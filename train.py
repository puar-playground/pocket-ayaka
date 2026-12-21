"""Train (fine-tune) the flow model on a data directory made by prepare_data.py.

One GPU:   python train.py --data DIR --run_dir RUN
Several:   torchrun --nproc-per-node 8 train.py --data DIR --run_dir RUN
A run resumes from the newest RUN/checkpoint_*.pt. RUN/pocket-ayaka.safetensors is refreshed at every checkpoint
(EMA weights + the Mimi codec of --init), ready for synthesize.py.
"""
import argparse
import glob
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.latent_dataset import BucketBatchSampler, LatentDataset, collate, valid_batches
from model import HF_REPO, checkpoint_file
from model.flow_lm_trainer import FlowLMTrainer
from utils.ema import EMA
from utils.learning import learning_rate_at, set_learning_rate, set_random_seed
from utils.optimizer import build_optimizer


def get_args():
    parser = argparse.ArgumentParser(description="Train the Pocket Ayaka flow model.")
    parser.add_argument("--data", type=str, required=True, help="data directory from prepare_data.py")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--init", type=str, default=HF_REPO,
                        help="start weights (flow_lm.*), and the Mimi codec of the exported model")
    parser.add_argument("--real_repeat", type=int, default=5, help="weight of the real recordings (split real)")
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64, help="sentences per GPU")
    parser.add_argument("--max_batch_frames", type=int, default=6400, help="latent frames per GPU batch at most")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    parser.add_argument("--muon_lr", type=float, default=0.005, help="Muon learning rate")
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--max_norm", type=float, default=3.0, help="gradient clipping")
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--eos_weight", type=float, default=0.1)
    parser.add_argument("--text_dropout", type=float, default=0.1)
    parser.add_argument("--num_negatives", type=int, default=64, help="samples per position in the drifting loss")
    parser.add_argument("--compile", action="store_true", help="torch.compile the transformer layers and the head")
    parser.add_argument("--log_freq", type=int, default=100)
    parser.add_argument("--valid_freq", type=int, default=2500)
    parser.add_argument("--num_valid_batches", type=int, default=20)
    parser.add_argument("--ckpt_freq", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.init = checkpoint_file(args.init)  # a repo id -> the downloaded file
    return args


def setup_distributed():
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device
    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    return rank, world_size, device


def build_model(args, device):
    init = load_file(args.init)
    model = FlowLMTrainer(drifting_temperature=init["drifting_temperature"].item(), num_negatives=args.num_negatives,
                          eos_weight=args.eos_weight, text_dropout=args.text_dropout)
    model.flow_lm.load_state_dict({k[len("flow_lm."):]: v for k, v in init.items() if k.startswith("flow_lm.")})
    return model.to(device)


def save_checkpoint(args, step, model, optimizer, ema):
    path = os.path.join(args.run_dir, f"checkpoint_{step:08d}.pt")
    torch.save({"step": step, "model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict()},
               path + ".tmp")
    os.replace(path + ".tmp", path)
    for old in sorted(glob.glob(os.path.join(args.run_dir, "checkpoint_*.pt")))[:-1]:
        # older checkpoints keep the weights, the optimizer state is only needed to resume
        state = torch.load(old, map_location="cpu", weights_only=True)
        if "optimizer" in state:
            state.pop("optimizer")
            torch.save(state, old)

    # the model for synthesize.py: EMA weights + the codec of --init
    weights = ema.ema_state_dict(model)
    export = {k: v.float().contiguous() for k, v in load_file(args.init).items() if k.startswith("mimi.")}
    export.update({k: v.float().contiguous() for k, v in weights.items() if k.startswith("flow_lm.")})
    export["drifting_temperature"] = weights["drifting_loss.temperature"].float()
    save_file(export, os.path.join(args.run_dir, "pocket-ayaka.safetensors"))


@torch.no_grad()
def validate(model, batches, device, autocast):
    model.eval()
    totals, n = {}, 0
    for latents, mask, tokens in batches:
        with autocast:
            _, metrics = model(latents.to(device), mask.to(device), tokens)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        n += 1
    model.train()
    # average over the batches of every rank, not only rank 0's share of the validation set
    names = sorted(totals)
    summed = torch.tensor([totals[k] for k in names] + [n], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(summed)
    return {k: (summed[i] / summed[-1].clamp(min=1)).item() for i, k in enumerate(names)}


def train(args):
    rank, world_size, device = setup_distributed()
    set_random_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.run_dir, exist_ok=True)

    model = build_model(args, device)
    optimizer = build_optimizer(model.flow_lm, [model.drifting_loss.temperature], lr=args.lr, muon_lr=args.muon_lr)
    ema = EMA(model, mu=args.ema)

    step = 0
    checkpoints = sorted(glob.glob(os.path.join(args.run_dir, "checkpoint_*.pt")))
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed from {checkpoints[-1]}", flush=True)

    wrapped = model
    if world_size > 1:
        wrapped = DDP(model, device_ids=[device.index], find_unused_parameters=not args.compile)
    if args.compile:
        for layer in model.flow_lm.transformer.layers:
            layer.compile(dynamic=True)
        model.flow_lm.drift_head.compile(dynamic=True)

    # data: a fresh seed after a resume, so that the run does not replay the same order
    train_data = LatentDataset(args.data, splits=("train", "real"), repeat={"real": args.real_repeat})
    sampler = BucketBatchSampler(train_data, args.batch_size, args.max_batch_frames, rank=rank, world_size=world_size,
                                 seed=args.seed + step)
    train_loader = iter(DataLoader(train_data, batch_sampler=sampler, collate_fn=collate, num_workers=2,
                                   pin_memory=True, prefetch_factor=4))
    valid_data = LatentDataset(args.data, splits=("valid",))
    valid = valid_batches(valid_data, args.batch_size, rank, world_size)[:args.num_valid_batches]
    if rank == 0:
        print(f"{len(train_data)} training sentences, {len(valid_data)} validation sentences", flush=True)

    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    model.train()
    # in a job log (not a terminal) the bar is written once a minute instead of in place
    progress_bar = tqdm(total=args.max_steps, initial=step, desc="train", disable=rank != 0, dynamic_ncols=True,
                        mininterval=1 if sys.stderr.isatty() else 60)
    while step < args.max_steps:
        lr = learning_rate_at(step, args.lr, args.warmup_steps, args.max_steps)
        set_learning_rate(optimizer, lr)

        latents, mask, tokens = next(train_loader)
        with autocast:
            loss, metrics = wrapped(latents.to(device, non_blocking=True), mask.to(device, non_blocking=True), tokens)
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
        if not torch.isfinite(grad_norm):
            raise SystemExit(f"non-finite gradient at step {step}")
        optimizer.step()
        ema.update(model)
        step += 1

        progress_bar.update(1)
        if rank == 0 and (step % args.log_freq == 0 or step <= 3):
            logs = {k: f"{v.item():.4f}" for k, v in metrics.items() if k != "temperature"}
            progress_bar.set_postfix(lr=f"{lr:.2e}", grad=f"{grad_norm.item():.2f}", **logs)
        if step % args.valid_freq == 0 or step == args.max_steps:
            result = validate(model, valid, device, autocast)
            if rank == 0:
                progress_bar.write(f"valid @ {step}: " + " ".join(f"{k} {v:.4f}" for k, v in result.items()))
        if rank == 0 and (step % args.ckpt_freq == 0 or step == args.max_steps):
            save_checkpoint(args, step, model, optimizer, ema)
    progress_bar.close()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    train(get_args())
