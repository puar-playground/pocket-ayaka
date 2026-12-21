"""Fine-tune the decoder side of Mimi (upsample, decoder transformer, SEANet decoder, quantizer projection) on the
target voice. The encoder is frozen, so the latents and the flow model stay valid.

Loss: 15 * multi-scale log-mel L1 + least-squares GAN + 2 * feature matching (weights not tuned, see train()).
The input latents get a little noise, because at inference they come from the flow model and not from the encoder.
Usage: python train_decoder.py --data DIR --run_dir RUN   (one GPU; resumes from RUN/last.pt)
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from tqdm import tqdm

from dataset.audio import FRAME_SIZE, load_audio
from dataset.decoder_dataset import DecoderCrops, prefetch
from dataset.latent_dataset import LatentDataset
from losses.audio import MelLoss, discriminator_loss, feature_matching_loss, generator_loss
from model import HF_REPO, PocketAyaka, checkpoint_file, decode_batch
from model.discriminator import Discriminator

SKIP_FRAMES = 8  # the first frames of a crop get no loss: the decoder starts there without its past


def get_args():
    parser = argparse.ArgumentParser(description="Fine-tune the Mimi decoder on the target voice.")
    parser.add_argument("--data", type=str, required=True, help="data directory from prepare_data.py")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--init", type=str, default=HF_REPO)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=2000, help="steps in which only the discriminators learn")
    parser.add_argument("--noise", type=float, default=0.1, help="latent noise, in units of the latent std")
    parser.add_argument("--save_freq", type=int, default=5000)
    args = parser.parse_args()
    args.init = checkpoint_file(args.init)  # a repo id -> the downloaded file
    return args


def decoder_parameters(mimi):
    return {k: p for k, p in mimi.named_parameters() if not k.startswith(("encoder.", "encoder_transformer.", "downsample."))}


@torch.no_grad()
def validate(mimi, mel_loss, dataset, out_dir):
    """Round trip of the held-out real recordings and 40 held-out synthetic sentences; writes the real ones."""
    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for name, rows in (("real", dataset.split.get("real_valid", [])), ("synthetic", dataset.split.get("valid", [])[:40])):
        distances = []
        for row in rows:
            audio = decode_batch(mimi, dataset.latents[row][None].cuda())
            target = torch.from_numpy(load_audio(dataset.rows[row]["wav"])).cuda()[None, None]
            distances.append(mel_loss(audio, target).item())
            if name == "real":
                sf.write(os.path.join(out_dir, dataset.rows[row]["id"] + ".wav"), audio[0, 0].float().cpu().numpy(), 24000)
        result[name] = round(float(np.mean(distances)), 4) if distances else None
    return result


def save(args, step, mimi, ema):
    export = load_file(args.init)
    export.update({"mimi." + k: v.float().cpu().contiguous() for k, v in ema.items()})
    save_file(export, os.path.join(args.run_dir, "pocket-ayaka.safetensors"))
    torch.save({k: v.cpu() for k, v in ema.items()}, os.path.join(args.run_dir, f"decoder_{step:06d}.pt"))


def train(args):
    os.makedirs(args.run_dir, exist_ok=True)
    torch.manual_seed(0)
    tts = PocketAyaka.from_checkpoint(args.init, "cuda")
    mimi, latent_std = tts.mimi, tts.flow_lm.latent_std
    mimi.requires_grad_(False)
    generator = decoder_parameters(mimi)
    for p in generator.values():
        p.requires_grad_(True)
    print(f"training {sum(p.numel() for p in generator.values()) / 1e6:.2f}M decoder parameters", flush=True)

    discriminator, mel_loss = Discriminator().cuda(), MelLoss().cuda()
    optimizer_g = torch.optim.AdamW(generator.values(), args.lr, betas=(0.8, 0.99), weight_decay=0.0)
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), 2e-4, betas=(0.8, 0.99), weight_decay=0.0)
    ema = {k: v.detach().clone() for k, v in generator.items()}
    step = 0
    last = os.path.join(args.run_dir, "last.pt")
    if os.path.exists(last):
        state = torch.load(last, map_location="cuda", weights_only=True)
        step, ema = state["step"], state["ema"]
        for k, v in generator.items():
            v.data.copy_(state["generator"][k])
        discriminator.load_state_dict(state["discriminator"])
        optimizer_g.load_state_dict(state["optimizer_g"])
        optimizer_d.load_state_dict(state["optimizer_d"])
        print(f"resumed at step {step}", flush=True)

    dataset = LatentDataset(args.data, splits=())
    crops = DecoderCrops(dataset, args.batch_size, seed=step)
    num_frames = crops.num_frames
    if step == 0:
        print("valid @ 0:", validate(mimi, mel_loss, dataset, os.path.join(args.run_dir, "valid_0")), flush=True)

    batches = prefetch(iter(crops))
    progress_bar = tqdm(total=args.steps, initial=step, desc="train decoder", dynamic_ncols=True,
                        mininterval=1 if sys.stderr.isatty() else 60)
    while step < args.steps:
        lr = args.lr * min(1.0, max(0.05, 2 * (1 - step / args.steps)))  # constant, then linear decay over the second half
        for group in optimizer_g.param_groups:
            group["lr"] = lr
        latents, target, frames = (t.cuda(non_blocking=True) for t in next(batches))
        latents = latents + args.noise * torch.rand(len(latents), 1, 1, device="cuda") * latent_std * torch.randn_like(latents)
        audio = decode_batch(mimi, latents)
        valid = (torch.arange(num_frames, device="cuda")[None] < frames[:, None]).repeat_interleave(FRAME_SIZE, 1)[:, None]
        audio, target = (audio * valid)[..., SKIP_FRAMES * FRAME_SIZE:], (target * valid)[..., SKIP_FRAMES * FRAME_SIZE:]

        # discriminator step
        d_loss = discriminator_loss(discriminator(target), discriminator(audio.detach()))
        optimizer_d.zero_grad()
        d_loss.backward()
        nn.utils.clip_grad_norm_(discriminator.parameters(), 10.0)
        optimizer_d.step()

        # generator step; a spectral loss alone makes a metallic sound, so the decoder waits for the discriminators
        m_loss = mel_loss(audio, target)
        a_loss = f_loss = torch.zeros((), device="cuda")
        if step >= args.warmup_steps:
            discriminator.requires_grad_(False)
            with torch.no_grad():
                real = discriminator(target)
            fake = discriminator(audio)
            a_loss, f_loss = generator_loss(fake), feature_matching_loss(fake, real)
            discriminator.requires_grad_(True)
        # The loss weights were NOT tuned. They follow the HiFi-GAN convention (mel 45, GAN 1, feature matching 2),
        # with the mel weight lowered to 15; no other values were tried. Only their ratios matter much: the generator
        # gradient is clipped at 5.0 and is clipped at almost every step.
        loss = 15 * m_loss + a_loss + 2 * f_loss
        optimizer_g.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(generator.values(), 5.0)
        assert torch.isfinite(grad_norm), f"non-finite gradient at step {step}"
        if step >= args.warmup_steps:
            optimizer_g.step()
        step += 1
        with torch.no_grad():
            for k, v in generator.items():
                ema[k].lerp_(v, 0.001)

        progress_bar.update(1)
        if step % 100 == 0 or step < 4:
            progress_bar.set_postfix(mel=f"{m_loss.item():.4f}", adv=f"{a_loss.item():.3f}", fm=f"{f_loss.item():.3f}",
                                     disc=f"{d_loss.item():.3f}", grad=f"{grad_norm.item():.2f}")
        if step % args.save_freq == 0 or step == args.steps:
            raw = {k: v.detach().clone() for k, v in generator.items()}
            for k, v in generator.items():
                v.data.copy_(ema[k])
            result = validate(mimi, mel_loss, dataset, os.path.join(args.run_dir, f"valid_{step}"))
            progress_bar.write(f"valid @ {step}: {result}")
            for k, v in generator.items():
                v.data.copy_(raw[k])
            save(args, step, mimi, ema)
            torch.save({"step": step, "generator": raw, "ema": ema, "discriminator": discriminator.state_dict(),
                        "optimizer_g": optimizer_g.state_dict(), "optimizer_d": optimizer_d.state_dict()}, last + ".tmp")
            os.replace(last + ".tmp", last)
    progress_bar.close()


if __name__ == "__main__":
    train(get_args())
