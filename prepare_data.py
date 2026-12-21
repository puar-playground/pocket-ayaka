"""Turn recordings and their texts into a training set for train.py and train_decoder.py.

The manifest is a jsonl file, one sentence per line:
    {"id": "0001", "wav": "/path/0001.wav", "text": "Hello, traveler.", "split": "train"}
Splits: train (synthetic or any speech), real (recordings of the target voice, repeated in training), valid, real_valid.
Run once per shard (e.g. one per GPU): python prepare_data.py --manifest M --out DIR --rank R --world_size W
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import save_file

from dataset.audio import FRAME_SIZE, load_audio
from model import HF_REPO, PocketAyaka
from text import NUM_ENGLISH_TOKENS, encode, normalize


def write_rows(manifest, out_dir):
    """Normalize and tokenize every text; drop the ones the tokenizer can only spell with byte pieces."""
    rows, skipped = [], 0
    for line in open(manifest):
        row = json.loads(line)
        norm = normalize(row["text"])
        tokens = encode(norm, normalized=True)
        if any(t < 260 for t in tokens):  # ids 0..259 are control and byte pieces
            skipped += 1
            continue
        num_han = sum("\u4e00" <= c <= "\u9fff" for c in norm)
        assert sum(t >= NUM_ENGLISH_TOKENS for t in tokens) == num_han, norm
        rows.append({**row, "norm": norm, "tokens": tokens})
    path = os.path.join(out_dir, "rows.jsonl")
    with open(path + ".tmp", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)  # other shards wait for this file
    print(f"{len(rows)} rows, {skipped} skipped (byte pieces)")


@torch.no_grad()
def write_latents(out_dir, mimi, rank, world_size, device, batch_size=16):
    rows = [json.loads(line) for line in open(os.path.join(out_dir, "rows.jsonl"))]
    mine = list(range(len(rows)))[rank::world_size]
    latents, index, frames = [], [], []
    with ThreadPoolExecutor(16) as pool:
        for start in range(0, len(mine), 512):
            part = mine[start:start + 512]
            audios = list(pool.map(lambda i: load_audio(rows[i]["wav"]), part))
            part = sorted(zip(part, audios), key=lambda p: len(p[1]))
            for b in range(0, len(part), batch_size):
                batch = part[b:b + batch_size]
                x = torch.zeros(len(batch), 1, max(len(a) for _, a in batch))
                for k, (_, audio) in enumerate(batch):
                    x[k, 0, :len(audio)] = torch.from_numpy(audio)
                z = mimi.encode_to_latent(x.to(device)).float().cpu()
                for k, (i, audio) in enumerate(batch):
                    n = len(audio) // FRAME_SIZE
                    latents.append(z[k, :n].clone())
                    index.append(i)
                    frames.append(n)
            print(f"rank {rank}: {min(start + 512, len(mine))}/{len(mine)}", flush=True)
    latents = torch.cat(latents)
    assert torch.isfinite(latents).all()
    save_file({"latents": latents, "index": torch.tensor(index), "frames": torch.tensor(frames)},
              os.path.join(out_dir, f"latents_{rank}.safetensors"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare training data: tokens and Mimi latents.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out", type=str, required=True, help="data directory")
    parser.add_argument("--checkpoint", type=str, default=HF_REPO, help="a .safetensors file or a Hugging Face repo id; has the Mimi encoder")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.rank == 0:
        write_rows(args.manifest, args.out)
    else:
        while not os.path.exists(os.path.join(args.out, "rows.jsonl")):
            time.sleep(5)
    mimi = PocketAyaka.from_checkpoint(args.checkpoint, args.device).mimi
    write_latents(args.out, mimi, args.rank, args.world_size, args.device)
