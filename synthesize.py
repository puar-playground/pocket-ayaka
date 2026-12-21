import argparse
import time

import soundfile as sf
import torch

from model import HF_REPO, PocketAyaka

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read a text aloud with Pocket Ayaka.")
    parser.add_argument("--text", type=str, default="Nice to meet you! My GPU ran for 3.5 hours.", help="text to read")
    parser.add_argument("--text_file", type=str, default="", help="read the text from this file instead")
    parser.add_argument("--output", type=str, default="output.wav", help="output wav file (24 kHz)")
    parser.add_argument("--checkpoint", type=str, default=HF_REPO, help="a .safetensors file or a Hugging Face repo id")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = torch default")
    parser.add_argument("--temperature", type=float, default=0.3, help="noise of the drift head, lower = steadier")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    # line breaks are kept: normalize() turns them into spaces and drops the ones between Hanzi
    text = open(args.text_file).read() if args.text_file else args.text

    tts = PocketAyaka.from_checkpoint(args.checkpoint, args.device)
    start = time.time()
    audio = tts.synthesize(text, temperature=args.temperature, seed=args.seed)
    elapsed = time.time() - start
    sf.write(args.output, audio, tts.sample_rate)
    print(f"{len(audio) / tts.sample_rate:.1f} s of audio in {elapsed:.1f} s -> {args.output}")
