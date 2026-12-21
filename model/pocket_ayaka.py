import os

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from model.flow_lm import FlowLM
from model.mimi import build_mimi, decode_latents
from text import chunk, encode

HF_REPO = "puar-playground/pocket-ayaka"  # the released weights, as model.safetensors
CHECKPOINTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")


def checkpoint_file(path=HF_REPO, revision=None):
    """A local .safetensors file as it is, or a Hugging Face repo id -> its model.safetensors in checkpoints/, the same
    file as `hf download <repo> model.safetensors --local-dir checkpoints`, downloaded only if it is missing or old."""
    if os.path.isfile(path):
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(path, "model.safetensors", revision=revision, local_dir=CHECKPOINTS)

# seconds of silence after a piece of text, by the mark it ends with
PAUSE = {",": 0.15, ".": 0.4, "?": 0.45, "!": 0.45, "": 0.0}


def trim_silence(audio, sample_rate=24000):
    """Cut the silence before and after the speech (keeps 30 ms before and 60 ms after)."""
    hop = sample_rate // 100
    energy = np.sqrt((audio[: len(audio) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    voiced = np.where(energy > energy.max() * 0.01)[0]
    if len(voiced) == 0:
        return audio
    return audio[max(voiced[0] * hop - 3 * hop, 0): (voiced[-1] + 6) * hop]


class PocketAyaka(nn.Module):
    """The whole text-to-speech model: text tokens -> latents (flow_lm) -> 24 kHz audio (mimi decoder).

    Long texts are cut into pieces of about 10 s (text.chunk); each piece is generated on its own and the pieces are
    joined with a pause that follows the punctuation.
    """

    def __init__(self):
        super(PocketAyaka, self).__init__()
        self.flow_lm = FlowLM()
        self.mimi = build_mimi()
        self.sample_rate = 24000

    @classmethod
    def from_checkpoint(cls, path=HF_REPO, device="cpu", revision=None):
        """path: a local .safetensors file or a Hugging Face repo id (see checkpoint_file)."""
        model = cls()
        state = load_file(checkpoint_file(path, revision))
        weights = {k: v for k, v in state.items() if k.startswith(("flow_lm.", "mimi."))}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        # a release checkpoint may leave out the Mimi encoder, which only makes training data
        assert not unexpected, unexpected
        assert all(k.startswith(("mimi.encoder", "mimi.downsample")) for k in missing), missing
        return model.to(device).eval()

    @property
    def device(self):
        return self.flow_lm.audio_start.device

    def autocast(self):
        return torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def read_piece(self, text, temperature=0.3):
        """Audio (numpy) of one normalized piece of text, at most about 10 s."""
        tokens = torch.tensor(encode(text, normalized=True))
        with self.autocast():
            latents = self.flow_lm.generate(tokens, temperature=temperature)
        return decode_latents(self.mimi, latents).cpu().numpy()

    def pieces(self, text, temperature=0.3, seed=None):
        """(audio, pause) for each piece of text: the trimmed speech and the silence that follows it."""
        if seed is not None:
            torch.manual_seed(seed)
        for piece, last_mark in chunk(text):
            audio = trim_silence(self.read_piece(piece, temperature), self.sample_rate)
            yield audio, np.zeros(int(PAUSE[last_mark] * self.sample_rate), dtype=np.float32)

    def stream(self, text, temperature=0.3, seed=None):
        """Audio piece by piece, each followed by its pause, so that playback can start after the first piece."""
        for audio, pause in self.pieces(text, temperature, seed):
            yield np.concatenate([audio, pause])

    def synthesize(self, text, temperature=0.3, seed=None):
        """The whole text as one array, without the pause after the last piece."""
        parts = [p for audio, pause in self.pieces(text, temperature, seed) for p in (audio, pause)]
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts[:-1])
