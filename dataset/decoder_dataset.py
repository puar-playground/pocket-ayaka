from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from dataset.audio import FRAME_SIZE, load_audio


class DecoderCrops(object):
    """Endless batches of (latents, audio, valid frames) crops of num_frames frames for decoder training.

    Half of every batch comes from the real recordings (split real, cached in memory), half from split train.
    """

    def __init__(self, dataset, batch_size=16, num_frames=36, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_frames = num_frames
        self.rng = np.random.default_rng(seed)
        long_enough = lambda split: [i for i in dataset.split[split] if len(dataset.latents[i]) >= 13]
        self.real = long_enough("real")
        self.synthetic = long_enough("train")
        self.cache = {}
        self.pool = ThreadPoolExecutor(12)

    def audio(self, row):
        if row in self.cache:
            return self.cache[row]
        audio = load_audio(self.dataset.rows[row]["wav"])
        if self.dataset.rows[row]["split"] == "real":
            self.cache[row] = audio
        return audio

    def crop(self, row, position):
        latents, audio = self.dataset.latents[row], self.audio(row)
        start = int(position * max(len(latents) - self.num_frames + 1, 1))
        latents = latents[start:start + self.num_frames]
        audio = torch.from_numpy(audio[start * FRAME_SIZE:(start + self.num_frames) * FRAME_SIZE])
        n = len(latents)
        return (F.pad(latents, (0, 0, 0, self.num_frames - n)), F.pad(audio, (0, self.num_frames * FRAME_SIZE - len(audio))), n)

    def __iter__(self):
        while True:
            half = self.batch_size // 2
            rows = list(self.rng.choice(self.real, half)) + list(self.rng.choice(self.synthetic, self.batch_size - half))
            latents, audio, frames = zip(*self.pool.map(self.crop, rows, self.rng.random(self.batch_size)))
            yield torch.stack(latents), torch.stack(audio)[:, None], torch.tensor(frames)


def prefetch(iterator, size=4):
    """Run an iterator in a background thread, keeping up to `size` items ready."""
    import queue
    import threading

    items = queue.Queue(size)
    threading.Thread(target=lambda: [items.put(x) for x in iterator], daemon=True).start()
    while True:
        yield items.get()
