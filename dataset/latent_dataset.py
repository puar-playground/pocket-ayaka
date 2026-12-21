import glob
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset, Sampler


class LatentDataset(Dataset):
    """Sentences with their token ids and Mimi latents, all in memory.

    data_dir (written by prepare_data.py):
        rows.jsonl             one row per sentence: id, wav, text, norm, tokens, split
        latents_*.safetensors  latents [sum of frames, 32], index [rows], frames [rows]
    Each split (e.g. train, real, valid) is a list of row numbers; a split can be repeated to weight it.
    """

    def __init__(self, data_dir, splits=("train",), repeat=None):
        self.data_dir = data_dir
        self.rows = [json.loads(line) for line in open(os.path.join(data_dir, "rows.jsonl"))]
        self.latents = [None] * len(self.rows)
        for path in sorted(glob.glob(os.path.join(data_dir, "latents_*.safetensors"))):
            shard = load_file(path)
            for row, latents in zip(shard["index"].tolist(), shard["latents"].split(shard["frames"].tolist())):
                self.latents[row] = latents

        self.split = {}
        for i, row in enumerate(self.rows):
            self.split.setdefault(row["split"], []).append(i)

        repeat = repeat or {}
        self.index = [i for name in splits for i in self.split.get(name, []) * repeat.get(name, 1)]
        missing = sum(self.latents[i] is None for i in self.index)
        assert not missing, f"{missing} rows without latents in {data_dir}"

    def num_frames(self, i):
        return len(self.latents[self.index[i]])

    def __getitem__(self, i):
        row = self.index[i]
        return self.latents[row], torch.tensor(self.rows[row]["tokens"])

    def __len__(self):
        return len(self.index)


def collate(items):
    """Right-padded latents [B, T, 32], mask [B, T] and the list of token tensors."""
    latents, tokens = zip(*items)
    lengths = torch.tensor([len(z) for z in latents])
    padded = torch.nn.utils.rnn.pad_sequence(latents, batch_first=True)
    mask = torch.arange(padded.shape[1])[None] < lengths[:, None]
    return padded, mask, list(tokens)


class BucketBatchSampler(Sampler):
    """Endless batches of sentences of similar length.

    Every epoch shuffles the dataset, takes this rank's share, sorts groups of batch_size * num_bucket_batches
    sentences by length and cuts them into batches of batch_size, shorter where the frames would pass max_frames.
    """

    def __init__(self, dataset, batch_size, max_frames=6400, num_bucket_batches=20, rank=0, world_size=1, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.max_frames = max_frames
        self.num_bucket_batches = num_bucket_batches
        self.rank = rank
        self.world_size = world_size
        self.seed = seed

    def cut(self, ids):
        batches, batch, frames = [], [], 0
        for i in ids:
            n = self.dataset.num_frames(i)
            if batch and (len(batch) == self.batch_size or frames + n > self.max_frames):
                batches.append(batch)
                batch, frames = [], 0
            batch.append(i)
            frames += n
        if len(batch) >= self.batch_size // 4:
            batches.append(batch)
        return batches

    def __iter__(self):
        epoch = 0
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(len(self.dataset))[self.rank::self.world_size]
            rng = np.random.default_rng([self.seed, epoch, self.rank])
            group_size = self.batch_size * self.num_bucket_batches
            for start in range(0, len(order), group_size):
                group = sorted(order[start:start + group_size].tolist(), key=self.dataset.num_frames)
                batches = self.cut(group)
                for b in rng.permutation(len(batches)):
                    yield batches[b]
            epoch += 1


def valid_batches(dataset, batch_size, rank=0, world_size=1):
    """Fixed, length-sorted batches of this rank's share of a validation set."""
    ids = sorted(range(len(dataset)), key=dataset.num_frames)[rank::world_size]
    return [collate([dataset[i] for i in ids[start:start + batch_size]]) for start in range(0, len(ids), batch_size)]
