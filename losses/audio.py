import torch
import torchaudio
from torch import nn


class MelLoss(nn.Module):
    """L1 distance of log-mel spectrograms at four resolutions."""

    def __init__(self, sample_rate=24000, resolutions=((256, 20), (512, 40), (1024, 80), (2048, 128))):
        super(MelLoss, self).__init__()
        self.mels = nn.ModuleList([torchaudio.transforms.MelSpectrogram(sample_rate, n_fft, hop_length=n_fft // 4,
                                                                        n_mels=n_mels, power=1, normalized=False)
                                   for n_fft, n_mels in resolutions])

    def forward(self, x, y):
        distance = [(mel(x).clamp(min=1e-4).log() - mel(y).clamp(min=1e-4).log()).abs().mean() for mel in self.mels]
        return sum(distance) / len(self.mels)


def discriminator_loss(real, fake):
    """Least-squares GAN: real scores -> 1, fake scores -> 0."""
    return sum(((r - 1) ** 2).mean() + (f ** 2).mean() for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_loss(fake):
    return sum(((f - 1) ** 2).mean() for f, _ in fake) / len(fake)


def feature_matching_loss(fake, real):
    """L1 between discriminator features of fake and real audio, relative to the size of the real features."""
    total = sum((u - v).abs().mean() / v.abs().mean().clamp(min=1e-4)
                for (_, fake_features), (_, real_features) in zip(fake, real)
                for u, v in zip(fake_features, real_features))
    return total / sum(len(features) for _, features in real)
