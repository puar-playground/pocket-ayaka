import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    """Looks at the waveform folded into rows of `period` samples (HiFi-GAN)."""

    def __init__(self, period):
        super(PeriodDiscriminator, self).__init__()
        self.period = period
        channels = [1, 32, 64, 128, 256, 256]
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(channels[i], channels[i + 1], (5, 1), (3 if i < 4 else 1, 1), (2, 0)))
                                    for i in range(5)])
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, x):
        x = F.pad(x, (0, -x.shape[-1] % self.period), mode="reflect")
        x = x.view(x.shape[0], 1, -1, self.period)
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        return self.output(x), features


class STFTDiscriminator(nn.Module):
    """Looks at the complex spectrogram (real and imaginary parts) at one resolution."""

    def __init__(self, n_fft):
        super(STFTDiscriminator, self).__init__()
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(n_fft))
        channels = [2, 32, 32, 64, 64, 64]
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(channels[i], channels[i + 1],
                                                          (3, 9) if i else (7, 7),
                                                          (1, 2) if 0 < i < 4 else (1, 1),
                                                          (1, 4) if i else (3, 3)))
                                    for i in range(5)])
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        spec = torch.stft(x[:, 0], self.n_fft, self.n_fft // 4, window=self.window, return_complex=True, normalized=True)
        x = torch.stack([spec.real, spec.imag], 1).transpose(2, 3)
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        return self.output(x), features


class Discriminator(nn.Module):
    """Five period discriminators and four STFT discriminators; returns a (score, features) pair for each."""

    def __init__(self, periods=(2, 3, 5, 7, 11), n_ffts=(2048, 1024, 512, 256)):
        super(Discriminator, self).__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods] +
                                            [STFTDiscriminator(n) for n in n_ffts])

    def forward(self, x):
        return [d(x) for d in self.discriminators]
