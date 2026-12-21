"""The drift head: a one-step generator from noise to a latent, conditioned on the transformer output.

An MLP with adaptive LayerNorm (AdaLN), adapted from the diffusion-loss MLP of MAR
(https://github.com/LTH14/mar, models/diffloss.py) as used in Kyutai's Pocket TTS.
"""
import torch
from torch import nn


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class LayerNorm(nn.Module):
    """LayerNorm written out (the built-in one does not support jvp)."""

    def __init__(self, channels, eps=1e-6, elementwise_affine=True):
        super(LayerNorm, self).__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        if hasattr(self, "weight"):
            x = x * self.weight + self.bias
        return x


class ResBlock(nn.Module):
    """x + gate * MLP(modulate(LayerNorm(x), shift, scale)); shift, scale and gate come from the condition y."""

    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.in_ln = LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(channels, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 3 * channels))

    def forward(self, x, y):
        shift, scale, gate = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = self.mlp(modulate(self.in_ln(x), shift, scale))
        return x + gate * h


class FinalLayer(nn.Module):
    """LayerNorm without affine, modulated by the condition, then a linear layer to the output size."""

    def __init__(self, channels, out_channels):
        super(FinalLayer, self).__init__()
        self.norm_final = LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(channels, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 2 * channels))

    def forward(self, x, y):
        shift, scale = self.adaLN_modulation(y).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class DriftHead(nn.Module):
    """noise [N, latent_dim] + condition [N, cond_dim] -> normalized latent [N, latent_dim], in one step."""

    def __init__(self, latent_dim=32, width=192, cond_dim=64, num_blocks=4):
        super(DriftHead, self).__init__()
        self.input_proj = nn.Linear(latent_dim, width)
        self.cond_embed = nn.Linear(cond_dim, width)
        self.res_blocks = nn.ModuleList([ResBlock(width) for _ in range(num_blocks)])
        self.final_layer = FinalLayer(width, latent_dim)

    def forward(self, condition, noise):
        x = self.input_proj(noise)
        y = self.cond_embed(condition)
        for block in self.res_blocks:
            x = block(x, y)
        return self.final_layer(x, y)
