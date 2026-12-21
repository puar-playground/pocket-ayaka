import math

import torch
from torch import nn


def pairwise_distance(x, y, eps=1e-8):
    """Euclidean distances [B, N, M] between x [B, N, D] and y [B, M, D]."""
    square = x.square().sum(-1)[:, :, None] + y.square().sum(-1)[:, None, :] - 2 * torch.einsum("bnd,bmd->bnm", x, y)
    return square.clamp(min=eps).sqrt()


class DriftingLoss(nn.Module):
    """Training loss of the one-step drift head (Drifting models, https://arxiv.org/abs/2602.04770).

    For every position the head makes num_negatives samples from fresh noise. Each sample is pulled towards the data
    latent and pushed away from the other samples (a Laplacian kernel on normalized distances); the head regresses onto
    its own output moved by that drift: ||x - stopgrad(x + V)||^2.
    The kernel temperature is learned: it maximizes the share of kernel mass that the data latent gets.
    """

    def __init__(self, temperature=0.1345, num_negatives=64, min_scale=1e-3, min_temperature=1e-3):
        super(DriftingLoss, self).__init__()
        self.num_negatives = num_negatives
        self.min_scale = min_scale
        self.min_temperature = min_temperature
        self.temperature = nn.Parameter(torch.full((1,), temperature))

    def drift(self, distances, x, positives, negatives, temperature):
        num_positives = positives.shape[1]
        logit = -distances / temperature  # [N, num_negatives, num_positives + num_negatives]
        # log-mass of the data relative to a flat kernel (0 = chance)
        log_mass = logit.log_softmax(dim=-1)[..., :num_positives].logsumexp(dim=-1)
        positive_log_mass = log_mass + math.log(self.num_negatives / num_positives)

        affinity = (logit.softmax(dim=-1) * logit.softmax(dim=-2)).clamp(min=1e-6).sqrt().detach()
        affinity_positive, affinity_negative = affinity[..., :num_positives], affinity[..., num_positives:]
        weight_positive = affinity_positive * affinity_negative.sum(dim=-1, keepdim=True)
        weight_negative = affinity_negative * affinity_positive.sum(dim=-1, keepdim=True)
        force = weight_positive @ positives - weight_negative @ negatives
        force = force - (weight_positive.sum(dim=-1, keepdim=True) - weight_negative.sum(dim=-1, keepdim=True)) * x
        # normalize by the mean force size over the batch
        rms = force.square().mean((-1, -2), keepdim=True).clamp(min=1e-8).sqrt()
        return force / rms.mean(dim=0, keepdim=True), positive_log_mass

    def forward(self, drift_head, target):
        """drift_head: noise [N, D] -> sample [N, D] (the head with its condition bound); target: data latents [N, D]."""
        noise = torch.randn(self.num_negatives, *target.shape, device=target.device, dtype=target.dtype)
        x = torch.vmap(drift_head, out_dims=1)(noise)  # [N, num_negatives, D]
        negatives = x.detach()
        positives = target[:, None]
        num_positives = 1
        with torch.no_grad():
            distances = torch.cat([pairwise_distance(negatives, positives), pairwise_distance(negatives, negatives)], dim=-1)
            n = self.num_negatives + num_positives
            scale = (distances * n / (n - 1)).mean(dim=(-1, -2), keepdim=True).clamp(min=self.min_scale)
            # a sample never attracts or repels itself
            self_mask = torch.eye(self.num_negatives, device=x.device) * 100.0
            distances = distances / scale + torch.cat([torch.zeros_like(distances[..., :num_positives]),
                                                       self_mask.expand_as(distances[..., num_positives:])], dim=-1)
            input_scale = scale / x.shape[-1] ** 0.5
        x, positives, negatives = (v / input_scale for v in (x, positives, negatives))

        temperature = self.temperature.clamp(min=self.min_temperature)
        force, positive_log_mass = self.drift(distances, x.detach(), positives, negatives, temperature)
        drifting_loss = (x - (x + force).detach()).square().mean(dim=(-1, -2))
        # per position, the sample that puts the most mass on the data sets the temperature
        temperature_loss = -positive_log_mass.amax(dim=-1).mean()
        return drifting_loss.mean() + temperature_loss, drifting_loss.mean().detach()
