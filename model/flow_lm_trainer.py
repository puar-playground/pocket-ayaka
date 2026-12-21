from functools import partial

import torch
from torch import nn

from losses.drifting import DriftingLoss
from losses.eos import eos_loss
from model.flow_lm import FlowLM


class FlowLMTrainer(nn.Module):
    """FlowLM with its training losses: drifting loss of the drift head + eos_weight * end-of-speech loss."""

    def __init__(self, drifting_temperature=0.1345, num_negatives=64, eos_weight=0.1, text_dropout=0.1):
        super(FlowLMTrainer, self).__init__()
        self.flow_lm = FlowLM()
        self.drifting_loss = DriftingLoss(temperature=drifting_temperature, num_negatives=num_negatives)
        self.eos_weight = eos_weight
        self.text_dropout = text_dropout

    def forward(self, latents, mask, text_tokens):
        """latents: [B, T, 32] raw Mimi latents, mask: [B, T] valid frames, text_tokens: list of B token tensors."""
        batch_size = latents.shape[0]
        dropout = self.text_dropout if self.training else 0.0
        keep_text = torch.rand(batch_size) < 1 - dropout

        target = self.flow_lm.normalize(latents)
        h = self.flow_lm(target, text_tokens, keep_text)  # [B, T + 1, head_dim]

        # one more position than frames, so that the longest row of the batch also has its end-of-speech target
        end_mask = torch.cat([mask, torch.zeros_like(mask[:, :1])], dim=1)
        end_loss = eos_loss(self.flow_lm.eos_head(h).squeeze(-1), end_mask)
        h = h[:, :-1]  # [B, T, head_dim]: position t predicts latent t

        # the drift head is small; its loss runs in fp32 (the backward through 64 samples overflows in bf16)
        with torch.autocast(device_type=latents.device.type, enabled=False):
            drift_head = partial(self.flow_lm.drift_head, h[mask].float())
            flow_loss, drifting = self.drifting_loss(drift_head, target[mask].float())

        loss = flow_loss + self.eos_weight * end_loss
        metrics = {"loss": loss.detach(), "flow_loss": flow_loss.detach(), "drifting_loss": drifting,
                   "eos_loss": end_loss.detach(), "temperature": self.drifting_loss.temperature.detach().squeeze()}
        return loss, metrics
