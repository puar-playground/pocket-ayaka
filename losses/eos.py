import torch
import torch.nn.functional as F


def eos_loss(eos_logits, mask):
    """End-of-speech loss. eos_logits, mask: [B, T]; the target is 1 on the first position after the speech.

    Counted over the valid positions and that first padded one.
    """
    is_end = ~mask
    is_end[:, 0] = False
    counted = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    loss = is_end * F.softplus(-eos_logits) + ~is_end * F.softplus(eos_logits)
    return (loss * counted).sum() / counted.sum().clamp(min=1)
