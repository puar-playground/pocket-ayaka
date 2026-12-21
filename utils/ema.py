import torch


class EMA(object):
    """Exponential moving average of the parameters (kept in fp32)."""

    def __init__(self, module, mu=0.999):
        self.mu = mu
        self.shadow = {name: p.detach().clone().float() for name, p in module.named_parameters() if p.requires_grad}
        self.params = None

    @torch.no_grad()
    def update(self, module):
        if self.params is None:
            named = dict(module.named_parameters())
            self.params = [named[name] for name in self.shadow]
        shadows = list(self.shadow.values())
        torch._foreach_mul_(shadows, self.mu)
        torch._foreach_add_(shadows, self.params, alpha=1 - self.mu)

    def ema_state_dict(self, module):
        """The module's state dict with the averaged parameters."""
        state = {k: v.detach().clone() for k, v in module.state_dict().items()}
        state.update({k: v.clone() for k, v in self.shadow.items()})
        return state

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        for name, value in state_dict.items():
            self.shadow[name].copy_(value)
