import torch
from torch import Tensor, nn

from .config import ModelConfig


class Rotary(nn.Module):
    """Adjacent channel pairs. Checkpoint import must respect this convention."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        exponents = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim
        angles = torch.outer(torch.arange(cfg.context).float(), cfg.rope_base ** -exponents)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        # [batch, heads, time, head_dim] broadcasts against [time, head_dim/2].
        length = x.size(-2)
        c, s = self.cos[:length].to(x.dtype), self.sin[:length].to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
