from math import sqrt

import torch
from torch import Tensor, nn

from .config import ModelConfig
from .rope import Rotary


def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Full sequence only. The diagonal is visible to each query."""
    scores = (q @ k.transpose(-2, -1)) / sqrt(q.size(-1))
    n = q.size(-2)
    future = torch.ones(n, n, device=q.device, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(future, -torch.inf)
    weights = scores.softmax(dim=-1)
    return weights @ v


class GroupedAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        kv_width = cfg.kv_heads * cfg.head_dim
        self.query = nn.Linear(cfg.width, cfg.width, bias=False)
        self.key = nn.Linear(cfg.width, kv_width, bias=False)
        self.value = nn.Linear(cfg.width, kv_width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.rotary = Rotary(cfg)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape

        def split_heads(y: Tensor) -> Tensor:
            return y.reshape(batch, length, -1, self.cfg.head_dim).transpose(1, 2)

        q = self.rotary(split_heads(self.query(x)))
        k = self.rotary(split_heads(self.key(x)))
        v = split_heads(self.value(x))
        # Explicit repetition makes sharing easy to inspect. It costs temporary memory.
        group = self.cfg.heads // self.cfg.kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        attended = causal_attention(q, k, v)
        return self.out(attended.transpose(1, 2).reshape(batch, length, width))
