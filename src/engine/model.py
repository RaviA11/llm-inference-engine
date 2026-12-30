import torch
from torch import Tensor, nn

from .attention import GroupedAttention
from .config import ModelConfig
from .layers import RMSNorm, SwiGLU


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.width, cfg.eps)
        self.attn = GroupedAttention(cfg)
        self.ff_norm = RMSNorm(cfg.width, cfg.eps)
        self.ff = SwiGLU(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ff(self.ff_norm(x))


class Decoder(nn.Module):
    """Map unpadded token IDs [B,T] to next-token logits [B,T,V]."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.width, cfg.eps)
        self.head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)

    def forward(self, ids: Tensor) -> Tensor:
        if ids.ndim != 2 or ids.size(0) == 0 or not 1 <= ids.size(1) <= self.cfg.context:
            raise ValueError(f"expected nonempty [batch, time] with time <= {self.cfg.context}")
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token IDs must be int32 or int64")
        if ids.min().item() < 0 or ids.max().item() >= self.cfg.vocab_size:
            raise ValueError("token ID outside vocabulary")
        x = self.embedding(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
