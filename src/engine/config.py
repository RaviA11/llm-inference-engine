from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    width: int = 128
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    hidden: int = 352
    context: int = 256
    rope_base: float = 10000.0
    eps: float = 1e-5

    def __post_init__(self) -> None:
        for key in ("vocab_size", "width", "layers", "heads", "kv_heads", "hidden", "context"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.width % self.heads or self.heads % self.kv_heads:
            raise ValueError("width must divide evenly into heads and heads into KV groups")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        if not all(isfinite(x) and x > 0 for x in (self.eps, self.rope_base)):
            raise ValueError("eps and rope_base must be finite and positive")

    @property
    def head_dim(self) -> int:
        return self.width // self.heads
