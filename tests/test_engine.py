from math import cos, sin

import pytest
import torch
from torch.nn import functional as F

from engine import Decoder, ModelConfig
from engine.attention import GroupedAttention, causal_attention
from engine.layers import RMSNorm, SwiGLU
from engine.rope import Rotary


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(336)


@pytest.fixture
def cfg():
    return ModelConfig(width=16, hidden=24, vocab_size=32, context=8)


@pytest.mark.parametrize("invalid", [
    {"heads": 3}, {"kv_heads": 3}, {"layers": 0}, {"width": 12},
    {"eps": 0}, {"context": -1}, {"rope_base": float("nan")},
])
def test_config(invalid):
    with pytest.raises(ValueError):
        ModelConfig(**invalid)


def test_rmsnorm(cfg):
    x = torch.randn(2, 3, cfg.width)
    x[0, 0].zero_()
    norm = RMSNorm(cfg.width, cfg.eps)
    with torch.no_grad():
        norm.weight.copy_(torch.arange(cfg.width))
    expected = F.rms_norm(x, (cfg.width,), norm.weight, cfg.eps)
    torch.testing.assert_close(norm(x), expected)


def test_swiglu(cfg):
    x = torch.randn(2, 3, cfg.width)
    ff = SwiGLU(cfg)
    g = x @ ff.gate.weight.T
    expected = (g * g.sigmoid() * (x @ ff.up.weight.T)) @ ff.down.weight.T
    torch.testing.assert_close(ff(x), expected)


def test_rotations(cfg):
    x = torch.tensor([1., 0., 1., 0.]).expand(1, 1, 4, 4)
    rotated = Rotary(cfg)(x)
    torch.testing.assert_close(rotated[..., 0, :], x[..., 0, :])
    expected = torch.tensor([cos(1), sin(1), cos(.01), sin(.01)])
    torch.testing.assert_close(rotated[0, 0, 1], expected)
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))


def test_attention_reference():
    q, k, v = torch.randn(3, 2, 4, 7, 8)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(causal_attention(q, k, v), expected)


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_group_mapping(kv_heads):
    # Independent reference: compute every query head separately with its assigned KV.
    cfg = ModelConfig(width=16, kv_heads=kv_heads)
    layer = GroupedAttention(cfg)
    x = torch.randn(2, 5, cfg.width)
    heads = []
    for i in range(cfg.heads):
        j = i // (cfg.heads // kv_heads)
        q = layer.query(x).chunk(cfg.heads, dim=-1)[i]
        k = layer.key(x).chunk(kv_heads, dim=-1)[j]
        v = layer.value(x).chunk(kv_heads, dim=-1)[j]
        heads.append(F.scaled_dot_product_attention(
            layer.rotary(q), layer.rotary(k), v, is_causal=True
        ))
    torch.testing.assert_close(layer(x), layer.out(torch.cat(heads, dim=-1)))


def test_prefix_and_batch_independence(cfg):
    model = Decoder(cfg).eval()
    ids = torch.randint(cfg.vocab_size, (2, cfg.context))
    full = model(ids)
    assert full.shape == (2, 8, 32)
    assert torch.isfinite(full).all()
    for length in (1, 3, 8):
        torch.testing.assert_close(model(ids[:1, :length]), full[:1, :length])
    changed = ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % cfg.vocab_size
    torch.testing.assert_close(model(changed)[:, :3], full[:, :3])


def test_gradients(cfg):
    model = Decoder(cfg)
    model(torch.tensor([[1, 2, 3]])).square().mean().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.parametrize("shape", [(2,), (0, 2), (2, 0), (1, 9)])
def test_bad_shape(cfg, shape):
    with pytest.raises(ValueError):
        Decoder(cfg)(torch.zeros(shape, dtype=torch.long))


def test_invalid_tokens(cfg):
    model = Decoder(cfg)
    with pytest.raises(TypeError):
        model(torch.ones(1, 2))
    for token in (-1, cfg.vocab_size):
        with pytest.raises(ValueError):
            model(torch.tensor([[token]]))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_mps_matches_cpu(cfg):
    ids = torch.tensor([[1, 2, 3, 4]])
    model = Decoder(cfg).eval()
    with torch.inference_mode():
        expected = model(ids)
        actual = model.to("mps")(ids.to("mps")).cpu()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
