"""Checks for the from-scratch attention and transformer."""
import torch
import torch.nn.functional as F

from src.models import build_model
from src.models.attention import MultiHeadSelfAttention, scaled_dot_product_attention
from src.models.transformer import SignTransformer


def test_sdpa_matches_torch_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 4, 10, 16) for _ in range(3))
    pad = torch.zeros(3, 10, dtype=torch.bool)
    pad[0, 7:] = True
    pad[2, 3:] = True
    ours, w = scaled_dot_product_attention(q, k, v, pad)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(3, 4, 10), atol=1e-5)
    assert (w[0, :, :, 7:] == 0).all()


def test_multihead_matches_nn_multiheadattention():
    torch.manual_seed(0)
    d, h = 32, 4
    ours = MultiHeadSelfAttention(d, h)
    ref = torch.nn.MultiheadAttention(d, h, batch_first=True)
    with torch.no_grad():  # copy our weights into the reference module
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.weight.copy_(ours.out.weight)
        ref.out_proj.bias.copy_(ours.out.bias)
    x = torch.randn(2, 9, d)
    pad = torch.zeros(2, 9, dtype=torch.bool)
    pad[1, 5:] = True
    want, _ = ref(x, x, x, key_padding_mask=pad)
    assert torch.allclose(ours(x, pad), want, atol=1e-5)


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = SignTransformer(in_dim=12, num_classes=5, d_model=32, num_layers=2, num_heads=4,
                            dropout=0.0, max_len=16).eval()
    x = torch.randn(1, 16, 12)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[0, :9] = True
    x2 = x.clone()
    x2[0, 9:] = torch.randn(7, 12) * 100  # garbage in padded frames
    with torch.no_grad():
        assert torch.allclose(model(x, mask), model(x2, mask), atol=1e-5)


def test_shapes_and_attention_maps():
    model = SignTransformer(in_dim=178, num_classes=250, max_len=64).eval()
    x = torch.randn(4, 64, 178)
    mask = torch.ones(4, 64, dtype=torch.bool)
    model.set_store_attention(True)
    with torch.no_grad():
        out = model(x, mask)
    assert out.shape == (4, 250)
    maps = model.attention_maps()
    assert len(maps) == 4 and maps[0].shape == (4, 4, 65, 65)
    n = sum(p.numel() for p in model.parameters())
    assert 1e6 < n < 3e6, n  # the plan's 1-3M parameter budget


def test_baselines_and_learned_pe():
    x = torch.randn(3, 64, 20)
    mask = torch.ones(3, 64, dtype=torch.bool)
    mask[1, 10:] = False
    for cfg in [{"name": "lstm"}, {"name": "cnn1d"},
                {"name": "transformer", "pos_encoding": "learned", "conv_stem": True}]:
        model = build_model(cfg, 20, 7).eval()
        with torch.no_grad():
            assert model(x, mask).shape == (3, 7)
