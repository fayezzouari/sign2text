"""Pre-norm transformer encoder for keypoint sequences, written from scratch."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .attention import MultiHeadSelfAttention


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sin/cos encoding from "Attention Is All You Need"."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].to(x.dtype)


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, mult * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mult * d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    """x -> x + Attn(LN(x)) -> x + FFN(LN(x))"""

    def __init__(self, d_model: int, num_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, ff_mult, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        x = x + self.drop1(self.attn(self.norm1(x), pad_mask))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class ConvStem(nn.Module):
    """Optional depthwise temporal conv before attention (a fallback from the risk table)."""

    def __init__(self, d_model: int, kernel: int = 5):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.pw = nn.Linear(d_model, d_model)

    def forward(self, x, valid):
        y = self.norm(x) * valid[..., None]
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        return x + self.pw(nn.functional.gelu(y))


class SignTransformer(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, d_model: int = 192, num_layers: int = 4,
                 num_heads: int = 4, ff_mult: int = 2, dropout: float = 0.25, max_len: int = 64,
                 pos_encoding: str = "sinusoidal", conv_stem: bool = False):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.conv_stem = ConvStem(d_model) if conv_stem else None
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        pe_cls = {"sinusoidal": SinusoidalPositionalEncoding, "learned": LearnedPositionalEncoding}
        if pos_encoding not in pe_cls:
            raise ValueError(f"pos_encoding must be one of {list(pe_cls)}")
        self.pos = pe_cls[pos_encoding](d_model, max_len + 1)  # +1 for [CLS]
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, ff_mult, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, T, in_dim]; mask: [B, T] bool, True = real frame. Returns logits [B, C]."""
        h = self.embed(x)
        if self.conv_stem is not None:
            h = self.conv_stem(h, mask.to(h.dtype))
        h = torch.cat([self.cls.expand(h.size(0), -1, -1).to(h.dtype), h], dim=1)
        h = self.drop(self.pos(h))
        cls_valid = torch.ones(mask.size(0), 1, dtype=torch.bool, device=mask.device)
        pad_mask = ~torch.cat([cls_valid, mask], dim=1)
        for block in self.blocks:
            h = block(h, pad_mask)
        return self.head(self.norm(h[:, 0]))

    def set_store_attention(self, on: bool = True) -> None:
        for b in self.blocks:
            b.attn.store_attention = on

    def attention_maps(self) -> list[torch.Tensor]:
        """Per layer [B, H, T+1, T+1], after a forward with set_store_attention(True)."""
        return [b.attn.last_attention for b in self.blocks]
