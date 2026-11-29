"""Multi-head self-attention written from scratch (no nn.MultiheadAttention).

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V

M is -inf at padded frames and 0 elsewhere.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 pad_mask: torch.Tensor | None = None,
                                 dropout: nn.Module | None = None):
    """q, k, v: [B, H, T, d_k]. pad_mask: [B, T] bool, True = padded key.

    Returns (output [B, H, T, d_k], attention weights [B, H, T, T]).
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if pad_mask is not None:
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
    # softmax in float32 for stability under mixed precision
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    if dropout is not None:
        weights = dropout(weights)
    return torch.matmul(weights, v), weights


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads:
            raise ValueError(f"d_model={d_model} not divisible by num_heads={num_heads}")
        self.h = num_heads
        self.d_k = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.store_attention = False
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.h, self.d_k).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each [B, H, T, d_k]
        y, w = scaled_dot_product_attention(q, k, v, pad_mask, self.attn_dropout)
        if self.store_attention:
            self.last_attention = w.detach()
        y = y.transpose(1, 2).reshape(b, t, d)  # concat heads
        return self.out(y)
