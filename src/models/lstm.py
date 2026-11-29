"""Baselines on the same features: bidirectional LSTM and a 1D temporal CNN."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask[..., None].to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


class SignLSTM(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256, num_layers: int = 2,
                 dropout: float = 0.25, **_):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.lstm = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(2 * hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, x, mask):
        lengths = mask.sum(1).clamp(min=1).cpu()
        h = self.embed(x)
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.head(self.drop(self.norm(masked_mean(out, mask))))


class SignCNN1D(nn.Module):
    """Stack of residual depthwise-separable temporal conv blocks + masked mean pooling."""

    def __init__(self, in_dim: int, num_classes: int, d_model: int = 192, num_layers: int = 4,
                 kernel: int = 7, dropout: float = 0.25, **_):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(nn.ModuleDict({
                "norm": nn.BatchNorm1d(d_model),
                "dw": nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model),
                "pw": nn.Conv1d(d_model, d_model, 1),
            }))
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x, mask):
        m = mask[:, None, :].to(x.dtype)
        h = self.embed(x).transpose(1, 2) * m  # [B, d, T]
        for blk in self.blocks:
            y = blk["pw"](nn.functional.gelu(blk["dw"](blk["norm"](h))))
            h = (h + self.drop(y)) * m
        return self.head(self.norm(masked_mean(h.transpose(1, 2), mask)))
