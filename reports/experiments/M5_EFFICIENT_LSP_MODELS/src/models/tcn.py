"""Reconstruido el 2026-12-23 (la limpieza borró el módulo M5 original).

Arquitectura verificada contra el ONNX embarcado `asl_dynamic.onnx` y el
checkpoint final (90.592 parámetros):
- input_proj: Conv1d(in->64, k=1)
- 4 bloques residuales: Conv1d(64->64, k=5, dilaciones 1/2/4/8, padding=2*d),
  LayerNorm(canal), GELU exacta, Dropout, suma residual.
- Cabeza por atención temporal: score lineal por paso -> softmax sobre T ->
  pooling ponderado -> Linear(64 -> n_classes).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Block(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=5,
                              dilation=dilation, padding=2 * dilation)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: (B, T, C)
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(y)
        y = F.gelu(y)
        y = self.dropout(y)
        return x + y


class TCNClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, channels: int = 64, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [_Block(channels, d, dropout) for d in (1, 2, 4, 8)])
        self.score = nn.Linear(channels, 1)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x):  # x: (B, T, in_dim)
        h = self.input_proj(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)  # (B, T)
        pooled = (w.unsqueeze(-1) * h).sum(dim=1)
        return self.head(pooled)
