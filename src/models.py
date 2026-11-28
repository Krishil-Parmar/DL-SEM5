"""Models for the project (docs/01 §4, E1): the graded CNN (`cnn4`) and the Dense baseline (`mlp`).

Both output 5 logits (one per CheXpert competition task); the sigmoid is folded into the loss.
Run `python -m src.models` for a shape self-test.
"""
from __future__ import annotations

import torch
from torch import nn

N_TASKS = 5


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def cnn4(dropout: float = 0.2) -> nn.Module:
    """4 blocks of [conv3x3-BN-ReLU x2, maxpool2], widths 32-64-128-256, GAP, Dropout, Linear(256, 5)."""
    widths = (32, 64, 128, 256)
    layers, c_in = [], 1
    for w in widths:
        layers.append(_block(c_in, w))
        c_in = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(widths[-1], N_TASKS))


def mlp(dropout: float = 0.2) -> nn.Module:
    """Dense baseline for 64x64 input: Flatten -> 512 -> 256 -> 5 (BN-ReLU-Dropout after each hidden layer)."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 64, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(256, N_TASKS),
    )


_BUILDERS = {"cnn4": cnn4, "mlp": mlp}


def build_model(name: str, dropout: float) -> nn.Module:
    if name not in _BUILDERS:
        raise ValueError(f"unknown architecture {name!r}; choose from {sorted(_BUILDERS)}")
    return _BUILDERS[name](dropout)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name, size in (("cnn4", 128), ("mlp", 64)):
        m = build_model(name, 0.2).eval()
        out = m(torch.zeros(2, 1, size, size))
        assert out.shape == (2, N_TASKS)
        print(f"{name}: {count_params(m):,} params, output {tuple(out.shape)}")
    print("src.models self-test passed")
