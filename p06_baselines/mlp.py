"""The 12-class network: log-mel picture in, two hidden layers, twelve scores out.

What it is: an MLP with a choice of start weights, normalization and dropout,
plus the checks that look inside it.
Why it exists in a voice agent: it is the simplest neural baseline for spoken
commands. P7's small CNN replaces it.
Deck slides: "Loss before training", "Twenty runs".
"""
from __future__ import annotations

import math

import torch
from torch import nn

from p06_baselines import COMMAND_LABELS

BANDS, FRAMES = 40, 101
INPUTS, CLASSES = BANDS * FRAMES, len(COMMAND_LABELS)
FIRST_LOSS = math.log(CLASSES)               # a model that knows nothing gives each class 1/12
LAST_LAYER_SCALE = 0.05
INITS, NORMS = ("kaiming", "bad"), ("none", "batch", "layer")


def norm_layer(kind: str, width: int) -> list[nn.Module]:
    return {"none": [], "batch": [nn.BatchNorm1d(width)], "layer": [nn.LayerNorm(width)]}[kind]


class MLP(nn.Module):
    def __init__(self, hidden: int = 256, layers: int = 2, norm: str = "batch", dropout: float = 0.2,
                 init: str = "kaiming", inputs: int = INPUTS, classes: int = CLASSES) -> None:
        super().__init__()
        parts, width = [], inputs
        for _ in range(layers):
            parts += [nn.Linear(width, hidden), *norm_layer(norm, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        self.net = nn.Sequential(*parts, nn.Linear(width, classes))
        self.start(init)

    # [S17] weights sized so that signals neither blow up nor die, and a quiet last layer
    def start(self, init: str) -> None:
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        for layer in linears:
            nn.init.zeros_(layer.bias)
            if init == "bad":
                nn.init.normal_(layer.weight, std=1.0)
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        if init != "bad":
            with torch.no_grad():
                linears[-1].weight *= LAST_LAYER_SCALE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


def look_inside(model: MLP, x: torch.Tensor, y: torch.Tensor) -> list[dict]:
    """Per hidden layer: spread of activations, share of silent units, spread of the weight gradient."""
    seen, hooks = [], [m.register_forward_hook(lambda _, __, out: seen.append(out.detach()))
                       for m in model.net if isinstance(m, nn.ReLU)]
    model.zero_grad()
    nn.functional.cross_entropy(model(x), y).backward()
    for hook in hooks:
        hook.remove()
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    rows = [{"layer": i + 1, "activation_spread": float(h.std()), "zeros": float((h == 0).float().mean()),
             "gradient_spread": float(linears[i].weight.grad.std()),
             "histogram": torch.histc(h[h > 0].clamp(max=6 * float(h.std()) + 1e-9), 30).tolist()}
            for i, h in enumerate(seen)]
    model.zero_grad()
    return rows
