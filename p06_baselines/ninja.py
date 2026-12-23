"""Backprop by hand through embedding, linear, BatchNorm, tanh and cross-entropy.

What it is: every gradient of makemore's MLP written as a formula, then
compared with PyTorch's autograd. After Karpathy's "Backprop Ninja" lecture.
Why it exists in a voice agent: when a loss goes flat or to NaN, knowing which
step kills the gradient is how you find the bug.
Deck slide: "Gradients by hand".
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from p06_baselines import SEED

LETTERS, CONTEXT, EMBEDDING, HIDDEN = 27, 3, 10, 64
EPS = 1e-5
NAMES = ("embedding", "w1", "b1", "gain", "shift", "w2", "b2")


def start(batch: int, dtype: torch.dtype, seed: int = SEED) -> tuple[dict, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape, scale=1.0: (torch.randn(shape, generator=g, dtype=torch.float64) * scale).to(dtype)
    p = {"embedding": draw(LETTERS, EMBEDDING), "w1": draw(CONTEXT * EMBEDDING, HIDDEN, scale=0.3),
         "b1": draw(HIDDEN, scale=0.1), "gain": 1 + draw(1, HIDDEN, scale=0.1), "shift": draw(1, HIDDEN, scale=0.1),
         "w2": draw(HIDDEN, LETTERS, scale=0.1), "b2": draw(LETTERS, scale=0.1)}
    x, y = (torch.randint(0, LETTERS, shape, generator=g) for shape in ((batch, CONTEXT), (batch,)))
    return p, x, y


def forward(p: dict, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The loss, and every value the backward pass needs again."""
    joined = p["embedding"][x].view(len(x), -1)
    z = joined @ p["w1"] + p["b1"]
    variance = z.var(0, keepdim=True)
    centred = z - z.mean(0, keepdim=True)
    normal = centred / torch.sqrt(variance + EPS)
    h = torch.tanh(p["gain"] * normal + p["shift"])
    scores = h @ p["w2"] + p["b2"]
    return F.cross_entropy(scores, y), {"joined": joined, "variance": variance, "centred": centred, "normal": normal,
                                        "h": h, "scores": scores}


# [S18] seven gradients, from the loss back to the letters
def backward(p: dict, x: torch.Tensor, y: torch.Tensor, seen: dict) -> dict[str, torch.Tensor]:
    n, grad = len(x), {}
    d_scores = F.softmax(seen["scores"], dim=1)            # cross-entropy: what it said minus what was true
    d_scores[torch.arange(n), y] -= 1.0
    d_scores /= n
    grad["w2"], grad["b2"] = seen["h"].T @ d_scores, d_scores.sum(0)
    d_inside = (d_scores @ p["w2"].T) * (1.0 - seen["h"] ** 2)       # through tanh
    grad["gain"] = (d_inside * seen["normal"]).sum(0, keepdim=True)
    grad["shift"] = d_inside.sum(0, keepdim=True)
    d_z = batchnorm_backward(d_inside * p["gain"], seen["centred"], seen["variance"])
    grad["w1"], grad["b1"] = seen["joined"].T @ d_z, d_z.sum(0)
    d_joined = (d_z @ p["w1"].T).view(n, CONTEXT, EMBEDDING)
    grad["embedding"] = torch.zeros_like(p["embedding"]).index_put_((x,), d_joined, accumulate=True)
    return grad


# [S18] every row changes the mean and the variance, so every row's gradient mixes with the others
def batchnorm_backward(d_normal: torch.Tensor, centred: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
    n = len(centred)
    spread = torch.sqrt(variance + EPS)
    through_variance = (d_normal * centred).sum(0, keepdim=True) / (spread ** 2 * (n - 1))
    d_centred = (d_normal - centred * through_variance) / spread
    return d_centred - d_centred.mean(0, keepdim=True)


def compare(batch: int = 32, dtype: str = "float64", seed: int = SEED) -> dict[str, float]:
    """Largest absolute difference from autograd, per parameter."""
    p, x, y = start(batch, getattr(torch, dtype), seed)
    for tensor in p.values():
        tensor.requires_grad = True
    loss, seen = forward(p, x, y)
    loss.backward()
    with torch.no_grad():
        by_hand = backward(p, x, y, {k: v.detach() for k, v in seen.items()})
    return {name: float((by_hand[name] - p[name].grad).abs().max()) for name in NAMES}
