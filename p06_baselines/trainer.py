"""The reusable training loop: one config in, one logged run out.

What it is: seeding, three optimizers, schedules, clipping, early stopping,
checkpoints that resume to the same bits, and three bugs to switch on.
Why it exists in a voice agent: P7 to P15 all train something. The loop should
be boring and trusted, so that a strange curve means a strange model.
Deck slides: "Optimizers and learning rate", "The bug diary".
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from p06_baselines import SEED
from p06_baselines.mlp import BANDS, MLP
from p06_baselines.pool import work_path

OPTIMIZERS, SCHEDULES = ("sgd", "momentum", "adamw"), ("none", "cosine", "warmup-cosine")
BUGS = ("none", "no-zero-grad", "bn-train-mode", "shuffled-labels")
EVAL_BATCH = 512
WARMUP_SHARE = 0.1
MOMENTUM = 0.9


@dataclass(frozen=True)
class TrainConfig:
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-2
    schedule: str = "cosine"
    clip: float = 1.0                # largest gradient norm, 0 = off
    init: str = "kaiming"
    norm: str = "batch"
    dropout: float = 0.2
    hidden: int = 256
    layers: int = 2
    batch: int = 256
    epochs: int = 15
    patience: int = 0                # epochs without a better validation loss before stopping, 0 = off
    zero_input: bool = False
    bug: str = "none"
    seed: int = SEED

    @property
    def run_id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]

    def with_(self, **changes) -> "TrainConfig":
        return replace(self, **changes)


@dataclass
class Pictures:
    """Log-mel clips on disk, scaled band by band when a batch is read."""
    x: np.ndarray
    y: torch.Tensor
    mean: torch.Tensor
    spread: torch.Tensor

    def batch(self, rows: np.ndarray, zero_input: bool = False) -> torch.Tensor:
        x = (torch.from_numpy(np.asarray(self.x[rows], dtype=np.float32)) - self.mean) / self.spread
        return torch.zeros_like(x) if zero_input else x


def load_pictures(split: str) -> Pictures:
    """The scaler always comes from the training clips."""
    scaler = work_path("commands_scaler.npz")
    if not scaler.exists():
        train = np.load(work_path("commands_train_pictures.npy"), mmap_mode="r")
        bands = [np.asarray(train[:, b], dtype=np.float64) for b in range(BANDS)]
        np.savez(scaler, mean=[b.mean() for b in bands], spread=[b.std() for b in bands])
    s = np.load(scaler)
    mean, spread = (torch.tensor(s[k], dtype=torch.float32).view(1, BANDS, 1) for k in ("mean", "spread"))
    return Pictures(np.load(work_path(f"commands_{split}_pictures.npy"), mmap_mode="r"),
                    torch.from_numpy(np.load(work_path(f"commands_{split}.npz"))["y"]), mean, spread)


def make_model(config: TrainConfig) -> MLP:
    torch.manual_seed(config.seed)
    return MLP(config.hidden, config.layers, config.norm, config.dropout, config.init)


# [S21] three optimizers. AdamW shrinks weights apart from the gradient step
def make_optimizer(config: TrainConfig, model: nn.Module) -> torch.optim.Optimizer:
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    momentum = MOMENTUM if config.optimizer == "momentum" else 0.0
    return torch.optim.SGD(model.parameters(), lr=config.lr, momentum=momentum, weight_decay=config.weight_decay)


# [S21] the learning rate at each step
def rate(config: TrainConfig, step: int, total: int) -> float:
    if config.schedule == "none":
        return config.lr
    warm = int(WARMUP_SHARE * total) if config.schedule == "warmup-cosine" else 0
    if step < warm:
        return config.lr * (step + 1) / warm
    return config.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def scores_for(model: nn.Module, data: Pictures, config: TrainConfig) -> torch.Tensor:
    model.train(config.bug == "bn-train-mode")
    with torch.no_grad():
        return torch.cat([model(data.batch(np.arange(i, min(i + EVAL_BATCH, len(data.y))), config.zero_input))
                          for i in range(0, len(data.y), EVAL_BATCH)])


def measure(model: nn.Module, data: Pictures, config: TrainConfig) -> tuple[float, float]:
    scores = scores_for(model, data, config)
    return nn.functional.cross_entropy(scores, data.y).item(), float((scores.argmax(1) == data.y).float().mean())


# [S21] the loop: rate, forward, zero, backward, clip, step
def one_epoch(model, optimizer, data: Pictures, labels: torch.Tensor, config: TrainConfig, epoch: int) -> dict:
    order = np.random.default_rng([config.seed, epoch]).permutation(len(labels))
    starts = range(0, len(order) - config.batch + 1, config.batch)
    total, losses, norms = config.epochs * len(starts), [], []
    model.train()
    for i, start in enumerate(starts):
        rows = np.sort(order[start:start + config.batch])
        for group in optimizer.param_groups:
            group["lr"] = rate(config, (epoch - 1) * len(starts) + i, total)
        loss = nn.functional.cross_entropy(model(data.batch(rows, config.zero_input)), labels[rows])
        if config.bug != "no-zero-grad":
            optimizer.zero_grad()
        loss.backward()
        norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), config.clip or float("inf"))))
        optimizer.step()
        losses.append(loss.item())
    return {"train_loss": float(np.mean(losses)), "gradient_norm": float(np.mean(norms)), "lr": optimizer.param_groups[0]["lr"]}


def update_ratio(before: list[torch.Tensor], model: nn.Module, steps: int) -> float:
    """Typical change per step relative to the weights. About 0.001 is healthy."""
    after = [m.weight for m in model.modules() if isinstance(m, nn.Linear)]
    return float(np.mean([float((a - b).std() / b.std()) for a, b in zip([w.detach() for w in after], before)]) / steps)


def folder(config: TrainConfig) -> Path:
    path = work_path(f"runs/{config.run_id}/config.json")
    path.write_text(json.dumps(asdict(config), indent=1))
    return path.parent


# [S21] stop at any epoch, carry on later, get the same bits
def train(config: TrainConfig, stop_after: int | None = None, data: Pictures | None = None,
          val: Pictures | None = None, where: Path | None = None) -> dict:
    data, val = data or load_pictures("train"), val or load_pictures("val")
    labels = data.y
    if config.bug == "shuffled-labels":
        labels = labels[torch.from_numpy(np.random.default_rng(config.seed).permutation(len(labels)))]
    model, where = make_model(config), where or folder(config)
    optimizer, paused = make_optimizer(config, model), where / "paused.pt"
    state = {"epoch": 0, "history": [], "best_loss": float("inf"), "best_epoch": 0, "first_loss": measure(model, val, config)[0]}
    if paused.exists():
        saved = torch.load(paused, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        state = saved["state"]
    while state["epoch"] < config.epochs:
        state["epoch"] += 1
        before = [m.weight.detach().clone() for m in model.modules() if isinstance(m, nn.Linear)]
        row = one_epoch(model, optimizer, data, labels, config, state["epoch"])
        loss, accuracy = measure(model, val, config)
        state["history"].append(row | {"epoch": state["epoch"], "val_loss": loss, "val_accuracy": accuracy,
                                       "update_ratio": update_ratio(before, model, max(1, len(labels) // config.batch))})
        if loss < state["best_loss"]:
            state["best_loss"], state["best_epoch"] = loss, state["epoch"]
            torch.save(model.state_dict(), where / "best.pt")
        if config.patience and state["epoch"] - state["best_epoch"] >= config.patience:
            break
        if state["epoch"] == stop_after:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": torch.get_rng_state(), "state": state}, paused)
            return state
    paused.unlink(missing_ok=True)
    return state


def best_model(config: TrainConfig, where: Path | None = None) -> MLP:
    path = (where or folder(config)) / "best.pt"
    if not path.exists():
        raise FileNotFoundError(f"run {config.run_id} is not trained yet")
    model = make_model(config)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()
