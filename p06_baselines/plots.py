"""The study plots, saved to outputs/. ESC-50 is never plotted."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p06_baselines import OUTPUT_DIR

BLUE, RED, GREY = "#2456a6", "#c0392b", "#7a869a"


def figure(cols: int = 1, size: tuple[float, float] = (10.0, 3.8)):
    fig, axes = plt.subplots(1, cols, figsize=size, constrained_layout=True)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    return fig, axes


def save(fig, name: str) -> Path:
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)
    return path


def confusion(matrix: np.ndarray, labels: list[str], title: str, name: str) -> Path:
    fig, ax = figure(size=(6.4, 5.6))
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(share):
        if v >= 0.01:
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "black")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="heard as", ylabel="truth", title=f"{title}, % of row")
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    return save(fig, name)


def two_colorings(flat: np.ndarray, digit: np.ndarray, speaker: np.ndarray) -> Path:
    fig, axes = figure(2, (10.5, 4.4))
    for ax, labels, title in zip(axes, (digit, speaker), ("colored by digit", "colored by speaker")):
        for i, value in enumerate(np.unique(labels)):
            ax.scatter(*flat[labels == value].T, s=5, alpha=0.6, color=plt.cm.tab10(i), label=str(value) if title.endswith("digit") else f"speaker {i + 1}")
        ax.set(title=title, xlabel="component 1", ylabel="component 2")
        ax.legend(fontsize=7, markerscale=2, ncols=2)
    return save(fig, "pca")


def roc_and_pr(out: dict) -> Path:
    fig, axes = figure(2)
    axes[0].plot(out["fpr"], out["tpr"], color=BLUE)
    axes[0].plot([0, 1], [0, 1], "--", color=GREY)
    axes[0].set(xlabel="false alarms, share of the rest", ylabel="nines found", title=f"ROC, area {out['roc_auc']:.3f}")
    axes[1].plot(out["recall"], out["precision"], color=BLUE)
    axes[1].axhline(out["share_of_nines"], ls="--", color=GREY)
    axes[1].set(xlabel="nines found", ylabel="share of alarms that are nines", ylim=(0, 1.02),
                title=f"Precision and recall, average {out['average_precision']:.3f}")
    return save(fig, "nine_roc_pr")


def lr_ranges(out: dict) -> Path:
    fig, ax = figure(size=(7, 3.8))
    for name, color in zip(out, (GREY, RED, BLUE)):
        ax.semilogx(out[name]["rates"], out[name]["loss"], color=color, label=name)
    ax.set(xlabel="learning rate", ylabel="training loss, smoothed", ylim=(0, 6), title="One pass, the rate rising every step")
    ax.legend()
    return save(fig, "lr_range")


def bug_diary(results: dict) -> Path:
    names = ["base", *(n for n in results if n.startswith("bug"))]
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.3), constrained_layout=True)
    for ax, name in zip(axes, names):
        history = results[name]["history"]
        epochs = [r["epoch"] for r in history]
        ax.plot(epochs, [r["train_loss"] for r in history], color=BLUE, label="training")
        ax.plot(epochs, [r["val_loss"] for r in history], color=RED, label="validation")
        ax.set(title=name, xlabel="epoch", yscale="log")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    return save(fig, "bug_diary")


def predicted_against_truth(truth: np.ndarray, guess: np.ndarray, title: str) -> Path:
    fig, ax = figure(size=(5.4, 4.8))
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(truth))
    ax.scatter(truth + jitter, guess, s=5, alpha=0.35, color=BLUE)
    ax.plot([0, 10], [0, 10], color=GREY)
    ax.set(xlabel="experts' score (spread sideways to be visible)", ylabel="model's score", title=title)
    return save(fig, "fluency_scatter")
