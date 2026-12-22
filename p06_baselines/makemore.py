"""makemore's three-letter MLP and its four fixes, reproduced from the lecture's own numbers.

What it is: an embedding, one tanh layer and a softmax that predict the next
letter. Follows Andrej Karpathy's makemore part 3 notebook (MIT), including its
random seeds, so the losses can be compared digit by digit. The same code then
learns from English words instead of names.
Why it exists in a voice agent: a model of which letters follow which is the
smallest pronunciation and spelling model.
Deck slides: "Five versions, one loss", "Invented words".
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from p06_baselines import DATA_DIR

STAGES = ("original", "softmax", "tanh", "kaiming", "batchnorm")
LECTURE_DEV_LOSS = {"original": 2.1682, "softmax": 2.13, "tanh": 2.1027, "kaiming": 2.1070, "batchnorm": 2.1048}
CONTEXT, EMBEDDING, HIDDEN, BATCH = 3, 10, 200, 32
STEPS, LR_START, LR_END = 200_000, 0.1, 0.01
LECTURE_SEED, SHUFFLE_SEED = 2147483647, 42
RUNNING_SHARE = 0.001
MAX_LETTERS = 30


def corpus(name: str) -> list[str]:
    """names.txt in file order, or the different words of LibriSpeech dev-clean's transcripts."""
    if name == "names":
        return (DATA_DIR / "text" / "names.txt").read_text().splitlines()
    words = {w for path in (DATA_DIR / "LibriSpeech" / "dev-clean").glob("*/*/*.trans.txt")
             for line in path.read_text().splitlines() for w in line.lower().split()[1:]}
    return sorted(w for w in words if w.isalpha() and w.isascii())


def pairs(words: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Three letters in, the next letter out. 0 marks the edge of a word."""
    x, y = [], []
    for word in words:
        context = [0] * CONTEXT
        for letter in [*(ord(c) - 96 for c in word), 0]:
            x.append(context)
            y.append(letter)
            context = context[1:] + [letter]
    return torch.tensor(x), torch.tensor(y)


def split(words: list[str]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    words = list(words)
    random.Random(SHUFFLE_SEED).shuffle(words)
    a, b = int(0.8 * len(words)), int(0.9 * len(words))
    return {"train": pairs(words[:a]), "dev": pairs(words[a:b]), "test": pairs(words[b:])}


@dataclass
class Net:
    stage: str

    # [S19] the four fixes are four small changes to the starting weights
    def __post_init__(self) -> None:
        self.g = torch.Generator().manual_seed(LECTURE_SEED)
        calm_softmax = self.stage != "original"
        inputs = EMBEDDING * CONTEXT
        self.embedding = torch.randn((27, EMBEDDING), generator=self.g)
        scale = {"tanh": 0.2, "kaiming": (5 / 3) / inputs ** 0.5, "batchnorm": (5 / 3) / inputs ** 0.5}.get(self.stage, 1.0)
        self.w1 = torch.randn((inputs, HIDDEN), generator=self.g) * scale
        self.normalizes = self.stage == "batchnorm"
        if not self.normalizes:
            self.b1 = torch.randn(HIDDEN, generator=self.g) * (0.01 if self.stage in ("tanh", "kaiming") else 1.0)
        self.w2 = torch.randn((HIDDEN, 27), generator=self.g) * (0.01 if calm_softmax else 1.0)
        self.b2 = torch.randn(27, generator=self.g) * (0.0 if calm_softmax else 1.0)
        if self.normalizes:
            self.b1, self.gain = torch.zeros((1, HIDDEN)), torch.ones((1, HIDDEN))
            self.running_mean, self.running_std = torch.zeros((1, HIDDEN)), torch.ones((1, HIDDEN))
        for p in self.parameters():
            p.requires_grad = True

    def parameters(self) -> list[torch.Tensor]:
        return [self.embedding, self.w1, self.b1, self.w2, self.b2] + ([self.gain] if self.normalizes else [])

    def hidden(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        z = self.embedding[x].view(len(x), -1) @ self.w1
        if not self.normalizes:
            return torch.tanh(z + self.b1)
        mean, std = (z.mean(0, keepdim=True), z.std(0, keepdim=True)) if training else (self.running_mean, self.running_std)
        if training:
            with torch.no_grad():
                self.running_mean = (1 - RUNNING_SHARE) * self.running_mean + RUNNING_SHARE * mean
                self.running_std = (1 - RUNNING_SHARE) * self.running_std + RUNNING_SHARE * std
        return torch.tanh(self.gain * (z - mean) / std + self.b1)

    def scores(self, x: torch.Tensor, training: bool = False) -> torch.Tensor:
        return self.hidden(x, training) @ self.w2 + self.b2

    @torch.no_grad()
    def loss(self, data: tuple[torch.Tensor, torch.Tensor]) -> float:
        return F.cross_entropy(self.scores(data[0]), data[1]).item()

    @torch.no_grad()
    def saturated(self, x: torch.Tensor) -> float:
        """Share of tanh outputs beyond 0.99, where almost no gradient passes."""
        return float((self.hidden(x, training=False).abs() > 0.99).float().mean())


def train(stage: str, corpus_name: str = "names", steps: int = STEPS) -> tuple[Net, dict]:
    data = split(corpus(corpus_name))
    x, y = data["train"]
    net, curve, total = Net(stage), [], 0.0
    dead = None if net.normalizes else net.saturated(x[:2000])     # its running averages are still empty
    params = net.parameters()
    for step in range(steps):
        rows = torch.randint(0, len(x), (BATCH,), generator=net.g)
        loss = F.cross_entropy(net.scores(x[rows], training=True), y[rows])
        for p in params:
            p.grad = None
        loss.backward()
        lr = LR_START if step < steps // 2 else LR_END
        with torch.no_grad():
            for p in params:
                p -= lr * p.grad
        first = loss.item() if step == 0 else first
        total += loss.item()
        if (step + 1) % max(1, steps // 100) == 0:
            curve.append(total / max(1, steps // 100))
            total = 0.0
    return net, {"stage": stage, "corpus": corpus_name, "steps": steps, "first_loss": first, "saturated_at_start": dead,
                 "train": net.loss(data["train"]), "dev": net.loss(data["dev"]), "curve": curve}


@torch.no_grad()
def sample(net: Net, count: int, seed: int = LECTURE_SEED + 10) -> list[str]:
    g, words = torch.Generator().manual_seed(seed), []
    for _ in range(count):
        context, letters = [0] * CONTEXT, []
        while len(letters) < MAX_LETTERS:
            p = F.softmax(net.scores(torch.tensor([context])), dim=1)
            letter = torch.multinomial(p, 1, generator=g).item()
            if letter == 0:
                break
            letters.append(chr(96 + letter))
            context = context[1:] + [letter]
        words.append("".join(letters))
    return words
