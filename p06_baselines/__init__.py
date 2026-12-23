"""Speakscore (P6): honest baselines first, then a disciplined training loop.

What it is: a fluency scorer for non-native read speech, a classical model
bake-off on digits and sounds, and a small reusable PyTorch trainer.
Why it exists in a voice agent: every later model is judged against these
baselines, with splits that never let a speaker sit on both sides.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
WORK_DIR = DATA_DIR / "p06_baselines"           # feature caches, checkpoints, predictions: never committed
OUTPUT_DIR = Path(__file__).parent / "outputs"
CONFIG_DIR = Path(__file__).parent / "configs"

SEED = 6
ADULT_AGE_YEARS = 18
SCORE_MIN, SCORE_MAX = 0, 10

KEYWORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
COMMAND_LABELS = ("_silence_", "_unknown_", *KEYWORDS)
