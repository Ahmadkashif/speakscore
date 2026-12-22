"""Run independent jobs in several processes, one thread each.

What it is: a thin wrapper over a process pool. Every process caps its own
threads at 1, inside the process.
Why it exists: with one thread per job, the sums inside a fit always run in the
same order. The result is the same to the last bit for any number of jobs.
Deck slide: "Same command, same bits".
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from p06_baselines import PROJECT_DIR

LOCK = PROJECT_DIR.parent / ".quiet-window"       # other builds on this machine reserve the cores with it
DEFAULT_JOBS = 6


def one_thread() -> None:
    """The cap only reaches libraries that are already loaded, so scikit-learn's OpenMP is loaded first."""
    import sklearn.ensemble  # noqa: F401
    import sklearn.svm  # noqa: F401
    import torch
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    torch.set_num_threads(1)


def reserved_by_others(own_word: str = "p06") -> bool:
    owner = LOCK / "owner.txt"
    return LOCK.exists() and own_word not in (owner.read_text() if owner.exists() else "")


# [S25] one thread per job, any number of jobs
def run_jobs(function, jobs: list[tuple], workers: int = DEFAULT_JOBS) -> list:
    """function(*job) for each job, results in job order."""
    if workers > 1 and reserved_by_others():
        print("another build has reserved the cores: using 1 process", file=sys.stderr)
        workers = 1
    if workers <= 1 or len(jobs) <= 1:
        one_thread()
        return [function(*job) for job in jobs]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=one_thread) as pool:
        return list(pool.map(function, *zip(*jobs)))


class Clock:
    """Wall time for the console. Times never go into a result file."""

    def __init__(self) -> None:
        self.start = time.perf_counter()

    def __str__(self) -> str:
        return f"{time.perf_counter() - self.start:.0f} s"


def work_path(name: str) -> Path:
    from p06_baselines import WORK_DIR

    path = WORK_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
