"""Metrics, timing and memory measurement helpers."""
import os
import random
import threading
import time
from contextlib import contextmanager

import numpy as np
import psutil
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def metrics(y_true, prob, threshold=0.5) -> dict:
    """Illicit (positive) class metrics, as in the Elliptic literature."""
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
    }


class PeakMemory:
    """Samples the process RSS in a background thread and reports the peak
    increase over the starting value. Unlike tracemalloc this also sees memory
    allocated by C/C++ libraries (LightGBM, XGBoost, PyTorch)."""

    def __init__(self, interval=0.02):
        self.proc = psutil.Process(os.getpid())
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self.start = self.proc.memory_info().rss
        self.peak = self.start
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.peak_mb = (self.peak - self.start) / 2**20


@contextmanager
def measure():
    """with measure() as m: ...  ->  m['time_s'], m['mem_mb']"""
    out = {}
    t0 = time.perf_counter()
    with PeakMemory() as pm:
        yield out
    out["time_s"] = time.perf_counter() - t0
    out["mem_mb"] = pm.peak_mb
