from __future__ import annotations

from typing import Iterable, List

import numpy as np


def safe_normalize(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    denom = arr.sum(axis=axis, keepdims=axis is not None)
    denom = np.where(denom == 0.0, 1.0, denom)
    return arr / denom


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=float) / max(temperature, 1e-8)
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    return safe_normalize(exp)


def moving_mode(labels: List[str], window: int) -> List[str]:
    if window <= 1 or len(labels) <= 2:
        return labels[:]
    radius = window // 2
    smoothed = []
    for i, current in enumerate(labels):
        start = max(0, i - radius)
        end = min(len(labels), i + radius + 1)
        counts = {}
        for label in labels[start:end]:
            counts[label] = counts.get(label, 0) + 1
        smoothed.append(max(counts.items(), key=lambda kv: (kv[1], kv[0] == current))[0])
    return smoothed


def mean_or_zero(values: Iterable[float]) -> float:
    vals = list(values)
    return float(np.mean(vals)) if vals else 0.0
