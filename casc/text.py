from __future__ import annotations

import re
from typing import Iterable, List


def normalize_label(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def slugify_label(text: str, prefix: str = "act") -> str:
    normalized = normalize_label(text)
    slug = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "_", normalized).strip("_")
    return slug or prefix


def token_set(text: str) -> set[str]:
    normalized = normalize_label(text)
    ascii_tokens = re.findall(r"[a-zA-Z0-9]+", normalized)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
    return set(ascii_tokens + cjk_chars)


def lexical_similarity(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def best_label_match(text: str, labels: Iterable[str]) -> tuple[str | None, float]:
    best_label = None
    best_score = 0.0
    for label in labels:
        score = lexical_similarity(text, label)
        if score > best_score:
            best_label = label
            best_score = score
    return best_label, best_score


def compact_description(parts: Iterable[str | None], max_chars: int = 120) -> str:
    chunks: List[str] = []
    for part in parts:
        if part and part not in chunks:
            chunks.append(part.strip())
    text = "；".join(chunks)
    return text[:max_chars]
