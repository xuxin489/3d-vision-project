from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from casc.bayes import BayesResult
from casc.schemas import ActionCandidate, CorrectionEvent, Observation
from casc.utils import moving_mode, safe_normalize


@dataclass(frozen=True)
class CorrectionConfig:
    min_confidence: float = 0.35
    min_margin: float = 0.08
    readiness_threshold: float = 0.45
    validity_threshold: float = 0.20
    posterior_weight: float = 0.55
    evidence_weight: float = 0.30
    graph_weight: float = 0.15
    smooth_window: int = 3


@dataclass(frozen=True)
class CorrectionResult:
    raw_ids: List[str]
    corrected_ids: List[str]
    confidence: List[float]
    events: List[CorrectionEvent]
    fused_scores: np.ndarray


def _top_two(row: np.ndarray) -> Tuple[int, float, float]:
    if len(row) == 1:
        return 0, float(row[0]), 0.0
    order = np.argsort(row)[::-1]
    return int(order[0]), float(row[order[0]]), float(row[order[1]])


def correct_candidates(
    actions: List[ActionCandidate],
    observations: List[Observation],
    bayes: BayesResult,
    cfg: CorrectionConfig,
    none_id: str = "__none__",
) -> CorrectionResult:
    action_ids = bayes.action_ids
    n_actions = len(actions)
    graph_gate = np.ones_like(bayes.beliefs)
    graph_gate[:, :n_actions] = bayes.readiness * bayes.validity
    graph_gate[:, -1] = 1.0

    fused = (
        cfg.posterior_weight * bayes.beliefs
        + cfg.evidence_weight * bayes.evidence
        + cfg.graph_weight * safe_normalize(graph_gate, axis=1)
    )
    fused = safe_normalize(fused, axis=1)

    raw_ids = []
    corrected_ids = []
    confidence = []
    events = []

    for t, row in enumerate(fused):
        raw_idx, raw_conf, second_conf = _top_two(bayes.evidence[t, :n_actions])
        adjusted = row.copy()
        raw_id = action_ids[raw_idx]

        reason = None
        if raw_idx < n_actions:
            ready = bayes.readiness[t, raw_idx]
            valid = bayes.validity[t, raw_idx]
            if ready < cfg.readiness_threshold:
                reason = "prerequisite_not_ready"
                adjusted[raw_idx] *= max(ready, 1e-6)
            elif valid < cfg.validity_threshold:
                reason = "temporal_validity_low"
                adjusted[raw_idx] *= max(valid, 1e-6)
        if raw_conf < cfg.min_confidence:
            reason = "low_visual_confidence"
            adjusted[raw_idx] *= max(raw_conf, 1e-6)
        elif raw_conf - second_conf < cfg.min_margin:
            reason = "ambiguous_candidate_margin"
            adjusted[raw_idx] *= 0.5

        adjusted = safe_normalize(adjusted)
        corr_idx, corr_conf, _ = _top_two(adjusted)
        corr_id = action_ids[corr_idx]

        if reason is None and raw_id != corr_id and corr_conf > raw_conf:
            reason = "posterior_preferred_candidate"

        if reason is None:
            corr_id = raw_id
            corr_conf = raw_conf

        raw_ids.append(raw_id)
        corrected_ids.append(corr_id)
        confidence.append(float(corr_conf))

        if corr_id != raw_id:
            events.append(
                CorrectionEvent(
                    index=t,
                    time=float(observations[t].time),
                    raw_action=raw_id,
                    corrected_action=corr_id,
                    reason=reason or "corrected",
                    raw_confidence=float(raw_conf),
                    corrected_confidence=float(corr_conf),
                )
            )

    smoothed = moving_mode(corrected_ids, cfg.smooth_window)
    for t, (before, after) in enumerate(zip(corrected_ids, smoothed)):
        if before != after:
            events.append(
                CorrectionEvent(
                    index=t,
                    time=float(observations[t].time),
                    raw_action=before,
                    corrected_action=after,
                    reason="temporal_smoothing",
                    raw_confidence=float(confidence[t]),
                    corrected_confidence=float(confidence[t]),
                )
            )

    return CorrectionResult(
        raw_ids=raw_ids,
        corrected_ids=smoothed,
        confidence=confidence,
        events=events,
        fused_scores=fused,
    )


def config_from_dict(data: Dict) -> CorrectionConfig:
    return CorrectionConfig(**{k: v for k, v in data.items() if k in CorrectionConfig.__annotations__})
