from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from casc.schemas import ActionCandidate, Observation, SegmentProposal
from casc.text import lexical_similarity


@dataclass(frozen=True)
class SegmentMatch:
    proposal: SegmentProposal
    action_id: str
    label: str
    object: str | None
    confidence: float
    reason: str
    description: str


def _aggregate_scores(
    proposal: SegmentProposal,
    observations: List[Observation],
    candidates: List[ActionCandidate],
) -> Dict[str, float]:
    accum = {candidate.id: [] for candidate in candidates}
    for obs in observations[proposal.start_index : proposal.end_index + 1]:
        label_to_id = {candidate.label: candidate.id for candidate in candidates}
        for key, value in obs.scores.items():
            if key in accum:
                accum[key].append(float(value))
            elif key in label_to_id:
                accum[label_to_id[key]].append(float(value))
    return {key: float(np.mean(values)) for key, values in accum.items() if values}


def match_segment(
    proposal: SegmentProposal,
    observations: List[Observation],
    candidates: List[ActionCandidate],
    unknown_id: str,
    confidence_threshold: float,
) -> SegmentMatch:
    scores = _aggregate_scores(proposal, observations, candidates)
    description = proposal.description
    if not description:
        description = " ".join(
            obs.caption or "" for obs in observations[proposal.start_index : proposal.end_index + 1]
        ).strip()

    candidate_scores = {}
    for candidate in candidates:
        if candidate.id == unknown_id:
            continue
        visual = scores.get(candidate.id, 0.0)
        lexical = max(
            [lexical_similarity(description, candidate.label)]
            + [lexical_similarity(description, alias) for alias in candidate.aliases]
        )
        candidate_scores[candidate.id] = max(visual, lexical)

    if not candidate_scores:
        best_id = unknown_id
        best_score = 0.0
    else:
        best_id = max(candidate_scores, key=candidate_scores.get)
        best_score = candidate_scores[best_id]

    candidate_by_id = {candidate.id: candidate for candidate in candidates}
    if best_score < confidence_threshold:
        best_id = unknown_id
        label = candidate_by_id.get(unknown_id, ActionCandidate(unknown_id, unknown_id)).label
        reason = "low confidence, keep natural-language description"
    else:
        label = candidate_by_id[best_id].label
        reason = "matched by visual score or local description"

    return SegmentMatch(
        proposal=proposal,
        action_id=best_id,
        label=label,
        object=proposal.object,
        confidence=float(best_score),
        reason=reason,
        description=description,
    )


def match_segments(
    proposals: List[SegmentProposal],
    observations: List[Observation],
    candidates: List[ActionCandidate],
    unknown_id: str,
    confidence_threshold: float,
) -> List[SegmentMatch]:
    return [
        match_segment(proposal, observations, candidates, unknown_id, confidence_threshold)
        for proposal in proposals
    ]
