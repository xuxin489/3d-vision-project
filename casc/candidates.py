from __future__ import annotations

from typing import Dict, Iterable, List

from casc.schemas import ActionCandidate, Episode, SegmentProposal
from casc.text import lexical_similarity, slugify_label


def _add_candidate(
    candidates: Dict[str, ActionCandidate],
    label: str,
    source: str,
    merge_threshold: float,
) -> None:
    label = label.strip()
    if not label:
        return
    for existing_id, existing in list(candidates.items()):
        if label == existing.label or lexical_similarity(label, existing.label) >= merge_threshold:
            aliases = list(dict.fromkeys([*existing.aliases, label]))
            candidates[existing_id] = ActionCandidate(
                id=existing.id,
                label=existing.label,
                prerequisites=existing.prerequisites,
                aliases=aliases,
                source=existing.source,
            )
            return
    candidate_id = slugify_label(label)
    base = candidate_id
    suffix = 2
    while candidate_id in candidates:
        candidate_id = f"{base}_{suffix}"
        suffix += 1
    candidates[candidate_id] = ActionCandidate(id=candidate_id, label=label, source=source)


def rough_action_sequence(episode: Episode) -> List[str]:
    values = episode.global_understanding.get("rough_action_sequence", [])
    return [str(v) for v in values if str(v).strip()]


def build_open_vocabulary_candidates(
    episode: Episode,
    segment_proposals: Iterable[SegmentProposal],
    unknown_id: str,
    unknown_label: str,
    merge_threshold: float = 0.72,
    use_global_sequence: bool = True,
) -> List[ActionCandidate]:
    candidates: Dict[str, ActionCandidate] = {}
    for action in episode.actions:
        candidates[action.id] = action
    if use_global_sequence:
        for label in rough_action_sequence(episode):
            _add_candidate(candidates, label, "global", merge_threshold)
    for proposal in segment_proposals:
        if proposal.description:
            _add_candidate(candidates, proposal.description, "local_description", merge_threshold)
    if unknown_id not in candidates:
        candidates[unknown_id] = ActionCandidate(id=unknown_id, label=unknown_label, source="system")
    return list(candidates.values())


def append_candidate(
    candidates: List[ActionCandidate],
    label: str,
    source: str = "self_correction",
    merge_threshold: float = 0.72,
) -> tuple[List[ActionCandidate], str]:
    by_id = {c.id: c for c in candidates}
    before_ids = set(by_id)
    _add_candidate(by_id, label, source, merge_threshold)
    new_ids = [candidate_id for candidate_id in by_id if candidate_id not in before_ids]
    if new_ids:
        return list(by_id.values()), new_ids[0]
    best = max(by_id.values(), key=lambda c: lexical_similarity(label, c.label))
    return list(by_id.values()), best.id
