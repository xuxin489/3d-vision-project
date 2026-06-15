from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import numpy as np

from casc.candidates import append_candidate, build_open_vocabulary_candidates
from casc.matcher import SegmentMatch, match_segment, match_segments
from casc.schemas import CorrectionEvent, Episode, Segment, SegmentProposal
from casc.segmenter import propose_segments
from casc.text import best_label_match


def _needs_correction_with_config(
    idx: int,
    matches: List[SegmentMatch],
    unknown_id: str,
    confidence_threshold: float,
    order_labels: List[str],
    check_description_mismatch: bool,
) -> Tuple[bool, str]:
    match = matches[idx]
    if match.confidence < confidence_threshold:
        return True, "low_confidence"
    if match.action_id == unknown_id:
        return True, "unknown_action"
    if (
        check_description_mismatch
        and match.description
        and best_label_match(match.description, [match.label])[1] < 0.05
    ):
        return True, "description_label_mismatch"
    if order_labels and match.label in order_labels:
        expected_pos = order_labels.index(match.label)
        prev_positions = [
            order_labels.index(m.label)
            for m in matches[:idx]
            if m.label in order_labels and m.action_id != unknown_id
        ]
        if prev_positions and expected_pos + 1 < max(prev_positions):
            return True, "order_jump"
    return False, ""


def _candidate_from_description(description: str) -> str:
    text = description.strip(" 。.，,；;")
    for sep in ["，", ",", "；", ";", "。", "."]:
        if sep in text:
            text = text.split(sep)[0]
            break
    return text[:40] or "未知动作"


def _is_placeholder_description(description: str) -> bool:
    return "video frame sampled at" in description or "rough stage:" in description


def _single_round_correction(
    episode: Episode,
    candidates,
    matches: List[SegmentMatch],
    config: Dict[str, Any],
    unknown_id: str,
) -> Tuple[list, List[SegmentMatch], List[CorrectionEvent]]:
    threshold = float(config.get("confidence_threshold", 0.35))
    merge_threshold = float(config.get("merge_threshold", 0.72))
    check_description_mismatch = bool(config.get("check_description_mismatch", False))
    allow_new_candidates = bool(config.get("allow_new_candidates_from_description", False))
    order_labels = [str(x) for x in episode.global_understanding.get("rough_action_sequence", [])]
    events: List[CorrectionEvent] = []
    affected = set()

    for idx in range(len(matches)):
        needs, reason = _needs_correction_with_config(
            idx,
            matches,
            unknown_id,
            threshold,
            order_labels,
            check_description_mismatch,
        )
        if not needs:
            continue
        old_action = matches[idx].action_id
        new_action_id = old_action
        if allow_new_candidates and not _is_placeholder_description(matches[idx].description):
            new_label = _candidate_from_description(matches[idx].description)
            candidates, new_action_id = append_candidate(
                candidates,
                new_label,
                source="self_correction",
                merge_threshold=merge_threshold,
            )
            for j in range(max(0, idx - 1), min(len(matches), idx + 2)):
                affected.add(j)
        events.append(
            CorrectionEvent(
                index=idx,
                time=matches[idx].proposal.start_time,
                raw_action=old_action,
                corrected_action=new_action_id,
                reason=reason,
                raw_confidence=matches[idx].confidence,
                corrected_confidence=matches[idx].confidence,
            )
        )

    for idx in sorted(affected):
        rematched = match_segment(
            matches[idx].proposal,
            episode.observations,
            candidates,
            unknown_id,
            threshold,
        )
        matches[idx] = rematched
    refreshed_events = []
    for event in events:
        if event.index in affected:
            refreshed = matches[event.index]
            refreshed_events.append(
                CorrectionEvent(
                    index=event.index,
                    time=event.time,
                    raw_action=event.raw_action,
                    corrected_action=refreshed.action_id,
                    reason=event.reason,
                    raw_confidence=event.raw_confidence,
                    corrected_confidence=refreshed.confidence,
                )
            )
        else:
            refreshed_events.append(event)
    return candidates, matches, refreshed_events


def _merge_boundaries(
    matches: List[SegmentMatch],
    unknown_id: str,
    min_duration: float,
    low_confidence: float,
) -> List[SegmentMatch]:
    if not matches:
        return []
    merged = [matches[0]]
    for match in matches[1:]:
        prev = merged[-1]
        same_action = prev.action_id == match.action_id
        short_low = (
            prev.proposal.end_time - prev.proposal.start_time < min_duration
            and prev.confidence < low_confidence
            and len(merged) >= 2
        )
        if same_action:
            proposal = prev.proposal.__class__(
                start_time=prev.proposal.start_time,
                end_time=match.proposal.end_time,
                start_index=prev.proposal.start_index,
                end_index=match.proposal.end_index,
                description="；".join(x for x in [prev.description, match.description] if x),
                object=prev.object or match.object,
            )
            merged[-1] = SegmentMatch(
                proposal=proposal,
                action_id=prev.action_id,
                label=prev.label,
                object=prev.object or match.object,
                confidence=float(np.mean([prev.confidence, match.confidence])),
                reason="merged consecutive same action",
                description=proposal.description,
            )
        elif short_low and prev.action_id != unknown_id:
            merged[-1] = match
        else:
            merged.append(match)
    return merged


def _has_overlap(matches: List[SegmentMatch]) -> bool:
    return any(
        prev.proposal.end_index >= cur.proposal.start_index
        for prev, cur in zip(matches, matches[1:])
    )


def _collapse_overlapping_windows(episode: Episode, matches: List[SegmentMatch]) -> List[SegmentMatch]:
    if not matches or not _has_overlap(matches):
        return matches

    per_obs: List[SegmentMatch | None] = []
    for obs_idx in range(len(episode.observations)):
        covering = [
            match
            for match in matches
            if match.proposal.start_index <= obs_idx <= match.proposal.end_index
        ]
        if not covering:
            per_obs.append(None)
            continue
        per_obs.append(max(covering, key=lambda m: m.confidence))

    collapsed: List[SegmentMatch] = []
    start_idx = None
    current: SegmentMatch | None = None
    confidences: List[float] = []
    descriptions: List[str] = []

    def flush(end_idx: int) -> None:
        nonlocal start_idx, current, confidences, descriptions
        if current is None or start_idx is None:
            return
        observations = episode.observations
        end_time = observations[end_idx].time
        if end_idx + 1 < len(observations):
            end_time = observations[end_idx + 1].time
        proposal = SegmentProposal(
            start_time=observations[start_idx].time,
            end_time=end_time,
            start_index=start_idx,
            end_index=end_idx,
            description="；".join(dict.fromkeys(d for d in descriptions if d)),
            object=current.object,
        )
        collapsed.append(
            SegmentMatch(
                proposal=proposal,
                action_id=current.action_id,
                label=current.label,
                object=current.object,
                confidence=float(np.mean(confidences)) if confidences else current.confidence,
                reason="collapsed overlapping fixed windows",
                description=proposal.description,
            )
        )
        start_idx = None
        current = None
        confidences = []
        descriptions = []

    for obs_idx, match in enumerate(per_obs):
        if match is None:
            flush(obs_idx - 1)
            continue
        if current is None:
            current = match
            start_idx = obs_idx
        elif match.action_id != current.action_id:
            flush(obs_idx - 1)
            current = match
            start_idx = obs_idx
        confidences.append(match.confidence)
        descriptions.append(match.description)

    flush(len(per_obs) - 1)
    return collapsed


def run_short_video_pipeline(episode: Episode, config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    config = config or {}
    unknown_id = config.get("unknown_id", "__unknown__")
    unknown_label = config.get("unknown_label", "未知动作")
    segmentation_cfg = config.get("local_segmentation", {}) or {}
    candidate_cfg = config.get("candidate_generation", {}) or {}
    matching_cfg = config.get("segment_matching", {}) or {}
    correction_cfg = config.get("lightweight_correction", {}) or {}
    smoothing_cfg = config.get("short_temporal_smoothing", {}) or {}

    proposals = propose_segments(episode, segmentation_cfg)
    candidates = build_open_vocabulary_candidates(
        episode,
        proposals if candidate_cfg.get("use_local_descriptions", True) else [],
        unknown_id=unknown_id,
        unknown_label=unknown_label,
        merge_threshold=float(candidate_cfg.get("merge_threshold", 0.72)),
        use_global_sequence=bool(candidate_cfg.get("use_global_sequence", True)),
    )
    threshold = float(matching_cfg.get("confidence_threshold", 0.35))
    matches = match_segments(proposals, episode.observations, candidates, unknown_id, threshold)

    correction_events: List[CorrectionEvent] = []
    if correction_cfg.get("enabled", True):
        candidates, matches, correction_events = _single_round_correction(
            episode, candidates, matches, correction_cfg | {"confidence_threshold": threshold}, unknown_id
        )

    matches = _collapse_overlapping_windows(episode, matches)
    matches = _merge_boundaries(
        matches,
        unknown_id=unknown_id,
        min_duration=float(smoothing_cfg.get("min_duration", 0.35)),
        low_confidence=float(smoothing_cfg.get("low_confidence", threshold)),
    )

    segments = [
        Segment(
            action_id=match.action_id,
            label=match.label,
            start_time=match.proposal.start_time,
            end_time=match.proposal.end_time,
            start_index=match.proposal.start_index,
            end_index=match.proposal.end_index,
            confidence=match.confidence,
            object=match.object,
            description=match.description if match.action_id == unknown_id else None,
            reason=match.reason,
        )
        for match in matches
    ]

    return {
        "episode_id": episode.episode_id,
        "task": episode.task,
        "mode": "short_video_open_vocabulary",
        "global_understanding": episode.global_understanding,
        "candidates": [asdict(candidate) for candidate in candidates],
        "segment_proposals": [asdict(proposal) for proposal in proposals],
        "segments": [asdict(segment) for segment in segments],
        "corrections": [asdict(event) for event in correction_events],
        "summary": {
            "num_observations": len(episode.observations),
            "num_candidates": len(candidates),
            "num_segment_proposals": len(proposals),
            "num_segments": len(segments),
            "num_corrections": len(correction_events),
            "mean_confidence": float(np.mean([s.confidence for s in segments])) if segments else 0.0,
        },
    }
