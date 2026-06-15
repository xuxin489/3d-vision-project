from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

import numpy as np

from casc.align import align_ordered_actions, topological_order
from casc.bayes import run_bayes_filter
from casc.corrector import config_from_dict, correct_candidates
from casc.schemas import Episode, Segment
from casc.short_pipeline import run_short_video_pipeline
from casc.utils import mean_or_zero


def _label_map(episode: Episode, none_id: str, none_label: str) -> Dict[str, str]:
    labels = {action.id: action.label for action in episode.actions}
    labels[none_id] = none_label
    return labels


def _segments(
    ids: List[str],
    confidences: List[float],
    times: List[float],
    labels: Dict[str, str],
    min_len: int = 1,
) -> List[Segment]:
    if not ids:
        return []
    out = []
    start = 0
    current = ids[0]
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != current:
            if i - start >= min_len:
                end_i = i - 1
                end_time = times[end_i]
                if end_i + 1 < len(times):
                    end_time = times[end_i + 1]
                out.append(
                    Segment(
                        action_id=current,
                        label=labels.get(current, current),
                        start_time=float(times[start]),
                        end_time=float(end_time),
                        start_index=start,
                        end_index=end_i,
                        confidence=mean_or_zero(confidences[start:i]),
                    )
                )
            start = i
            if i < len(ids):
                current = ids[i]
    return out


def _deep_get(config: Dict[str, Any], section: str, default: Dict[str, Any]) -> Dict[str, Any]:
    merged = default.copy()
    merged.update(config.get(section, {}) or {})
    return merged


def run_pipeline(episode: Episode, config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    config = config or {}
    if config.get("mode", "short_video") == "short_video":
        return run_short_video_pipeline(episode, config)

    none_id = config.get("none_id", "__none__")
    none_label = config.get("none_label", "background or unknown")

    filter_cfg = _deep_get(
        config,
        "filter",
        {
            "transition_self_weight": 1.0,
            "transition_none_weight": 0.25,
            "readiness_power": 1.0,
            "validity_power": 1.0,
            "score_floor": 1e-6,
        },
    )
    bayes = run_bayes_filter(episode.actions, episode.observations, none_id=none_id, **filter_cfg)

    corr_cfg = config_from_dict(config.get("correction", {}) or {})
    corrected = correct_candidates(
        episode.actions,
        episode.observations,
        bayes,
        corr_cfg,
        none_id=none_id,
    )

    final_ids = corrected.corrected_ids
    alignment_info = None
    align_cfg = config.get("alignment", {}) or {}
    if align_cfg.get("enabled", True) and episode.actions:
        ordered = topological_order(episode.actions)
        alignment = align_ordered_actions(
            bayes.action_ids,
            corrected.fused_scores,
            ordered,
            none_id=none_id,
            frame_drop_cost=float(align_cfg.get("frame_drop_cost", 0.75)),
            node_drop_cost=float(align_cfg.get("node_drop_cost", 1.25)),
        )
        # Use graph labels only where the self-corrected result is uncertain or unknown.
        final_ids = [
            graph_id if self_id == none_id and graph_id != none_id else self_id
            for self_id, graph_id in zip(final_ids, alignment.labels)
        ]
        alignment_info = asdict(alignment)

    labels = _label_map(episode, none_id, none_label)
    times = [obs.time for obs in episode.observations]
    min_segment_length = int((config.get("segmentation", {}) or {}).get("min_segment_length", 1))
    segments = _segments(final_ids, corrected.confidence, times, labels, min_segment_length)

    frames = []
    for i, obs in enumerate(episode.observations):
        frames.append(
            {
                "index": i,
                "time": obs.time,
                "caption": obs.caption,
                "raw_action": corrected.raw_ids[i],
                "corrected_action": corrected.corrected_ids[i],
                "final_action": final_ids[i],
                "confidence": corrected.confidence[i],
                "belief": {
                    action_id: float(value)
                    for action_id, value in zip(bayes.action_ids, bayes.beliefs[i].tolist())
                },
            }
        )

    return {
        "episode_id": episode.episode_id,
        "task": episode.task,
        "actions": [asdict(action) for action in episode.actions],
        "frames": frames,
        "segments": [asdict(segment) for segment in segments],
        "corrections": [asdict(event) for event in corrected.events],
        "alignment": alignment_info,
        "summary": {
            "num_observations": len(episode.observations),
            "num_segments": len(segments),
            "num_corrections": len(corrected.events),
            "mean_confidence": float(np.mean(corrected.confidence)) if corrected.confidence else 0.0,
        },
    }
