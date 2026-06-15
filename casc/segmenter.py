from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from casc.schemas import Episode, Observation, SegmentProposal
from casc.text import compact_description


def _cue_signature(obs: Observation) -> tuple:
    return (
        obs.gripper_state,
        obs.contact_object,
        obs.main_object,
        obs.motion_direction,
        obs.object_state,
    )


def _proposal_from_range(episode: Episode, start: int, end: int) -> SegmentProposal:
    observations = episode.observations
    segment_obs = observations[start : end + 1]
    description = compact_description(obs.caption for obs in segment_obs)
    objects = [
        obs.contact_object or obs.main_object
        for obs in segment_obs
        if obs.contact_object or obs.main_object
    ]
    obj = max(set(objects), key=objects.count) if objects else None
    end_time = observations[end].time
    if end + 1 < len(observations):
        end_time = observations[end + 1].time
    return SegmentProposal(
        start_time=float(observations[start].time),
        end_time=float(end_time),
        start_index=start,
        end_index=end,
        description=description,
        object=obj,
    )


def _next_index_at_or_after(observations: List[Observation], start: int, target_time: float) -> int:
    for i in range(start, len(observations)):
        if observations[i].time >= target_time:
            return i
    return len(observations)


def _fixed_window_by_seconds(episode: Episode, window_seconds: float, stride_seconds: float) -> List[SegmentProposal]:
    observations = episode.observations
    proposals = []
    start = 0
    while start < len(observations):
        start_time = observations[start].time
        end_exclusive = _next_index_at_or_after(observations, start + 1, start_time + window_seconds)
        end = max(start, min(len(observations) - 1, end_exclusive - 1))
        proposals.append(_proposal_from_range(episode, start, end))
        if end == len(observations) - 1:
            break
        next_start = _next_index_at_or_after(observations, start + 1, start_time + stride_seconds)
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return proposals


def _fixed_window_by_observations(episode: Episode, window: int, stride: int) -> List[SegmentProposal]:
    observations = episode.observations
    proposals = []
    start = 0
    while start < len(observations):
        end = min(len(observations) - 1, start + window - 1)
        proposals.append(_proposal_from_range(episode, start, end))
        if end == len(observations) - 1:
            break
        start += stride
    return proposals


def _fixed_window(episode: Episode, config: Dict[str, Any]) -> List[SegmentProposal]:
    if "window_seconds" in config:
        return _fixed_window_by_seconds(
            episode,
            window_seconds=max(1e-6, float(config.get("window_seconds", 2.0))),
            stride_seconds=max(1e-6, float(config.get("stride_seconds", config.get("window_seconds", 2.0)))),
        )
    window = max(1, int(config.get("window_observations", 2)))
    stride = max(1, int(config.get("stride_observations", window)))
    return _fixed_window_by_observations(episode, window, stride)


def _load_gray(path: str | None, resize: int) -> np.ndarray | None:
    if not path:
        return None
    image_path = Path(path)
    if not image_path.exists():
        return None
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((resize, resize))
        return np.asarray(gray, dtype=np.float32) / 255.0


def _block_motion(prev: np.ndarray, cur: np.ndarray, block: int, search: int) -> float:
    motions = []
    h, w = prev.shape
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            patch = prev[y : y + block, x : x + block]
            best_err = None
            best_dist = 0.0
            y0, y1 = max(0, y - search), min(h - block, y + search)
            x0, x1 = max(0, x - search), min(w - block, x + search)
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    candidate = cur[yy : yy + block, xx : xx + block]
                    err = float(np.mean(np.abs(patch - candidate)))
                    if best_err is None or err < best_err:
                        best_err = err
                        best_dist = float(np.hypot(yy - y, xx - x))
            motions.append(best_dist / max(1.0, float(search)))
    return float(np.mean(motions)) if motions else 0.0


def optical_flow_scores(observations: List[Observation], config: Dict[str, Any]) -> List[float]:
    resize = int(config.get("flow_resize", 64))
    block = int(config.get("flow_block", 8))
    search = int(config.get("flow_search", 3))
    scores = [0.0]
    prev = _load_gray(observations[0].frame_path, resize)
    for obs in observations[1:]:
        cur = _load_gray(obs.frame_path, resize)
        if prev is None or cur is None:
            scores.append(0.0)
        else:
            scores.append(_block_motion(prev, cur, block, search))
        prev = cur
    return scores


def _threshold_from_scores(scores: List[float], config: Dict[str, Any]) -> float:
    if "flow_threshold" in config:
        return float(config["flow_threshold"])
    arr = np.asarray(scores[1:] or [0.0], dtype=float)
    if float(np.max(arr)) <= 0.0:
        return float("inf")
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    threshold = mean + float(config.get("flow_std_factor", 1.0)) * std
    return max(float(config.get("min_flow_threshold", 0.05)), threshold)


def _boundaries_to_proposals(episode: Episode, boundaries: List[int]) -> List[SegmentProposal]:
    observations = episode.observations
    unique = sorted(set(i for i in boundaries if 0 <= i < len(observations)))
    if not unique or unique[0] != 0:
        unique = [0] + unique
    proposals = []
    for idx, start in enumerate(unique):
        end = (unique[idx + 1] - 1) if idx + 1 < len(unique) else len(observations) - 1
        if end >= start:
            proposals.append(_proposal_from_range(episode, start, end))
    return proposals


def _optical_flow_segments(episode: Episode, config: Dict[str, Any]) -> List[SegmentProposal]:
    observations = episode.observations
    min_len = int(config.get("min_observations", 1))
    scores = optical_flow_scores(observations, config)
    threshold = _threshold_from_scores(scores, config)
    boundaries = [0]
    for i, score in enumerate(scores[1:], start=1):
        if i - boundaries[-1] >= min_len and score >= threshold:
            boundaries.append(i)
    return _boundaries_to_proposals(episode, boundaries)


def _combined_fixed_window_optical_flow(episode: Episode, config: Dict[str, Any]) -> List[SegmentProposal]:
    observations = episode.observations
    scores = optical_flow_scores(observations, config)
    threshold = _threshold_from_scores(scores, config)
    fixed = _fixed_window(episode, config)
    proposals = []
    for proposal in fixed:
        inner_boundaries = [proposal.start_index]
        for i in range(proposal.start_index + 1, proposal.end_index + 1):
            if scores[i] >= threshold and i - inner_boundaries[-1] >= int(config.get("min_observations", 1)):
                inner_boundaries.append(i)
        for idx, start in enumerate(inner_boundaries):
            end = (
                inner_boundaries[idx + 1] - 1
                if idx + 1 < len(inner_boundaries)
                else proposal.end_index
            )
            if end >= start:
                proposals.append(_proposal_from_range(episode, start, end))
    return proposals


def propose_segments(episode: Episode, config: Dict[str, Any]) -> List[SegmentProposal]:
    if episode.segment_proposals:
        return episode.segment_proposals
    observations = episode.observations
    if not observations:
        return []

    method = config.get("method", "fixed_window")
    min_len = int(config.get("min_observations", 1))

    if method == "fixed_window":
        return _fixed_window(episode, config)
    if method == "optical_flow":
        return _optical_flow_segments(episode, config)
    if method in {"fixed_window_optical_flow", "fixed_window+optical_flow"}:
        return _combined_fixed_window_optical_flow(episode, config)

    boundaries = [0]
    last_sig = _cue_signature(observations[0])
    for i, obs in enumerate(observations[1:], start=1):
        sig = _cue_signature(obs)
        changed = sum(a != b for a, b in zip(last_sig, sig) if a is not None or b is not None)
        caption_shift = bool(
            config.get("use_caption_shift", True)
            and obs.caption
            and observations[i - 1].caption
            and obs.caption != observations[i - 1].caption
        )
        if i - boundaries[-1] >= min_len and (changed >= int(config.get("min_changed_cues", 1)) or caption_shift):
            boundaries.append(i)
        last_sig = sig

    proposals = []
    for idx, start in enumerate(boundaries):
        end = (boundaries[idx + 1] - 1) if idx + 1 < len(boundaries) else len(observations) - 1
        if end >= start:
            proposals.append(_proposal_from_range(episode, start, end))
    return proposals
