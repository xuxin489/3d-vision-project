from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from casc.schemas import ActionCandidate, Observation
from casc.utils import safe_normalize


@dataclass(frozen=True)
class BayesResult:
    action_ids: List[str]
    beliefs: np.ndarray
    readiness: np.ndarray
    validity: np.ndarray
    evidence: np.ndarray


def dependency_matrix(actions: List[ActionCandidate]) -> np.ndarray:
    action_to_idx = {action.id: idx for idx, action in enumerate(actions)}
    dep = np.zeros((len(actions), len(actions)), dtype=float)
    for action in actions:
        row = action_to_idx[action.id]
        for prereq in action.prerequisites:
            if prereq in action_to_idx:
                dep[row, action_to_idx[prereq]] = 1.0
    return dep


def observation_matrices(
    actions: List[ActionCandidate],
    observations: List[Observation],
    none_id: str,
    score_floor: float = 1e-6,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    action_ids = [a.id for a in actions] + [none_id]
    scores = np.zeros((len(observations), len(action_ids)), dtype=float)
    progress = np.zeros((len(observations), len(actions)), dtype=float)

    for t, obs in enumerate(observations):
        for i, action in enumerate(actions):
            scores[t, i] = max(float(obs.scores.get(action.id, score_floor)), score_floor)
            progress[t, i] = np.clip(float(obs.progress.get(action.id, 0.0)), 0.0, 1.0)
        none_score = obs.scores.get(none_id)
        if none_score is None:
            none_score = max(score_floor, 1.0 - np.max(scores[t, :-1]))
        scores[t, -1] = max(float(none_score), score_floor)
        scores[t] = safe_normalize(scores[t])
    return action_ids, scores, progress


def compute_readiness_validity(dep_mat: np.ndarray, progress_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    row_sum = dep_mat.sum(axis=1)
    readiness = np.ones(dep_mat.shape[0], dtype=float)
    has_prereq = row_sum > 0
    readiness[has_prereq] = (dep_mat[has_prereq] @ progress_vec) / row_sum[has_prereq]

    col_sum = dep_mat.T.sum(axis=1)
    validity = np.ones(dep_mat.shape[0], dtype=float)
    is_prereq = col_sum > 0
    validity[is_prereq] = (dep_mat.T[is_prereq] @ (1.0 - progress_vec)) / col_sum[is_prereq]
    return np.clip(readiness, 0.0, 1.0), np.clip(validity, 0.0, 1.0)


def successor_matrix(
    dep_mat: np.ndarray,
    self_weight: float = 1.0,
    none_weight: float = 0.25,
) -> np.ndarray:
    n = dep_mat.shape[0]
    mat = dep_mat.T.copy()
    empty_cols = mat.sum(axis=0) == 0
    mat[:, empty_cols] = 1.0
    np.fill_diagonal(mat, mat.diagonal() + self_weight)
    mat = np.concatenate([mat, np.full((n, 1), none_weight)], axis=1)
    mat = np.concatenate([mat, np.ones((1, n + 1), dtype=float)], axis=0)
    return safe_normalize(mat, axis=1)


def run_bayes_filter(
    actions: List[ActionCandidate],
    observations: List[Observation],
    none_id: str = "__none__",
    transition_self_weight: float = 1.0,
    transition_none_weight: float = 0.25,
    readiness_power: float = 1.0,
    validity_power: float = 1.0,
    score_floor: float = 1e-6,
) -> BayesResult:
    action_ids, evidence, progress = observation_matrices(actions, observations, none_id, score_floor)
    dep_mat = dependency_matrix(actions)
    transition_base = successor_matrix(dep_mat, transition_self_weight, transition_none_weight)

    belief = np.ones(len(action_ids), dtype=float) / len(action_ids)
    monotonic_progress = np.zeros(len(actions), dtype=float)
    beliefs = []
    readiness_rows = []
    validity_rows = []

    for t in range(len(observations)):
        monotonic_progress = np.maximum(monotonic_progress, progress[t])
        readiness, validity = compute_readiness_validity(dep_mat, monotonic_progress)
        readiness_rows.append(readiness)
        validity_rows.append(validity)

        transition_t = transition_base.copy()
        gate = (readiness ** readiness_power) * (validity ** validity_power)
        transition_t[:, :-1] *= gate[None, :]
        transition_t = safe_normalize(transition_t, axis=1)

        prior = belief @ transition_t
        belief = safe_normalize(prior * evidence[t])
        beliefs.append(belief)

    return BayesResult(
        action_ids=action_ids,
        beliefs=np.vstack(beliefs),
        readiness=np.vstack(readiness_rows),
        validity=np.vstack(validity_rows),
        evidence=evidence,
    )


def action_index(action_ids: List[str]) -> Dict[str, int]:
    return {action_id: idx for idx, action_id in enumerate(action_ids)}
