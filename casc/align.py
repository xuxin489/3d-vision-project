from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from casc.schemas import ActionCandidate


@dataclass(frozen=True)
class AlignmentResult:
    labels: List[str]
    cost: float
    dropped_frames: List[int]
    dropped_nodes: List[str]


def topological_order(actions: List[ActionCandidate]) -> List[str]:
    ids = [a.id for a in actions]
    prereqs = {a.id: set(p for p in a.prerequisites if p in ids) for a in actions}
    order = []
    while prereqs:
        ready = sorted([node for node, reqs in prereqs.items() if not reqs])
        if not ready:
            raise ValueError("Action prerequisite graph contains a cycle.")
        for node in ready:
            order.append(node)
            prereqs.pop(node)
        for reqs in prereqs.values():
            reqs.difference_update(ready)
    return order


def align_ordered_actions(
    action_ids: List[str],
    score_matrix: np.ndarray,
    ordered_nodes: List[str],
    none_id: str = "__none__",
    frame_drop_cost: float = 0.75,
    node_drop_cost: float = 1.25,
) -> AlignmentResult:
    idx = {action_id: i for i, action_id in enumerate(action_ids)}
    nodes = [node for node in ordered_nodes if node in idx]
    k = len(nodes)
    t_len = score_matrix.shape[0]
    inf = 1e12
    dp = np.full((k + 1, t_len + 1), inf, dtype=float)
    back: Dict[Tuple[int, int], Tuple[int, int, str]] = {}
    dp[0, 0] = 0.0

    for t in range(1, t_len + 1):
        dp[0, t] = dp[0, t - 1] + frame_drop_cost
        back[(0, t)] = (0, t - 1, "drop_frame")
    for z in range(1, k + 1):
        dp[z, 0] = dp[z - 1, 0] + node_drop_cost
        back[(z, 0)] = (z - 1, 0, "drop_node")

    for z in range(1, k + 1):
        node = nodes[z - 1]
        node_idx = idx[node]
        for t in range(1, t_len + 1):
            match_cost = -np.log(max(float(score_matrix[t - 1, node_idx]), 1e-8))
            choices = [
                (dp[z, t - 1] + frame_drop_cost, z, t - 1, "drop_frame"),
                (dp[z - 1, t] + node_drop_cost, z - 1, t, "drop_node"),
                (dp[z - 1, t - 1] + match_cost, z - 1, t - 1, "match"),
                (dp[z, t - 1] + match_cost, z, t - 1, "extend"),
            ]
            best = min(choices, key=lambda x: x[0])
            dp[z, t] = best[0]
            back[(z, t)] = (best[1], best[2], best[3])

    labels = [none_id] * t_len
    dropped_frames = []
    matched_nodes = set()
    z, t = k, t_len
    while (z, t) != (0, 0):
        prev_z, prev_t, op = back[(z, t)]
        if t > prev_t:
            frame = t - 1
            if op in {"match", "extend"} and z > 0:
                labels[frame] = nodes[z - 1]
                matched_nodes.add(nodes[z - 1])
            else:
                dropped_frames.append(frame)
        z, t = prev_z, prev_t

    dropped_nodes = [node for node in nodes if node not in matched_nodes]
    return AlignmentResult(
        labels=labels,
        cost=float(dp[k, t_len]),
        dropped_frames=sorted(dropped_frames),
        dropped_nodes=dropped_nodes,
    )
