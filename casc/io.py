from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from casc.schemas import ActionCandidate, Episode, Observation, SegmentProposal


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "none"}:
        return None
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack: list[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"Unsupported YAML line: {raw_line}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip() == "":
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(value)
    return root


def load_config(path: str | Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if str(path).endswith(".json"):
        return json.loads(text)
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)


def load_episode(path: str | Path) -> Episode:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    actions = [
        ActionCandidate(
            id=str(item["id"]),
            label=str(item.get("label", item["id"])),
            prerequisites=[str(x) for x in item.get("prerequisites", [])],
            aliases=[str(x) for x in item.get("aliases", [])],
            source=str(item.get("source", "provided")),
        )
        for item in data.get("actions", [])
    ]
    observations = [
        Observation(
            time=float(item.get("time", idx)),
            scores={str(k): float(v) for k, v in item.get("scores", {}).items()},
            progress={str(k): float(v) for k, v in item.get("progress", {}).items()},
            caption=item.get("caption"),
            frame_path=item.get("frame_path"),
            gripper_state=item.get("gripper_state"),
            contact_object=item.get("contact_object"),
            main_object=item.get("main_object"),
            motion_direction=item.get("motion_direction"),
            object_state=item.get("object_state"),
        )
        for idx, item in enumerate(data["observations"])
    ]
    proposals = []
    for item in data.get("segments", []):
        proposals.append(
            SegmentProposal(
                start_time=float(item["start_time"]),
                end_time=float(item["end_time"]),
                start_index=int(item.get("start_index", 0)),
                end_index=int(item.get("end_index", 0)),
                description=str(item.get("description", "")),
                object=item.get("object"),
            )
        )
    return Episode(
        episode_id=str(data.get("episode_id", Path(path).stem)),
        task=str(data.get("task", "unknown_task")),
        actions=actions,
        observations=observations,
        global_understanding=data.get("global_understanding", {}) or {},
        segment_proposals=proposals,
    )


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
