from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageStat

from casc.io import write_json
from casc.schemas import Episode, Observation
from casc.segmenter import propose_segments
from casc.vlm_adapter import VLMAdapter, create_vlm_adapter


def _require_executable(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"`{name}` was not found. Install ffmpeg or pass --frames-dir with pre-extracted frames."
        )
    return path


def probe_duration(video_path: str | Path) -> float:
    ffprobe = _require_executable("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(proc.stdout)
    return float(data["format"]["duration"])


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    fps: float = 2.0,
    width: int = 640,
) -> List[Path]:
    ffmpeg = _require_executable("ffmpeg")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pattern = out / "frame_%06d.jpg"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={width}:-1",
        "-q:v",
        "2",
        str(pattern),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    frames = sorted(out.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError(f"No frames were extracted from {video_path}.")
    return frames


def load_frames(frames_dir: str | Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    frames = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in exts)
    if not frames:
        raise RuntimeError(f"No image frames found in {frames_dir}.")
    return frames


def image_motion_cues(prev_frame: Path | None, frame: Path) -> Dict[str, Any]:
    with Image.open(frame) as img:
        gray = img.convert("L").resize((64, 64))
        stat = ImageStat.Stat(gray)
        brightness = stat.mean[0] / 255.0

    cue: Dict[str, Any] = {
        "brightness": round(brightness, 4),
        "motion_direction": None,
        "object_state": None,
    }
    if prev_frame is None:
        cue["object_state"] = "initial"
        return cue

    with Image.open(prev_frame) as prev_img, Image.open(frame) as cur_img:
        prev = prev_img.convert("L").resize((64, 64))
        cur = cur_img.convert("L").resize((64, 64))
        prev_pixels = list(prev.getdata())
        cur_pixels = list(cur.getdata())
        diffs = [abs(a - b) for a, b in zip(prev_pixels, cur_pixels)]
        motion = sum(diffs) / (255.0 * len(diffs))

    cue["motion_amount"] = round(motion, 4)
    if motion < 0.025:
        cue["object_state"] = "static"
        cue["motion_direction"] = "stable"
    elif motion < 0.08:
        cue["object_state"] = "small_change"
        cue["motion_direction"] = "small_adjustment"
    else:
        cue["object_state"] = "moving"
        cue["motion_direction"] = "changed"
    return cue


def build_episode_from_frames(
    frames: List[Path],
    episode_id: str,
    task: str,
    sampling_fps: float,
    rough_actions: List[str] | None = None,
    task_summary: str | None = None,
    main_object: str | None = None,
) -> Dict[str, Any]:
    rough_actions = rough_actions or []
    observations = []
    num_actions = len(rough_actions)
    for idx, frame in enumerate(frames):
        cue = image_motion_cues(frames[idx - 1] if idx > 0 else None, frame)
        scores: Dict[str, float] = {}
        if num_actions:
            stage = min(num_actions - 1, int(idx * num_actions / max(1, len(frames))))
            for action_idx, action in enumerate(rough_actions):
                distance = abs(action_idx - stage)
                if distance == 0:
                    scores[action] = 0.55
                elif distance == 1:
                    scores[action] = 0.25
                else:
                    scores[action] = 0.05
        caption_parts = [f"video frame sampled at {idx / sampling_fps:.2f}s"]
        if main_object:
            caption_parts.append(f"main object: {main_object}")
        if num_actions:
            caption_parts.append(f"rough stage: {rough_actions[min(num_actions - 1, int(idx * num_actions / max(1, len(frames))))]}")
        if cue.get("object_state"):
            caption_parts.append(f"visual state: {cue['object_state']}")
        observations.append(
            {
                "time": round(idx / sampling_fps, 3),
                "frame_path": str(frame.resolve()),
                "caption": "; ".join(caption_parts),
                "main_object": main_object,
                "motion_direction": cue.get("motion_direction"),
                "object_state": cue.get("object_state"),
                "scores": scores,
            }
        )

    return {
        "episode_id": episode_id,
        "task": task,
        "global_understanding": {
            "task_summary": task_summary or task,
            "rough_action_sequence": rough_actions,
        },
        "observations": observations,
    }


def _sample_paths(paths: List[Path], max_items: int) -> List[str]:
    if max_items <= 0 or len(paths) <= max_items:
        return [str(path.resolve()) for path in paths]
    if max_items == 1:
        return [str(paths[len(paths) // 2].resolve())]
    indices = [
        round(i * (len(paths) - 1) / (max_items - 1))
        for i in range(max_items)
    ]
    return [str(paths[idx].resolve()) for idx in indices]


def _episode_obj_from_dict(data: Dict[str, Any]) -> Episode:
    observations = [
        Observation(
            time=float(item["time"]),
            frame_path=item.get("frame_path"),
            caption=item.get("caption"),
            main_object=item.get("main_object"),
            motion_direction=item.get("motion_direction"),
            object_state=item.get("object_state"),
            scores={str(k): float(v) for k, v in item.get("scores", {}).items()},
        )
        for item in data["observations"]
    ]
    return Episode(
        episode_id=str(data["episode_id"]),
        task=str(data["task"]),
        observations=observations,
        global_understanding=data.get("global_understanding", {}) or {},
    )


def build_episode_with_vlm(
    frames: List[Path],
    episode_id: str,
    task: str,
    sampling_fps: float,
    vlm_adapter: VLMAdapter,
    segmentation_config: Dict[str, Any],
    rough_actions: List[str] | None = None,
    task_summary: str | None = None,
    main_object: str | None = None,
    max_global_frames: int = 12,
    max_segment_frames: int = 6,
) -> Dict[str, Any]:
    global_result = vlm_adapter.describe_global(
        _sample_paths(frames, max_global_frames),
        task,
    )
    final_summary = task_summary or str(global_result.get("task_summary", task))
    final_actions = rough_actions or [
        str(x)
        for x in global_result.get("rough_action_sequence", [])
        if str(x).strip()
    ]

    episode = build_episode_from_frames(
        frames=frames,
        episode_id=episode_id,
        task=task,
        sampling_fps=sampling_fps,
        rough_actions=final_actions,
        task_summary=final_summary,
        main_object=main_object,
    )
    episode_obj = _episode_obj_from_dict(episode)
    proposals = propose_segments(episode_obj, segmentation_config)

    observation_updates = [
        {
            "caption": obs.get("caption"),
            "main_object": obs.get("main_object"),
            "scores": obs.get("scores", {}),
        }
        for obs in episode["observations"]
    ]
    segment_items = []
    for proposal in proposals:
        segment_frames = frames[proposal.start_index : proposal.end_index + 1]
        result = vlm_adapter.describe_segment(
            _sample_paths(segment_frames, max_segment_frames),
            final_summary,
            final_actions,
        )
        caption = str(result.get("caption", "")).strip() or proposal.description
        obj = result.get("main_object") or proposal.object or main_object
        scores = {
            str(k): float(v)
            for k, v in (result.get("scores", {}) or {}).items()
            if str(k).strip()
        }

        segment_items.append(
            {
                "start_time": proposal.start_time,
                "end_time": proposal.end_time,
                "start_index": proposal.start_index,
                "end_index": proposal.end_index,
                "description": caption,
                "object": obj,
                "vlm_predicted_action": result.get("predicted_action"),
            }
        )
        for idx in range(proposal.start_index, proposal.end_index + 1):
            observation_updates[idx] = {
                "caption": caption,
                "main_object": obj,
                "scores": scores,
            }

    for idx, update in enumerate(observation_updates):
        episode["observations"][idx]["caption"] = update["caption"]
        episode["observations"][idx]["main_object"] = update["main_object"]
        episode["observations"][idx]["scores"] = update["scores"]

    episode["segments"] = segment_items
    episode["global_understanding"] = {
        "task_summary": final_summary,
        "rough_action_sequence": final_actions,
    }
    episode["vlm"] = {
        "enabled": True,
        "max_global_frames": max_global_frames,
        "max_segment_frames": max_segment_frames,
    }
    return episode


def video_to_episode_json(
    video_path: str | Path | None,
    frames_dir: str | Path | None,
    output_path: str | Path,
    work_dir: str | Path,
    episode_id: str,
    task: str,
    sampling_fps: float = 2.0,
    rough_actions: List[str] | None = None,
    task_summary: str | None = None,
    main_object: str | None = None,
    width: int = 640,
    use_vlm: bool = False,
    vlm_backend: str = "mock",
    vlm_model_dir: str | Path | None = None,
    vlm_device: str = "cuda",
    vlm_dtype: str = "auto",
    vlm_max_new_tokens: int = 512,
    segmentation_config: Dict[str, Any] | None = None,
    max_global_frames: int = 12,
    max_segment_frames: int = 6,
) -> Dict[str, Any]:
    if frames_dir:
        frames = load_frames(frames_dir)
    else:
        if video_path is None:
            raise ValueError("Either video_path or frames_dir is required.")
        frames = extract_frames(video_path, Path(work_dir) / episode_id / "frames", sampling_fps, width)

    if use_vlm:
        adapter = create_vlm_adapter(
            backend=vlm_backend,
            model_dir=vlm_model_dir,
            device=vlm_device,
            dtype=vlm_dtype,
            max_new_tokens=vlm_max_new_tokens,
            rough_actions=rough_actions,
            main_object=main_object,
        )
        episode = build_episode_with_vlm(
            frames=frames,
            episode_id=episode_id,
            task=task,
            sampling_fps=sampling_fps,
            vlm_adapter=adapter,
            segmentation_config=segmentation_config or {},
            rough_actions=rough_actions,
            task_summary=task_summary,
            main_object=main_object,
            max_global_frames=max_global_frames,
            max_segment_frames=max_segment_frames,
        )
    else:
        episode = build_episode_from_frames(
            frames=frames,
            episode_id=episode_id,
            task=task,
            sampling_fps=sampling_fps,
            rough_actions=rough_actions,
            task_summary=task_summary,
            main_object=main_object,
        )
    write_json(output_path, episode)
    return episode
