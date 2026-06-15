#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casc.io import load_config, load_episode, write_json
from casc.pipeline import run_pipeline
from casc.video import video_to_episode_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CASC directly from a video or frame directory.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Path to an input video, e.g. .mp4.")
    source.add_argument("--frames-dir", help="Directory containing pre-extracted frames.")
    parser.add_argument("--task", required=True, help="Task name or short task description.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to CASC config.")
    parser.add_argument("--output", required=True, help="Output parsing result JSON.")
    parser.add_argument("--episode-output", default=None, help="Optional intermediate episode JSON path.")
    parser.add_argument("--work-dir", default="work/video_to_episode", help="Directory for extracted frames.")
    parser.add_argument("--episode-id", default=None, help="Episode id. Defaults to video/frame folder stem.")
    parser.add_argument("--sampling-fps", type=float, default=2.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--task-summary", default=None)
    parser.add_argument("--main-object", default=None)
    parser.add_argument("--rough-actions", default="", help="Comma-separated rough action sequence.")
    parser.add_argument("--use-vlm", action="store_true", help="Use a VLM adapter to build episode observations.")
    parser.add_argument("--vlm-backend", default="local_qwen", choices=["local_qwen", "qwen", "qwen_vl", "mock"])
    parser.add_argument(
        "--vlm-model-dir",
        default=None,
        help="Local VLM model directory, e.g. vlm/Qwen3.5-VL-35B.",
    )
    parser.add_argument("--vlm-device", default="cuda")
    parser.add_argument("--vlm-dtype", default="auto", choices=["auto", "float16", "bfloat16"])
    parser.add_argument("--vlm-max-new-tokens", type=int, default=512)
    parser.add_argument("--max-global-frames", type=int, default=12)
    parser.add_argument("--max-segment-frames", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.video or args.frames_dir
    episode_id = args.episode_id or Path(source).stem
    episode_path = args.episode_output or str(Path(args.output).with_suffix(".episode.json"))
    rough_actions = [x.strip() for x in args.rough_actions.split(",") if x.strip()]
    config = load_config(args.config)

    video_to_episode_json(
        video_path=args.video,
        frames_dir=args.frames_dir,
        output_path=episode_path,
        work_dir=args.work_dir,
        episode_id=episode_id,
        task=args.task,
        sampling_fps=args.sampling_fps,
        rough_actions=rough_actions,
        task_summary=args.task_summary,
        main_object=args.main_object,
        width=args.width,
        use_vlm=args.use_vlm,
        vlm_backend=args.vlm_backend,
        vlm_model_dir=args.vlm_model_dir,
        vlm_device=args.vlm_device,
        vlm_dtype=args.vlm_dtype,
        vlm_max_new_tokens=args.vlm_max_new_tokens,
        segmentation_config=config.get("local_segmentation", {}) or {},
        max_global_frames=args.max_global_frames,
        max_segment_frames=args.max_segment_frames,
    )
    episode = load_episode(episode_path)
    result = run_pipeline(episode, config)
    write_json(args.output, result)
    print(f"Wrote episode {episode_path}")
    print(f"Wrote result {args.output}")
    print(
        "Summary: "
        f"{result['summary']['num_segments']} segments, "
        f"{result['summary']['num_corrections']} corrections, "
        f"mean confidence {result['summary']['mean_confidence']:.3f}"
    )


if __name__ == "__main__":
    main()
