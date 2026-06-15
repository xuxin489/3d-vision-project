# Short Robot Egocentric Action Parsing

This project implements a lightweight open-vocabulary action parsing pipeline for short ordinary robot first-person videos.

The current version follows the revised scheme in `短时机器人第一人称视频动作解析方案.docx`: global video understanding first, local refinement second, and one round of candidate action self-correction.

## Core Idea

For a short robot task video, the system should not depend on a fixed manually predefined action list. Instead, it:

1. Samples the full video and obtains a global task summary plus a rough action sequence.
2. Splits the video using fixed short windows, optical-flow change points, or a combination of both.
3. Builds an open-vocabulary candidate list from the global rough sequence.
4. Matches each local segment to the candidate list using visual scores and local descriptions.
5. Runs one lightweight self-correction pass for low-confidence, unknown, mismatched, or order-inconsistent segments.
6. Merges boundaries and smooths short unstable segments.
7. Outputs action segments with start/end times, object, confidence, and natural-language descriptions for unknown parts.

The older BaGLM-style Bayesian filter and AXG-style alignment modules are still kept in `casc/bayes.py` and `casc/align.py` for comparison experiments, but the default mode is now the short-video open-vocabulary pipeline.

## Project Layout

```text
candidate_action_self_correction/
  casc/
    vlm_adapter.py    # mock and local Qwen-VL style VLM adapters
    video.py           # raw video/frame directory to episode JSON
    segmenter.py       # fixed windows, optical-flow changes, and combined segmentation
    candidates.py      # open-vocabulary candidate generation and merging
    matcher.py         # segment-level action matching
    short_pipeline.py  # revised short-video pipeline
    bayes.py           # legacy BaGLM-style filter
    align.py           # legacy AXG-style alignment
  configs/default.yaml
  configs/vlm.yaml
  examples/toy_episode.json
  scripts/run_casc.py
  scripts/video_to_episode.py
  scripts/run_video_casc.py
  tests/test_core.py
```

## Input

The intended user input is a short ordinary first-person video, or a directory of frames that has already been extracted from a video.

```text
demo.mp4
→ sampled frames
→ internal episode JSON
→ local segmentation
→ action parsing result
```

`episode JSON` is an intermediate/cache format used by the code after frame extraction. You normally do not need to write it by hand.

## Run From Video

This is the main entrypoint.

```bash
cd /Users/xuxin/Documents/FQbot/3d-vision/candidate_action_self_correction
python scripts/run_video_casc.py \
  --video /path/to/demo.mp4 \
  --task "机器人抓取并移动杯子" \
  --main-object "杯子" \
  --rough-actions "接近杯子,抓取杯子,移动杯子,放下杯子" \
  --config configs/default.yaml \
  --output outputs/demo_result.json
```

This path requires `ffmpeg` and `ffprobe` to be available on `PATH`. If the machine does not have ffmpeg, pre-extract frames and use:

```bash
python scripts/run_video_casc.py \
  --frames-dir /path/to/frames \
  --task "机器人抓取并移动杯子" \
  --main-object "杯子" \
  --rough-actions "接近杯子,抓取杯子,移动杯子,放下杯子" \
  --config configs/default.yaml \
  --output outputs/demo_result.json
```

Current raw-video conversion is a lightweight scaffold: it extracts/sorts frames, records `frame_path`, assigns weak temporal priors from `--rough-actions`, and creates placeholder captions. It does not assume gripper state, contact sensors, or robot state. In a full system, replace or augment this stage with a VLM adapter that produces `task_summary`, `rough_action_sequence`, frame/segment captions, and candidate action scores.

## Use Local VLM

Put local multimodal models under:

```text
/Users/xuxin/Documents/FQbot/3d-vision/candidate_action_self_correction/vlm/
```

For example:

```text
vlm/Qwen3.5-VL-35B/
```

Run with a real local Qwen-VL style model:

```bash
python scripts/run_video_casc.py \
  --video /path/to/demo.mp4 \
  --task "机器人抓取并移动杯子" \
  --use-vlm \
  --vlm-backend local_qwen \
  --vlm-model-dir vlm/Qwen3.5-VL-35B \
  --config configs/vlm.yaml \
  --output outputs/demo_result.json
```

Test the VLM path without a real model:

```bash
python scripts/run_video_casc.py \
  --frames-dir /path/to/frames \
  --task "机器人抓取并移动杯子" \
  --rough-actions "接近杯子,抓取杯子,移动杯子,放下杯子" \
  --use-vlm \
  --vlm-backend mock \
  --config configs/vlm.yaml \
  --output outputs/mock_result.json
```

Current VLM adapter entrypoints:

- `describe_global(frame_paths, task_hint)`: generates `task_summary` and `rough_action_sequence`.
- `describe_segment(frame_paths, task_summary, candidate_actions)`: generates local `caption`, `main_object`, `predicted_action`, and candidate action `scores`.

`local_qwen` is loaded lazily, so the rest of the project still works without transformers installed.

## Intermediate Episode JSON

When `run_video_casc.py` runs, it creates an intermediate file next to the output, for example:

```text
outputs/demo_result.episode.json
```

That file has this structure:

```json
{
  "episode_id": "robot_pick_place_001",
  "task": "pick_and_place_cup",
  "global_understanding": {
    "task_summary": "机器人接近杯子，抓取杯子，将杯子移动到右侧并放下。",
    "rough_action_sequence": ["接近杯子", "抓取杯子", "移动杯子", "放下杯子"]
  },
  "observations": [
    {
      "time": 0.0,
      "frame_path": "/abs/path/frame_000001.jpg",
      "caption": "video frame sampled at 0.00s; rough stage: 接近杯子",
      "main_object": "杯子",
      "scores": {"接近杯子": 0.55, "抓取杯子": 0.25}
    }
  ]
}
```

You can run this intermediate file directly for debugging or ablation:

```bash
python scripts/run_casc.py \
  --episode examples/toy_episode.json \
  --config configs/default.yaml \
  --output outputs/toy_result.json
```

This debug path is useful after adding a VLM adapter, because you can inspect or edit `caption`, `rough_action_sequence`, and `scores` before running the parser.

## Output

The output JSON contains:

- `candidates`: final open-vocabulary action candidates.
- `segment_proposals`: local segments before final merging.
- `segments`: final action parsing result.
- `corrections`: one-round self-correction diagnostics.
- `summary`: counts and mean confidence.

Example final segment:

```json
{
  "action_id": "移动杯子",
  "label": "移动杯子",
  "start_time": 3.0,
  "end_time": 4.0,
  "object": "杯子",
  "confidence": 0.78
}
```

## Configuration

Main options in `configs/default.yaml`:

- `local_segmentation.method`: `fixed_window`, `optical_flow`, or `fixed_window_optical_flow`.
- `local_segmentation.window_seconds`: default window length is 2 seconds.
- `local_segmentation.stride_seconds`: default stride is 1 second, so windows overlap.
- `local_segmentation.flow_*`: lightweight optical-flow/block-motion parameters.
- `candidate_generation.use_local_descriptions`: keep `false` by default to avoid every local description matching itself.
- `segment_matching.confidence_threshold`: low-confidence threshold.
- `lightweight_correction.enabled`: one-round self-correction switch.
- `lightweight_correction.allow_new_candidates_from_description`: keep `false` unless local descriptions come from a real VLM.
- `short_temporal_smoothing`: boundary merge and short unstable segment handling.

Segmentation modes:

```yaml
local_segmentation:
  method: "fixed_window"
  window_seconds: 2.0
  stride_seconds: 1.0
```

```yaml
local_segmentation:
  method: "optical_flow"
  flow_std_factor: 1.0
  min_flow_threshold: 0.05
```

```yaml
local_segmentation:
  method: "fixed_window_optical_flow"
  window_seconds: 2.0
  stride_seconds: 1.0
  flow_std_factor: 1.0
  min_flow_threshold: 0.05
```

`fixed_window_optical_flow` is the default: fixed windows guarantee coverage, and optical-flow changes can split a window when motion changes sharply.

## Notes

This code is a research scaffold. In a full robot system, the global understanding, segment descriptions, and visual scores should be produced by a multimodal model or robot perception stack, then written into the episode JSON consumed by this pipeline.
