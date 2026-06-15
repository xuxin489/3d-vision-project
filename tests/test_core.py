from casc.bayes import run_bayes_filter
from casc.pipeline import run_pipeline
from casc.schemas import ActionCandidate, Episode, Observation
from casc.segmenter import propose_segments
from casc.video import build_episode_from_frames, build_episode_with_vlm
from casc.vlm_adapter import MockVLMAdapter


def _make_test_frame(path, value):
    from PIL import Image

    img = Image.new("RGB", (16, 16), (value, value, value))
    img.save(path)


def test_bayes_filter_shapes():
    actions = [
        ActionCandidate("a", "action a"),
        ActionCandidate("b", "action b", prerequisites=["a"]),
    ]
    observations = [
        Observation(0, {"a": 0.8, "b": 0.1}, {"a": 0.8}),
        Observation(1, {"a": 0.2, "b": 0.7}, {"a": 1.0, "b": 0.3}),
    ]
    result = run_bayes_filter(actions, observations)
    assert result.beliefs.shape == (2, 3)
    assert result.readiness.shape == (2, 2)


def test_pipeline_returns_segments():
    episode = Episode(
        episode_id="x",
        task="demo",
        observations=[
            Observation(0, {"a": 0.9, "b": 0.05}, {"a": 0.8}, caption="action a"),
            Observation(1, {"a": 0.2, "b": 0.8}, {"a": 1.0, "b": 0.8}, caption="action b"),
        ],
        actions=[
            ActionCandidate("a", "action a"),
            ActionCandidate("b", "action b", prerequisites=["a"]),
        ],
    )
    result = run_pipeline(episode, {"mode": "legacy", "alignment": {"enabled": False}})
    assert result["summary"]["num_observations"] == 2
    assert len(result["segments"]) >= 1


def test_short_pipeline_open_vocabulary():
    episode = Episode(
        episode_id="short",
        task="pick_place",
        global_understanding={"rough_action_sequence": ["接近杯子", "抓取杯子"]},
        observations=[
            Observation(0, caption="机械臂向杯子靠近", main_object="杯子"),
            Observation(1, caption="夹爪接触杯子并闭合", contact_object="杯子", gripper_state="closing"),
        ],
    )
    result = run_pipeline(episode, {"mode": "short_video"})
    assert result["mode"] == "short_video_open_vocabulary"
    assert result["summary"]["num_candidates"] >= 3
    assert result["summary"]["num_segments"] >= 1


def test_build_episode_from_frames(tmp_path):
    frame_a = tmp_path / "frame_000001.jpg"
    frame_b = tmp_path / "frame_000002.jpg"
    _make_test_frame(frame_a, 20)
    _make_test_frame(frame_b, 220)
    episode = build_episode_from_frames(
        [frame_a, frame_b],
        episode_id="vid",
        task="move object",
        sampling_fps=2.0,
        rough_actions=["approach object", "move object"],
        main_object="cup",
    )
    assert episode["episode_id"] == "vid"
    assert len(episode["observations"]) == 2
    assert episode["observations"][0]["frame_path"].endswith("frame_000001.jpg")


def test_optical_flow_segmentation_from_frames(tmp_path):
    frame_a = tmp_path / "frame_000001.jpg"
    frame_b = tmp_path / "frame_000002.jpg"
    frame_c = tmp_path / "frame_000003.jpg"
    _make_test_frame(frame_a, 20)
    _make_test_frame(frame_b, 20)
    _make_test_frame(frame_c, 230)
    observations = [
        Observation(0.0, frame_path=str(frame_a)),
        Observation(0.5, frame_path=str(frame_b)),
        Observation(1.0, frame_path=str(frame_c)),
    ]
    episode = Episode("vid", "demo", observations)
    segments = propose_segments(
        episode,
        {
            "method": "optical_flow",
            "flow_threshold": 0.01,
            "min_observations": 1,
        },
    )
    assert len(segments) >= 1


def test_combined_segmentation_from_frames(tmp_path):
    frames = []
    for i, value in enumerate([20, 20, 220, 220, 40], start=1):
        frame = tmp_path / f"frame_{i:06d}.jpg"
        _make_test_frame(frame, value)
        frames.append(frame)
    observations = [
        Observation(float(i), frame_path=str(frame))
        for i, frame in enumerate(frames)
    ]
    episode = Episode("vid", "demo", observations)
    segments = propose_segments(
        episode,
        {
            "method": "fixed_window_optical_flow",
            "window_observations": 5,
            "stride_observations": 5,
            "flow_threshold": 0.01,
            "min_observations": 1,
        },
    )
    assert len(segments) >= 2


def test_build_episode_with_mock_vlm(tmp_path):
    frames = []
    for i, value in enumerate([20, 80, 180, 220], start=1):
        frame = tmp_path / f"frame_{i:06d}.jpg"
        _make_test_frame(frame, value)
        frames.append(frame)
    adapter = MockVLMAdapter(rough_actions=["approach cup", "grasp cup"], main_object="cup")
    episode = build_episode_with_vlm(
        frames=frames,
        episode_id="vlm_vid",
        task="pick up cup",
        sampling_fps=2.0,
        vlm_adapter=adapter,
        segmentation_config={
            "method": "fixed_window",
            "window_observations": 2,
            "stride_observations": 2,
        },
        max_global_frames=2,
        max_segment_frames=2,
    )
    assert episode["vlm"]["enabled"] is True
    assert episode["global_understanding"]["rough_action_sequence"] == ["approach cup", "grasp cup"]
    assert len(episode["segments"]) == 2
    assert episode["observations"][0]["scores"]["approach cup"] == 0.8
