from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Protocol


class VLMAdapter(Protocol):
    def describe_global(self, frame_paths: List[str], task_hint: str) -> Dict[str, Any]:
        ...

    def describe_segment(
        self,
        frame_paths: List[str],
        task_summary: str,
        candidate_actions: List[str],
    ) -> Dict[str, Any]:
        ...


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw_text": text}


def _safe_scores(candidate_actions: List[str], scores: Dict[str, Any] | None) -> Dict[str, float]:
    scores = scores or {}
    out = {}
    for action in candidate_actions:
        try:
            out[action] = max(0.0, min(1.0, float(scores.get(action, 0.0))))
        except (TypeError, ValueError):
            out[action] = 0.0
    return out


class MockVLMAdapter:
    """Deterministic adapter for tests and pipeline dry-runs."""

    def __init__(self, rough_actions: List[str] | None = None, main_object: str | None = None):
        self.rough_actions = rough_actions or []
        self.main_object = main_object
        self._segment_idx = 0

    def describe_global(self, frame_paths: List[str], task_hint: str) -> Dict[str, Any]:
        return {
            "task_summary": task_hint,
            "rough_action_sequence": self.rough_actions,
        }

    def describe_segment(
        self,
        frame_paths: List[str],
        task_summary: str,
        candidate_actions: List[str],
    ) -> Dict[str, Any]:
        if candidate_actions:
            idx = min(len(candidate_actions) - 1, self._segment_idx)
            action = candidate_actions[idx]
        else:
            action = "未知动作"
        self._segment_idx += 1
        scores = {
            candidate: (0.8 if candidate == action else 0.1)
            for candidate in candidate_actions
        }
        return {
            "caption": f"Mock segment description for {action}",
            "main_object": self.main_object,
            "scores": scores,
            "predicted_action": action,
        }


class LocalQwenVLMAdapter:
    """Local Hugging Face Qwen-VL style adapter.

    This class is intentionally loaded lazily so the rest of the project works
    without transformers/torch installed. Place the model directory under
    candidate_action_self_correction/vlm/ and pass it with --vlm-model-dir.
    """

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cuda",
        dtype: str = "auto",
        max_new_tokens: int = 512,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"VLM model directory not found: {self.model_dir}")

        try:
            import torch
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "local_qwen backend requires torch and transformers. "
                "Install them in the VLM environment first."
            ) from exc

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
        self.model = self._load_model(dtype=dtype)
        self.device = device
        self.max_new_tokens = max_new_tokens

    def _load_model(self, dtype: str):
        from transformers import AutoModelForCausalLM

        model_classes = []
        try:
            from transformers import AutoModelForImageTextToText

            model_classes.append(AutoModelForImageTextToText)
        except ImportError:
            pass
        try:
            from transformers import AutoModelForVision2Seq

            model_classes.append(AutoModelForVision2Seq)
        except ImportError:
            pass
        model_classes.append(AutoModelForCausalLM)

        torch_dtype = "auto"
        if dtype == "float16":
            torch_dtype = self.torch.float16
        elif dtype == "bfloat16":
            torch_dtype = self.torch.bfloat16

        last_error = None
        for model_cls in model_classes:
            try:
                return model_cls.from_pretrained(
                    self.model_dir,
                    torch_dtype=torch_dtype,
                    device_map="auto",
                    trust_remote_code=True,
                )
            except Exception as exc:  # pragma: no cover - depends on local model package
                last_error = exc
        raise RuntimeError(f"Failed to load VLM model from {self.model_dir}: {last_error}")

    def _generate(self, frame_paths: List[str], prompt: str) -> str:
        from PIL import Image

        images = [Image.open(path).convert("RGB") for path in frame_paths]
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": image} for image in images],
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        if hasattr(self.processor, "apply_chat_template"):
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(text=[text], images=images, return_tensors="pt")
        else:
            inputs = self.processor(text=prompt, images=images, return_tensors="pt")

        inputs = {k: v.to(self.model.device) for k, v in inputs.items() if hasattr(v, "to")}
        with self.torch.no_grad():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        if "input_ids" in inputs:
            generated = generated[:, inputs["input_ids"].shape[-1] :]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    def describe_global(self, frame_paths: List[str], task_hint: str) -> Dict[str, Any]:
        prompt = (
            "你是机器人第一人称视频动作解析助手。请根据这些按时间顺序抽样的视频帧，"
            "总结机器人完成的任务，并给出粗动作序列。只输出 JSON，不要输出解释。"
            "\nJSON schema:"
            '{"task_summary": "一句话任务摘要", "rough_action_sequence": ["动作1", "动作2"]}'
            f"\n任务提示: {task_hint}"
        )
        data = _extract_json(self._generate(frame_paths, prompt))
        actions = data.get("rough_action_sequence", [])
        if not isinstance(actions, list):
            actions = []
        return {
            "task_summary": str(data.get("task_summary", task_hint)),
            "rough_action_sequence": [str(x) for x in actions if str(x).strip()],
        }

    def describe_segment(
        self,
        frame_paths: List[str],
        task_summary: str,
        candidate_actions: List[str],
    ) -> Dict[str, Any]:
        action_list = "\n".join(f"- {action}" for action in candidate_actions)
        prompt = (
            "你是机器人第一人称视频局部动作识别助手。请判断这些连续帧最符合哪个候选动作，"
            "并给每个候选动作一个 0 到 1 的匹配分数。只输出 JSON，不要输出解释。"
            "\nJSON schema:"
            '{"caption": "局部片段描述", "main_object": "主要交互对象或null", '
            '"predicted_action": "候选动作或未知动作", "scores": {"动作": 0.0}}'
            f"\n全局任务摘要: {task_summary}"
            f"\n候选动作:\n{action_list}"
        )
        data = _extract_json(self._generate(frame_paths, prompt))
        return {
            "caption": str(data.get("caption", data.get("raw_text", ""))),
            "main_object": data.get("main_object"),
            "predicted_action": data.get("predicted_action"),
            "scores": _safe_scores(candidate_actions, data.get("scores")),
        }


def create_vlm_adapter(
    backend: str,
    model_dir: str | Path | None = None,
    device: str = "cuda",
    dtype: str = "auto",
    max_new_tokens: int = 512,
    rough_actions: List[str] | None = None,
    main_object: str | None = None,
) -> VLMAdapter:
    if backend == "mock":
        return MockVLMAdapter(rough_actions=rough_actions, main_object=main_object)
    if backend in {"local_qwen", "qwen", "qwen_vl"}:
        if model_dir is None:
            raise ValueError("--vlm-model-dir is required for local_qwen backend.")
        return LocalQwenVLMAdapter(
            model_dir=model_dir,
            device=device,
            dtype=dtype,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unknown VLM backend: {backend}")
