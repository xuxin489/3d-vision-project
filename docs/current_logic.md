# 当前代码功能与整体逻辑说明

## 1. 当前项目定位

当前项目实现的是普通短时第一人称视频的开放词汇动作解析 baseline。默认用户输入是视频或帧目录，不依赖机器人状态数据。

默认流程：

```text
普通视频 / 帧目录
→ 抽帧或读取帧
→ 可选 VLM 全局理解和局部窗口识别
→ 生成 episode JSON 中间文件
→ 固定短窗口 + 光流变化组合划分局部片段
→ 生成候选动作列表
→ 片段级动作匹配
→ 轻量自校正
→ 重叠窗口压缩与边界合并
→ 输出动作片段
```

## 2. 输入与入口

主入口：

```text
scripts/run_video_casc.py
```

支持：

```bash
python scripts/run_video_casc.py --video demo.mp4 ...
python scripts/run_video_casc.py --frames-dir frames/ ...
```

调试入口：

```text
scripts/run_casc.py
```

用于直接读取 episode JSON。

## 3. 视频到 Episode

实现文件：

```text
casc/video.py
```

如果不使用 VLM，每个抽样帧会生成一个 observation：

- `time`
- `frame_path`
- 占位 `caption`
- 简单 `motion_direction`
- 简单 `object_state`
- 基于 `--rough-actions` 的弱时间先验 `scores`

如果使用 `--use-vlm`，则由 VLM 生成：

- `task_summary`
- `rough_action_sequence`
- 局部窗口 `caption`
- `main_object`
- 候选动作 `scores`

## 4. VLM 接入

实现文件：

```text
casc/vlm_adapter.py
```

当前后端：

- `mock`：测试用，不加载真实模型。
- `local_qwen`：本地 Qwen-VL 风格模型，模型目录由 `--vlm-model-dir` 指定。

模型建议放在：

```text
candidate_action_self_correction/vlm/
```

运行示例：

```bash
python scripts/run_video_casc.py \
  --video demo.mp4 \
  --task "机器人抓取并移动杯子" \
  --use-vlm \
  --vlm-backend local_qwen \
  --vlm-model-dir vlm/Qwen3.5-VL-35B \
  --config configs/vlm.yaml \
  --output outputs/demo_result.json
```

VLM 需要实现两个能力：

```text
describe_global(): 全局任务摘要 + 粗动作序列
describe_segment(): 局部窗口描述 + 候选动作分数
```

## 5. 局部片段划分

实现文件：

```text
casc/segmenter.py
```

支持三种模式：

- `fixed_window`
- `optical_flow`
- `fixed_window_optical_flow`

默认：

```yaml
local_segmentation:
  method: "fixed_window_optical_flow"
  window_seconds: 2.0
  stride_seconds: 1.0
```

光流目前是 PIL + NumPy 的轻量块匹配，不依赖 OpenCV。组合模式会先用固定窗口保证覆盖，再用光流变化细分窗口。

## 6. 候选动作生成

实现文件：

```text
casc/candidates.py
```

候选动作来自：

- VLM 或命令行提供的 `rough_action_sequence`
- 可选人工 `actions`
- 可选低置信片段描述新增候选

始终保留：

```text
__unknown__ / 未知动作
```

## 7. 片段级动作匹配

实现文件：

```text
casc/matcher.py
```

匹配依据：

- 片段内 observations 的 `scores`
- 局部描述与动作标签的文本相似度

低于阈值则输出未知动作：

```yaml
segment_matching:
  confidence_threshold: 0.35
```

## 8. 自校正、压缩与合并

实现文件：

```text
casc/short_pipeline.py
```

已经实现：

- 低置信 / 未知片段诊断
- 可选从真实 VLM 描述新增候选动作
- 重叠窗口压缩为 observation 级非重叠时间线
- 连续相同动作合并

使用真实 VLM 时建议：

```yaml
lightweight_correction:
  check_description_mismatch: true
  allow_new_candidates_from_description: true
```

## 9. 输出

输出 JSON 包含：

- `candidates`
- `segment_proposals`
- `segments`
- `corrections`
- `summary`

核心结果是 `segments`：

```json
{
  "action_id": "移动杯子",
  "label": "移动杯子",
  "start_time": 3.0,
  "end_time": 5.0,
  "confidence": 0.78
}
```

## 10. 当前限制

- 真实 Qwen3.5-VL 模型尚未放入 `vlm/`。
- `local_qwen` 依赖 transformers/torch 和对应模型代码。
- 不使用 VLM 时，caption 和 scores 是 baseline，占位属性较强。
- 光流是轻量块匹配，后续可替换成 Farneback/RAFT。

## 11. 推荐实验

先 mock 跑通：

```bash
python scripts/run_video_casc.py \
  --frames-dir frames/ \
  --task "机器人抓取杯子" \
  --rough-actions "接近杯子,抓取杯子,移动杯子,放下杯子" \
  --use-vlm \
  --vlm-backend mock \
  --config configs/vlm.yaml \
  --output outputs/mock_result.json
```

再换真实模型：

```bash
python scripts/run_video_casc.py \
  --video demo.mp4 \
  --task "机器人抓取杯子" \
  --use-vlm \
  --vlm-backend local_qwen \
  --vlm-model-dir vlm/Qwen3.5-VL-35B \
  --config configs/vlm.yaml \
  --output outputs/demo_result.json
```
