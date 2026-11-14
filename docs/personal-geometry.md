# 个人几何分支的校准与识别

这是 v0.5 概率组合中的紧凑识别分支。外部资产按主 README 准备；以下命令均从项目根目录运行。

## 为新用户校准

以下命令复现个人几何分支：词段校准、整句细化、个人三维输出头校准。三个阶段复用同一组录制，不增加朗读时间。更简单的原方案仍可通过 `scripts/adapt_speaker.py --word-aux` 使用。

### 1. 选择指定朗读内容

准备候选清单 `work/candidates.jsonl`，每行例如：

```json
{"id":"user/prompt001","speaker":"user","split":"calibration","text":"place green at a zero now","duration_seconds":3.0,"video":"work/recordings/prompt001.mp4","features":"work/motion/prompt001.npz"}
```

`duration_seconds` 是录制时长计划，`video` 和 `features` 是保存路径；相对路径以命令运行目录为基准。候选清单只包含可供朗读的内容，不包含待识别查询的答案。

```bash
python scripts/select_calibration.py \
  --manifest work/candidates.jsonl --output work/reading \
  --budget-seconds 300 --prompt-overhead-seconds 1 --profile grid
```

按输出的 `reading.txt` 录制，将每段视频保存到 `manifest.jsonl` 对应路径。`selection.json` 保存音素和上下文覆盖、录制时长与提示间隔预算。

该协议使用 75 段约三秒的录制；每人另计 75 秒提示间隔。**这是一份约五分钟的预算，没有测量真人连续完成整套朗读的总时间。** 训练计算、三维提取和对齐时间另计。随包权重使用英语 GRID 发音表及孤立字母读法，不代表中文或开放词汇能力。

### 2. 提取三维运动并对齐校准文字

```bash
python scripts/extract_motion.py --manifest work/reading/manifest.jsonl \
  --checkpoint assets/spectre_model.tar \
  --landmarks assets/shape_predictor_68_face_landmarks.dat \
  --cache-encoder-features \
  --precision bfloat16 --batch-size 16 --threads 4 --device cpu \
  --status work/extraction.jsonl

python scripts/align_calibration.py --manifest work/reading/manifest.jsonl \
  --model-directory assets/wav2vec2-base-960h \
  --profile grid --threads 1 --output work/aligned
```

`--cache-encoder-features` 为后续个人三维输出头校准保留空间编码结果，避免每次更新重新处理视频。音频对齐只读取校准记录，用 Wav2Vec2 与 `ctc-segmentation` 产生已知文字的词段监督，详见 [校准对齐说明](calibration-alignment.md)。已测实验使用有声校准。

`bfloat16` 是已测 CPU 上的速度取舍，硬件须支持；默认 `float32` 使用更高计算精度。缓存按视频、模型和处理参数核对来源。改变来源需要重新提取。少于五帧的片段会明确失败，不会写入成功缓存。

### 3. 词段校准后，以完整句子细化

```bash
python scripts/adapt_contextual.py \
  --checkpoint checkpoints/phoneme_adaptable_base.pt \
  --manifest work/aligned/manifest.jsonl --output work/contextual \
  --word-steps 2400 --word-learning-rate 0.001 \
  --sentence-steps 300 --sentence-learning-rate 0.0001 \
  --batch-size 16 --budget-seconds 300 --prompt-overhead-seconds 1 \
  --seed 6143 --threads 1 --device cpu
```

输出 `adapted.pt` 和 `adaptation.json`。两个阶段采用同一个人的校准归一化，整句阶段保留跨词发音变化。更新次数在开发说话人上选定，个人训练不使用查询答案选择权重。

要复现原方案，使用同一份清单运行：

```bash
python scripts/adapt_speaker.py \
  --checkpoint checkpoints/phoneme_adaptable_base.pt \
  --manifest work/aligned/manifest.jsonl --output work/baseline \
  --steps 2400 --batch-size 16 --learning-rate 0.001 \
  --normalization speaker --trainable all --word-aux \
  --budget-seconds 300 --prompt-overhead-seconds 1 \
  --seed 6143 --threads 1 --device cpu
```

### 4. 校准个人三维输出头

```bash
python scripts/calibrate_expression.py \
  --recognizer work/contextual/adapted.pt \
  --spectre-checkpoint assets/spectre_model.tar \
  --manifest work/aligned/manifest.jsonl --output work/personal \
  --steps 200 --head-learning-rate 0.0001 --recognizer-learning-rate 0 \
  --limit-sd 0.25 --jaw-limit-radians 0.01 --geometry-weight 0.1 \
  --batch-size 16 --budget-seconds 300 --prompt-overhead-seconds 1 \
  --seed 6143 --threads 1 --device cpu
```

这一步固定音素识别器，只更新 13,621 个输出头参数。输出仍是 FLAME 表情和下颌量，并对偏移设定构造上的界限。产物 `recognizer.pt` 与 `expression.pt` 是一对，推理时必须一起使用；`calibration.json` 保存来源、预算、训练轨迹和模型哈希。三个阶段的朗读预算只计算一次。

## 从新视频得到音素概率

```bash
python -m lip3d.cli \
  --video work/query.mp4 \
  --spectre-checkpoint assets/spectre_model.tar \
  --landmarks assets/shape_predictor_68_face_landmarks.dat \
  --recognizer work/personal/recognizer.pt \
  --expression-checkpoint work/personal/expression.pt \
  --speed-ensemble --temperature 1.8 --beam 32 --top-n 8 \
  --llm-mode posterior \
  --precision bfloat16 --batch-size 16 --threads 4 --device cpu \
  --output work/query_result
```

`--speed-ensemble` 对同一组三维运动建立 1.0、0.9、1.1 三个语速视图，平均完整 CTC 音素序列概率。三个视图只需一次视频提取；不同时间轴的逐帧概率不混合。温度 1.8、束宽 32、八个候选均在最终测试前固定。

使用原方案 `work/baseline/adapted.pt` 时省略 `--expression-checkpoint` 和 `--speed-ensemble`。为保留概率解释，当前 `--lexicon` 与 `--speed-ensemble` 互斥。

| 输出 | 用途 |
|---|---|
| `motion.npz` | 三维参数、时间轴、检测状态与提取来源 |
| `posterior.npz` | 每个语速视图各自的 logits、log probabilities 和音素表 |
| `phonemes.json` | 候选序列、序列概率与保留概率质量 |
| `llm_request.json` | 匿名语言模型请求 |
| `run.json` | 状态、模型哈希、处理时间与视频信息 |

候选的条件概率仅在保留集合内归一化，不代表所有可能发音的总概率。省略 LLM 连接配置时，`request_exported` 表示请求导出完成，尚未产生文字。

已有三维数据可以用 `--motion FILE.npz` 代替视频与提取模型参数。个人三维输出头必须先应用到缓存，不能把原始 SPECTRE 缓存直接交给配对识别器。批量处理入口为：

```bash
python scripts/apply_expression.py --manifest work/query_manifest.jsonl \
  --spectre-checkpoint assets/spectre_model.tar \
  --expression-checkpoint work/personal/expression.pt \
  --split test --threads 1 --output work/personal_query_motion

python scripts/predict.py --manifest work/personal_query_motion/manifest.jsonl \
  --checkpoint work/personal/recognizer.pt --split test \
  --speed-ensemble --temperature 1.8 --beam 32 --top-n 8 \
  --output work/phonemes
```

`apply_expression.py` 需要查询缓存也包含 `--cache-encoder-features` 产物。查询清单不需要参考文字。流程处理完整恒定帧率片段，尚未实现摄像头流式接口；可变帧率视频需先按真实时间轴转换。

