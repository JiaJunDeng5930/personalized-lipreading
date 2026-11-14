# 视频 → 三维运动 → 音素概率 → 文字

目标：通用基座经过新用户**几分钟指定朗读**的校准后，完整视频到文字链条达到 **WER < 5%**。识别时只读取画面；校准录音只用于对齐已知朗读文字。最后由普通语言模型恢复文字。本工程只实现核心模型和命令行工作流。

## 最终验收：20.50% WER，未达到 5%

同一组 **200 条新说话人查询、1,200 个参考词**，全部回答先固定再评分：

| 方案 | S9（600 词） | S10（600 词） | 合计 |
|---|---:|---:|---:|
| 上一版选中方案 | 130 错 / 21.67% | 156 错 / 26.00% | 286 错 / 23.83% |
| 原个人几何 + THUNDER | 118 错 / 19.67% | 138 错 / 23.00% | 256 错 / 21.33% |
| 预先选定的三路三维组合 | 108 错 / 18.00% | 138 错 / 23.00% | **246 错 / 20.50%** |

相同查询上减少 40 个词错误，绝对下降 3.33 个百分点、相对下降 13.99%。两个说话人都改善，但这仍未达到工程目标。三种条件均无缺失或失败；完整原始回答、后验、独立计数和逐句结果随包提供。

## v0.5 的实质变化

这一版将自然视频上预训练的三维语音表征接入原工程。实际路径为 SPECTRE 面部重建 → FLAME 网格顶点 → 三维语音编码器 → 可快速个人校准的音素读出模型。源说话人上的音素映射先学习好，个人的几分钟材料再用于适应。查询侧没有图像识别隐藏特征或声音旁路。

按各公开流程的默认解码，开发集上上一版选中方案的音素错误为 **438/2,738 = 16.00% PER**；新的三维基座加源说话人预训练降至 **384/2,738 = 14.02%**；与原个人几何分支的完整序列概率等权组合后，降至 **325/2,738 = 11.87%**；再加入声音—网格共同表征这一互补分支，选中方案达到 **313/2,738 = 11.43%**。单独网格读出默认贪心解码；使用相同束宽 64 时，THUNDER 单模型为 374 错，三路组合仍为 313 错。这些是开发集诊断，不是完整文字链条的验收结果。

配套实验资料的 `results/RESULTS.md` 记录最终结果、冻结协议、实际盲读回答、逐句预测和失败路线。`results/historical_v0_4/` 保存另一组 S7/S8 查询的历史结果。

## 安装和外部资产

实测环境：Linux x86_64、Python 3.12、PyTorch 2.10 CPU。没有使用 GPU。需要 FFmpeg；编译 dlib 需要 CMake 和 C++ 编译器。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
python -m pip install -e '.[alignment,mesh,mesh-prepare]'
python scripts/download_assets.py --output assets --groups video alignment mesh
bzip2 -dc assets/landmarks.dat.bz2 > assets/shape_predictor_68_face_landmarks.dat
```

下载版本与 SHA-256 在 [assets.lock.json](../assets.lock.json)。源码包包含本项目实际训练的小型基座和个人权重，**不包含**下载依赖、原始数据、SPECTRE、FLAME、THUNDER、感知网格编码器或 LLM 权重。上游代码和模型有各自的许可。

THUNDER 与 FLAME 的准备命令、精确上游提交以及安全转换入口见 [三维语音基座用法](../docs/mesh-speech.md)。转换产物为只包含张量的运行时资产；旧格式转换入口只接受已记录哈希的已测文件。声音—网格共同表征使用 `scripts/perceptual_mesh_prepare.py`，下载与准备方法见 [共同表征用法](../docs/perceptual-mesh.md)。它使用相同 FLAME 资产，选择原因在 ADR 0021，实测结果随实验记录交付。

## 为新用户进行几分钟校准

### 1. 指定朗读与三维提取

候选清单的每条记录包含实际用户、朗读文字和计划保存路径，例如：

```json
{"id":"user/prompt001","speaker":"user","split":"calibration","text":"place green at a zero now","duration_seconds":3.0,"video":"work/recordings/prompt001.mp4","features":"work/motion/prompt001.npz"}
```

```bash
python scripts/select_calibration.py --manifest work/candidates.jsonl \
  --output work/reading --budget-seconds 300 --prompt-overhead-seconds 1 --profile grid

python scripts/extract_motion.py --manifest work/reading/manifest.jsonl \
  --checkpoint assets/spectre_model.tar \
  --landmarks assets/shape_predictor_68_face_landmarks.dat \
  --cache-encoder-features --precision bfloat16 --batch-size 16 \
  --threads 4 --device cpu --status work/extraction.jsonl

python scripts/align_calibration.py --manifest work/reading/manifest.jsonl \
  --model-directory assets/wav2vec2-base-960h --profile grid --threads 1 \
  --output work/aligned
```

按 `reading.txt` 录制后再提取和对齐。校准分区中的音频用于给**已知文字**定位词段；识别查询不需要音频。默认精度为 `float32`；示例 `bfloat16` 是已测 CPU 的速度取舍，需要对应硬件支持。

本轮比较维持每人 75 段约三秒录像，加每段一秒提示间隔，预算不超过 300 秒。最终实验的校准词段监督使用 GRID 官方标注边界；查询不提供词边界。公开音频对齐入口已另行验收，但自动对齐误差没有纳入这轮最终数字。这个数是实验约定，并非用户必须恰好读五分钟的产品要求；真人完成整套朗读的总耗时尚未测量。模型训练计算时间另计。所有随包识别权重基于英语 GRID 发音表，尚未完成中文、自然会话和无声口型验收。

### 2. 使用已经训练好的三维基座适应个人

先按三维基座用法准备 `prepared/mesh_backbone.pt`、`prepared/flame_geometry.pt` 和上游源码目录。

```bash
python scripts/mesh_speech.py extract \
  --manifest work/aligned/manifest.jsonl --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output work/mesh_calibration

python scripts/mesh_speech.py adapt \
  --manifest work/mesh_calibration/manifest.jsonl \
  --initialize-readout checkpoints/mesh_speech_tfhp_source.pt \
  --steps 2400 --learning-rate 0.001 --batch-size 16 \
  --budget-seconds 300 --prompt-seconds 1 --output work/mesh_personal
```

`checkpoint.pt` 是该用户的个人音素模型。源基座已随包提供，不需要为每个用户重新学习全体说话人。个人归一化与优化只读取 `calibration` 分区，按实际时间轴核算预算，词段辅助样本复用同一份录制。`training.json` 保留来源、预算、更新轨迹和权重哈希。

更紧凑的个人几何分支按照 [个人几何校准用法](../docs/personal-geometry.md) 训练；它复用完全相同的录制，得到 `recognizer.pt` 和配对的 `expression.pt`。三条分支都复用同一批材料，不要求用户再读一套内容。

第三条共同表征分支使用相同 `mesh_speech.py extract/adapt`，将 `--thunder-source` 改为 `--perceptual-source upstream/perceptual`，编码器改为 `prepared/perceptual/mesh_encoder.pt`，初始化读出使用 `checkpoints/mesh_speech_perceptual_source.pt`。输出个人模型记为 `work/perceptual_personal/checkpoint.pt`。

## 从新视频得到音素

单独使用三维语音基座的完整视频入口：

```bash
python scripts/mesh_speech_video.py --video work/query.mp4 \
  --spectre-checkpoint assets/spectre_model.tar \
  --landmarks assets/shape_predictor_68_face_landmarks.dat \
  --thunder-source upstream/thunder --backbone prepared/mesh_backbone.pt \
  --geometry prepared/flame_geometry.pt --checkpoint work/mesh_personal/checkpoint.pt \
  --output work/query_result
```

输出真实三维运动、网格表征、音素候选、完整后验矩阵、匿名 LLM 请求和来源账本。未调用语言模型时状态是请求已导出，不会把它记作文字识别成功。

### 三个三维识别分支组合

批量查询清单只需要 `id`、`split`、`video` 和 `features`。先提取一次带空间编码缓存的原始 SPECTRE 运动；三支都复用它。两个大基座按原运动还原网格，紧凑分支应用个人表情输出头。

```bash
python scripts/mesh_speech.py extract --manifest work/query_motion.jsonl \
  --thunder-source upstream/thunder --backbone prepared/mesh_backbone.pt \
  --geometry prepared/flame_geometry.pt --output work/mesh_query
python scripts/mesh_speech.py predict --manifest work/mesh_query/manifest.jsonl \
  --checkpoint work/mesh_personal/checkpoint.pt --split test \
  --temperature 1.8 --beam 64 --top-n 8 --output work/mesh_predictions

python scripts/apply_expression.py --manifest work/query_motion.jsonl \
  --spectre-checkpoint assets/spectre_model.tar \
  --expression-checkpoint work/personal/expression.pt --split test --threads 1 \
  --output work/personal_query_motion
python scripts/predict.py --manifest work/personal_query_motion/manifest.jsonl \
  --checkpoint work/personal/recognizer.pt --split test \
  --temperature 1.8 --beam 64 --top-n 8 --output work/geometry_predictions

python scripts/mesh_speech.py extract --manifest work/query_motion.jsonl \
  --perceptual-source upstream/perceptual \
  --backbone prepared/perceptual/mesh_encoder.pt \
  --geometry prepared/flame_geometry.pt --output work/perceptual_query
python scripts/mesh_speech.py predict --manifest work/perceptual_query/manifest.jsonl \
  --checkpoint work/perceptual_personal/checkpoint.pt --split test \
  --temperature 1.8 --beam 64 --top-n 8 --output work/perceptual_predictions

python scripts/mix_native_posteriors.py \
  --sources work/geometry_predictions work/mesh_predictions work/perceptual_predictions \
  --beam 64 --top-n 8 --output work/combined
```

这里平均的是**完整 CTC 序列概率**。这些模型的帧率与对齐不同，不对逐帧概率强行平均。若输入目录来自旧的三语速输出，只取原速分量，使每个模型获得相同权重；因此不用为组合额外计算另外两个语速。组合保留后验、模型来源哈希、发音策略和匿名查询映射，原有 LLM 导入接口直接可用。

当前处理完整视频片段；尚未实现持续摄像头流式推理。冷启动耗时和单段编码耗时不等于持续实时性能。

## 普通语言模型与评分

```bash
python scripts/llm_decode.py --posterior-dir work/combined \
  --mode posterior --output work/llm_requests

python scripts/llm_decode.py --posterior-dir work/combined \
  --responses work/responses.jsonl --policy llm --output work/text
```

也可连接已有的 chat-completions 或 Ollama 服务。`--policy llm` 取语言模型第一答案，`phonetic` 则按完整音素序列概率重排候选；正式评估在评分前固定策略。`private_id_map.json` 不传给读者。

本轮盲读使用普通子代理，输入只有重新匿名的音素候选、条件概率和保留质量。读者不见原文、视频、音轨、文件名或词边界，先保存全部回答和 SHA-256，再关联参考计分。读者实际输入保存在 `results/blind_readers/`；它们不包含完整逐帧矩阵，不能将另行生成的 posterior 请求声称为实际见过的输入。

正式重新评分：

```bash
python scripts/evaluate.py --manifest results/final/evaluation_manifest.jsonl \
  --predictions results/final/selected_text.jsonl \
  --compare results/final/baseline_text.jsonl --split test --profile grid \
  --output work/replayed_final_metrics.json
```

空分区会明确失败。失败、弃答和缺失按空结果进入完整分母。PER 只用于模型开发；目标始终是整链 WER，而不是软件测试数量、校准集拟合率或词表限制下的分数。

## 权重、复现与验收

| 交付内容 | 用途 |
|---|---|
| `checkpoints/mesh_speech_tfhp_source.pt` | 新用户三维语音读出的通用初始化 |
| `checkpoints/mesh_speech_perceptual_source.pt` | 共同表征分支的新用户初始化 |
| `checkpoints/mesh_speech_tfhp_s2.pt`、`mesh_speech_tfhp_s4.pt` | 开发说话人的实际个人模型 |
| `checkpoints/phoneme_adaptable_base.pt` | 紧凑个人几何分支的初始化 |
| 同目录的个人识别器与配对表情头 | 已测开发、历史和最终说话人的可复算模型 |
| `results/experiments/` | 已完成路线的结果、训练模型和未合入主运行时的源码补丁 |
| `results/reproduction/` | 本轮执行与独立重新计数脚本；原始路径保留作来源记录 |
| `results/final/`、`results/blind_readers/` | 冻结的最终查询、回答和可重新计分结果 |

源预训练使用 S1、S3、S11–S16；开发人是 S2/S4；本轮最终人是 S9/S10。视频压缩包文件名与规范说话人标签有错位：例如本次 `s11.zip` 对应 S10。以录像 ID 和官方标注的完整集合匹配为依据，实际映射、下载哈希及预检记录已保留。

```bash
python -m pytest -q
```

永久测试通过公开入口执行。真实视频、训练与上游资产用例按 [tests/README.md](../tests/README.md) 配置；缺资产会明确跳过。实际执行日志随结果交付，测试通过不代表低于 5% 的识别目标达到。

```bash
python scripts/build_release.py --project . \
  --output dist/video_3d_phoneme_llm_source.zip --evidence /path/to/curated_results
```

发布仅收录 Git 跟踪源码、项目训练权重和显式选择的证据。所有内容写入 `SOURCE_SHA256.json`，再从 ZIP 回读逐项验证。历史记录与当前最终结果分开保存。
