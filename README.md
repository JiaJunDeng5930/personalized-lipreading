# 个性化唇读 · Personalized Lipreading

工程目标：通用基座经过新用户几分钟指定朗读的校准后，让完整视频到文字链条的错误率低于 **5%**。查询只使用画面；校准录音可用于对齐已知读材。普通语言模型负责恢复文字，本工程提供核心模型与命令行流程。

## 从视频识别普通话 IPA

给一位新人录下几分钟指定朗读，模型就可以用这些录像做个人校准。识别另一段录像时，两个视觉编码器从同一原片读取嘴部运动，输出整句 IPA 候选和概率。当前权重覆盖 398 个普通话音节，采用不标词汇声调的宽式 IPA。数据准备、校准、预测及概率复算的命令见[本地开发指南](docs/development.md#从视频直接预测普通话-ipa)。

在六位未见说话人的盲测中，每人先读约两分半钟指定材料，再识别各自另外 20 段录像。120 段查询均返回了首选 IPA。在同样的 14,391 个参考音素上，原模型错了 4,511 个（31.35%），合并三路视觉输入后错了 3,030 个（21.05%）。[盲测结果与逐人计数](docs/adr/0048-video-conditioned-ipa-syllable-history.md#frozen-evaluation-after-enrollment-from-raw-video)

揭盲后，在相同视频上复测了按校准读材中音节出现次数调整个人模型权重的方法。四位说话人改善，两位略有退步，合计少错 71 个，降至 **2,959 / 14,391（20.56%）**。要让这批录像的首选 IPA 错误率低于 10%，还需少错至少 1,520 个音素。[校准读材加权复测](docs/adr/0048-video-conditioned-ipa-syllable-history.md#personal-evidence-for-a-sparsely-observed-syllable)

此前，两位开发说话人使用历史保存的个人参数，在 40 段查询上得到 662 / 4,495（14.73%）。个人参数的拟合方法也影响识别。例如在开发说话人 158 的 20 段录像上，历史个人参数给出 347 / 2,315，重新拟合主编码器的个人参数后给出 405 / 2,315。[开发集实验](docs/adr/0048-video-conditioned-ipa-syllable-history.md#independent-mandarin-visual-encoder)

在 Apple M5 CPU 上，从一位新说话人的 16 段原始录像开始，两套个人参数都保存好耗时 7 分 44 秒。读材共 2 分 41 秒，计时从录像已经录好开始。完整运行的整机已用内存峰值为 16.33 GiB。[校准计时](docs/adr/0048-video-conditioned-ipa-syllable-history.md#independent-mandarin-visual-encoder)

## 历史中文三维运动基线

取得配套检查点和三维运动缓存后，可以运行中文 v0.10 的个人校准、查询和音素评分。项目的整体目标与验收方法见[个人唇读校准的工程方法](docs/lipreading_convergent_engineering_method.md)。

**v0.10 实现并实际比较了短时个人更新、跨音素共用的个人运动映射，以及预训练三维运动表示。** 基座训练先用一个源说话人的限时材料完成个人更新，再根据该人的不同句子更新基座。新人的校准材料为 16 段、177.64 秒，包含提示时间；查询为另外 20 段、2546 个 IPA 音素。查询预测不读取原文或音频。

**本轮仍未达到整链 5% 的目标。** 在配有实验资料的本地工作区，已训练权重位于 `checkpoints/ipa/v10/`，报告位于 `results/ipa/personal_v10/RESULTS.md`。

旧 CTC 权重继续保留完整概率，其含义见 [ADR 0035](docs/adr/0035-visual-evidence-and-language-priors.md)。本轮新增的音素位置边缘分布对完整 CTC 路径求和，避免把一个贪心 blank 误当成没有发音；它没有增加新的视觉信息，也没有消除原网络学到的语言先验。

此前中文测试见 `results/ipa/REPORT.md`，局部发音事件实验见 [ADR 0036](docs/adr/0036-local-phone-events-and-personal-update.md)。英文入口见[英文说明](docs/english-workflow.md)。旧中文声母／韵母权重不属于 IPA 模型。

## v0.10 的个人学习入口

| 工作 | 公开入口 | 使用方法与选择原因 |
|---|---|---|
| 准备 IPA、训练个人更新规则、校准与预测 | `scripts/learn_personal_sequence.py` | [个人序列学习](docs/personal-sequence.md) |
| 根据个人运动分布计算 IPA 候选 | `scripts/learn_shared_speaker_motion.py` | [共享运动映射](docs/adr/0038-shared-speaker-motion.md) |
| 同时使用 FLAME 系数和独立嘴部三维测量 | `scripts/learn_personal_mouth_fusion.py` | [嘴部观测比较](docs/adr/0041-personal-mouth-fusion.md) |
| 使用已训练的三维嘴部表示学习个人校准 | `scripts/learn_pretrained_local_motion.py` | [预训练表示比较](docs/adr/0042-pretrained-local-motion.md) |
| 从完整 CTC 概率导出不确定的音素位置 | `scripts/ctc_phone_marginals.py` | [保留发音歧义](docs/adr/0040-ctc-phone-position-marginals.md) |

`learn_personal_sequence.py prepare` 只需要三维运动与已知朗读，不需要音素时间戳。共享运动模型可以用校准录音提供的近似时序开始个人拟合；录音不进入查询。各入口使用同一 IPA 字母表。个人检查点适用于对应的实验说话人，新用户应从基座开始校准。

已有三维运动与校准录音时，下面的命令使用本轮完整序列损失最低的共享运动基座。`calibration_motion.jsonl` 包含已知朗读及运动文件，`query_motion.jsonl` 只需查询身份与运动文件。输入字段沿用[中文输入契约](docs/mandarin.md)。

```bash
python -m pip install -e '.[mandarin,articulatory,audio-phone-targets]'
python -m allosaurus.bin.download_model -m uni2005
python scripts/prepare_audio_phone_targets.py \
  --manifest calibration_motion.jsonl --audio-directory calibration_audio \
  --target-mode duration --output work/calibration_phones.pt
python scripts/learn_shared_speaker_motion.py adapt \
  --prepared-path work/calibration_phones.pt \
  --checkpoint checkpoints/ipa/v10/shared_motion/trajectory_history/base.pt \
  --output work/personal_motion.pt
python scripts/learn_shared_speaker_motion.py predict \
  --manifest query_motion.jsonl --checkpoint work/personal_motion.pt \
  --output work/motion_predictions
```

预测目录保留全部 IPA 候选概率；显示用的候选位置是近似时间汇总。语言后端还可使用同一入口的 `score-readings` 子命令，对自己提出的整句中文候选评分。当前权重的实际识别错误率仍很高，见上述实测结果。

## 中文入口

| 工作 | 公开入口 | 说明 |
|---|---|---|
| 标签、训练、个人校准、预测、发音评分 | `scripts/mandarin.py` | [输入输出契约](docs/mandarin.md) |
| 从已保存后验恢复完整匿名 IPA 证据 | `scripts/ipa_evidence.py export` | [完整 CTC 格](docs/mandarin.md#outputs) |
| 评分完整分布中的参考序列概率 | `scripts/score_ipa_evidence.py` | [概率评分与选模](docs/ipa-evidence-scoring.md) |
| 校准后新句目标、个人校准 | `scripts/phone_meta.py` | [基座与个人更新](docs/phone-meta.md) |
| 限时选择读材 | `scripts/select_mandarin_calibration.py` | [预算与选读](docs/mandarin-calibration.md) |
| 用录音和已知读材定位音节 | `scripts/align_mandarin.py` | 仅接受源训练／校准录制 |
| 原始视频经真实 FLAME 网格到发音 | `scripts/mandarin_mesh.py` | [网格迁移流程](docs/mandarin-mesh.md) |
| 受语音监督的几何重建对照 | `scripts/mandarin_spectre.py` | [SPECTRE 流程与实测](docs/mandarin-spectre.md) |
| 全卷积整句基座与个人学习 | `scripts/mandarin.py train --architecture temporal` | [拟合与泛化对照](docs/mandarin-temporal.md) |
| 局部源 IPA 监督 | 现有训练与校准入口组合 | [实际比较](docs/ipa-local-supervision.md) |
| 激活、权重归因和直接编辑 | `scripts/diagnose_weights.py` | [权重诊断](docs/weight-diagnostics.md) |
| 音系特征分解与单坐标编辑 | `scripts/phone_features.py` | [实验输出头](docs/articulatory-ipa.md) |
| 跨语言发音输出迁移 | `scripts/mandarin_phone_transfer.py` | [近似代码、歧义和上下文](docs/mandarin-phone-transfer.md) |
| 盲解码后的文字评分 | `scripts/evaluate_mandarin.py` | CER、固定分词 WER、缺失与失败 |
| 重建公开实验数据选择 | `scripts/prepare_chinese_lips.py` | 固定数据版本、说话人、种子与查询隔离 |

IPA 权重位于 `checkpoints/ipa/`，旧中文权重位于 `checkpoints/mandarin/`。检查点记录实际训练材料与个人校准材料；结果目录提供对应预测和评分。原始数据、下载依赖及上游大模型不在包内。

## 安装

实测环境为 Linux、Python 3.12、PyTorch 2.10 CPU，没有使用 GPU。最小中文 FLAME 路线使用 SMIRK 和 MediaPipe；使用网格先验时再安装 `mesh` 扩展。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[mandarin,smirk]'
python scripts/download_assets.py --output assets --groups mandarin-video
```

音系特征实验另安装 `.[articulatory]`；源／校准录音对齐另安装 `.[mandarin-alignment]` 并下载相应资产。`ctc-segmentation` 需要 C/C++ 编译器。对齐模型压缩包需解压，`--model-directory` 指向包含 `model.int8.onnx` 与 `bbpe.model` 的目录。外部权重地址和校验值在 [assets.lock.json](assets.lock.json)。

## v0.9 局部发音事件模型

先按下文从视频提取三维运动。校准清单提供已知读稿 `text`、`features`、`duration_seconds`、`id` 和 `speaker`；录音目录中的 WAV 与 `id` 同名。个人材料仍限制在三分钟内。安装训练侧音频教师后，准备音素区间、拟合个人读出并更新局部编码器：

```bash
python -m pip install -e '.[mandarin,audio-phone-targets]'
python -m allosaurus.bin.download_model -m uni2005
python scripts/prepare_audio_phone_targets.py \
  --manifest work/calibration_motion/manifest.jsonl \
  --audio-directory calibration_audio --target-mode duration \
  --output work/calibration_phones.pt
python scripts/learn_local_events.py adapt \
  --prepared work/calibration_phones.pt \
  --checkpoint checkpoints/ipa/v09/local_events/checkpoint.pt \
  --output work/personal_events.pt
python scripts/learn_local_events.py refine \
  --prepared work/calibration_phones.pt --checkpoint work/personal_events.pt \
  --output work/personal_events_refined.pt --epochs 20
python scripts/learn_local_events.py predict \
  --manifest work/query_motion/manifest.jsonl \
  --checkpoint work/personal_events_refined.pt --output work/event_prediction
```

`predictions.jsonl` 中每个事件的六项摘要保留原始概率，不重新归一；相应 NPZ 的 `probabilities` 保存全部 42 类。推理无需录音、读稿或音素数量。局部编码器使用 16 个原始运动帧，事件积分随后按预测的发音速率形成可变长区间。以上模型是实际失败结果也一并交付的研究版本，不是已达到听写准确率的产品。

## 历史基线的校准与预测

自己的校准清单包含 `id`、`speaker`、`split=calibration`、`video`、已知 `text` 和实际 `duration_seconds`。全体录制加每条一秒提示开销应不超过 180 秒。查询清单包含录制身份与视频。可为 `extract` 加上 `--device auto`，使用本机可用的 CUDA 或 Metal 执行 SMIRK 编码。分别提取两组录制的 FLAME 运动：

```bash
python scripts/smirk_geometry.py --threads 1 extract \
  --manifest calibration_videos.jsonl \
  --checkpoint assets/SMIRK_em1.pt --landmarks assets/face_landmarker.task \
  --output work/calibration_motion

python scripts/phone_meta.py --threads 1 adapt \
  --manifest work/calibration_motion/manifest.jsonl \
  --initialize checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output work/personal --steps 32 --budget-seconds 180

python scripts/smirk_geometry.py --threads 1 extract \
  --manifest query_videos.jsonl \
  --checkpoint assets/SMIRK_em1.pt --landmarks assets/face_landmarker.task \
  --output work/query_motion

python scripts/mandarin.py --threads 1 predict \
  --manifest work/query_motion/manifest.jsonl \
  --checkpoint work/personal/checkpoint.pt --output work/prediction \
  --beam 8 --top-n 3
```

这组命令重现实测选中的 IPA 配方。学习率、批大小、种子与更新范围由基座检查点提供。名称中含 `personal` 的已交付权重仅适用于其记录的实验说话人，不应作为另一人的通用初始化。读材计时包含完整录制和提示开销，不会切窗后少计成本；梯度更新耗时与视频重建延迟分别报告。

v0.8 的 IPA 证据包含全部帧、全部 IPA 候选和 blank 的 CTC 格。`--top-n` 仅控制整句摘要数量，不裁剪完整格。不能仅截取三条整句送给下游，再把候选内部归一化当成整个分布。现有权重输出明确标为模型后验；它尚未通过“排除语言先验”的对照验收。历史预测可使用 `scripts/ipa_evidence.py export` 从原始 NPZ 无损导出，具体命令见输入输出契约。

将 `work/prediction/blind_payloads/` 中的匿名 IPA 证据交给未获得原文的普通中文语言模型，固定每条的一个首选 `{ "id": "匿名ID", "text": "转写" }`，再由持有参考的评价方评分：

```bash
python scripts/evaluate_mandarin.py \
  --manifest private_query_references.jsonl \
  --predictions blind_responses.jsonl \
  --id-map work/prediction/private_id_map.json \
  --output work/text_metrics.json
```

评分保留所有预定查询，缺失回答计删除。`target_passed` 是严格小于 5% 的 CER 门限，WER 单独报告；`text_thresholds_passed` 同时检查两者。这些是文字评分条件，实验协议另行证明回答来自真实查询视频。正确 IPA 到汉字的盲读成绩单独记录，不算视频模型成绩。

## 测量范围

v0.7 使用 [Chinese-LiPS 作者数据](https://huggingface.co/datasets/BAAI/Chinese-LiPS)及已验证的真实 SMIRK FLAME 缓存。其 IPA 基座使用八名源说话人，开发与最终说话人分开，校准句与查询分开。测试了 60／180／300 秒预算，最终选择 180 秒，均包含每段一秒提示开销。部分最终录制曾属于旧版校准候选池，但未进入该轮 IPA 基座或对应个人支持集，且未从旧目标人权重初始化。选择已有录像属于离线模拟；用户重新朗读时需要记录实际总时长。

主要模型输出固定 42 个宽式 IPA 段与空白的概率，不带声调，保留不确定性供语言解码。词组读音转为 IPA 后构成训练标签；字典转写是标签约定，不是细窄声学实测标注。当前普通话库存也不等于已经训练出覆盖所有语言的模型。数字与外语须写成实际准备读出的汉语。查询推理不读取原文、音频或参考边界。

数据、外部模型及其派生产物保留原来源的使用条件，源码 MIT 许可不重新许可这些资产。架构选择的原因记录在 `docs/adr/`，实验和错误率证据保存在发布包结果目录。
