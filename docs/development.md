# 本地开发

项目研究的是短时个人校准。用户按提示朗读几分钟，模型用这些视频和已知读材适应个人动作，部分方法用校准录音辅助对齐。查询只读取画面，三维面部运动模型给出带不确定性的 IPA 候选，语言模型结合上下文恢复文字。目标是新用户在未读过的句子上达到低于 5% 的整链错误率，中文按字计算，英文按词计算。

中文 v0.10 用同一位开发说话人的 16 段材料做约三分钟校准，在另外 20 段材料上评估音素。其中五段进入文字盲读，字错误率约 95%–99%。共享运动模型提高了正确音素序列的概率，距离可用的文字转写仍有明显差距。英文的独立实验见 [英文流程](english-workflow.md)。当前缓存来自已有的朗读录像，真正静默发音和从摄像头到文字的设备端体验仍需单独验证。

## 安装开发环境

以下命令都从项目根目录运行。Apple Silicon 使用 Python 3.12，安装音素对齐依赖时需要本机的 C 编译工具。已有 `.venv` 时可直接激活。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
```

Linux x86_64 的 CPU 环境使用 [requirements-cpu.txt](../requirements-cpu.txt)。安装该清单后，运行 `python -m pip install -e '.[test,mandarin,articulatory,audio-phone-targets]'`。

## 从视频直接预测普通话 IPA

这套模型按音节读取视频，输出普通话宽式 IPA 音素序列。每个候选附带整条序列的概率。校准使用指定朗读的视频和已知读材，查询清单只提供视频观测。模型和评分方法见 [ADR 0048](adr/0048-video-conditioned-ipa-syllable-history.md)。

下面的例子使用本项目归档的 ViSpeR 基座与源适配参数。`known`、`query` 分别指向 `duration_ipa.py capture` 生成的两份 `manifest.jsonl`。两批录像来自同一位新说话人，使用相同的采集前端，录制 ID 互不重叠。

```bash
backbone=work/visual-reference/assets/visper_vsr_base.pth
stem=work/ipa-goal/speaker-held-out/visper-warm/raw-development/public-stem.pt
out=work/personal-ipa

python scripts/duration_ipa.py component-import --backbone "$backbone" \
  --adapter work/visual-reference/tail-source-expanded-joint/adapter.pt \
  --tokens work/visual-reference/assets/visper/spm/unigram/unigram_units.txt \
  --stem "$stem" --output "$out/source.pt"
python scripts/duration_ipa.py component-adapt --backbone "$backbone" \
  --model "$out/source.pt" --manifest "$known" --output "$out/personal.pt"
python scripts/duration_ipa.py component-predict --backbone "$backbone" \
  --model "$out/source.pt" --personal "$out/personal.pt" \
  --manifest "$query" --output "$out/query"
```

`query/predictions.jsonl` 中 `candidates` 的第一项是模型首选。锁定预测后，可用 `scripts/evaluate_ipa.py` 对完整查询清单评分。要查询另一条发音的概率，把该录像输出的 `posterior` 路径交给 `component-score`，并通过 `--units` 按音素逐项传入，例如 `--units n i`。

保留原始视频时，也可以把同一张嘴的两种画面合起来识别。`capture-smoothed` 按每秒 25 帧选择真实视频帧，用相邻帧的嘴部标志点稳定裁剪位置。它需要 `extract` 依赖中的 dlib 和 68 点标志模型。`raw_query` 指向包含 `id`、`speaker`、`video` 的原始查询清单。

```bash
python scripts/duration_ipa.py capture-smoothed --manifest "$raw_query" \
  --landmarks work/visual-reference/assets/landmarks.dat --stem "$stem" \
  --batch-size 8 --output "$out/smoothed"
python scripts/duration_ipa.py component-predict --backbone "$backbone" \
  --model "$out/source.pt" --personal "$out/personal.pt" --manifest "$query" \
  --alternate-manifest "$out/smoothed/manifest.jsonl" --output "$out/paired"
```

还可以让独立训练的 CNVSRC 视觉模型读取同一段录像。导入时把它的输出映射到主模型的 IPA 音节表，同时生成它自己的嘴部图像前端。下面的 `cnvsrc_weights` 指向发布的 `model_avg_cncvs_2_3_cnvsrc.pth`，`cnvsrc_tokens` 指向对应的 `VSR/datamodule/char_units.txt`。`raw_known` 中的录像带有已知朗读内容。查询清单只需录像，两个视觉编码器会核对原片摘要。[CNVSRC 基线与词表](https://github.com/liu12366262626/CNVSRC2025) 和[发布的视觉权重](https://huggingface.co/ReflectionL/CNVSRC2025Baseline)。

```bash
independent="$out/cnvsrc"
python scripts/download_assets.py --groups cnvsrc --output "$out/assets"
cnvsrc_weights="$out/assets/cnvsrc/model_avg_cncvs_2_3_cnvsrc.pth"
cnvsrc_tokens="$out/assets/cnvsrc/char_units.txt"
python scripts/duration_ipa.py cnvsrc-import --weights "$cnvsrc_weights" --tokens "$cnvsrc_tokens" \
  --inventory "$out/source.pt" --stem "$stem" --output "$independent"
encode_cnvsrc() {
  python scripts/duration_ipa.py capture-smoothed --manifest "$2" \
    --landmarks work/visual-reference/assets/landmarks.dat --stem "$independent/stem.pt" \
    --output "$independent/$1-camera"
  python scripts/duration_ipa.py cnvsrc-encode --model "$independent/readout.pt" \
    --manifest "$independent/$1-camera/manifest.jsonl" --output "$independent/$1"
}
encode_cnvsrc known "$raw_known"
encode_cnvsrc query "$raw_query"
python scripts/duration_ipa.py cnvsrc-adapt --model "$independent/readout.pt" \
  --manifest "$independent/known/manifest.jsonl" --output "$independent/personal.pt"
python scripts/duration_ipa.py component-predict --backbone "$backbone" \
  --model "$out/source.pt" --personal "$out/personal.pt" --manifest "$query" \
  --alternate-manifest "$out/smoothed/manifest.jsonl" --cnvsrc-model "$independent/readout.pt" \
  --cnvsrc-personal "$independent/personal.pt" --cnvsrc-manifest "$independent/query/manifest.jsonl" \
  --output "$out/three-views"
```

用 `component-score` 对保存的三路观测重新计算任意 IPA 序列的概率时，传入相同的 `--cnvsrc-model` 和 `--cnvsrc-personal`，再指定 `--posterior` 和 `--units`。

要让识别器利用新人在校准时实际读过的音节，在上述三路预测命令中加入 `--calibration-readings "$known"`，并把结果写入 `--output "$out/three-views-calibrated"`。这里使用拟合这位说话人时的同一份已知读材。读得越多的音节，个人模型在预测该音节时占的权重越高。每段查询保存的后验包含这些计数，之后仍可用同一条 `component-score` 命令复算概率。

## 复跑中文 v0.10 基线

这一流程使用项目目录中已有的训练状态、三维运动和权重。基座用指定朗读的已对齐音素目标做个人适配。查询清单只提供样本身份和运动文件等元数据，参考文字只在评分时读取。

```bash
source .venv/bin/activate
baseline=checkpoints/ipa/v10/shared_motion/trajectory_history
state=training_state_v09
run=work/v10-baseline
mkdir -p "$run"

python scripts/learn_shared_speaker_motion.py adapt \
  --prepared-path "$state/audio_teacher/calibration_duration.pt" \
  --checkpoint "$baseline/base.pt" \
  --output "$run/personal.pt"

python scripts/learn_shared_speaker_motion.py predict \
  --manifest "$state/query_available.jsonl" \
  --checkpoint "$run/personal.pt" \
  --output "$run/predictions"

python scripts/learn_shared_speaker_motion.py evaluate \
  --prediction-directory "$run/predictions" \
  --references results/ipa/protocol/development/175/references.jsonl \
  --manifest "$state/query_available.jsonl" \
  --checkpoint "$run/personal.pt" \
  --output "$run/phone_metrics.json"
```

`predictions/` 内的 NPZ 保存音素概率。上面的评分以音素为单位。文字识别需要把匿名的音素证据交给未接触原文的语言模型，再按 [中文评估流程](mandarin.md) 评分。本地 v0.10 报告 `results/ipa/personal_v10/RESULTS.md` 记录了原有的音素和文字结果及续训命令。

运行现有测试使用 `python -m pytest -q`。测试中需要外部录像或预训练模型的部分会按 [测试说明](../tests/README.md) 跳过，提供对应资料后可启用。

## 源码和实验资料

- `src/lip3d/` 是实现，`scripts/` 提供训练、校准、预测与评分入口，`docs/adr/` 记录设计选择。
- 本地研究工作区从 `work/experiments/README.md` 进入。每项实验在索引中记录假设、配对基线、运行命令与证据位置。实验脚本、清单、预测、检查点和报告保存在本地。历史发布资料沿用 `results/`、`reports/`、`checkpoints/` 和 `training_state_v09/` 的相对路径。
- 从原视频重建运动需要另行取得数据和上游模型。中文见 [SMIRK 提取步骤](../README.md#历史基线的校准与预测) 和 [输入契约](mandarin.md)，英文见 [英文流程](english-workflow.md)。[资产清单](../assets.lock.json) 记录可按校验值取得的依赖。第三方资产和派生数据按各自来源的许可使用。

[后续工程方法](lipreading_convergent_engineering_method.md) 描述了怎样先在同样的纯视觉查询条件下验证参考系统，再检验短时校准能否达到它的表现。参考系统和主动选句方案仍待验证。
