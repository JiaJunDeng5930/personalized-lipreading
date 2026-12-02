# Evaluate known timing during personal IPA calibration

Known-text audio alignment can be tested at personal adaptation time using the
existing training interface. A calibration row must have the same recording's
`audio`, known `text`, identified 3D `features`, and its measured duration.

```bash
python scripts/align_mandarin.py \
  --manifest calibration.jsonl --model-directory assets/zh-alignment \
  --output runs/calibration-aligned

python scripts/mandarin.py --threads 1 train \
  --manifest runs/calibration-aligned/manifest.jsonl --unit ipa \
  --base checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output runs/personal-local --budget-seconds 180 \
  --steps 32 --batch-size 4 --lr 0.001 --seed 7802 --span-weight 1

python scripts/mandarin.py --threads 1 predict \
  --manifest query-motion.jsonl --checkpoint runs/personal-local/checkpoint.pt \
  --output runs/prediction --beam 8 --top-n 3
```

Use `--span-weight 0` for the whole-sentence control. The interval text is
converted to IPA segments using the same whole-phrase pronunciation as the
recording; no syllable class replaces the IPA alphabet. Full recording duration
and prompt overhead remain charged even though additional losses use intervals.
The query command consumes only identified motion and recording IDs.

The delivered comparison did not improve the selected personal calibration
recipe, so no new meta-learning inner-loss option was added. The measured source
local-supervision benefit remains separate. The two diagnostic personal weights,
control references and full provenance are in
[`checkpoints/ipa/calibration_timing`](../checkpoints/ipa/calibration_timing/README.md).

## Measure initials and finals in a known reading

For the 10 ms Mandarin phone classifier, place the frame-classification ONNX
file in `assets/zh-phones/chinese-phones.onnx` and its 210-label pinyin vocabulary
in `assets/zh-phones/pinyin.json`. The released model and conversion identify
the weights used in this experiment.
[Original model](https://huggingface.co/charsiu/zh_w2v2_tiny_fc_10ms) ·
[ONNX conversion](https://huggingface.co/mnaoizyyy/charsiu-js-models) ·
[Mandarin vocabulary](https://huggingface.co/charsiu/tokenizer_zh_pinyin)

```bash
python scripts/align_mandarin.py \
  --acoustic-model charsiu --model-directory assets/zh-phones \
  --manifest calibration.jsonl --output runs/known-phone-timing
```

The classifier measures the recorded audio. The aligner sums probabilities
over tones for each sound, follows the prescribed order of sounds, and allows
pauses between syllables. Each `syllable_spans` entry contains the individual
phone intervals and their mean acoustic probabilities. Times are seconds from
the start of the audio. Source training can use these measurements to select
mouth frames from the synchronized video.

On four source recordings from four speakers, the command located 123
syllables. Their centers were a median 112.5 ms later than the existing
character-based alignment on those same recordings. This measures a difference
in training labels. The video-to-IPA evaluation scores complete query
recordings separately.
