# Obtain word boundaries from a calibration reading

The calibration video must contain the user's audible reading of the supplied
text. FFmpeg and ffprobe must be on `PATH`. This optional step produces word
boundaries for `adapt_speaker.py --word-aux`; normal recognition still uses only
three-dimensional motion.

Install the optional packages and obtain the fixed acoustic model:

```bash
pip install -e '.[alignment]'
python scripts/download_assets.py --output assets --groups alignment
python scripts/align_calibration.py \
  --manifest work/reading/manifest.jsonl \
  --model-directory assets/wav2vec2-base-960h \
  --profile grid --threads 1 --output work/aligned
```

For ordinary English sentences, use `--profile english`; `grid` interprets an
isolated letter as its letter name. Input rows need `split=calibration`, `video`
and `text`, along with the other fields used by subsequent adaptation. Existing
`word_spans` are replaced. The command reads no query or test recording and
preserves the original text and other row fields.

The output `manifest.jsonl` can be passed directly to `adapt_speaker.py`.
`alignment.json` records acoustic model hashes, processed calibration IDs,
recording hashes and elapsed times. Each interval contains its original word and
an `alignment_log_score`. The score reports how well the supplied text aligns;
it is not an independently calibrated probability that the user read correctly.

No intervals are returned if an input recording fails. For silent calibration,
omit this step and train with sentence transcripts without `--word-aux`.

Run the real-audio acceptance tests with the downloaded data and model:

```bash
LIP3D_ALIGNMENT_MODEL="$PWD/assets/wav2vec2-base-960h" \
LIP3D_GRID_DATA="$PWD/data" \
pytest tests/test_alignment_cli.py -q
```
