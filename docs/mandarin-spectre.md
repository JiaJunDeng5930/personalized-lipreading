# Mandarin transfer through speech-aware SPECTRE motion

This experimental route uses the original speech-aware SPECTRE reconstruction,
the existing frozen TFHP mesh prior and the shared Mandarin pronunciation-transfer
head. The implementation retains real FLAME expression and jaw coefficients;
the query recognizer receives no audio, transcript or phoneme timings.

Use the [Mandarin input contract](mandarin.md) and the
[pronunciation transfer instructions](mandarin-phone-transfer.md) for recording
budgets, approximate English transfer codes and spelling ambiguities. These
research weights are not a completed five-percent-error recognizer.

## Assets and reconstruction

Prepare the frozen TFHP and FLAME assets using [mesh-speech.md](mesh-speech.md).
Their identities must match `checkpoints/mesh_speech_tfhp_source.pt`. Download the
original SPECTRE and dlib landmark weights through the existing hash-checked asset
command:

```bash
python scripts/download_assets.py --groups video --output assets/spectre
python -c "import bz2,pathlib; p=pathlib.Path('assets/spectre'); (p/'landmarks.dat').write_bytes(bz2.decompress((p/'landmarks.dat.bz2').read_bytes()))"
```

The extractor uses the existing optional `dlib` API. The evaluated Linux
CPython 3.12 environment used the public `dlib-bin==20.0.0` wheel to avoid a local
C++ build. Install it instead of the source-built `extract` extra when that wheel
matches the deployment environment. Downloaded models and dependencies remain
external to the source release.

A motion manifest retains each genuine recording ID and video path and assigns
`features` to the destination SPECTRE NPZ. Retain the calibration text only in the
calibration partition. Give queries video observations alone. Reconstruct and
encode each partition with the existing commands:

```bash
python scripts/extract_motion.py \
  --manifest calibration_motion.jsonl \
  --checkpoint assets/spectre/spectre_model.tar \
  --landmarks assets/spectre/landmarks.dat \
  --status work/spectre-calibration-status.jsonl \
  --device cpu --threads 2 --batch-size 16 --precision float32

python scripts/mesh_speech.py extract \
  --manifest calibration_motion.jsonl --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output work/spectre-calibration
```

Apply these commands to the query partition with separate output paths. The mesh
manifest binds each output to the SHA-256 of its actual originating motion. Both
the SPECTRE identity and the frozen mesh identity participate in model checks.
Do not replace metadata to reuse a checkpoint trained with another reconstruction.

## Personal calibration and cached prediction

```bash
python scripts/mandarin_phone_transfer.py --threads 1 initialize \
  --english-checkpoint checkpoints/mesh_speech_tfhp_source.pt \
  --manifest work/spectre-calibration/manifest.jsonl \
  --output work/spectre-normalized \
  --budget-seconds 300 --prompt-overhead-seconds 1

python scripts/mandarin.py --threads 1 train \
  --manifest work/spectre-calibration/manifest.jsonl \
  --base work/spectre-normalized/checkpoint.pt \
  --output work/spectre-personal --unit arpabet_transfer_v1 \
  --steps 200 --batch-size 8 --lr 0.0003 --seed 6143 \
  --budget-seconds 300 --prompt-overhead-seconds 1

python scripts/mandarin.py --threads 1 predict \
  --manifest work/spectre-query/manifest.jsonl \
  --checkpoint work/spectre-personal/checkpoint.pt \
  --output work/spectre-predictions --beam 64 --top-n 8
```

The normalized initializer consumes the full personal reading to estimate mean
and scale despite performing zero gradient updates. It is not a zero-shot
condition. Its subsequent adaptation retains the same recording IDs and budget.

## Recognize a recording directly

```bash
python scripts/mandarin_spectre.py --threads 1 \
  --video recording.mp4 --sample-id recording \
  --checkpoint checkpoints/mandarin/spectre_transfer/personal175_299s_step200.pt \
  --spectre-checkpoint assets/spectre/spectre_model.tar \
  --landmarks assets/spectre/landmarks.dat \
  --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output work/spectre-video
```

The command writes motion, mesh observations, frame posteriors, phonetic
candidates and `run.json` with model and video identities and elapsed time.
Preserve `pinyin_options` and `alternative_segmentations` in a blind language
decoder request: an English transfer code can represent several Mandarin
spellings. Neither its approximate-code error nor its first-spelling syllable
error is Chinese text error.

This command processes a complete recording. The frozen prior and the temporal
readout use future frames; no causal streaming latency is claimed. The optional
`--window-seconds` controls only the existing readout context mechanism and does
not change upstream causality.

The measured release comparison and trained checkpoint identities are recorded
in `checkpoints/mandarin/spectre_transfer/provenance.json`.
See [ADR 0029](adr/0029-mandarin-speech-aware-reconstruction.md) for the reason for
isolating the reconstruction domain and retaining float32.
