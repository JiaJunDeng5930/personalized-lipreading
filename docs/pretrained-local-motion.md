# Adapt IPA recognition with pretrained 3D motion features

This experiment reuses the TFHP mesh-to-speech model's geometry encoder, with an
optional Conformer restricted to 0.64-second windows. It appends 512 features to
the existing 53 FLAME expression/jaw coordinates. The shared Mandarin model is
then trained to improve different sentences after a personal update of at most
three minutes of known readings. No query audio or query text enters prediction.

The outputs are IPA CTC probability arrays. The existing CTC model can retain
statistical priors from its training readings; this experiment does not label
those posteriors as pure visual likelihoods. See [ADR 0042](adr/0042-pretrained-local-motion.md)
for the choice of representation and its limits.

## Calibrate with the delivered affine approximation

The delivered `affine_encoder.pt` approximates the 512 framewise features using
a matrix fitted only to 297 source recordings, comprising 73,489 frames from
eight speakers. No personal or query recording was used to fit it. This path
needs the project's 3D motion files, the small matrix and the trained Mandarin
base; it does not load THUNDER or FLAME surface assets during personal
calibration or prediction.

```bash
export PYTHONPATH=src

python scripts/learn_pretrained_local_motion.py extract-affine \
  --manifest calibration.jsonl \
  --mapping checkpoints/ipa/v10/pretrained_local/affine_encoder.pt \
  --output runs/affine/calibration
python scripts/learn_pretrained_local_motion.py extract-affine \
  --manifest query.jsonl \
  --mapping checkpoints/ipa/v10/pretrained_local/affine_encoder.pt \
  --output runs/affine/query
python scripts/learn_pretrained_local_motion.py prepare \
  --manifest runs/affine/calibration/manifest.jsonl \
  --output runs/affine/calibration.pt
python scripts/learn_personal_sequence.py adapt \
  --prepared runs/affine/calibration.pt \
  --checkpoint checkpoints/ipa/v10/pretrained_local/frame/base.pt \
  --output runs/affine/person --steps 32
python scripts/learn_pretrained_local_motion.py predict \
  --manifest runs/affine/query/manifest.jsonl \
  --checkpoint runs/affine/person/checkpoint.pt --output runs/affine/predictions
python scripts/learn_personal_sequence.py evaluate \
  --prediction-directory runs/affine/predictions \
  --references query_references.jsonl --output runs/affine/score.json
```

This complete path was run with 177.64 seconds of personal reading and 20
different query sentences. It gave sequence NLL per phone **3.096620** and
greedy phone error rate **1997/2546 = 78.4368%**. The provided development
person's weights are at
`checkpoints/ipa/v10/pretrained_local/affine/personal.pt`; use newly adapted
weights for another person.

The matrix file stores the source mean, source standard deviation, affine
weights and source recording IDs. It was fitted to the framewise teacher
features by ridge least squares: normalize each of the 53 source coordinates,
prepend an intercept column, and solve `(U.T @ U + 0.01 * I) @ W = U.T @ F`.
The standard deviation uses sample correction and a `1e-4` lower bound. `F`
contains only the source recordings' 512 teacher features. The remaining
sections reproduce the original teacher-based experiments.

## External encoder

Use the official THUNDER checkout at revision
`c5605dabe2e7c7e7dd1537e2fa166838522bbe3b`, and obtain:

- [TFHP-MouthToSpeech.zip](https://download.is.tue.mpg.de/thunder/models/mesh_to_speech/TFHP-MouthToSpeech.zip)
- [FLAME.zip](https://download.is.tue.mpg.de/thunder/assets/talking_head/FLAME.zip)

The checkpoint inside the first archive is
`TFHP-MouthToSpeech/checkpoints/model-epoch=0006-val/loss_total=15.426222801208.ckpt`.
Its SHA-256 is `704bead81bc7116840310b2ec639834e925954a27d7dfaad57153547a6eb612c`.
The FLAME archive supplies `assets/FLAME/geometry/generic_model.pkl` and
`assets/FLAME/geometry/mouth_selection_3.txt`. These external assets and their
licenses remain separate from this project's trained Mandarin weights.

The existing `scripts/mesh_speech_prepare.py` converts these assets to a
tensor-only `flame_geometry.pt`. For example, after unpacking under `assets/`:

```bash
export PYTHONPATH=src

python scripts/mesh_speech_prepare.py \
  --thunder-source upstream/thunder \
  --checkpoint 'assets/TFHP-MouthToSpeech/checkpoints/model-epoch=0006-val/loss_total=15.426222801208.ckpt' \
  --flame-model assets/assets/FLAME/geometry/generic_model.pkl \
  --mouth-selection assets/assets/FLAME/geometry/mouth_selection_3.txt \
  --output assets/mesh

python scripts/learn_pretrained_local_motion.py prepare-encoder \
  --checkpoint 'assets/TFHP-MouthToSpeech/checkpoints/model-epoch=0006-val/loss_total=15.426222801208.ckpt' \
  --mouth-selection assets/assets/FLAME/geometry/mouth_selection_3.txt \
  --output assets/frame_encoder.pt

python scripts/learn_pretrained_local_motion.py prepare-window-encoder \
  --checkpoint 'assets/TFHP-MouthToSpeech/checkpoints/model-epoch=0006-val/loss_total=15.426222801208.ckpt' \
  --thunder-source upstream/thunder --output assets/window_encoder.pt
```

Install the project's `mandarin`, `mesh` and `mesh-prepare` optional
dependencies in the environment used for these commands. The published audio
generator and vocoder are not needed.

## Prepare source, personal and query motion

A motion manifest contains one JSON object per line:

```json
{"id":"reading_001","speaker":"person_01","features":"motion/reading_001.npz","duration_seconds":5.0,"text":"请把这句话读出来。"}
```

`features` is a motion file from the existing video-to-FLAME extractor. Known
source and personal readings need `text`; query records need only `id` and
`features`. The existing motion loader resamples the observations to 25 Hz.

For the framewise representation:

```bash
python scripts/learn_pretrained_local_motion.py --threads 2 extract \
  --manifest source.jsonl --encoder assets/frame_encoder.pt \
  --geometry assets/mesh/flame_geometry.pt --output runs/frame/source
```

For local motion through the Conformer:

```bash
python scripts/learn_pretrained_local_motion.py --threads 4 extract-windows \
  --manifest source.jsonl --frame-encoder assets/frame_encoder.pt \
  --window-encoder assets/window_encoder.pt \
  --geometry assets/mesh/flame_geometry.pt --thunder-source upstream/thunder \
  --output runs/window/source
```

Apply the selected extraction command to the calibration and query manifests,
using separate output directories. Keep the same representation for source,
calibration and query data. Each output file contains the 53 FLAME coordinates
followed by 512 derived features, plus the observed timestamps. The additional
features are not new observations.

## Learn the base and calibrate a person

The following example uses `runs/window` throughout; use `runs/frame` for the
framewise comparison.

```bash
python scripts/learn_pretrained_local_motion.py prepare \
  --manifest runs/window/source/manifest.jsonl --output runs/window/source.pt
python scripts/learn_pretrained_local_motion.py prepare \
  --manifest runs/window/calibration/manifest.jsonl --output runs/window/calibration.pt
python scripts/learn_pretrained_local_motion.py extend \
  --checkpoint checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output runs/window/initial.pt

python scripts/learn_personal_sequence.py train \
  --prepared runs/window/source.pt --initialize runs/window/initial.pt \
  --output runs/window/base --tasks 64
python scripts/learn_personal_sequence.py adapt \
  --prepared runs/window/calibration.pt --checkpoint runs/window/base/checkpoint.pt \
  --output runs/window/person --steps 32
```

The reading budget includes one second for presenting each recording. Source
tasks reserve different utterances for their query loss; the model is updated
from that loss after the personal steps. Detailed update options are described
in [personal-sequence.md](personal-sequence.md).

## Predict without the query text

```bash
python scripts/learn_pretrained_local_motion.py predict \
  --manifest runs/window/query/manifest.jsonl \
  --checkpoint runs/window/person/checkpoint.pt --output runs/window/predictions
python scripts/learn_personal_sequence.py evaluate \
  --prediction-directory runs/window/predictions \
  --references query_references.jsonl --output runs/window/score.json
```

Each prediction file contains `log_probs`, `symbols` and `timestamps`, with CTC
blank at symbol index zero. Preserve those probabilities for later text
reconstruction. Evaluation separately measures the exact reference-sequence
negative log likelihood and the greedy IPA edit rate. Neither metric is the
whole-chain Chinese character error rate.
