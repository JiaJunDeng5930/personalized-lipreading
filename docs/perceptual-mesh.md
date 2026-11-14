# Perceptual speech–mesh prior experiment

This route keeps the requested inference boundary: video → SPECTRE expression
and jaw motion → actual FLAME vertices → a frozen speech–mesh encoder → a
personally calibrated phoneme readout. The speech–mesh encoder comes from
[Perceptually Accurate 3D Talking Head Generation, CVPR 2025](https://arxiv.org/html/2503.20308v3).
It was trained on SPECTRE-reconstructed LRS3 motion. No query audio, query
reference text, word boundaries, or image recognition features enter the
phoneme recognizer.

This encoder is a complementary component of the selected sequence mixture.
It did not outperform the THUNDER route on its own. Design reasons,
including the canonical-identity transfer assumption, are in ADR 0021.

## Setup

Run the commands from the project root. The delivered source does not include
the large external encoder, its upstream implementation, FLAME, SPECTRE,
landmark assets, downloaded dependencies, or videos.

Use the project's CPU environment. The measured environment used PyTorch
2.10.0+cpu, NumPy 2.3.5, timm 1.0.22, einops 0.8.1 and smplx 0.1.28.

```sh
python -m pip install timm==1.0.22 einops==0.8.1 smplx==0.1.28
git clone https://github.com/kaist-ami/Perceptual-3D-Talking-Head upstream/perceptual
git -C upstream/perceptual checkout 2bf9d3bb197c1c32b74e9a9f739e35f4bd64e0c1
python scripts/perceptual_mesh_prepare.py \
  --checkpoint model_eval.pth --output prepared/perceptual
```

Obtain `model_eval.pth` from the official repository's
[evaluation-model download](https://drive.google.com/uc?id=1jk204wq6EEmYvksI5UaR2oWVlE1GAhEC).
The converter accepts SHA256
`edfa384fb1d76d9bc76cd19a092dc9a76be618d6dd7b6c0cc4e9918ba7428fcc`.
It verifies the digest before allowing the published archive's legacy
NumPy scalar and argument-container data types, and keeps only mesh-encoder
tensors. Inference does not load the original optimizer or audio network.
The resulting `mesh_encoder.pt` has SHA256
`1c8cb1aadb0656e06d923e63cb704651e49603f920c0bfa23763d0c1a6f62053`.

Reuse the shared `flame_geometry.pt` prepared for the existing mesh-speech
route, plus the existing SPECTRE and landmark assets. This geometry has SHA256
`89d57105839dff04337b5da8bacbda6ff8084727f3c8838d685d5d5b708e66b6`.
The same skinning implementation serves both mesh priors. The external
repository's code license and the external assets' terms remain their own.

## Source training and personal calibration

The ordinary motion manifest supplies `id`, `speaker`, `split`, `features`,
and training-only `text` and `word_spans`. `features` points to the existing
53-dimensional SPECTRE expression/jaw NPZ. Extraction adds `mesh_features`.
It can resume completed records without recomputing them; changed source
motion or mismatched encoder/geometry requires a new output directory.

```sh
python scripts/mesh_speech.py extract \
  --manifest source-motion.jsonl --perceptual-source upstream/perceptual \
  --backbone prepared/perceptual/mesh_encoder.pt \
  --geometry prepared/flame_geometry.pt --output source-features

python scripts/mesh_speech.py adapt \
  --manifest source-features/manifest.jsonl --source-training \
  --initialize-motion checkpoints/phoneme_adaptable_base.pt \
  --steps 2400 --output source-readout

python scripts/mesh_speech.py extract \
  --manifest personal-motion.jsonl --perceptual-source upstream/perceptual \
  --backbone prepared/perceptual/mesh_encoder.pt \
  --geometry prepared/flame_geometry.pt --output personal-features

python scripts/mesh_speech.py adapt \
  --manifest personal-features/manifest.jsonl \
  --initialize-readout source-readout/checkpoint.pt \
  --steps 2400 --budget-seconds 300 --prompt-seconds 1 \
  --output personal-readout

python scripts/mesh_speech.py predict \
  --manifest personal-features/manifest.jsonl \
  --checkpoint personal-readout/checkpoint.pt --split validation \
  --output predictions
```

Source training selects `train` records and balances source people. Personal
calibration selects `calibration` records, fits that speaker's statistics,
and measures recording duration plus prompt overhead. The experiment used
75 recordings of three seconds and one second per prompt: 225 seconds of
video and 75 seconds of overhead, exactly 300 seconds per person. Word-span
auxiliary examples reuse those recordings and do not increase reading time.

The direct-personal control omits source-readout training and initializes
the existing generic temporal phone model using `--initialize-motion`.
This still transfers its temporal and phone layers, while the projection
from the new mesh representation must be learned from personal readings.

## Video inference

```sh
python scripts/mesh_speech_video.py \
  --video new-recording.mp4 \
  --spectre-checkpoint spectre_model.tar \
  --landmarks shape_predictor_68_face_landmarks.dat \
  --perceptual-source upstream/perceptual \
  --backbone prepared/perceptual/mesh_encoder.pt \
  --geometry prepared/flame_geometry.pt \
  --checkpoint personal-readout/checkpoint.pt --output video-result
```

The command writes `phonemes.json`, `posterior.npz`, `llm_request.json`,
the extracted motion and mesh features, and a timing/provenance ledger.
It does not report a text-decoding result when no language decoder has run.
Both supported mesh priors use this same public entry point and readout.


## Delivered initialization

Use `checkpoints/mesh_speech_perceptual_source.pt` as `--initialize-readout` for a new user. The source-training commands reproduce the supplied base and are not repeated per person. The selected combined recipe is documented in the project README; measurements are in the release evidence.
