# Calibrate the first stage with the same personal reading session

## Decision and reason

The short reading session can supervise both stages without requiring more user
recordings. A recognizer already calibrated on that session supplies a
differentiable speech objective for the existing SPECTRE output head. Its
recognition weights remain frozen by default, so a comparison measures a change
in the video-to-FLAME mapping. A nonzero recognizer learning rate enables the
controlled joint-update comparison.

The general joint-training command selects an epoch using a validation set.
Personal calibration instead uses a fixed update count chosen on development
speakers. It filters to one person's calibration rows before opening any motion
cache or transcript, checks the actual recording duration plus declared prompt
overhead, and requires the initializer to identify exactly those same recordings.
Reusing a recording for the second training stage does not add reading time.
`adapt_speaker.py --steps 0` supplies a normalization-only initializer when
comparing the order of the two calibration stages.

The shared forward computation and cache reader live in `lip3d.joint`; the
general and personal trainers use the same implementation. A separate model,
feature format, or image-to-phoneme path would introduce unnecessary competing
representations. Spatial caches are read only by the first stage. The recognizer
continues to receive 50 FLAME expression coefficients and three jaw axis-angle
coordinates, followed by its existing normalization and temporal differences.

The first-stage update retains ADR 0004's bounded residual construction around
the pretrained output head. The frozen FLAME basis, spatial encoder, temporal
convolution, and batch-normalization statistics retain their original meaning.
The coefficient bound is relative to the initializer's training standard
deviation, with an additional bound in radians for jaw coordinates. A small
quadratic penalty discourages using the entire allowed deviation when it does
not help recognition. These constraints bound deviation from SPECTRE; they are
not measurements of ground-truth reconstruction error.

The output reuses the existing expression-head and recognizer checkpoint
schemas. Their hashes pair the first and second stages at raw-video inference
and at cached-motion inference. Calibration provenance records the exact
initializer, SPECTRE asset, manifest, elapsed training time, update count, and
observed coefficient changes. Query data has no role in producing those files.

## Evidence required to select a configuration

Development comparison includes both greedy phoneme error and reference CTC
negative log likelihood, alongside the actual geometric change. A lower support
loss is insufficient: the existing personal recognizer already fits its reading
transcripts closely. Motion augmentation and the ordering of the two calibration
stages therefore need direct comparison. A jointly updated candidate also needs
a matched frozen-head control to distinguish geometry gains from extra
recognizer updates. Final selection remains a complete-chain text evaluation;
the public workflow tests do not establish recognition accuracy.

The development experiments did not support applying this step directly after
the original word-segment adaptation: its small gain for one person reversed for
the other. A lower head learning rate did not resolve that mismatch, and fitting
geometry before personal recognition adaptation degraded the first development
speaker. After the whole-sentence refinement, the same bounded-head recipe
reduced the combined development error, although the two speakers still moved
in different directions. It remains an explicit candidate for final evaluation,
rather than an unconditional addition to every personal model. The delivered
development pairs use the whole-sentence initializer and record its hash.

## Research basis

[SPECTRE's authors](https://filby89.github.io/spectre/) use a visual-speech
perceptual objective to retain speech information in reconstructed mouth
movement. Their [paper](https://openaccess.thecvf.com/content/CVPR2023W/ABAW/papers/Filntisis_SPECTRE_Visual_Speech-Informed_Perceptual_3D_Facial_Expression_Reconstruction_From_Videos_CVPRW_2023_paper.pdf)
also shows artifacts when geometric constraints are omitted. This motivates a
speech-supervised adjustment within the existing constrained FLAME output,
without treating recognition loss as a sufficient geometric objective.

## Public acceptance

`tests/test_personal_expression_cli.py` invokes the public calibration,
cached-head application, and raw-video inference commands. With real caches and
assets it checks identical video/cached predictions, pairing enforcement, query
isolation, and the complete reading-time budget. Set
`LIP3D_GEOMETRY_MANIFEST` to calibration rows containing spatial caches, and use
the existing `LIP3D_SPECTRE_CHECKPOINT` and `LIP3D_LANDMARKS` asset variables.
