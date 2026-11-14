# Reuse a speech-synchronized mesh representation

## Why

The product needs a three-dimensional speech representation that can learn a
new speaker from a few minutes of prompted readings. Training the complete
motion-to-phone mapping from those recordings places most of the burden on
personal calibration. A frozen mesh encoder with a broad speech pretraining
history is a different starting point worth measuring.

[Perceptually Accurate 3D Talking Head Generation (CVPR 2025)](https://arxiv.org/html/2503.20308v3)
learns a synchronized speech–mesh representation on SPECTRE reconstructions
of LRS3. Its authors release a mesh encoder independently usable without the
audio encoder. We choose the evaluation checkpoint, before the separate
Vocaset loss-model fine-tuning, because its mesh training uses the same
SPECTRE reconstruction family as this project's video frontend.

## Decision

Use the authors' mesh encoder from their
[official MIT-licensed implementation](https://github.com/kaist-ami/Perceptual-3D-Talking-Head)
at commit `2bf9d3bb197c1c32b74e9a9f739e35f4bd64e0c1`. Keep that dependency and its
large published weights external to this repository. Prepare only the
encoder tensors from the exact published evaluation checkpoint: verifying
its digest before allowing the legacy NumPy scalar and argument-container
types prevents unrelated archives from inheriting that exception to
tensor-only loading.

Apply the pretrained representation to actual FLAME vertices, reconstructed
from the same expression and jaw coefficients already used by the other
mesh prior. Both priors share the FLAME skinning function. Fix identity,
global pose, neck and eye rotations to their canonical values, so an
individual's camera position and head pose do not become speech evidence.
The released upstream dataset code does not establish that its training
meshes used identical identity handling. This coordinate choice is therefore
an experimental transfer assumption, not a claim of exact dataset
reproduction.

Retain the published five-frame, mean-pooled, normalized representation.
Use overlapping windows at the video's 25 Hz mesh clock, repeating boundary
observations where a centered window extends past the recording. The
projection preceding the transformer acts independently on each frame;
computing it once per frame removes redundant work without changing any
window output. Duplicate the resulting observations to the established
50 Hz phoneme readout clock without extending the recording duration.

Reuse the existing mesh feature cache, source phoneme training, personal
calibration, CTC decoding and video entry point. A second prior does not
need a second calibration model or budget policy. Backbone and geometry
digests remain part of each feature cache and readout, preventing accidental
mixing of representations even when their feature dimensions match.

## Evaluation boundary

First train the common phone readout on the fixed source-speaker partition,
then calibrate it using the same 75 prompted recordings per development
speaker as the existing experiments. The budget includes recording duration
and prompt overhead. Query inference consumes video or previously extracted
3D motion, never query audio, reference sentences or word boundaries.
Development performance determines whether this candidate merits a final
held-out-speaker run; unsuccessful transfer does not justify repeated
selection on the final evaluation speakers.

The new integration's permanent checks exercise its public preparation,
extraction and video commands. Existing readout checks remain responsible
for the unchanged calibration budget and training-partition contracts.
