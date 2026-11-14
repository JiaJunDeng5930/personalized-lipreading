# Measure a more expressive reconstruction before increasing the phoneme model

## Decision and reason

The sentence visual-speech control retains substantially more recognizable
speech than the current geometry pipeline. More phoneme-model capacity cannot
recover an observation already discarded by reconstruction. SMIRK offers a
testable alternative: its neural synthesis training explicitly targets subtle
and asymmetric expressions, while its public encoder still produces actual
FLAME parameters. It does not require relabelling visual embeddings as geometry.

The experiment replaces the first-stage observation while retaining the existing
53-dimensional expression-and-jaw recognizer, reading recordings and fixed
personal update count. Its initializer estimates a regularized linear coordinate
map from paired *calibration* reconstructions, and composes that map into the
existing input projection. The map is initialization, not an additional query
input. Both sides originate in the same video and use the same sample clock.
This preserves the learned temporal phonetic prior without requiring a new
large-source reconstruction before there is evidence for its value.

SMIRK inference uses its independent expression branch to export the published
expression, jaw and eyelid parameters in canonical head coordinates. Only the
existing expression and jaw coordinates enter recognition. Identity and global
pose are not speech inputs; running their independent networks would add latency
without changing the recognized coordinates. The neural image generator is
also excluded. The original crop scale, warp
quantization, input range, backbone names and parameter constraints are
retained, and the model loads complete author weights without fetching a second
ImageNet initializer. The existing constant-frame-rate sampler is shared with
SPECTRE, so a geometry comparison does not change the video clock.

Equal array shapes do not make SMIRK and SPECTRE observations interchangeable.
Personal checkpoints therefore identify the geometry model, landmark model and
preprocessing, and the SMIRK inference command checks those fields. The paired
initializer's calibration identifiers remain attached to the personal model;
later adaptation cannot claim the cost of a smaller support subset.

The development comparison uses the original S2/S4 recordings, with 225 seconds
of video and 75 seconds of prompt overhead per speaker. It uses 2,400 personal
updates chosen before the experiment, not query-label checkpoint selection.
Improvement must appear on new complete utterances. Low support loss alone does
not justify extending extraction to more source data or selecting this model.

## Development decision

The fixed comparison produced 221/1,069 phoneme errors for S2 and 474/1,669 for
S4: 695/2,738 combined, compared with 527 errors for the original matched reading
budget. This alternative is therefore delivered as an isolated, rejected
experiment rather than a new default. More accurate general facial-expression
reconstruction did not establish better phonetic observations in this test, so
expanding source extraction or sweeping personal updates is not justified by
these results. The two trained personal checkpoints remain available to inspect
and reproduce this finding.

## Basis

- [Official SMIRK implementation and published encoder](https://github.com/georgeretsi/smirk).
- [SMIRK: 3D Facial Expressions through Analysis-by-Neural-Synthesis](https://arxiv.org/abs/2404.04104).

The reference implementation is MIT licensed; its attribution is retained in
`licenses/SMIRK.txt`. Public model downloads remain external assets, and their
hashes are recorded in extraction outputs. Optional runtime requirements are
`timm==1.0.22` and `mediapipe==0.10.32`, in addition to the existing project
dependencies. The independent acceptance task exercises public CLI behaviour;
the separate author-output comparison checks faithful weight conversion.
