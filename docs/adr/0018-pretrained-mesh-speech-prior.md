# 0018 — Transfer an existing speech prior that consumes real 3D mouth motion

## Status

Experimental. Development comparisons decide whether its trained readouts should replace the small motion recognizer.

## Why this experiment exists

The engineering objective is accurate text after a few minutes of personal reading. The previous recognizer had already fitted its calibration examples while failing on new utterances. Additional decoding capacity did not supply the missing generalization. A visual speech teacher gave a useful information comparison, but using its image features at inference would change the requested 3D interface.

THUNDER publishes a mesh-to-speech model trained on TFHP reconstructions from SPECTRE. That gives this project a pretrained speech representation whose inference input remains actual FLAME geometry. We choose the TFHP release rather than the earlier GRID-containing release to keep the project’s GRID people separate from that release’s declared training corpus.

## Decision and reasons

Use the released mouth encoder and Conformer with their original coordinate conventions. Preserve the zero-shape convention of the checkpoint. Convert SPECTRE’s first 50 expression coefficients and three jaw rotations to FLAME mouth vertices with the standard SMPL-X skinning implementation. A direct numerical comparison against the corresponding INFERNO skinning function verifies the conversion before the recognition experiment.

Reuse the upstream ESPnet implementation rather than reimplementing its attention, positional encoding or convolution blocks. Load only the components needed for speech features. The vocoder, mel decoder, audio preprocessing and speaker-voice embedding do not contribute to phoneme prediction and are excluded from the inference path.

Freeze this large prior for the first comparison. On the available CPU, caching its real geometric inputs makes repeated calibration affordable. A linear readout is an underfitting control; a temporal readout reuses the existing `MotionCTC` architecture and source initialization so the prior is not evaluated only through an inadequate single layer. Source-person training of the new readout and later personal calibration remain separate operations. Source batches balance speakers, since the available source populations have unequal recording counts.

Known reading text and word intervals supervise only the selected training partition. Personal normalization is fitted to personal calibration recordings. The training budget is computed from the actual feature time axis, with prompt overhead added once. Query video is sufficient for the full public inference command; query audio and transcript have no input role.

## Consequences

The optional experiment needs the separately downloaded THUNDER source, its non-commercial pretrained release, and its FLAME assets. These upstream files are not redistributed in the project’s source deliverable. The preparation command produces tensor-only runtime assets and records the source hashes. Personal readouts are paired with the exact prepared backbone and geometry.

This is an utterance-level model. THUNDER’s internal 50 Hz sequence is generated from 25 Hz observed motion; it is not evidence of extra video observations. Full-recording context and the Conformer’s quadratic attention make long unsegmented videos outside this experiment’s performance claim. Changing to streaming chunks would require a separate accuracy and latency comparison.

Accuracy is measured on held-out utterances after calibration. Successful conversion, low calibration loss and CPU speed do not establish the whole-chain 5% text-error target.

## Sources

- [THUNDER paper](https://arxiv.org/html/2504.13386v4), including TFHP reconstruction and mesh-to-speech experiments.
- [Official THUNDER repository](https://github.com/radekd91/thunder), tested revision `c5605dabe2e7c7e7dd1537e2fa166838522bbe3b`.
- [Official mesh-to-speech release inventory](https://github.com/radekd91/thunder/blob/main/apps/Mesh2Speech/MODEL_ZOO.md).
- [SMPL-X skinning implementation](https://github.com/vchoutas/smplx/blob/main/smplx/lbs.py).
