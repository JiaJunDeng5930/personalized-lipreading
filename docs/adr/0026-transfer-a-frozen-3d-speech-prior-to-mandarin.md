# 0026 — Transfer a frozen 3D speech prior to Mandarin

## Status

Evaluated pilot; stopped after the development screen. The measured readout is
preserved for reproduction. The selected 299.32-second personal plan gave
95.20% syllable error on the 175 development speaker after the bounded pilot.

## Reason

The Mandarin diagnosis separates the pronunciation recognizer from language
decoding: correct toneless Pinyin already gives a low character error rate through
an independent reader. A model trained on a few minutes of personal motion must
therefore acquire generalizable articulatory features before calibration.

The TFHP release of THUNDER has already learned to infer speech representations
from actual FLAME mouth vertices. The preceding English experiments found this
prior more useful than the alternative perceptual mesh encoder. Reusing one
measured candidate has a better cost than training an equally large Chinese model
from scratch or trying both large encoders without a decisive comparison.

## Decision

Keep the official TFHP encoder frozen. Reconstruct the SMIRK expression and jaw
coefficients with the existing FLAME skinning implementation, preserving the
encoder's canonical zero-identity coordinate convention. Use the original mouth
vertex selection and original upstream network implementation. A 25 Hz motion
sequence produces the encoder's native 50 Hz features; the repeated input frames
do not create additional visual observations.

Use the same Mandarin CTC training loop, fixed initial/final inventory and legal
Pinyin decoder as the direct-motion experiment. The observation contract carries
its actual dimension, frame rate, originating geometry identity, source-motion
hash and frozen-model hashes. This preserves the distinction between 53 genuine
FLAME coefficients and 512 learned features derived from that geometry.

Reuse the delivered English source readout's projection, temporal convolutions
and recurrent layers, resetting only its alphabet-dependent output layer. This
small model has already learned temporal articulation from 1,402 English source
recordings; discarding it would impose an unnecessary learning burden on the
small Chinese source set. Preserve its normalization coordinates in the explicit
transfer artifact, then let the shared source-continuation operation rebase them
to Chinese statistics. The artifact records zero Chinese updates and the English
checkpoint hash; it is an initializer, not a trained Chinese recognizer.

Start with the already frozen balanced 160-record source subset and the 175
development speaker's already selected reading plan. Training and calibration
use their known transcripts. Query inference uses only the observed motion. Keep
the recording budget unchanged and count prompt overhead once. Do not tune on
the final 019/041 references.

## Consequences

This is a transferred English-dominant speech prior applied to Mandarin and to
SMIRK reconstructions rather than the SPECTRE reconstructions used by the upstream
release. The small transferred readout was trained on short, closed-vocabulary
GRID sentences, whereas the Chinese queries are longer and open-vocabulary.
These shifts are experimental variables, not proven invariances. A low training
loss alone cannot establish that the prior improved Mandarin recognition.

Measured long-sentence updates cost about 1.7 seconds each on the shared CPU.
Before spending roughly 35 minutes on the proposed 600 source plus 600 personal
updates, the experiment used the complete atomic 100-update source checkpoint and
200 personal updates as a development screen. A continuation gate required the
personal syllable error to fall below 85%; the observed 95.20% failed that gate.
This selection rule is an experiment budget decision, separate from the user's
5% whole-chain text-error objective. The next candidate should change the
pronunciation-transfer or emission-learning mechanism before extending this
readout's training schedule.

The frozen weights, FLAME assets and upstream source remain external downloads.
The project delivers its own small Chinese readout weights and records the exact
external inputs needed to reproduce them. The raw-video CLI composes existing
extractors; it introduces no alternate image or acoustic path to the recognizer.

## Sources

- [THUNDER paper](https://arxiv.org/html/2504.13386v4).
- [Official implementation](https://github.com/radekd91/thunder), revision
  `c5605dabe2e7c7e7dd1537e2fa166838522bbe3b`.
- [TFHP model inventory](https://github.com/radekd91/thunder/blob/main/apps/Mesh2Speech/MODEL_ZOO.md).
