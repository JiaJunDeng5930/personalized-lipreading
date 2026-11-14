# Do not add acoustic phoneme timing to the selected recognizer

## Decision

Do not add acoustic phoneme timing or its loss to the selected personal
recognizer. Retain the evaluated implementation in a separate experimental source
deliverable so the negative result is reproducible. The experiment preserves the
40-symbol posterior and visual-only inference contracts, and reuses the existing
calibration budget and checkpoint rules.

Use the released English CUPE acoustic model and Bournemouth Forced Aligner's
segmental decoder. Supply pronunciations from the existing project dictionary,
including its isolated-letter convention, rather than load another G2P model.
Use the already obtained calibration word intervals to bound each phoneme search.
The acoustic model processes each recording once. No query audio is opened.

## Why

The prescribed reading supplies the text without additional user effort. Finer
acoustic timing could give the small visual recognizer more supervision per
minute. Cross-modal ASR supervision is a published way to train lipreading,
but its benefit at this project's personal-calibration scale has to be measured.

The initial multilingual model probe assigned near-zero posterior mass to several
combined English diphthongs. The English CUPE inventory represents those phones
directly. Its unconstrained whole-recording alignment, however, assigned part of
the initial silence to the first consonants on actual calibration recordings.
Bounding its search by existing word intervals fixed that observed failure
without changing the established transcript or inventing equal-duration phones.
The word intervals remain estimates; the resulting phone times are not hand-labelled
ground truth.

Dense acoustic labels can conflict with a CTC recognizer whose peaks have learned
to move in time. Visual articulatory events also need not coincide with their
acoustic consequences. The experiment therefore keeps the sequence objective,
allows an explicit visual timing offset, moves motion and frame labels through
the same speed augmentation, and excludes neighboring-word labels from crop
padding. A small auxiliary weight is a hypothesis to test, not a default quality
guarantee. The recognizer's phoneme inventory is unchanged: stress is used only
to distinguish schwa when choosing the acoustic model's labels.

## Observed development evidence

Both development speakers used exactly 75 calibration recordings: 225 seconds
of video plus 75 seconds of declared prompt overhead. Query motion and reference
text were used only to score the fixed updates. They never entered training.

Directly adding a 0.2 frame loss to an existing personal model worsened s2 PER
from 164/1069 to 228/1069 after 600 updates. Sentence-only training from the common
base remained worse than the established word-crop recipe and was stopped.
Retaining word crops and speed augmentation with weight 0.05 and a -40 ms visual
offset reached 168/1069 on s2 and 339/1669 on s4 at 2400 updates. The established
personal checkpoints score 164/1069 and 363/1669. This small, mixed change is not
evidence for the final five-percent word-error objective. The matched sampling control without frame loss reached 181/1069 and 333/1669,
so dense phonetic supervision reduced only seven errors in aggregate and
changed the two speakers in opposite directions. The observed twenty-error
improvement against the older recipe cannot all be attributed to phone timing.

A final conditional-phone objective excluded the blank class from the auxiliary
softmax, leaving the emission targets to CTC. Its public 2400-update replay reached
190/1069 and 374/1669; NLL per reference phone at temperature 1.8 was 0.8082 and
0.9554. The matched no-frame-loss control was 0.7732 and 0.9871. This also failed
to produce a consistent gain. The experiment is therefore closed without adding
an acoustic dependency or training objective to the selected system.

Detailed traces, intermediate checkpoints and datasets are experiment outputs,
not source files. Keep the trained recognizer selected by the complete system's
development and blind text evaluation; do not select by calibration frame loss.

## Limits and dependency choice

This path requires audible, correctly transcribed calibration and word intervals.
It does not demonstrate silent-calibration or open-vocabulary accuracy. The
upstream confidence is retained as diagnostic evidence, not a calibrated
probability that a boundary is correct. CUPE and BFA remain optional assets and
dependencies; their source and weight licenses apply independently. Use the
recorded model revision and hashes rather than an unversioned download.

## Sources

- [ASR is all you need: Cross-modal distillation for lip reading](https://arxiv.org/abs/1911.12747)
- [Bournemouth Forced Aligner source used in the experiment](https://github.com/tabahi/bournemouth-forced-aligner/tree/60657c3f5304587153d1a80ba1fe9a1315071df0)
- [English CUPE release used in the experiment](https://huggingface.co/Tabahi/CUPE-3-en/tree/cf87be29456f00f71bcfcd0f1c0e37d48e719e33)
