# Refine personal pronunciation calibration in sentence context

## Decision

Finish word-supervised personal calibration with a short, lower-learning-rate
stage on the same complete utterances. Both stages use the existing adaptation
operation and its ordinary CTC objective. The resulting checkpoint has the
existing recognizer format; inference gains no extra model or alignment input.

## Reason

The calibration session is too short to discard useful local supervision.
Isolated word examples give rare pronunciations repeated training opportunities,
but their recurrent context ends at crop boundaries. Recognition consumes complete
utterances. Replacing the whole calibration with sentence-only supervision did
not recover the word-supervised baseline on the development recordings. A short
sentence stage after learning the local pronunciations improved both development
speakers while preserving their fixed reading budget.

We first tested a stronger alignment change: forward the complete utterance and
apply a separate CTC objective to each word's output window. This produced many
deletions. Word windows overlap, and one window can require a neighboring word's
phone to be blank while the other requires it to be emitted. The existing model's
CTC peaks also need not lie inside the physical word intervals. A single CTC path
with word-time constraints removed the overlapping-objective conflict, but did
not outperform ordinary complete-utterance CTC in the bounded comparison. We do
not retain either additional loss implementation.

Contiguous multiword crops were another candidate. This follows the use of
consecutive-word subsequences in
[Prajwal et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Prajwal_Sub-Word_Level_Lip_Reading_With_Visual_Attention_CVPR_2022_paper.pdf).
Their effect differed between the two development speakers, so that sampler is
not added to the release. Sequence-length sensitivity is also reported by
[Martinez et al., ICASSP 2020](https://arxiv.org/abs/2001.08702); it motivated the
context comparison, but does not establish which calibration recipe works here.

The selected change keeps the first-stage pronunciation learning and makes a
bounded final adjustment to the context used at inference. Reusing
`adapt_checkpoint` avoids separate optimizers, augmentation rules or checkpoint
formats drifting between the ordinary and contextual commands. Counts and rates
are fixed before a new speaker's query recordings are scored. The training report
retains the two stages separately while charging the actual recording and prompt
duration once: replaying a recording in an optimizer is not extra user reading.

## Scope

The evidence is development phoneme error and reference CTC likelihood on the
same two English GRID speakers, each with one five-minute calibration budget.
It supports this training choice; it does not establish the full video-to-text
five-percent target or open-vocabulary and silently mouthed performance. All
query recordings remain outside both optimizers.
