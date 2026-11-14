# 0030: Complete-sentence parallel temporal learning for Mandarin

## Context

The target is a video-only Chinese pronunciation recognizer that adapts from at
most five minutes of one person's prescribed readings. The recurrent Mandarin
control still made 48.91% syllable errors on its own calibration readings after
200 updates. Its poor unseen-sentence result therefore did not distinguish an
insufficiently fitted model from an intrinsically unsuitable representation.
Whole-sentence recurrent updates also cost approximately 0.86–0.97 seconds on
the available single CPU thread. Short-window updates were faster but introduced
a different training and inference sequence distribution.

[Martinez et al.](https://arxiv.org/abs/2001.08702) replaced recurrent temporal
layers with TCNs for English and Mandarin **isolated-word** lipreading and studied
sequence-length augmentation. [Bai et al.](https://arxiv.org/abs/1803.01271)
compared convolutional and recurrent sequence models more broadly. These results
motivate a computational mechanism; they do not establish sentence-level
Mandarin accuracy for our 3D observations.

## Decision

Reuse the existing masked gated `TemporalBlock` in a fully convolutional model,
and preserve complete-sentence CTC in both source training and personal
calibration. The blocks evaluate all times in parallel, so longer optimization
does not require proportionally more recurrent steps. Architecture selection is
local to the Mandarin model factory; the English checkpoint configuration is
unchanged.

Source data can explicitly use per-speaker normalization. This removes each
source person's static offsets and scales using only their training recordings.
Personal readings then establish the same coordinate meaning for a new person.
For this policy, applying the old affine rebase would put the new person's offset
back into the initialized function and undo the intended normalization. The
checkpoint records the policy, and continuation cannot silently change it.
The pooled policy remains available for the existing measured recurrent control.

## Consequences

The experiment can separate insufficient learning of the personal readings from
failure to generalize to unseen sentences. Both errors must be measured; training
fit alone never satisfies the end-to-end target. Full utterances, not aligned
syllable fragments, are charged to the calibration budget.

The model's bounded temporal context differs from a bidirectional recurrent
model's whole-utterance context. Symmetric convolutions also require future
frames; this is an offline sequence recognizer, with its context-dependent
lookahead relevant to any later streaming integration. No query text, audio,
reference boundaries or query-estimated normalization is consumed.

The existing public-CLI lifecycle contract is exercised for both architectures:
real source training, a separate speaker's bounded calibration, checkpoint
reload, prediction, and exact invariance to hostile extra query-label fields.

The actual continuation experiment also exposed a budget loophole: a personal
checkpoint could switch to another reading set while reporting only the new
set's duration. Reuse the existing personal reading identities to require the
same recordings across optimization stages. This retains one reading budget
without a second accumulated-budget state. An independent black-box test uses
two actual recordings from the same speaker and rejects their over-budget
composition through separate training calls.

The fitted model exposed a separate search limitation: the finite lexicon beam
can omit a legal greedy path and introduce extra tokens. At 600 personal updates,
the unconstrained greedy path had only 1 error in 2,309 calibration initial/final
units, while the lexicon output inserted 74 units. Preserve both diagnostics;
the rise in calibration beam error is not evidence of renewed underfitting.
Candidate selection still uses the same fixed unseen-sentence syllable metric.
