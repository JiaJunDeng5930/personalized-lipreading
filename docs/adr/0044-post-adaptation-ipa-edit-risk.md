# 0044 — Train the IPA initialization on errors after personal adaptation

## Status

Keep ordinary source CTC as the baseline. The matched comparison at the
5–10 minute enrollment budget found no measurable improvement from the
expected edit distance objective. See the local experiment index at
`work/experiments/README.md` for the matched protocol and evidence.

## Experiment design

The experimental objectives train the initialization with tasks that resemble
deployment. Each task uses one source speaker and two disjoint sets of
utterances. The inner update adapts on known readings using enrollment CTC,
which takes an ordered transcript and marginalizes frame alignment. The
outer update trains the shared parameters on independent utterances from
the same speaker after adaptation.

Approximate edit risk over the decoded IPA hypotheses. Recompute each
hypothesis likelihood by summing all its CTC alignments, add the decode
prior, and normalize across the retained sequence set. Weight each sequence
by its Levenshtein distance to the reference. Sum these expected edit
counts and divide by the total reference units. The shortlist is generated
from video and stays fixed for that gradient calculation. First-order
adaptation transfers the gradient from the adapted parameters to the
initialization. These approximations allow the actual 160-step personal
optimizer to run per task without storing its gradient history.

## Acceptance

Match baseline and treatment on source speaker episodes, input representation
and the personal update used on device. Measure calibration from preparation
through checkpoint save on the M5. Report top-choice corpus IPA edit rate on
the same independent video-only query set, with a failed query scored as an
empty sequence. Source tasks with short enrollment material can diagnose the
outer objective. A claim about the intended training budget requires source
tasks with a complete enrollment session and a separate query pool.

Use [minimum expected word error training](https://research.google/pubs/minimum-word-error-rate-training-for-attention-based-sequence-to-sequence-models/)
and [first-order meta-learning](https://arxiv.org/abs/1803.02999) as the
references for the approximations. The project measures edit distances in
canonical IPA units as specified by the evaluation protocol.
