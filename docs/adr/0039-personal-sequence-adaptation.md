# 0039 — Learn the personal update on different sentences

## Status

Experimental. The existing best checkpoint remains available. The new source
and personal checkpoints are evaluated through the same complete CTC sequence
probability; none of the new parameterizations has improved the reference
query negative log likelihood in this development comparison.

## Decision and reasons

Use the permitted reading duration to define each source speaker's support
set. Update personal parameters from that set, then update the shared model
from different query recordings. Keep phone timing latent through CTC. This
avoids assigning a visual gesture to an acoustically estimated instant when
anticipatory and carry-over articulation can move the visible gesture.

A small shared personal vector was the first candidate. Global hidden gains,
invertible coordinate transformations, observed encoder-update directions, and
low-rank residuals all left more query uncertainty than the existing full
personal update. The recording budget therefore remains the constraint, while
personal parameter count is allowed to increase.

The full candidate learns one positive update multiplier for each output
channel of each parameter tensor. A personal residual changes the encoder and
the visual readout weights. Readout class biases remain shared. Source tasks
learn the multipliers and the initialization from query loss after the same
32-step update used for personal calibration. The first-order approximation
holds the fitted personal residual fixed in the outer backward pass.

Keep the full update and the hidden-gain model used to compare one versus two
readout positions per observed frame. Delete the other superseded
parameterizations. Each readout position has distinct output weights. They
increase possible phonetic positions while keeping one observed motion frame;
their posterior arrays consequently use a finer latent clock.

Preparing a reading needs its 3D motion and known text. It does not need an
acoustic teacher or estimated phone timestamps: the sequence loss already
marginalizes those assignments.

## Interpretation of the output

These models export CTC posteriors under the natural-reading training
distribution. They do not certify a uniform-prior visual likelihood; the
distinction in ADR 0035 continues to apply.

A greedy collapsed path is insufficient for judging phonetic information.
For independent CTC frame states with probabilities `p[t,k]`, the expected
number of output phones is

`sum(k>0, p[0,k]) + sum(t>0,k>0, p[t,k] * (1 - p[t-1,k]))`.

The two-position model predicts about 2,000 phones in expectation for 2,030
calibration phones while its greedy path retains only 345. Selection therefore
uses the exact complete-sequence negative log likelihood and downstream text
recovery, alongside the reading budget. Greedy edit counts remain descriptive.

## References

- Wu, Wan and Pan, [Speaker Code Based Speaker Adaptive Training Using Model
  Agnostic Meta-Learning](https://www.isca-archive.org/interspeech_2020/wu20o_interspeech.pdf), 2020.
- Li et al., [Meta-SGD: Learning to Learn Quickly for Few-Shot Learning](https://arxiv.org/abs/1707.09835), 2017.
- Kuhn et al., [Eigenvoices for Speaker Adaptation](https://www.isca-archive.org/icslp_1998/kuhn98_icslp.html), 1998.
