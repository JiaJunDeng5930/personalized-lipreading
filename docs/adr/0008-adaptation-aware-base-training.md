# Train the phoneme base for a short personal calibration

## Reason

The product permits a new user to read selected text before recognition. A base
chosen only for accuracy before this calibration does not directly optimize the
requested behavior. We therefore compare conventional supervised training with
training that includes the adaptation operation in its objective.

For a training speaker, let `S` be a short set of calibration recordings and `Q`
be different recordings by the same person. With base weights `theta` and the
existing personal adaptation operation `A`, the meta-learning objective is
`CTC(Q; A(theta, S))`. The normalization statistics for this episode come only
from `S`. Both sets are drawn from the base-training partition; the separate
development speaker selects the eventual method and calibration schedule.

Speaker-adaptive training formulated this way follows
[Klejch et al.](https://arxiv.org/abs/1910.10605). The implementation uses the
first-order approximation described by
[Nichol et al.](https://arxiv.org/abs/1803.02999): gradients at the adapted model
update the initialization, without differentiating through the inner optimizer.
This keeps CPU cost bounded and reuses the same adaptation operation used for a
real user. It does not establish that meta-learning will outperform supervised
training on every dataset; both methods remain available for the controlled
development comparison.

The release checkpoint uses speaker-balanced supervised training. In the
completed comparison it had lower development phoneme error and lower reference
CTC negative log-likelihood than first-order MAML after the same personal
calibration. The experimental meta-learning command remains available to
reproduce that comparison; inference does not depend on it.

A later controlled extension compared another training speaker with the same
number of additional updates on the existing two speakers. Neither candidate
improved the development results after the same calibration, so the selected
weights remain unchanged. Increasing the base-training budget is therefore not
assumed to improve personal adaptation automatically.

## Choices

- Reuse `adapt_checkpoint` for the inner calibration. Separate training loops for
  simulated and real calibration would allow their behavior to drift.
- Balance base-training episodes across speakers. Otherwise the original large
  single-speaker partition would dominate a newly added speaker.
- For the supervised comparison, normalize each speaker from that speaker's
  training recordings. For the meta-learning method, estimate statistics from
  the episode's calibration recordings, matching the small-data condition.
- Use a fixed training budget. Base-training validation or test transcripts must
  not silently choose an initialization; model selection belongs to the recorded
  development experiment.
- Keep the existing motion checkpoint format. This changes how weights are
  obtained, without adding a different inference network or per-user architecture.

The training record identifies all source recordings, the initialization hash,
the episode support and query IDs, and the actual run duration. A trained base
requires a separate personal calibration before assessing the product target.
