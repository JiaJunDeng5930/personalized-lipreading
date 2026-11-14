# 0032 — Optimize the base after personal calibration

## Decision

Train the IPA initialization with same-speaker support/query tasks. The support
set is bounded by recorded reading duration, and the query recordings are
excluded from support learning and normalization. The objective is

\[
\min_\theta \mathbb E_s\left[
  L_{\mathrm{CTC}}(Q_s; U^K(\theta,S_s))
\right],\qquad
S_s\cap Q_s=\varnothing,\quad
\operatorname{duration}(S_s)+\operatorname{prompts}(S_s)\le B.
\]

Here `U` is the actual personal AdamW update used by the public calibration
command. `K` and `B` are recorded in the checkpoint. The first-order
approximation uses the query gradient at the adapted weights and omits the inner
optimizer Jacobian. This avoids second derivatives through long CTC sequences
on the available CPU while retaining the requested post-calibration objective.

## Why this changes the previous experiment

The previous Mandarin source models minimized ordinary pronunciation loss, then
were evaluated after personal fine-tuning. Their source objective did not directly
reward transfer from a few readings to the same person's new sentences. One
model memorized the permitted readings exactly while failing on new sentences.
Training on tasks makes the desired relationship part of the loss rather than
only a later evaluation condition.

The first bounded comparison uses the same random IPA initialization for both
methods. On real recordings, the meta learner adapts to almost entirely blank
paths while the supervised control learns nonempty phone sequences. Therefore,
the second comparison starts both methods from that partially trained supervised
checkpoint. This tests the post-calibration objective after basic CTC alignment
has formed. The common initializer still makes substantial source-query errors;
it has not already memorized the source material exactly. Target-person weights
are never used as an initializer. This revision follows observed failure of the
random initialization, rather than preserving it as a permanent design rule.

Reuse the existing motion loading, augmentation, pronunciation contract, temporal
model and CTC machinery; there is no second observation format or decoder.

Support-only statistics are part of the task. Query motion contributes neither
its mean nor its scale. The same restriction is used in the supervised control
so that a change in normalization cannot explain the method comparison.

The supervised control performs the same support and query backward passes but
updates persistent source weights directly. This matches data and gradient
computation counts. It does not make its optimizer trajectory identical to MAML;
that difference is the behavior under investigation.

## Observation and selection

The evidence-probability interpretation and future selection protocol are refined
by [ADR 0035](0035-visual-evidence-and-language-priors.md). The observations below
describe the original v0.7 experiment; its reported selection remains historical.

Record phone error and sequence length alongside loss before and after support
updates. A measured weight intervention in the existing recognizer changed CTC
loss by scaling logits while leaving greedy phone errors unchanged. Therefore,
CTC reduction cannot select the final candidate by itself.

Parameter-group update norms and support-update/query-gradient alignment make
harmful or ineffective adaptation detectable without attributing every error to
a named neuron. These diagnostics select concrete hypotheses for separate weight
interventions. They do not claim that a gradient correlation proves causation.

## References

- Finn, Abbeel and Levine, [Model-Agnostic Meta-Learning for Fast Adaptation of
  Deep Networks](https://proceedings.mlr.press/v70/finn17a.html), ICML 2017.
- Nichol, Achiam and Schulman, [On First-Order Meta-Learning
  Algorithms](https://arxiv.org/abs/1803.02999), 2018.
- Raghu et al., [Rapid Learning or Feature Reuse? Towards Understanding the
  Effectiveness of MAML](https://arxiv.org/abs/1909.09157), ICLR 2020.
