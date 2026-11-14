# 0035 — Preserve visual ambiguity and assign language priors to the LLM

## Decision and scope

The desired 3D-to-IPA interface expresses the evidence supplied by visible
articulation. Linguistic preferences belong to the downstream ordinary LLM.
Physical temporal cues, including coarticulation, remain useful observations.

For a local comparison with matched speaker, view and physical articulation
conditions, let `L(phi) = p(visible motion | phi, conditions)`. The evidence ratio
for two visually indistinguishable alternatives is one. A probability-like
display is defined using declared reference weights:

`q0(phi | motion) = pi0(phi) L(phi) / sum_j pi0(j) L(j)`.

Equal reference weights and two exhaustive, equally supported alternatives give
0.5 each. Extra alternatives retain their own mass. Detectable differences may
give unequal evidence. Natural language frequency is not the reference weight.
This local formulation is not permission to multiply overlapping windows as
independent evidence for a complete sentence.

The current weights were trained on natural reading data. Their CTC posteriors
remain explicitly labeled as model posteriors. This release changes transport
and probability evaluation; it does not certify the weights as prior-free.

## Why the previous handoff is insufficient

The v0.7 Mandarin blind handoff supplied three complete IPA sequences although
the full frame distribution was saved separately. A collection of local
ambiguities can imply exponentially many sequences: twelve independent binary
choices produce 4,096 paths, of which three retain only 3/4,096 probability.
Renormalizing those three candidates hides this loss from their displayed
conditional weights. The new handoff retains the complete existing CTC
distribution; candidates are a convenience summary.

Frame evidence is not a sequence of independent phone positions. CTC blanks,
repeats and alternative alignments change both the phone sequence and its length.
Keeping the original frame distribution with its collapse rule preserves that
model's complete sequence distribution without inventing word boundaries or
increasing the beam indefinitely. This is lossless transport under the current
model, not a claim about real-world correctness.

## Why hard phone error cannot be the main evidence score

On balanced, indistinguishable alternatives, 0.5/0.5 and 0.999/0.001 can have the
same 50% hard error. Their expected negative log scores are approximately 0.693
and 3.454. Thus a hard decision score alone fails to reward the required behavior.
An exact complete-sequence log score provides a public probabilistic diagnostic.
No finite candidate list or candidate-conditional normalization enters it.

This extends ADR 0032's post-calibration objective and refines its selection
discussion. The important score is measured on unseen queries **after** the
allowed personal reading update. A fixed, balanced comparison protocol is
needed to evaluate reference-distribution evidence; a lower NLL on ordinary
natural sentences alone does not demonstrate removal of linguistic bias.
Whole-chain Chinese character error remains the final acceptance metric.
Historical final selections and reported errors are not retrospectively changed.

## Implications for the next training experiment

Use controlled readings that balance target alternatives within matched
neighboring articulation conditions, mixed with natural readings for motion
coverage. Keep personal support and query material separate and charge the same
few-minute reading budget. Compare the post-update probability score on fixed
queries across unseen speakers. Existing one-hot CTC supervision is not by
definition incompatible with ambiguity: balanced indistinguishable observations
favor equal probabilities under log loss. The sampling distribution and the
available context paths also determine what the model learns.

A bounded temporal encoder can exclude far-away words by construction. It does
not eliminate linguistic correlations within its window. Controlled context
comparisons must therefore separate real coarticulatory changes from label
co-occurrence. Do not assign fixed universal viseme equivalence classes, force
all difficult cases to uniform outputs, or divide CTC frame outputs by unigram
phone counts and declare the result a visual likelihood. Each would impose
unverified assumptions on the evidence.

## References

- Saenko, Livescu, Glass and Darrell, [Articulatory Feature Based Visual Speech
  Recognition](https://publications.csail.mit.edu/abstracts/abstracts05/saenko/saenko.html),
  2005. Visible articulator evidence separated from pronunciation modeling.
- Files et al., [Visual speech discrimination and identification of natural and
  synthetic consonant stimuli](https://pmc.ncbi.nlm.nih.gov/articles/PMC4499841/),
  2015. Traditional viseme classes need not be strictly indistinguishable.
- Zhao and Bell, [Regarding the existence of the internal language model in
  CTC-based E2E ASR](https://www.research.ed.ac.uk/en/publications/regarding-the-existence-of-the-internal-language-model-in-ctc-bas/),
  2025; Yang et al., [Label-Context-Dependent Internal Language Model Estimation
  for CTC](https://www.isca-archive.org/interspeech_2025/yang25j_interspeech.html),
  2025. Different empirical results caution against inferring an internal
  language model's strength from the CTC objective alone.
- Gneiting and Raftery, [Strictly Proper Scoring Rules, Prediction, and
  Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf),
  2007. Probability forecasts require scores that reward truthful uncertainty.
