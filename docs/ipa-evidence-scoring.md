# Score the retained IPA probability distribution

The public scorer evaluates complete exported CTC evidence against reference IPA
tokens. It uses the probability of the reference sequence after summing every CTC
alignment, including blank and repeated-symbol paths. Candidate lists and their
conditional probabilities do not enter the score.

```bash
PYTHONPATH=src python scripts/score_ipa_evidence.py \
  --manifest private_ipa_references.jsonl --output work/ipa_score.json
```

Each manifest line is an object:

```json
{"id":"anonymous-query-1","evidence":"evidence/query-1.json","tokens":["l","ɤ"]}
```

`evidence` is relative to the reference manifest's directory, or an absolute path.
Its `id` must match the reference row. Use the `lip3d.ipa-evidence.v1` JSON from
`scripts/ipa_evidence.py export` or IPA `scripts/mandarin.py predict`. For a
`history-ctc` checkpoint, use the prediction's `posteriors/*.npz` file, which
contains the per-state transition distribution and the anonymous ID. Reference
tokens must name nonblank symbols in that file. An empty token list denotes
the empty CTC sequence. Reference tokens enter only this evaluation command.

## Interpretation

The output includes the number of queries and reference phones, each query's
log probability and negative log likelihood, their total, and two aggregates:

- `mean_sequence_nll`: mean negative natural log probability, giving every
  query equal weight. Lower is better. Use the same independent query set when
  comparing models after the same permitted personal-calibration budget.
- `nll_per_reference_phone`: the same total divided by the corpus's total
  reference phones. This is a useful scale for a fixed corpus; it does not
  individually normalize each sentence or change the ranking on that corpus.
  If all references are empty sequences this field is `null`, while the
  sequence score remains defined.

For equally frequent, visually indistinguishable two-way alternatives,
probabilities 0.5/0.5 have mean log loss `0.693147`; 0.999/0.001 have mean log loss
`3.454378`. Their hard argmax accuracy can both be 50%. The probability score
therefore distinguishes justified ambiguity from unsupported confidence.
Gneiting and Raftery explain this property of
[strictly proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).

The scoring distribution matters: ordinary, unbalanced text rewards its own
language frequencies. To assess visually grounded ambiguity, fix a reference
distribution and collect balanced contrasts with matched speaker, view, and
neighboring articulation. A lower score on natural recordings alone does not
show that linguistic priors have been removed. Keep the short-calibration
support recordings separate from these query recordings and report their
actual reading budget.

These probabilities remain **model posteriors**. Neither the new transport format
nor this score converts them into prior-free visual likelihoods. Chinese CER
from the complete blind video-to-text chain still determines the 5% target.

## Failure and provenance

An empty manifest, mismatched IDs, invalid frame distributions, and reference
tokens outside the IPA alphabet fail explicitly. A reference sequence with zero
CTC probability has infinite log loss; the command fails without publishing a
new successful report, instead of clipping it to a finite value or excluding
that query. No result is saved until every query has been scored.

The report records SHA-256 hashes of the reference manifest and each evidence
file. Original evidence files are unchanged. CTC alignment sums reuse the
project's PyTorch-backed implementation with `zero_infinity=False`; see the
[PyTorch CTCLoss documentation](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CTCLoss.html).
