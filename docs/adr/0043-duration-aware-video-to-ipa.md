# 0043 — Recognize IPA from continuous video with explicit duration

## Status

Implemented as an experimental video-to-IPA entry point in
`scripts/duration_ipa.py`. The first frozen evaluation fell short of
the adoption targets. Its predictions and scores are indexed in the
local `work/experiments/README.md`.

## Inputs and output

The inference input is a timestamped video of a target speaker. Process the
video on its original timeline, including pauses and missing observations.
Combine mouth RGB features and pose-normalized 3D mouth motion in one visual
encoder before scoring any IPA hypothesis. The 3D estimate comes from the same
images. Supply its fit quality and mask unavailable geometry so the RGB
features remain usable on their own. Treat camera or tracking failure as
missing evidence for the affected observations.

Return a weighted directed acyclic graph with one start and one terminal
vertex. Each edge carries a log score and either an IPA unit or no label. A
complete path gives one sequence of units. The graph also carries the log
normalizer over all complete paths. A sequence probability sums the
normalized weights of all paths that emit that sequence, including paths
with different alignments. A consumer can request a finite list of
candidates with their sequence probabilities and the mass outside that
list. Searching for the candidates can be approximate. Score each returned
sequence against the full graph, deduplicate by canonical unit sequence,
and preserve the original probabilities. These are model posteriors. Their
empirical calibration requires measurement.

The initial search ranked very short sequences on development recordings
even when the graph's expected number of emitted units was much larger.
The search now uses the exact posterior expected count at each boundary
and the uncertainty of its unit identities to guide pruning. This affects
which candidates are discovered. Their exported probabilities and the
retained mass still use the full graph.

Use one versioned broad IPA transcription convention for Mandarin, English
and their mixture. A unit is a base segment or a transcribed nucleus plus
any attributes it carries. The same unit has the same identity across
languages. For example, `[pʰ]` is a consonant with aspiration, and
`[a˧˥]` is a nucleus with a rising tone. A nucleus transcribed as a
diphthong can carry one tone across its full span. Aspiration and tone use
the time of their carrier and can have their own visual scoring terms. A
known absence of an attribute is a value in the convention. An unknown
annotation accepts every compatible value. In Mandarin, the tonal target
is a broad contour of the uttered sound, including sandhi. A neutral-tone
annotation without a reliable contour constrains the compatible values
and can leave the contour unspecified.

Use the same inventory, unit parser and renderer for reference preparation
and consumers of the graph. The convention explicitly enumerates supported
multi-segment nuclei and is a new version of the segment-only inventory
in [ADR 0031](0031-ipa-segment-targets.md). The probability API keys sequences
by canonical units. If a consumer asks for the probability of a plain IPA
string without unit boundaries, use the union of all paths whose units
render to that string, so the result accounts for rendering collisions.

## Model and legal paths

Build one deterministic timeline for the clip before scoring it. Use its
media start and end and the frame timestamps within that half-open range.
Sort timestamps and resolve duplicates by keeping the first decoded frame
at a timestamp. Subdivide an interval longer than the configured maximum
step into equal steps with no new observation. This keeps a long camera
gap from creating an artificial limit of only a few emitted units in the
entire gap. An advance uses a frame's visual score only at its own
timestamp. Subdivision does not replicate the frame or extend its
evidentiary coverage. Carry RGB and geometry availability separately,
and keep advancing the clock through gaps. The timeline and availability
are fixed independently of the reference and of the computational batch size.

A visual feature uses an explicitly bounded range of raw frames. Any
tracking, stabilization or smoothing used to form that feature must also
respect the bound and give the same result when computed in batches.
Use a separate scoring operation at the start and end of a candidate IPA
unit. It queries observations within a bounded offset from that boundary
using the unit and local visual features. Sparse attention can assign zero
weight to a feature and has a zero-valued option for using none. Two units
can use the same transition frames. The bound on raw evidence includes
preprocessing and the encoder's receptive field. With no observations
in range, the visual score is zero. A zero attention weight excludes
that feature's contribution through the pooling operation. A raw frame
might also contribute to another selected feature, so verify claims
about excluded raw observations by varying them with the rest held fixed.
The useful ranges and actual attention behavior require measurement.

At a video time boundary, a path can be idle or have one open unit. A
computational step uses the next interval of recorded time. Boundaries are
latent positions for alignment and may differ across paths. They do not
assign exclusive ownership of raw frames to units. Use the following
transitions.

| Transition | Advance video time | Change in state and score |
| --- | --- | --- |
| Skip | One interval | Stay idle and apply the score for no emitted unit. An observed pause or silent mouth movement can take this path. |
| Start | None | Open a unit and apply its start score and the IPA transition bias, if enabled. |
| Hold | One interval | Keep the unit open. Add a local visual score and advance its duration by the recorded elapsed time. |
| Finish | None | Apply the end and duration scores, emit the unit once, and return to idle. |

The skip and hold operations use separate visual scores. A missing observation
contributes no visual score to either. A unit can remain open through a
camera gap and accumulate elapsed time there. Give available but irrelevant
observations a way to contribute exactly zero to a hold score, using a gate
computed from the open unit, the local feature and a phase derived from its
modeled age. A fully idle path emits the empty sequence.

The base configuration uses zero transition bias between IPA units. To test
an explicit IPA sequence prior, use a separately versioned configuration
with a smoothed first-order score over base units and train and score with
that same factor. It admits all supported units after any preceding base
unit, including at a language switch. The graph records which configuration
was used. Even with this factor disabled, learned scores can reflect the
training distribution. The separation of pronunciation and text in
[ADR 0035](0035-visual-evidence-and-language-priors.md) applies to both
configurations.

At each timestamp, a finite counter limits finishes without a time advance.
This permits ordered short units to share a sampling interval. A start
changes idle to open, and a finish increments the counter and changes open
to idle. Skip and hold reset the counter when they advance time. Order
vertices by time, then by the counter, then idle before open. Every edge
moves forward in that order. An idle state at the clip end has a zero-score,
unlabeled edge to the terminal vertex. The maximum time step and same-time
cap are sampling and computation choices to validate against target videos.

## State and scoring

Each path's future depends on the video, the time boundary, the same-time
counter, and the following phase state.

- Idle needs no phonetic history with the base configuration. With an explicit
  transition prior, it stores the preceding base unit or the initial marker.
  The prior score for the next unit uses only that marker or base unit.
- Open stores the full candidate unit and its start timestamp while the
  elapsed duration is below a threshold `D`. Once the duration reaches
  `D`, use a shared state for continued holds of that unit.

Compute each visual score from the fixed observations and the state at its
transition. Apply start scores at entry, accumulate hold scores directly as
edge weights, and apply finish scores on exit. Use a small set of
elapsed-time bins for hold scoring, with one shared rule at and beyond
`D`. This gives the scorer access to motion in different phases of a unit
while keeping a finite state. For duration `d`, interpolate a learned
finish term at `min(d, D)` and use a learned linear term for
`max(0, d - D)`. Charge the linear term as time advances beyond `D`,
including on the transition that first crosses `D`. The shared state
therefore has identical future scores for any two paths that enter it at
the same time. `D` determines where the duration model simplifies, and
units can continue for any recorded duration. A running visual summary
whose contents vary with the path would have to be part of the state
to allow exact merging.

The model has a finite number of active start times within `D` and one
shared older state per unit. Use log-sum-exp when combining arrivals at
the same vertex. Represent the complete graph by its timeline, unit
inventory, state rules, duration parameters and score tables. Store the
skip score per time, start and end scores per time and unit, hold scores
per time, unit and phase, and the shared prior if enabled. This allows
exact edge reconstruction without running the visual encoder or expanding
all edges. In the forward pass with a prior, first combine idle arrivals
by the proposed next base unit after charging the prior, then distribute
that sum to the base unit's possible attributed forms. This avoids
repeating the same preceding-to-next base sum for every form.

A long input may be computed in batches. Each time boundary belongs to one
batch, which processes all its same-time transitions once. Carry the open
and idle arrivals at the first unprocessed boundary forward. Include the
past and future observations needed by the bounded scorers before
finalizing their weights, and retain the score tables for completed
boundaries so the entire graph can still be queried. Batch size changes
scheduling, so chunked and whole-video runs should produce equivalent
scores up to floating-point tolerance.

## Training and adaptation

Train the visual encoder and graph scores jointly on continuous
speech with corresponding IPA references, including real language switches.
An IPA reference in the shared inventory can be supplied directly. Where
reference audio is available, transcribe the uttered sounds using the shared
convention. For enrollment with video and a known reading, use the prepared
IPA reference for that reading, allowing variants and leaving unverified
attributes unspecified. Existing segment-only targets supply partial
supervision after explicit conversion to the new convention, or need
relabeling when the conversion is ambiguous. Timestamped unit boundaries
are latent. Include clips with true silence or non-speech movements and
empty references. For multiple acceptable pronunciations or partial
attribute labels, use an acceptor that counts each compatible canonical
sequence once.

For video `V`, let `Z(V)` sum the exponentiated scores of all complete
paths. Let `Z(V, y)` sum them over paths accepted by reference `y`. Minimize
`log Z(V) - log Z(V, y)`. Use the same transition scores for training and
inference. Compute the denominator with a forward pass over the graph and
the numerator with the same pass augmented by the reference position or
acceptor state. When two paths have different reference states, retain
them separately for that pass. Check reachability of every supervised
reference in this graph. Report unsupported labels and an empty graph
intersection as distinct data errors, with the clip and reference
identified. Check the maximum time step and emission cap on the corpus
if valid references cannot fit. For training in batches within a clip,
preserve the gradient through carried states or recompute the necessary
forward states during differentiation.

Audio-derived occupancy and event probabilities from a source-only
visual IPA teacher can warm up the local scorer or provide auxiliary
training losses. Every legal alignment remains available to the
sequence objective. An optional context operation in the interval scorer
uses sparse weights within a specified time radius and can select no
additional evidence. An optional compiled CPU pass computes the same
partition and the gradient from expected edge counts. The PyTorch pass
provides a reference implementation and fallback.

For personal fitting, cache the frozen RGB and geometry features, and
update only small parameters in the visual scoring layers and the
speaker's duration model. Keep the IPA inventory and transition scores
shared. Select the base model by performance on new sentences from held-out
speakers after the same short adaptation procedure. Time adaptation from
the user's input recordings through the saved personal parameters,
including feature extraction and target preparation.

## Checks before adoption

- Enumerate paths on a small graph and check the forward sums, including
  the empty sequence, repeated units, simultaneous sampling of short
  units, and multiple alignments for one IPA sequence.
- Compare a short and long unit with similar shapes. Check the duration
  score on both sides of `D`, including a hold that crosses the limit
  within a variable frame interval. Compare merged and unmerged path
  sums on the same input.
- Test a visible non-speech movement between units and a gap due to camera
  failure within a unit. The former has an idle path and the latter allows
  the existing unit to continue. Also check that a multi-unit reference
  fits in a long gap without a visual contribution from a repeated frame.
  Check that the same input scores equivalently when computation splits
  inside either case or at a boundary with several same-time finishes.
- On held-out Mandarin, English and mixed clips, measure IPA sequence
  error, reference sequence negative log likelihood and candidate
  coverage, including visually ambiguous sounds and tone. Use matched
  conditions to choose the context range and check what the scorer uses.
- Measure wall time on the target consumer device under a 5–10 minute
  fitting budget with unseen speakers and disjoint sentences. Assess the
  project-wide target of under 5% character error on the final text separately
  from the IPA-stage metrics.

## Running the implementation

`capture` takes JSONL rows with `id` and `video`. It records native
frame timestamps and mouth appearance with an optional five-frame ViSpeR
visual stem. Pass `--geometry-checkpoint` to also capture SMIRK geometry.
For a checkpoint that uses only mouth appearance, pass `--appearance-only`
to skip SMIRK entirely. The cache still records separate availability
masks and marks geometry unavailable in every frame in that mode. The
capture and training recipes need matching appearance features. A supplied
media duration sets the terminal boundary. Where the decoder has no
reliable terminal duration, capture estimates it from the available
frame and rate metadata.

`train` and `adapt` read captured observations plus an `ipa` array
of canonical units. An `ipa_variants` array can contain several whole
references. A nested array at one position gives the compatible units
for that position. `train` takes a versioned inventory as a JSON array
of canonical units. `adapt` takes the shared checkpoint and the user's
known readings. Each adaptation run records its computation time.

`predict` accepts query observations and a checkpoint. It emits one
manifest row for every query, a compressed graph for each successful
query, and search-ranked sequences with exact graph probabilities.
`score` takes a graph and either canonical units or a rendered IPA
string. The graph stays available when the shortlist omits most of the
posterior mass.

`scripts/evaluate_ipa.py` scores the first sequence from `predict` for
each frozen query against an array of reference IPA units. It reports
corpus substitutions, deletions and insertions, counts failed and missing
queries as empty hypotheses, and records the digests of both inputs.

`text_requests` exports the shortlist and its omitted mass under
opaque IDs for a separate language model. The ID map stays with the
evaluator. The text scorer counts every frozen query, including queries
for which capture or pronunciation failed.

## References

- [Articulatory experiments on anticipatory lip rounding](https://pubmed.ncbi.nlm.nih.gov/21303015/)
- [Visual discrimination of vowel duration](https://pubmed.ncbi.nlm.nih.gov/19778390/)
- [Visual discrimination of consonants](https://pmc.ncbi.nlm.nih.gov/articles/PMC4499841/)
- [Visual cues for Mandarin lexical tones](https://pubmed.ncbi.nlm.nih.gov/18397038/)
- [Marginalizing boundaries in segmental recognition](https://arxiv.org/abs/1603.00223)
- [Sparsemax](https://proceedings.mlr.press/v48/martins16.html)
