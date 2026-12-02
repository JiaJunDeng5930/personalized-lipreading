# 0048 — Keep visual evidence in the history of an IPA decoder

## Decision

An emitted IPA syllable can have several internal representations in a
pretrained visual decoder. On known development recordings, the visual
readout already distinguished pronunciations that the fixed IPA syllable
embedding in ADR 0047 lost. For each emitted syllable, the new decoder
sums its components' probabilities. Within the chosen syllable it uses
their conditional probabilities to average their embeddings. The next
decoder step therefore sees both the pronunciation and what the video
indicated about its realization. The hidden state is deterministic for a
given video and IPA syllable history.

The visual encoder also supplies frame probabilities over the same
syllables and a blank. For each possible extension, CTC sums the probability
of alignments that first reach that extended prefix. Adjacent identical
syllables require an intervening blank. The stop probability sums complete
alignments for the current prefix. At every step the decoder multiplies
attention probabilities to the power 0.70 by CTC probabilities to the power
0.30, then normalizes over the next syllable and stop. This gives a
distribution over finite sequences. More than one syllable path can render
the same IPA. The beam proposes strings, and the reported probability of
each string sums **every** syllabification. The saved video posterior also
supports scoring a string outside that beam.

The importer maps Mandarin rows of the pinned ViSpeR readout to the project's
broad IPA inventory. Known readings can supervise individual components
while fitting the personal parameters. Query inference consumes video
observations and previously emitted IPA. This checkpoint covers 398 Mandarin
syllables without lexical tone. The project also requires English, mixed
speech and tonal attributes. Those require trained coverage in the readout.

## Reproduction

`component-import`, `component-adapt`, `component-predict` and
`component-score` in `scripts/duration_ipa.py` implement the sequence above.
The source checkpoint records the SHA-256 hashes of its backbone and capture
stem. A personal checkpoint records its source and the known recording IDs.
The query manifest carries speaker and observation paths. A failed capture
stays in the prediction manifest and is scored as an empty sequence by
`scripts/evaluate_ipa.py`.

The personal fit caches six frozen visual layers, accumulates gradients
one recording at a time, and recomputes individual upper visual blocks
during backpropagation. `component-score` reads the saved encoded video
without materializing the visual trunk.

## Open development recordings

On the same 52 recordings from speakers 158 and 019, the previous personal
IPA model made 1,568 edits in 5,682 reference phones (27.60%). Importing the
archived visual adapters for the same known readings and using the
video-conditioned decoder gave 989 edits (17.41%). The three component
counts were 425/2,315 on the original 20 queries for 158, 192/1,187 on the
12 additional queries for 158, and 372/2,180 on the 20 queries for 019.
All 52 predictions were present. This comparison changes the readout and
the personal fitting objective together.

Starting from the shared source model, the public `component-adapt` command
fit the 17 known readings for 158. Its 32 queries gave 658/3,502 (18.79%),
compared with 991/3,502 for ADR 0047. The archived personal adapter on
those same 32 queries gave 617/3,502. These two personal checkpoints have
different fitting histories.

## Two views of the same camera recording

A second crop aligns five dlib landmarks after smoothing over up to six
observations on each side. It samples the nearest distinct source frames at
25 Hz. The native view retains the original presentation times. The two
views share an IPA prefix and keep separate attention and CTC states. Their
next-syllable probabilities are combined by a normalized geometric mean.
Each view can therefore support a different local reading while producing
one distribution over complete IPA sequences. Both observations must have
the same raw-video digest.

For the 20 original queries from speaker 158, the native view gave 425
edits, the alternate view gave 401, and pooling them gave 386. On the 20
queries from speaker 019, pooling gave 358 edits versus 372 for the native
view. Together the paired views made 744/4,495 errors (16.55%). These open
comparisons used the archived personal parameters and calibration counts
above. If one capture fails, the remaining view supplies the distribution.
The prediction reports which views were available. Losing both yields a
failed prediction.

## Independent Mandarin visual encoder

Two crops still share the same visual encoder. On the original 20 queries
from speaker 158, switching the second crop to an independent encoder
recovered 64 reference phones missed by the ViSpeR crop pair. The ViSpeR
crop pair recovered 72 missed by the native-plus-independent pair. Each
comparison used the same known readings and camera recordings.

The independent model is the published CNVSRC 2025 multi-speaker visual
baseline. Its own mouth-image stem and twelve encoder blocks supply frame
evidence. Its attention and CTC readouts map 4,465 Chinese character
components to 397 shared Mandarin IPA syllables. The remaining syllable
has a separately initialized low-probability component. Calibration fits
low-rank projections and a channel-wise affine transform on known
readings. At query time each model weighs the possible next IPA syllable
and the possibility of stopping. The normalized geometric mean gives
the two-crop ViSpeR distribution weight 0.65 and the CNVSRC distribution
weight 0.35. The saved video evidence retains all three numerical
representations so that an arbitrary IPA string can be scored again.
[CNVSRC model and vocabulary](https://github.com/liu12366262626/CNVSRC2025)

On those 20 open queries, pooling the two ViSpeR crops gave 386 edits.
Pooling the native crop with CNVSRC gave 385. Combining all three gave
347 edits in 2,315 reference phones (14.99%), with 235 substitutions,
77 deletions and 35 insertions. All 20 recordings returned predictions.
The two known speaker adapters used the same 17 readings. The open
comparison used a beam of eight and proposed four completed syllable
paths for exact IPA rescoring.

The same weights and search settings gave 315 edits in 2,180 phones
(14.45%) on the second development speaker, 019, after 21 known readings.
There were 203 substitutions, 76 deletions and 36 insertions on the 20
recordings. The paired crops had given 358 edits on these recordings.
Across the two speakers the three visual inputs gave 662/4,495 (14.73%),
compared with 744/4,495 for the crop pair. Reaching strictly below 10%
on this pool requires a further 213 fewer edits.

On a new speaker (018), processing 16 raw known recordings containing
160.53 seconds of speech and saving both personal parameter sets took
463.73 seconds on the Apple M5 CPU. The primary parameters were on disk
at 405.24 seconds. These timings start with the recorded files already
available and an empty observation cache. Whole-machine memory peaked
at 16.33 GiB on the completed run, with zero additional swap-out. An
earlier attempt stopped at the 18.8 GiB memory threshold.

## Frozen evaluation after enrollment from raw video

Six people outside source training enrolled with 14–20 known recordings
each, totaling 150–164 seconds of recorded material per person. Each then
contributed 20 different query recordings. The compared methods used the
same query videos in each cohort. Video predictions were sealed before
reference scoring. The numerator is the sum of insertions, deletions, and
substitutions in the first IPA prediction. All 120 queries returned an IPA
sequence and had all three visual inputs available.

| Unseen speakers | Reference phones | Previous model | Two crops | Two crops and independent encoder |
| --- | ---: | ---: | ---: | ---: |
| 027, 040, 190 | 7,286 | 2,410 | 1,604 | 1,571 |
| 018, 165, 185 | 7,105 | 2,101 | 1,441 | 1,459 |
| All six | 14,391 | 4,511 (31.35%) | 3,045 (21.16%) | 3,030 (21.05%) |

The final method made 2,017 substitutions, 623 deletions and 390
insertions. Across speakers the error rate ranged from 342/2,404
(14.23%, speaker 190) to 621/2,143 (28.98%, speaker 040). Adding the
independent encoder removed 33 errors in the first cohort and added 18 in
the second. The combined comparison against the previous model removed
1,481 errors. A further 1,591 fewer errors would be needed to meet the
strict 10% target on these recordings.
[Per-speaker counts and prediction digests](../evaluations/mandarin-ipa-six-speakers.json)

## Personal evidence for a sparsely observed syllable

A speaker's short enrollment covers some syllables repeatedly and leaves
others unheard. At each predicted IPA prefix the shared and personal models
can therefore contribute different amounts of evidence for different next
syllables. For a syllable heard `n` times in the prescribed readings, the
personal log probability receives weight `0.30 + 0.70 * n / (n + 1)`. An
unheard syllable receives 30% personal weight, one observation gives 65%, and
three give 82.5%. Every complete reading supplies an ending. The fitted rule
gives the end decision personal weight `1 - 0.70 / 10001`. The decoder
normalizes the combined next-step probabilities before extending the prefix.

With freshly fitted personal parameters and the same three visual inputs,
the ordinary decoder made 401/2,315 errors on development speaker 158 and
339/2,180 on speaker 019. Weighting by the enrollment counts gave 375 and
306 errors respectively (681/4,495, 15.15%). Each comparison used the same
20 queries per speaker and all 40 predictions were present.

Supply the same known-reading manifest used for personal calibration to
`component-predict --calibration-readings` to enable this rule. The saved
posterior includes the counts and the shared and personal encodings of each
available ViSpeR crop. The independent visual features can be shared by its two
readouts. `component-score` reconstructs the distribution from that
posterior and the corresponding checkpoints.

After the six-speaker references had been opened, we applied the rule selected
on the two development speakers to the same 120 query videos and retained all
120 predictions. Both methods used the same personal parameters, three visual
inputs, beam of eight, and up to eight completed paths for IPA rescoring.

| Speaker | Reference phones | Ordinary enrollment | Weighted by known syllable counts |
| --- | ---: | ---: | ---: |
| 027 | 2,739 | 608 | 593 |
| 040 | 2,143 | 621 | 630 |
| 190 | 2,404 | 342 | 330 |
| 018 | 2,263 | 436 | 423 |
| 165 | 2,572 | 461 | 419 |
| 185 | 2,270 | 562 | 564 |
| All six | 14,391 | 3,030 (21.05%) | 2,959 (20.56%) |

The weighted predictions contained 1,955 substitutions, 610 deletions and
394 insertions. Speaker 165 contributed 42 of the 71 fewer edits. The two
three-person cohorts gave 1,553/7,286 and 1,406/7,105 respectively.
[Paired counts and prediction hashes](../evaluations/mandarin-ipa-six-speakers.json)

## Which reference phones the saved hypotheses cover

After scoring the six speakers, we checked whether choosing differently among
the saved hypotheses could reach the 10% target. Selecting the best complete
sequence with access to the reference gave 2,716 errors from the eight
three-input predictions per recording. Adding the eight two-crop predictions,
the eight single-crop predictions and the previous model's first prediction
brought that minimum to 2,466 errors in 14,391 reference phones.

We then aligned every hypothesis to the three-input model's first prediction.
At each phone and each intervening gap we allowed any aligned alternative,
including a deletion. The minimum edit distance through this graph was 1,593
(11.07%) even when the reference selected each local alternative. The target
on these recordings allows at most 1,439 errors. A decoder needs additional
phone alternatives or different alignments to close that gap. Choosing the
most heavily supported alternative at each position without the reference
gave 2,977 errors (20.69%). The full counts for each set of hypotheses are
in the [six-speaker evaluation](../evaluations/mandarin-ipa-six-speakers.json).

Several paths through the four sets of hypotheses attain the same 1,593
edits. Among these we chose the path with the greatest product of the
observed support for its local choices. It had 964 substitutions, 410
deletions and 219 insertions. Substitutions or deletions affected 853 of
5,393 reference syllables. Of those 853, 597 retained at least one reference
phone and 256 lost or replaced every phone. In 530 cases an adjacent syllable
also contained an error. This breakdown uses the reference
to locate the gaps left by the existing visual predictions.

We also gave the same three-input model the correct preceding IPA before
every next-syllable decision on all 120 recordings. Concatenating its first
choices produced 2,560 errors in 14,391 phones (17.79%), down from 3,030
with its own preceding predictions. The correct syllable ranked first at
4,138 of 5,393 positions and among the first eight at 5,176 (95.98%).
The model frequently assigned probability to the correct sound and still
ranked another sound higher, even with the preceding pronunciation supplied.
Both the reference prefix and the position count were available during this
diagnosis. The per-speaker counts are in the
[six-speaker evaluation](../evaluations/mandarin-ipa-six-speakers.json).

## Timing the known readings from audio

On the 40 open development recordings we replaced the timing of the known
readings with acoustic measurements of Mandarin initials and finals. Query
recognition used the same videos and the same three visual inputs.
The resulting personal models made 402 errors on speaker 158 and 338 on
speaker 019. Ordinary enrollment had given 401 and 339 respectively, for
the same total of 740 in 4,495 reference phones. Holding the timed training
loss fixed on speaker 158 gave 402 errors with either the earlier word
intervals or the new phone intervals. We retained ordinary enrollment.

## Continuing source training on new recordings

The ViSpeR encoder's upper six blocks and its decoder trained for one
additional pass on 1,024 previously unused training videos and 256 replay
videos. The independent Mandarin encoder kept its original weights.
Fitting used all 1,280 recordings in 644 updates, took 8 min 32 s on the
M5 CPU and reached 17.85 GiB of used system memory. The resulting source
checkpoint has SHA-256
`c9db0db8988ac150325dff22c3549c38aeb80dc52af53babf17113b2c982d3b3`.

Each source was personalized on the same known readings. Both development
speakers then supplied 20 different query videos, with all 40 first-choice
predictions present in each comparison.

| Visual source and enrollment | 158, 2,315 phones | 019, 2,180 phones | Both, 4,495 phones |
| --- | ---: | ---: | ---: |
| Original, ordinary | 401 | 339 | 740 (16.46%) |
| Continued, ordinary | 406 | 311 | 717 (15.95%) |
| Original, weighted by known syllables | 375 | 306 | 681 (15.15%) |
| Continued, weighted by known syllables | 371 | 300 | 671 (14.93%) |
