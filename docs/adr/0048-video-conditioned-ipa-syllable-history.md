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
