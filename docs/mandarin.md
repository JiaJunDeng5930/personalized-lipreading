# Mandarin motion recognition

The Mandarin entry point consumes the same reconstructible FLAME motion as the
English pipeline. A source model is trained on source speakers, then adapted to
one person from recorded reading whose charged duration is at most the requested
budget. It exports uncertain pronunciation sequences for an ordinary language
decoder. This interface does not claim a 5% end-to-end result.

Install the project's `mandarin` extra. Run commands from the project root with
`PYTHONPATH=src` (or install the project as an editable package). IPA is the
default target. For the base objective that evaluates new sentences **after**
short personal calibration, use [the episodic training workflow](phone-meta.md).
The commands below provide the shared label, supervised initialization,
prediction and scoring interfaces.

```bash
python scripts/mandarin.py labels --text '音乐和旅行' --unit ipa

python scripts/mandarin.py --threads 1 train \
  --manifest source.jsonl --output work/mandarin/source \
  --unit ipa --architecture temporal --source-normalization speaker --steps 1200

python scripts/mandarin.py --threads 1 train \
  --manifest calibration.jsonl --output work/mandarin/personal \
  --base work/mandarin/source/checkpoint.pt \
  --unit ipa --steps 600 --budget-seconds 300

python scripts/mandarin.py --threads 1 predict \
  --manifest query.jsonl --checkpoint work/mandarin/personal/checkpoint.pt \
  --output work/mandarin/predictions

python scripts/mandarin.py evaluate --unit ipa \
  --manifest private_references.jsonl \
  --predictions work/mandarin/predictions/predictions.jsonl \
  --output work/mandarin/pronunciation_metrics.json
```

## Inputs

A training JSONL row has `id`, `speaker`, `split`, `features`, `text`, and optional
`duration_seconds`. `features` points to a motion NPZ produced by the identified
SMIRK geometry extractor. The NPZ contains expression `[T,50]`, pose `[T,6]`,
timestamps `[T]`, and extractor metadata. Only expression and jaw pose enter the
recognizer. Query JSONL needs only `id`, `features`, and an optional `split` for
selection. Query transcript/audio/boundary fields are never model inputs.

The optional `mesh_features` field selects an existing 512-dimensional, 50 Hz
mesh-speech prior cache. Keep `features` alongside it: the loader checks that the
prior cache was extracted from that exact FLAME recording and binds its backbone,
FLAME decoder, and source reconstruction identities. Both representations share
the same pronunciation target, training loop, reading budget, and query interface.

Without `--base`, only `split=train` rows are used. With `--base`, only
`split=calibration` rows are used and exactly one speaker is required. Every
selected recording is charged its full duration plus
`--prompt-overhead-seconds` (default one second). The checkpoint records the
geometry identity, pronunciation alphabet, normalization statistics, input
manifest hash, and actual training IDs.

`--initialize` continues source learning from a compatible Mandarin checkpoint,
preserving all learned weights. It uses a fresh optimizer and records the donor
hash. This allows source training to overlap extraction of later source batches;
it does not turn source rows into personal calibration or bypass a reading budget.

`--architecture history-ctc` trains an IPA temporal model that uses the video and
each candidate's last emitted phone to predict the identity of a new phone. The
model keeps the CTC clock for blanks and continuing phones. To start from an
existing temporal IPA checkpoint, pass `--architecture history-ctc` with
`--initialize` or `--base`. The new head initially assigns the same sequence
probabilities as the visual model; the sequence loss trains the two parts
together. Add `--freeze-visual` to an initialized model to fit just that head
while preserving the visual projection and using it in evaluation mode.
`predict` exports a compact anonymous IPA candidate list and a
lossless history posterior in `posteriors/`. The posteriors give exact sequence
scores even for candidates omitted by search.

For direct-motion `history-ctc` inputs with `detector_status`, absent detections
and their replacement motion are excluded at train and query time. A temporal
position can use the valid observations in its actual encoder support. When no
valid observation reaches it, the available nonblank probability is neutral
over phone identities, with CTC's repeat constraints. The blind payload reports
these intervals in `frames_without_visual_support`. Legacy caches without a
status field and separately derived mesh caches retain their prior input
behavior.

`--unit ipa` uses 42 broad IPA segments and the CTC blank. Affricates and their
aspiration remain atomic, for example `t͡ɕʰ`; vowel transitions use successive
segments. The inventory is fixed by a pinned pronunciation resource, independent
of source, calibration and query texts. Phrase pronunciation lookup is converted
to IPA before creating training labels. Tone and syllable boundaries are not
predicted. These are dictionary transcription conventions, not measured narrow
acoustic annotations or evidence of universal language coverage.

The explicit `initial_final`, `syllable` and `tonal_syllable` modes reproduce the
earlier Mandarin experiments. Their symbols, weights and error denominators do
not become IPA when loaded. The tonal mode uses dictionary lexical tone 1–5 and
does not account for surface tone sandhi. Digits and Latin words in label text
must first be written as their intended spoken Chinese. Punctuation and spaces
are not labels.

Optional `syllable_spans` contains objects with `start`, `end` (seconds), and
`text`, aligned using only the selected recording's audio and known script.
Each also has `char_start` and `char_end`, a half-open range into normalized
Chinese text. Targets use the whole-script reading at those indices, so a
polyphonic character retains its phrase pronunciation inside a short window.
`--span-weight 0.3` enables auxiliary CTC on short aligned intervals; default zero
keeps the whole-sentence control. An explicitly requested span-supervised run
fails when selected recordings lack these observations.

`--span-warmup-steps N` uses only the aligned short-window objective for the first
`N` of the requested `--steps`, then restores the full-sentence objective. This
curriculum targets the observed blank/alignment-learning plateau and avoids
running the expensive long-sequence network during its short-window phase.
`N` may equal `--steps` for a measured short-window-only comparison. It does not
reduce the charged duration of the full source/calibration recordings.

## Outputs

Training writes `checkpoint.pt`, `run.json`, and progress `trace.jsonl`.
It atomically replaces one `latest.pt` every 100 updates after a real memory-limit
interruption exposed the cost of losing an entire run. `completed_steps` records
the saved progress. Source recovery can use `--initialize latest.pt` and personal
recovery can use `--base latest.pt`; both start a fresh optimizer and must be
reported as continued runs, rather than bit-identical uninterrupted training.
Inference writes:

- `predictions.jsonl`: original IDs, retained pronunciation sequence, modeling
  units, unconstrained greedy units, and artifact paths.
- `posteriors/*.npz`: complete `log_probs [T,C]`, `symbols [C]`, and timestamps.
- `blind_payloads/*.json`: opaque IDs, pronunciation candidates and, for IPA,
  the complete CTC distribution, without query transcript, speaker, audio,
  video path, or reference word boundaries.
- `private_id_map.json`: evaluation-only opaque-to-original ID mapping.

The IPA decoder uses lexicon-free CTC prefix search, retains the greedy sequence,
and rescores each retained sequence with the full CTC probability. Its blind
payload uses `lip3d.ipa-evidence.v1`. Alongside candidate summaries, its
`ctc_lattice` contains `symbols`, `blank_index=0`, `timestamps_seconds`, and the
complete `log_probabilities [T,C]`. Values are natural logarithms; JSON `null`
means negative infinity (zero probability). No frame, symbol or path is removed,
and values are not rounded or renormalized. Complete-sequence probability is the
sum over frame paths that collapse to that sequence: first merge consecutive
identical symbols, then remove blank. A blank is an alignment symbol, not a
predicted phone or an observed silence interval. Repeated phones separated by a
blank remain separate phones.

These probabilities retain their **CTC model posterior** meaning. Export does
not establish that the trained encoder is free of language priors. It does not
assign equal probabilities to a fixed list of supposedly indistinguishable
phones or divide by corpus phone frequencies. The ordinary language decoder
receives every alternative supported by the current model and applies its own
linguistic reasoning. It must not treat frames as independent phoneme positions.

Candidate weights are normalized only over the displayed complete sequences;
`retained_sequence_probability_mass` refers only to those candidate summaries,
not to the complete lattice. They are not empirical correctness probabilities.
Passing just a few candidate strings discards the alternatives still present in
the lattice. Historical syllable modes retain their dictionary-syllable decoder.

Previously saved IPA posterior files can be exported without running the video
or neural model again. This command needs only NumPy and the project source:

```bash
PYTHONPATH=src python scripts/ipa_evidence.py export \
  --posterior work/mandarin/predictions/posteriors/recording.npz \
  --id anonymous-query --output work/evidence.json
```

The exporter accepts the existing NPZ keys `log_probs`, `symbols`, and
`timestamps`, and writes the same complete-lattice fields used by `predict`.
It copies only these arrays and the supplied anonymous ID, never unrelated NPZ
metadata. This export has no complete-sequence candidate summaries because it
does not run a beam search.

Evaluate Chinese text by character edits under a fixed normalization policy,
and report a fixed-segmenter word error rate separately. Pronunciation error is a
diagnostic metric with a different denominator, not a replacement for text error.
For IPA, the public `evaluate` command reports `phone_error`,
`unconstrained_greedy_unit_error`, and per-recording predicted/reference lengths.
It does not report a syllable score. Historical modes retain their syllable and
modeling-unit scores. Missing predictions count as deletions. References enter
only this separate scoring command, never the `predict` command.
