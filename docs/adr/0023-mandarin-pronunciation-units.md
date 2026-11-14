# 0023: Share Mandarin pronunciation units across reading and motion recognition

## Decision and reason

Personal calibration supplies only a few minutes of speech. A character classifier
would have thousands of output classes, and the same visible articulation can
correspond to many characters. The intermediate representation therefore remains
pronunciation evidence. Compare two learning units under the same source/person
split: canonical initial/final units and complete toneless Pinyin syllables.
This comparison separates the benefit of composing rare syllables from the cost
of emitting a longer CTC target. Both use the existing temporal motion network.

The alphabet is derived from pypinyin 0.55.0's complete pronunciation resource,
not the selected calibration or query transcripts. Phrase readings supply lexical
pronunciations. The pinned resource handles Pinyin's spelling conventions:
`y`/`w` are not extra initials, `ü` survives as `v`, and `iou`/`uei`/`uen` are
expanded in final units. Syllabic interjections such as `嗯` retain their own unit.
These are practical initial/final modeling units, not claims of narrow IPA labels.

Tone is a separate inference problem. The principal two experiments explicitly
mark tone as unobserved. A `tonal_syllable` label mode retains lexical tone for
diagnostics and later measured comparisons; it does not label inferred tone as
an observed property of the reconstructed face. Lexical tone labels do not
include context-dependent tone sandhi or an acoustic pronunciation correction.

Legal Pinyin syllables are a fixed pronunciation lexicon for CTC search. It contains
no characters, query vocabulary, sentences, or word frequency model. This
enforces initial/final composition during decoding without turning the task into
closed-set sentence retrieval. Export both the raw posterior and unconstrained
greedy path so the contribution of this constraint can be measured.

Source and calibration labels may include `syllable_spans` obtained by forced
alignment of their own audio and known script. Optional short-window CTC can
augment whole-sentence CTC or initialize emissions before whole-sentence
learning. The short objective avoids solving long alignments from random
emissions and substantially reduces update cost. However, a recurrent network
trained on reset short windows receives different context on a complete query;
the observed short-only model collapsed query length. A continuation therefore
needs a measured personal whole-sentence comparison before further investment.
Query inference receives no alignment, audio, script, or word boundary. The
actual recorded duration plus per-prompt overhead is charged once for the
complete calibration recordings.

When a source model is expressed in personal normalization coordinates, adjust
its first affine layer analytically. This preserves the initial model function
before learning and avoids making normalization itself an unmeasured destructive
update. Source and personal checkpoints bind their geometry extractor identity.

## Scope and consequences

Training transcripts require explicit spoken Chinese for digits and Latin text.
Guessing their reading or silently erasing them would change the supervised task.
Character evaluation can retain such symbols; it must not use this label filter
to remove recognition errors. A transcript dictionary is not an acoustic oracle:
polyphonic words and lexical/surface-tone differences remain annotation limits.

The end-to-end objective is Chinese character error below 5% after personal
calibration. Lower pronunciation error or a successful public CLI run is not
evidence that this objective was achieved. The implementation exports all
retained candidates for a language decoder that has not seen the query reference.

## References

- pypinyin usage and strict Pinyin rules:
  https://pypinyin.readthedocs.io/zh-cn/master/usage.html
- Zhao et al., *A Cascade Sequence-to-Sequence Model for Chinese Mandarin Lip
  Reading* (2019): https://arxiv.org/abs/1908.04917
- Sun et al., *VALLR-Pin* (2025): https://arxiv.org/abs/2512.20032
  Its character/LLM system motivates retaining phonetic uncertainty; its reported
  results are not evidence for this motion-only implementation.
