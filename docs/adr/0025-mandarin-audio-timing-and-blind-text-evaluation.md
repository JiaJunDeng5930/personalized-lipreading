# Use calibration audio to locate Mandarin syllables, and score blind text

## Decision

The Mandarin branch retains video → FLAME expression/jaw motion → uncertain
pronunciation → an ordinary language decoder. Source and personal reading audio
may locate the known script in time. Query recognition has no acoustic or text
input. The source/reading timing tool uses the published Chinese Zipformer CTC
model and `ctc-segmentation`; it is not an inference recognizer.

Aligned spans carry normalized character offsets. Training converts the whole
script to pronunciation once and slices it by those offsets. This preserves
phrase-dependent readings such as 乐 in 音乐; converting each isolated aligned
character would change the supervision.

The two main inventories are canonical initials/finals and complete toneless
Pinyin syllables. Tones remain explicitly unobserved in these models. A fixed
language-wide syllable inventory constrains decoding without query words or
query sentences. This constraint preserves legal pronunciations while allowing
unseen sentences.

## Why

English ARPABET and its dictionary do not encode Mandarin initial/final spelling
or polyphones. A new Mandarin pronunciation resource is necessary; the temporal
model, CTC implementation, geometry caches and reading-budget mechanism remain
shared. `pypinyin` 0.55 supplies the language resource and phrase pronunciation.

Whole-sentence CTC jointly learns motion discrimination and latent alignment.
The allowed personal audio provides a measured alignment signal without asking
the user to read longer. Short aligned crops can therefore supplement the whole
sentence objective. Their contribution must be selected on held-out development
speech; correct calibration fitting alone does not establish generalization.

Two independent blind readers received reference-derived development Pinyin
with and without lexical tones. Their inputs exclude characters and metadata.
This experiment isolates language reconstruction from motion recognition; its
scores are never reported as end-to-end model accuracy.

## Measurement

Chinese character error rate avoids an arbitrary word segmentation denominator.
The evaluator also reports word error rate using `jieba` 0.42.1, its packaged
dictionary and `HMM=False`, to retain the earlier word-level target. A separate
`text_thresholds_passed` flag requires both error rates to be strictly below 5%,
with every frozen query answered successfully. `target_passed` is specifically
the CER gate; `word_target_passed` is specifically the WER gate.

The scorer cannot establish the origin of its text inputs. The observed accurate-
Pinyin oracle passed these text thresholds even while the video recognizers
failed. It therefore reports a text criterion, never an upstream chain success;
the run protocol must separately establish actual video-only provenance.

Normalization is shared with training: Unicode NFKC, without whitespace,
punctuation or invisible format controls. Digits and letters remain in scoring;
they are never erased to improve the metric. The current pronunciation frontend
requires the training script to spell their spoken Chinese form explicitly.
This source benchmark excludes mixed-script recordings before splitting.

Missing predictions remain in the denominator and count as deletions; unknown
or duplicate IDs are invalid. Decoder answers are frozen before opening final
references. Final speaker sentences do not select hyperparameters or readings.

## Sources

- Chinese-LiPS author data: https://huggingface.co/datasets/BAAI/Chinese-LiPS
- Pinyin normalization: https://pypinyin.readthedocs.io/zh-cn/master/usage.html
- Chinese CTC model: https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipformer.html
- CTC segmentation: https://github.com/lumaku/ctc-segmentation

The byte alphabet utility is copied unchanged from Icefall's Fairseq-derived
`byte_utils.py`, with the original MIT license retained. This small vocabulary
adapter avoids importing an unrelated training stack just to encode model tokens.
