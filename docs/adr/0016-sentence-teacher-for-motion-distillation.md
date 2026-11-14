# 0016 — Transfer sentence-level speech knowledge without changing the 3-D inference contract

Date: 2026-11-02

Status: experimental; visual controls do not satisfy the product's 3-D inference requirement

## Decision and reason

Use a pretrained sentence-level visual speech encoder to investigate the information
and supervision available from the same short personal recordings. Use its phoneme
posteriors as an additional training target for a motion-only recognizer. Keep visual
controls explicitly identified as visual controls in the generated artifacts.

The existing source phoneme recognizer learned from only two GRID speakers. Learning
speech dynamics again from a few minutes of personal calibration is a substantially
different problem from adapting a representation that already encodes sentence-level
speech. An LRW word-classification CNN offered a useful first control, but its spatial
features alone leave the temporal speech model to be learned by the small target
network. Auto-AVSR's pretrained Conformer supplies that missing temporal knowledge.

The published INT8 ONNX export makes this comparison practical on the available CPU:
the first measured 75-frame recording took approximately 0.8 seconds of model inference
with one thread. Its complete exported graph uses standard ONNX operators. The file
is pinned by its published SHA-256; the adapter exposes the final encoder state and
does not execute code downloaded with a model repository. This avoids introducing
the upstream training framework into the application's runtime.

For transfer back to geometry, posterior supervision shares the application's
phoneme vocabulary and trains the existing recognizer directly. This follows the
established combination of CTC and frame-level cross-modal distillation. A closed-form
local motion-to-visual-feature map is retained as a diagnostic: it performed worse on
both development speakers and is not evidence that geometry has an information-theoretic
limit. Its linear function class is too restrictive to establish such a claim.

Calibration teachers and students must use the same personal recordings. Otherwise,
an apparent transfer improvement could come from extra personal data. Teacher frame
targets and motion frames must also share a clock. At inference, the distilled model
reads only the reconstructed motion; visual teacher features, audio, reference text
and reading boundaries are not inputs. The public CLI acceptance test exercises this
boundary by removing those query fields and checking identical posteriors.

The completed matched comparison improved one development speaker with posterior
distillation, but the two-person student result did not beat the previously selected
3-D models. It therefore remains an experimental option, not the default inference
path. Repeatedly tuning the same support-set soft targets would not supply the missing
observations or the large-scale motion pretraining available to the visual teacher.

## Scope and consequences

These experiments use a frozen visual encoder and a small calibrated phoneme head.
They do not claim to reproduce the upstream benchmark result, which uses its own
data distribution, decoder and language model. They also do not equate phoneme error
rate with the final text error rate required by this project.

The models and feature caches are optional research assets. They are not bundled in
the source delivery. The public Auto-AVSR export is a third-party conversion, rather
than an official quantized release, and carries research/non-commercial model terms.
Its declared training data are distinct from GRID. This provenance is retained as a
claim of the model publisher; it is not an independent audit of every pretraining clip.

`scripts/pretrained_transfer.py --help` and its subcommand help provide the executable
interface. Optional sentence-teacher extraction requires `onnx` and `onnxruntime`;
the motion-only checkpoint does not require either package for inference.
Donor-interval reading manifests must first be converted into standalone cropped
recordings. Extraction rejects interval fields because cropping a global encoder's
cached states afterwards would expose speech outside the declared reading material.

## Sources

- [Official LRW pretrained visual models](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks).
- [Official Auto-AVSR project and pretrained sentence models](https://github.com/mpc001/auto_avsr).
- [Pinned Auto-AVSR ONNX export and conversion measurements](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/tree/9359b25).
- [ASR is all you need: Cross-modal distillation for lip reading](https://robots.ox.ac.uk/~vgg/publications/2020/Afouras20/).
- [Prompt Tuning of Deep Neural Networks for Speaker-adaptive Visual Speech Recognition](https://arxiv.org/abs/2302.08102).
