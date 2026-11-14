# Personal calibration uses a fixed amount of known reading

## Decision and reason

The deployment target is a new user's accuracy after a short, prescribed reading
session. An unadapted model's speaker transfer error does not measure that target.
Calibration recordings carry the displayed transcript. CTC learns the alignment
between that transcript and the observed FLAME movement; the caller need not
supply frame-level phoneme labels.

`adapt_speaker.py` consumes only rows marked `calibration`, for one speaker. It
counts the actual extracted recording duration and a declared allowance between
prompts against the reading budget. The allowance models time spent presenting
the next prompt; it is not a measured interaction time. No additional user
recordings are reserved for hidden checkpoint selection.

The adaptation update count and hyperparameters are selected on development
speakers, then fixed before adapting a held-out speaker. The adaptation routine
never reads query motion, text or scores. Its output retains the existing motion
recognizer checkpoint format, so ordinary inference needs no additional adapter
object or mutable per-user state.

Two sources of mismatch are tested separately: calibration-only normalization
adjusts the coordinate distribution, and supervised updates adjust the mapping
from movement to phonemes. A source-normalization mode provides the controlled
comparison. The experiment also compares updating only the input projection with
updating the complete small recognizer; adding a separate adapter is unnecessary
to express these alternatives. Optional regularization towards the initial
parameters tests whether preserving the base reduces overfitting.

## Research basis

- [Speaker-adaptive Lip Reading with User-dependent Padding, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136960567.pdf)
  motivates supervised speaker adaptation from a small, explicitly bounded
  recording set. Its image-space padding is not copied into the FLAME recognizer.
- [Learning Separable Hidden Unit Contributions for Speaker-Adaptive Lip-Reading](https://arxiv.org/abs/2310.05058)
  distinguishes speaker-dependent variation from temporal speech content and
  motivates checking how much of the recognizer needs to change.
- [Explicit Inductive Bias for Transfer Learning with Convolutional Networks](https://arxiv.org/abs/1802.01483)
  motivates a penalty towards the starting model rather than towards zero.

The empirical choice between these alternatives is made by the recorded
development experiments. None is assumed to achieve the final 5% text target
from its training loss alone.
