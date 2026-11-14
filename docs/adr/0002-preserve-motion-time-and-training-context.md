# Preserve the meaning of motion during continued training

Status: accepted

The supplied recognizer learned normalized FLAME expression and jaw trajectories
from 25 Hz GRID recordings. Continuing that model on a larger training manifest
previously recomputed its normalization statistics. This changed the input affine
transform while reusing weights that had learned the old transform. The new
training run preserves the checkpoint's statistics; a model trained from scratch
fits statistics on its training partition.

Frame rate is another learned input convention. Sampling a three-second motion
at 50 Hz and treating it as 25 Hz changes the apparent duration of every gesture.
The recognizer now records its frame rate in the checkpoint and interpolates
external motion using its timestamps. The supplied older checkpoint is known to
use 25 Hz. Video extraction still needs to sample at that rate before SPECTRE's
temporal encoder; resampling coefficients afterward does not replace that step.

We tested word-interval CTC on full-utterance posteriors to reuse one forward
pass. The pretrained model's freely learned CTC emission times made this
constraint expensive to satisfy. Both a large auxiliary weight and a tenfold
smaller weight failed to improve on simpler temporal augmentation in the fixed
validation set. That additional loss and its interval state were removed.
The pre-existing optional word-crop training remains available, while continued
training uses full utterances. Validation and inference receive complete motion
sequences without word intervals.

Small speed perturbations and time masking are available as training-only
augmentation. They are candidates to evaluate, not assumed accuracy gains.
The precedent is the empirical study by Ma et al., *Training Strategies for
Improved Lip-reading* (ICASSP 2022), which evaluates time masking, additional
supervision, and temporal models: <https://arxiv.org/abs/2209.01383>. Its reported
isolated-word accuracy does not establish performance for this 3D pipeline.

Model selection includes the initialized checkpoint at epoch zero. A continuation
that worsens validation performance therefore cannot silently replace the better
input model. Phone error rate is an inexpensive early selection statistic; the
engineering target remains word error rate after the fixed language decoder.
