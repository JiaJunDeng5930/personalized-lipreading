# ADR 0004: Limit changes to FLAME coefficients during joint training

## Decision and reason

The recognition objective must preserve the requested three-dimensional intermediate representation. SPECTRE's authors report that a speech-perception loss alone can produce distorted reconstructions that a recognizer nevertheless decodes well. Their original training therefore includes geometric constraints.

This project has the pretrained SPECTRE coefficients and video-derived spatial features. It does not redistribute FLAME's mesh assets or introduce a new renderer. The joint experiment retains the existing FLAME coefficient basis and fixes the spatial encoder, temporal convolution, and batch-normalization statistics. It updates the existing 53-dimensional output through a bounded change and jointly trains the existing motion recognizer. Each coefficient change is limited relative to the original training standard deviation; the jaw limits additionally use radians. The original head remains the reference for every input, including inputs outside the training set.

The limits are implemented in the output expression itself. They bound the change relative to SPECTRE; they do not establish that the reference reconstruction is geometrically exact. Validation records the actual coefficient and jaw changes alongside phoneme error, and the final model decision uses complete-chain text error.

Freezing the earlier layers also permits caching their outputs. The expensive RGB networks run once. The cached vectors are inputs to the first stage only: the recognizer continues to receive FLAME expression and jaw parameters, with the same normalization and temporal differences as ordinary motion inference.

The two trained files are paired by hash. A motion recognizer trained with a changed expression head must not silently consume coefficients from the original head or another adapter. Checkpoints and generated motion metadata record this relation.

The default refinement freezes the recognizer and reuses its motion augmentation. In the measured comparisons, this improved the expression head on smaller training sets, whereas simultaneous updates to both stages were less effective than the strongest fixed-front-end recognizer. Joint updates remain available through a nonzero recognizer learning rate. The unchanged head is always evaluated as a candidate, so an attempted refinement does not force a worse front end into the deployed system.

## Alternatives considered

Unrestricted changes to the whole SPECTRE temporal network would add approximately 1.6 million trainable parameters and permit large geometric changes under the text objective. Keeping the front end entirely fixed would eliminate the opportunity to improve the retained speech information. A small bounded output change permits a measurable comparison at the available data and CPU scale, with an explicit geometric limit.

## Source

Filntisis et al., *SPECTRE: Visual Speech-Informed Perceptual 3D Facial Expression Reconstruction From Videos*, CVPR Workshops 2023, especially the discussion of geometric constraints:
<https://openaccess.thecvf.com/content/CVPR2023W/ABAW/papers/Filntisis_SPECTRE_Visual_Speech-Informed_Perceptual_3D_Facial_Expression_Reconstruction_From_Videos_CVPRW_2023_paper.pdf>.
