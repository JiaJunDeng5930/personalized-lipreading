# Video sampling and bounded extraction

## Decision

Keep SPECTRE's temporal context intact while decoding and spatially encoding a
video in bounded image batches. Use the training frame rate when sampling input
videos. Offer reduced precision as an explicit extraction setting, with full
precision as the default.

## Reasons

The recognizer was trained on GRID at 25 frames per second. Feeding a 60 fps
camera recording at its native rate stretches a phoneme across more model steps,
even though the speaker has not slowed down. Sampling by elapsed video time
preserves the duration and restores the training time scale. The output records
both the source frame rate and the sampled frame rate.

Previously, extraction retained every decoded RGB frame and every face crop
before running the encoder. That storage grows rapidly for ordinary camera
recordings. The spatial encoder is independent between frames, so its image
batches can be discarded immediately. The much smaller spatial feature sequence
can then be passed through the original temporal convolution without adding
artificial boundaries or repeatedly running overlapping image windows.

CPU bfloat16 can reduce the cost of the two spatial networks on supported
hardware. Its numerical effect depends on the input, so it is selected explicitly
and included in cache provenance. The final coefficients and recognizer inputs
remain float32. Cache reuse requires matching extraction settings and asset
hashes; changing precision must not silently reuse another extraction.
The fixed pretrained backbones also permit convolution and evaluation-mode
batch normalization to be fused once with PyTorch's existing utility. This
removes repeated activation reads and writes without fitting new model weights.

The public video command saves intermediate motion and phoneme evidence using
the same path as an already extracted motion file. This permits evaluation of
the complete video path and separate inspection of its intermediate result.
Starting another transcription in an output directory removes the old text and
LLM receipt so a request-only run cannot expose a previous transcript as new.

Joint training can additionally cache the already computed spatial features and
base coefficients. This avoids rerunning the expensive frozen image networks
when fitting the temporal expression head. Those optional arrays are training
inputs to the first model; ordinary phoneme inference continues to read only
the resulting facial expression and jaw motion. Adding this cache recomputes a
clip when needed and replaces its existing motion file atomically, so another
training process can keep reading the previous complete file in the meantime.

## Scope

The video reader currently uses a constant source frame rate. Variable-frame-rate
recordings need presentation timestamps before their timing can be represented
faithfully. Missing initial faces retain their time slots and are explicitly
marked; a video with no observable face fails extraction.

## Sources

- SPECTRE's spatial encoders and temporal expression model:
  <https://github.com/filby89/spectre/blob/master/src/models/encoders.py>
- PyTorch automatic mixed precision:
  <https://docs.pytorch.org/docs/stable/amp.html>
- PyTorch convolution/batch-normalization fusion:
  <https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.fusion.fuse_conv_bn_eval.html>
