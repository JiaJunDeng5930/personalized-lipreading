"""Convert the published evaluation checkpoint into a tensor-only mesh encoder."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from lip3d.common import save_json, sha256
from lip3d.perceptual_mesh import EVALUATION_CHECKPOINT_SHA256, UPSTREAM_COMMIT
from lip3d.pretrained_transfer import save_checkpoint


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
source_hash = sha256(args.checkpoint)
# DEFENSE: the published archive includes legacy NumPy scalars and Namespace;
# allow those data types only for this exact, reviewed public model file.
if source_hash != EVALUATION_CHECKPOINT_SHA256:
    parser.error('Expected the published Perceptual-3D-Talking-Head evaluation checkpoint')
allowed = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype,
           argparse.Namespace, type(np.dtype('float64')), type(np.dtype('float32'))]
with torch.serialization.safe_globals(allowed):
    archive = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
weights = {key.removeprefix('encoder.'): value for key, value in archive['model'].items()
           if key.startswith('encoder.')}
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
state = dict(model=weights, source_sha256=source_hash, upstream_commit=UPSTREAM_COMMIT,
             representation='FLAME5023 canonical vertices, centered five-frame windows, mean pooled L2 features')
save_checkpoint(output / 'mesh_encoder.pt', state)
save_json(output / 'preparation.json', dict(source_sha256=source_hash,
    mesh_encoder_sha256=sha256(output / 'mesh_encoder.pt'),
    tensors=len(weights), parameters=sum(value.numel() for value in weights.values()),
    upstream_commit=UPSTREAM_COMMIT))
