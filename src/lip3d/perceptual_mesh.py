"""Frozen speech-mesh representation learned from SPECTRE-reconstructed LRS3."""
from __future__ import annotations

import importlib.util
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import sha256
from .data import load_motion
from .flame_geometry import flame_vertices


UPSTREAM_COMMIT = '2bf9d3bb197c1c32b74e9a9f739e35f4bd64e0c1'
EVALUATION_CHECKPOINT_SHA256 = 'edfa384fb1d76d9bc76cd19a092dc9a76be618d6dd7b6c0cc4e9918ba7428fcc'


def encoder_class(source):
    path = Path(source) / 'src/model/modeling.py'
    spec = importlib.util.spec_from_file_location('_lip3d_perceptual_mesh_upstream', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MeshTransformerEncoder


class PerceptualMeshBackbone(nn.Module):
    """Five-frame canonical mesh windows; neither images nor audio enter this prior."""

    def __init__(self, source, backbone, geometry):
        super().__init__()
        self.network = encoder_class(source)(
            vertex_size=15069, patch_size=15069, embed_dim=512, depth=10,
            num_heads=8, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), max_length=5, init_values=0.,
        )
        state = torch.load(backbone, map_location='cpu', weights_only=True, mmap=True)
        self.network.load_state_dict(state['model'], strict=True)
        self.geometry = torch.load(geometry, map_location='cpu', weights_only=True)
        self.backbone_sha256 = sha256(backbone)
        self.geometry_sha256 = sha256(geometry)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def extract(self, motion):
        raw, times = load_motion(motion, frame_rate=25)
        vertices = flame_vertices(torch.from_numpy(raw), self.geometry).flatten(1)
        # The first linear map is frame-local. Apply it once before constructing
        # overlapping windows; the upstream transformer and pooled output are unchanged.
        projected = self.network.patch_embed(vertices)
        indices = (torch.arange(len(raw))[:, None] + torch.arange(-2, 3)[None]).clamp(0, len(raw)-1)
        windows = projected[indices] + self.network.pos_embed
        for block in self.network.blocks:
            windows = block(windows, None)
        hidden = nn.functional.normalize(self.network.norm(windows).mean(1), dim=-1)
        # The established readout runs at 50 Hz. Repeating observations preserves
        # the recording's duration and adds no visual evidence beyond the 25 Hz mesh.
        hidden = hidden.repeat_interleave(2, dim=0)
        return hidden.numpy(), times[0] + np.arange(len(hidden)) / 50
