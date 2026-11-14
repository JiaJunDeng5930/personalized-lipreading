"""Canonical FLAME surface geometry from expression and jaw motion."""
import torch


def flame_vertices(raw, geometry):
    from smplx.lbs import lbs

    count = len(raw)
    # Both speech priors consume a fixed identity in head coordinates. SPECTRE's
    # first 50 expression coefficients occupy FLAME's expression basis after shape.
    betas = torch.zeros(count, 400, dtype=raw.dtype, device=raw.device)
    betas[:, 300:350] = raw[:, :50]
    pose = torch.zeros(count, 15, dtype=raw.dtype, device=raw.device)
    pose[:, 6:9] = raw[:, 50:]
    vertices, _ = lbs(
        betas, pose, geometry['v_template'].unsqueeze(0), geometry['shapedirs'],
        geometry['posedirs'], geometry['J_regressor'], geometry['parents'], geometry['weights'],
    )
    return vertices
