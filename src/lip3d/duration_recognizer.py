"""Local multimodal scoring for the duration-aware video recognizer."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .duration_graph import DurationGraph, ScoreTables, timeline


@dataclass(frozen=True)
class RecognizerConfig:
    appearance_size: int
    geometry_size: int
    width: int = 96
    attention_size: int = 24
    adapter_rank: int = 8
    phases: int = 4
    boundary_context: float = .16
    motion_context: float = .08
    max_step: float = .05
    duration_limit: float = .36
    max_emissions: int = 2
    hold_context: float = 0.


@dataclass(frozen=True)
class Observations:
    clock: np.ndarray
    appearance: torch.Tensor
    geometry: torch.Tensor
    appearance_valid: torch.Tensor
    geometry_valid: torch.Tensor

    @classmethod
    def load(cls, path, config):
        with np.load(path, allow_pickle=False) as data:
            clock, source = timeline(data['timestamps'], data['start'].item(),
                                     data['end'].item(), config.max_step)
            count = len(data['timestamps'])

            def expand(name, size):
                values = data[name]
                mask_name = f'{name}_valid'
                valid = (np.asarray(data[mask_name], dtype=bool)
                         if mask_name in data else np.ones(count, dtype=bool))
                if values.shape != (count, size) or valid.shape != (count,):
                    raise ValueError(f'Inconsistent {name} features in {path}')
                selected = source >= 0
                available = np.zeros(len(source), dtype=bool)
                available[selected] = valid[source[selected]]
                expanded = np.zeros((len(clock), size), dtype=np.float32)
                expanded[available] = values[source[available]]
                if not np.isfinite(expanded).all():
                    raise ValueError(f'Nonfinite {name} observation in {path}')
                return torch.from_numpy(expanded), torch.from_numpy(available)

            appearance, appearance_valid = expand('appearance', config.appearance_size)
            geometry, geometry_valid = expand('geometry', config.geometry_size)
            return cls(clock, appearance, geometry, appearance_valid, geometry_valid)


def sparse_weights(logits):
    """Project onto the probability simplex, including the available null entry."""
    ordered = logits.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, ordered.shape[-1] + 1, device=logits.device)
    sums = ordered.cumsum(-1) - 1.
    support = (ranks * ordered > sums).sum(-1, keepdim=True)
    threshold = sums.gather(-1, support - 1) / support
    return (logits - threshold).clamp_min(0.)


class DurationRecognizer(nn.Module):
    def __init__(self, config, symbols):
        super().__init__()
        sizes = (config.appearance_size, config.geometry_size, config.width,
                 config.attention_size, config.adapter_rank, config.phases)
        if (min(sizes) < 1 or not len(symbols)
                or not np.isfinite([config.boundary_context, config.motion_context, config.hold_context]).all()
                or config.boundary_context <= 0 or min(config.motion_context, config.hold_context) < 0):
            raise ValueError('Expected positive feature dimensions and finite local observation ranges')
        self.config = config
        self.symbols = tuple(symbols)
        width = config.width
        size = len(symbols)
        self.appearance = nn.Linear(config.appearance_size, width)
        self.geometry = nn.Linear(config.geometry_size, width)
        self.fusion = nn.Sequential(nn.Linear(4 * width + 2, width), nn.LayerNorm(width), nn.SiLU(),
                                    nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
        self.attention_keys = nn.Linear(width, config.attention_size)
        self.attention_anchor = nn.Linear(width, config.attention_size)
        self.attention_queries = nn.Parameter(torch.randn(2, size, config.attention_size) * .15)
        self.attention_null = nn.Parameter(torch.zeros(2, size))
        self.attention_distance = nn.Parameter(torch.ones(2, size))
        self.boundary_values = nn.Linear(width, 2 * size)
        self.skip_values = nn.Linear(width, 1)
        self.hold_values = nn.Linear(width, (config.phases + 1) * size)
        self.hold_gate = nn.Linear(width, (config.phases + 1) * size)
        if config.hold_context > 0:
            self.motion_keys = nn.Linear(width, config.attention_size)
            self.motion_queries = nn.Linear(width, config.attention_size)
            self.motion_output = nn.Linear(width, width, bias=False)
            self.motion_null = nn.Parameter(torch.zeros(()))
            nn.init.zeros_(self.motion_output.weight)
        self.emission_bias = nn.Parameter(torch.full((size,), -3.))
        prior = -torch.linspace(0., config.duration_limit, config.phases + 1).sub(.07).abs() * 8.
        self.duration = nn.Parameter(prior[:, None].repeat(1, size))
        self.tail = nn.Parameter(torch.full((size,), -8.))
        self.adapter_down = nn.Linear(width, config.adapter_rank, bias=False)
        self.adapter_up = nn.Linear(config.adapter_rank, width, bias=False)
        nn.init.zeros_(self.adapter_up.weight)
        self.personal_duration = nn.Parameter(torch.zeros_like(self.duration))
        self.personal_tail = nn.Parameter(torch.zeros_like(self.tail))

    def train_parameters(self, personal=False):
        prefixes = ('adapter_', 'personal_')
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(prefixes) == personal)
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def visual_features(self, observations):
        device = self.emission_bias.device
        appearance_valid = observations.appearance_valid.to(device)
        geometry_valid = observations.geometry_valid.to(device)
        appearance = self.appearance(F.layer_norm(observations.appearance.to(device),
                                                 (self.config.appearance_size,)))
        geometry = self.geometry(observations.geometry.to(device) * 4.)
        appearance = appearance * appearance_valid[:, None]
        geometry = geometry * geometry_valid[:, None]
        dt = np.diff(observations.clock)
        short = torch.from_numpy(dt <= self.config.motion_context).to(device)

        def motion(value, valid):
            consecutive = short & valid[1:] & valid[:-1]
            delta = (value[1:] - value[:-1]) * consecutive[:, None]
            return torch.cat((value[:1] * 0., delta))

        features = self.fusion(torch.cat((appearance, geometry, motion(appearance, appearance_valid),
                                         motion(geometry, geometry_valid),
                                         appearance_valid[:, None], geometry_valid[:, None]), dim=-1))
        available = appearance_valid | geometry_valid
        features = features + self.adapter_up(self.adapter_down(features))
        return features * available[:, None], available

    def hold_features(self, features, available, clock, block_size):
        if self.config.hold_context == 0:
            return features
        radius = self.config.hold_context
        keys, queries = self.motion_keys(features), self.motion_queries(features)
        left = np.searchsorted(clock, clock - radius)
        right = np.searchsorted(clock, clock + radius, side='right')
        blocks = []
        for start in range(0, len(clock), block_size):
            end = min(len(clock), start + block_size)
            offsets = left[start:end, None] + np.arange(max(right[start:end] - left[start:end]))
            within = offsets < right[start:end, None]
            offsets = np.minimum(offsets, len(clock) - 1)
            indices = torch.from_numpy(offsets).to(features.device)
            distance = np.abs(clock[offsets] - clock[start:end, None]) / radius
            distance = torch.as_tensor(distance, device=features.device, dtype=features.dtype)
            valid = torch.from_numpy(within).to(features.device) & available[indices]
            logits = torch.einsum('bwd,bd->bw', keys[indices], queries[start:end])
            logits = logits / sqrt(self.config.attention_size) - distance
            logits = logits.masked_fill(~valid, -torch.inf)
            weights = sparse_weights(torch.cat((logits, self.motion_null.expand(end - start, 1)), -1))
            evidence = (weights[:, :-1, None] * features[indices]).sum(dim=1)
            blocks.append(features[start:end] + self.motion_output(evidence))
        return torch.cat(blocks)

    def boundary_scores(self, features, available, clock, block_size):
        keys = self.attention_keys(features)
        anchors = self.attention_anchor(features) * available[:, None]
        values = self.boundary_values(features).view(len(clock), 2, len(self.symbols))
        left = np.searchsorted(clock, clock - self.config.boundary_context)
        right = np.searchsorted(clock, clock + self.config.boundary_context, side='right')
        device = features.device
        results = []
        for start in range(0, len(clock), block_size):
            end = min(len(clock), start + block_size)
            offsets = left[start:end, None] + np.arange(max(right[start:end] - left[start:end]))
            within = offsets < right[start:end, None]
            offsets = np.minimum(offsets, len(clock) - 1)
            indices = torch.from_numpy(offsets).to(device)
            distance = np.abs(clock[offsets] - clock[start:end, None]) / self.config.boundary_context
            distance = torch.as_tensor(distance, device=device, dtype=features.dtype)
            valid = torch.from_numpy(within).to(device) & available[indices]
            neighbors = keys[indices]
            match = torch.einsum('bwd,sud->bsuw', neighbors, self.attention_queries)
            context = torch.einsum('bwd,bd->bw', neighbors, anchors[start:end])
            logits = (match + context[:, None, None]) / sqrt(self.config.attention_size)
            logits = logits - distance[:, None, None] * self.attention_distance[None, :, :, None]
            logits = logits.masked_fill(~valid[:, None, None], -torch.inf)
            null = self.attention_null[None, :, :, None].expand(end - start, -1, -1, -1)
            weights = sparse_weights(torch.cat((logits, null), dim=-1))[..., :-1]
            results.append((weights * values[indices].permute(0, 2, 3, 1)).sum(-1))
        return torch.cat(results)

    def forward(self, observations, block_size=128):
        if block_size < 1:
            raise ValueError('block_size must be positive')
        features, available = self.visual_features(observations)
        boundaries = self.boundary_scores(features, available, observations.clock, block_size)
        frames = self.hold_features(features, available, observations.clock, block_size)[:-1]
        valid = available[:-1]
        shape = (len(frames), self.config.phases + 1, len(self.symbols))
        hold = self.hold_values(frames) * (self.hold_gate(frames) + .5).clamp(0., 1.)
        scores = ScoreTables(self.skip_values(frames).squeeze(-1) * valid,
                             boundaries[:, 0] + self.emission_bias, boundaries[:, 1],
                             (hold * valid[:, None]).reshape(shape),
                             self.duration + self.personal_duration, self.tail + self.personal_tail)
        # The exact graph uses scatter reductions on CPU. Gradients still reach
        # the visual scorer when it runs on an accelerator.
        scores = ScoreTables(*(value.cpu() for value in vars(scores).values()))
        return DurationGraph(observations.clock, self.symbols, scores,
                             self.config.duration_limit, self.config.max_emissions)
