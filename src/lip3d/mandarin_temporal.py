"""Parallel temporal CTC for whole Mandarin reading sequences."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .history_ctc import HistoryCTC
from .model import ModelConfig, MotionCTC, TemporalBlock


@dataclass
class TemporalConfig:
    input_dim: int = 106
    width: int = 64
    layers: int = 2
    dropout: float = .1
    symbols: int = 64


class ParallelTemporalCTC(nn.Module):
    def __init__(self, config, head=None):
        super().__init__()
        self.config = config
        self.project = nn.Sequential(nn.Linear(config.input_dim, config.width),
                                     nn.LayerNorm(config.width), nn.GELU())
        self.temporal = nn.ModuleList([
            TemporalBlock(config.width, dilation, config.dropout)
            for _ in range(config.layers) for dilation in (1, 2, 4, 8)
        ])
        self.head = head
        if self.head is None:
            self.head = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.width, config.symbols))
            with torch.no_grad():
                self.head[-1].bias[0] = -.5

    def encode(self, x, lengths):
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]
        x = self.project(x).masked_fill(~mask[..., None], 0.)
        for block in self.temporal:
            x = block(x, mask)
        return x

    def forward(self, x, lengths):
        return self.head(self.encode(x, lengths))


class HistoryTemporalCTC(ParallelTemporalCTC):
    def __init__(self, config):
        super().__init__(config)
        self.history_ctc = HistoryCTC(config.width, config.symbols)

    def distribution(self, features, logits, observation_support=None):
        return self.history_ctc(features, logits, observation_support)

    def encode_with_support(self, x, lengths, observed):
        if observed is None:
            return self.encode(x, lengths), None
        if observed.dtype != torch.bool or observed.shape != x.shape[:2]:
            raise ValueError('Expected boolean support aligned with motion frames')
        clock = torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]
        actual = observed & clock
        # The inputs contain absolute motion and its first differences. A
        # temporal difference is observable only when both frames survived.
        absolute, delta = x.chunk(2, -1)
        has_difference = actual & F.pad(actual[:, :-1], (1, 0), value=True)
        x = torch.cat((absolute.masked_fill(~actual[..., None], 0.),
                       delta.masked_fill(~has_difference[..., None], 0.)), -1)
        encoded = self.encode(x, lengths)
        # Each convolution has three taps. The ordered dilation cycle covers
        # the full interval between the two extremal receptive field offsets.
        radius = sum(block.conv.dilation[0] for block in self.temporal)
        supported = F.max_pool1d(actual[:, None].to(x.dtype), 2 * radius + 1,
                                 stride=1, padding=radius)[:, 0].bool() & clock
        return encoded, supported

    def forward(self, x, lengths, observed=None):
        encoded, supported = self.encode_with_support(x, lengths, observed)
        logits = self.head(encoded)
        return tuple(self.distribution(encoded[i, :length], logits[i, :length],
                         None if supported is None else supported[i, :length])
                     for i, length in enumerate(lengths.tolist()))


def build_mandarin_model(architecture, config):
    if architecture == 'articulatory':
        from .articulatory_model import ArticulatoryHead
        cfg = TemporalConfig(**config)
        return ParallelTemporalCTC(cfg, ArticulatoryHead(cfg.width, cfg.symbols, cfg.dropout))
    config_type, model_type = {
        'gru': (ModelConfig, MotionCTC),
        'temporal': (TemporalConfig, ParallelTemporalCTC),
        'history-ctc': (TemporalConfig, HistoryTemporalCTC),
    }[architecture]
    return model_type(config_type(**config))
