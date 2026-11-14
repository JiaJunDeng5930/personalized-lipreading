from dataclasses import dataclass
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

@dataclass
class ModelConfig:
    input_dim: int = 106
    width: int = 64
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    symbols: int = 40

class TemporalBlock(nn.Module):

    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width * 2, 3, padding=dilation, dilation=dilation)
        self.project = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        y = self.norm(x).masked_fill(~mask[..., None], 0.0)
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        a, b = y.chunk(2, -1)
        return (x + self.dropout(self.project(torch.tanh(a) * torch.sigmoid(b)))).masked_fill(~mask[..., None], 0.0)

class MotionCTC(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.project = nn.Sequential(nn.Linear(config.input_dim, config.width), nn.LayerNorm(config.width), nn.GELU())
        self.temporal = nn.ModuleList([TemporalBlock(config.width, d, config.dropout) for d in (1, 2, 4)])
        self.rnn = nn.GRU(config.width, config.hidden, config.layers, batch_first=True, bidirectional=True, dropout=config.dropout if config.layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.hidden * 2, config.symbols))
        with torch.no_grad():
            self.head[-1].bias[0] = -0.5

    def forward(self, x, lengths):
        if x.ndim != 3 or x.shape[-1] != self.config.input_dim:
            raise ValueError('Unexpected input dimensions')
        if (lengths <= 0).any() or (lengths > x.shape[1]).any():
            raise ValueError('Invalid lengths')
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths.to(x.device)[:, None]
        x = self.project(x).masked_fill(~mask[..., None], 0.0)
        for block in self.temporal:
            x = block(x, mask)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.rnn(packed)
        x, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        return self.head(x)
