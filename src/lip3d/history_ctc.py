"""Normalized history-conditioned IPA choices on the ordinary CTC path clock."""
from dataclasses import dataclass
from itertools import chain
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ctc import Hypothesis


@dataclass(frozen=True)
class HistoryDistribution:
    """Frame log probabilities, with separate legal new-emission tables.

    Each append table is indexed by frame, last emitted phone (0 before
    the first phone), and new phone minus one. `after_phone` excludes
    continuing the previous frame's raw nonblank phone.
    """
    base: torch.Tensor
    after_blank: torch.Tensor
    after_phone: torch.Tensor

    def sequence_logprobs(self, sequences):
        """Sum the probabilities of all CTC alignments for each sequence."""
        frames, symbols = self.base.shape
        if not sequences or any(unit <= 0 or unit >= symbols for unit in chain.from_iterable(sequences)):
            raise ValueError('Expected a nonempty batch of valid IPA sequences')
        device = self.base.device
        lengths = torch.tensor([len(seq) for seq in sequences], device=device)
        width = max(map(len, sequences))
        if not width:
            return self.base[:, 0].sum().expand(len(sequences))

        units = torch.tensor([list(seq) + [1] * (width - len(seq)) for seq in sequences],
                             device=device)
        preceding = F.pad(units[:, :-1], (1, 0))
        # Impossible intermediate states need a finite floor for logaddexp's
        # backward pass. Its exponential is zero in the computation dtype.
        floor = torch.finfo(self.base.dtype).min / 4
        blank = self.base.new_full((len(sequences), width + 1), floor)
        blank[:, 0] = 0.
        phone = self.base.new_full((len(sequences), width), floor)
        continuing = self.base[:, units]
        append_blank = self.after_blank[:, preceding, units - 1]
        append_phone = self.after_phone[:, preceding, units - 1].clamp_min(floor)

        for time in range(frames):
            next_blank = torch.cat((blank[:, :1], torch.logaddexp(blank[:, 1:], phone)), dim=1)
            next_blank = next_blank + self.base[time, 0]
            from_blank = blank[:, :-1] + append_blank[time]
            from_phone = F.pad(phone[:, :-1], (1, 0), value=floor) + append_phone[time]
            phone = torch.logaddexp(phone + continuing[time], torch.logaddexp(from_blank, from_phone))
            blank = next_blank

        final_blank = blank.gather(1, lengths[:, None]).squeeze(1)
        final_phone = phone.gather(1, (lengths - 1).clamp_min(0)[:, None]).squeeze(1)
        score = torch.where(lengths == 0, final_blank, torch.logaddexp(final_blank, final_phone))
        required = lengths + torch.tensor([sum(a == b for a, b in zip(seq, seq[1:]))
                                           for seq in sequences], device=device)
        return score.masked_fill(required > frames, -torch.inf)

    @torch.no_grad()
    def greedy_tokens(self):
        """Collapse the path that takes the locally most likely transition."""
        base, after_blank, after_phone = (part.detach().cpu().numpy()
                                        for part in (self.base, self.after_blank, self.after_phone))
        raw = history = 0
        phones = []
        for time in range(len(base)):
            scores = np.empty_like(base[time])
            scores[0] = base[time, 0]
            scores[1:] = (after_phone if raw else after_blank)[time, history]
            if raw:
                scores[raw] = base[time, raw]
            selected = int(scores.argmax())
            if selected and selected != raw:
                phones.append(selected)
                history = selected
            raw = selected
        return tuple(phones)

    @torch.no_grad()
    def decode(self, width=64, top_n=16):
        """Discover prefixes, then rank surviving sequences by exact marginals."""
        if width < 1 or top_n < 1:
            raise ValueError('Positive beam sizes required')
        base, after_blank, after_phone = (part.detach().cpu().numpy().astype(np.float64)
                                        for part in (self.base, self.after_blank, self.after_phone))
        prefix = [()]
        blank = np.array([0.])
        phone = np.array([-np.inf])
        for frame in range(len(base)):
            existing = {path: i for i, path in enumerate(prefix)}
            last = np.array([path[-1] if path else 0 for path in prefix])
            next_blank = np.logaddexp(blank, phone) + base[frame, 0]
            next_phone = phone + base[frame, last]
            appended = np.logaddexp(blank[:, None] + after_blank[frame, last],
                                    phone[:, None] + after_phone[frame, last])
            for i, path in enumerate(prefix):
                if path and path[:-1] in existing:
                    parent = existing[path[:-1]]
                    next_phone[i] = np.logaddexp(next_phone[i], appended[parent, path[-1] - 1])
                    appended[parent, path[-1] - 1] = -np.inf
            flat = appended.ravel()
            growth = np.argsort(-flat, kind='stable')[:width]
            growth = growth[np.isfinite(flat[growth])]
            parents, labels = np.divmod(growth, appended.shape[1])
            possible = prefix + [prefix[i] + (int(label) + 1,) for i, label in zip(parents, labels)]
            next_blank = np.concatenate((next_blank, np.full(len(growth), -np.inf)))
            next_phone = np.concatenate((next_phone, flat[growth]))
            retained = np.argsort(-np.logaddexp(next_blank, next_phone), kind='stable')[:width]
            prefix = [possible[i] for i in retained]
            blank, phone = next_blank[retained], next_phone[retained]
        scores = [score for start in range(0, len(prefix), 16)
                  for score in self.sequence_logprobs(prefix[start:start + 16]).tolist()]
        return sorted((Hypothesis(path, logp) for path, logp in zip(prefix, scores)),
                      key=lambda item: (-item.log_probability, item.tokens))[:top_n]


class HistoryCTC(nn.Module):
    """Redistribute new-phone identity mass using video and emitted history."""

    def __init__(self, feature_size, symbols, joint_size=32):
        super().__init__()
        if symbols < 3:
            raise ValueError('History CTC requires blank and at least two phone identities')
        self.symbols = symbols
        self.video = nn.Sequential(nn.LayerNorm(feature_size), nn.Linear(feature_size, joint_size))
        self.history = nn.Embedding(symbols, joint_size)
        self.choices = nn.Linear(joint_size, symbols - 1, bias=False)
        nn.init.zeros_(self.choices.weight)
        ids = torch.arange(symbols)
        self.register_buffer('continuation', ids[:, None] == ids[None, 1:], persistent=False)

    def forward(self, features, logits, observation_support=None):
        if features.ndim != 2 or logits.shape != (len(features), self.symbols) or not len(features):
            raise ValueError('Expected one nonempty sequence of video features and aligned IPA logits')
        if observation_support is not None and (observation_support.dtype != torch.bool or
                observation_support.shape != (len(features),) or observation_support.device != logits.device):
            raise ValueError('Expected an aligned boolean vision support mask')
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        base = logits.log_softmax(-1)
        if observation_support is not None:
            nonblank = base[:, 1:]
            neutral = nonblank.logsumexp(-1, keepdim=True) - math.log(self.symbols - 1)
            base = torch.cat((base[:, :1], torch.where(observation_support[:, None], nonblank, neutral)), dim=1)
        phones = base[:, None, 1:]
        interaction = torch.tanh(self.video(features)[:, None, :] + self.history.weight[None, :, :])
        adjustment = self.choices(interaction)
        if observation_support is not None:
            adjustment = adjustment.masked_fill(~observation_support[:, None, None], 0.)
        identity = phones + adjustment
        blank_mass = phones.logsumexp(-1, keepdim=True)
        phone_mass = phones.masked_fill(self.continuation, -torch.inf).logsumexp(-1, keepdim=True)
        after_blank = identity.log_softmax(-1) + blank_mass
        after_phone = identity.masked_fill(self.continuation, -torch.inf).log_softmax(-1) + phone_mass
        return HistoryDistribution(base, after_blank, after_phone)
