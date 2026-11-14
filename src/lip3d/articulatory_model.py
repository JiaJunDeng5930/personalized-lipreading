"""IPA scores composed from an identifiable subset of PanPhon feature states."""
from functools import lru_cache
import math

import numpy as np
from panphon import FeatureTable
import torch
from torch import nn
from torch.nn import functional as F

from .phone_units import phone_symbols


@lru_cache(maxsize=1)
def feature_codebook():
    table = FeatureTable()
    # KNOWN LIMITATION: PanPhon distinguishes some phones using unspecified
    # versus negative states (a/ɑ differ only in delrel). These coordinates
    # identify codebook scores, not independent physiological measurements.
    phones = phone_symbols()[1:]
    vectors = []
    for phone in phones:
        segments = table.word_to_vector_list(phone, numeric=True)
        # DEFENSE: an IPA inventory extension may contain a segment absent from
        # PanPhon or split into several phones, which cannot label one CTC state.
        if len(segments) != 1:
            raise ValueError(f'Expected one PanPhon segment: {phone!r}')
        vectors.append(segments[0])
    values = np.asarray(vectors, dtype=np.int8)
    columns, factors, dependent, constant = [], [], [], []
    for index, name in enumerate(table.names):
        levels = sorted(set(values[:, index].tolist()))
        if len(levels) == 1:
            constant.append(dict(feature=name, value=levels[0]))
        for level in levels[1:]:
            column = (values[:, index] == level).astype(np.float64)
            column -= column[0]
            factor = dict(feature=name, value=level, reference_value=levels[0])
            # Softmax ignores a common score. Centering on one phone and keeping
            # independent columns removes feature directions that would leave all
            # phone odds unchanged. The retained coordinates keep PanPhon names.
            if np.linalg.matrix_rank(np.column_stack(columns + [column])) > len(columns):
                columns.append(column)
                factors.append(factor)
            else:
                dependent.append(factor)
    design = np.column_stack(columns).astype(np.float32)
    # DEFENSE: distinct external IPA additions can alias under the chosen
    # features; such an inventory would make those outputs inseparable by design.
    if len(np.unique(design, axis=0)) != len(phones):
        raise ValueError('PanPhon features do not distinguish this IPA inventory')
    return dict(phones=phones, features=list(table.names), values=values.tolist(),
                factors=factors, dependent=dependent, constant=constant,
                design=design.tolist(), source='panphon==0.22.2', rank=len(columns),
                value_semantics='Categorical PanPhon -, unspecified, +; 0 is not a numeric midpoint')


class ArticulatoryHead(nn.Module):
    def __init__(self, width, symbols, dropout):
        super().__init__()
        codebook = feature_codebook()
        # DEFENSE: this factory is also exposed by the Mandarin CLI for legacy
        # label units; the fixed feature head only defines the IPA inventory.
        if symbols != len(codebook['phones']) + 1:
            raise ValueError('The articulatory architecture requires IPA labels')
        self.dropout = nn.Dropout(dropout)
        self.factors = nn.Linear(width, codebook['rank'])
        self.blank = nn.Linear(width, 1)
        self.register_buffer('design', torch.tensor(codebook['design']))
        nn.init.normal_(self.factors.weight, std=.02)
        nn.init.zeros_(self.factors.bias)
        nn.init.normal_(self.blank.weight, std=.02)
        nn.init.constant_(self.blank.bias, -math.log(symbols - 1))

    def forward(self, hidden):
        hidden = self.dropout(hidden)
        conditional = F.log_softmax(self.factors(hidden) @ self.design.T, dim=-1)
        blank = self.blank(hidden)
        # A separate Bernoulli blank prevents the number of composed feature
        # terms from changing the initial blank prior. Returned values are joint
        # log probabilities, accepted by the shared CTC log_softmax interface.
        return torch.cat((F.logsigmoid(blank), F.logsigmoid(-blank) + conditional), dim=-1)

    def pair_contributions(self, hidden, positive, negative):
        """Exact nonblank log-odds contributions before CTC marginalization."""
        return self.factors(hidden) * (self.design[positive] - self.design[negative])
