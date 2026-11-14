"""Fine-tune a SPECTRE output head without leaving its FLAME coordinates."""
import copy
import json

import numpy as np

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .data import features, training_features
from .phones import encode_target


class BoundedExpressionHead(nn.Module):
    def __init__(self, reference, limit):
        super().__init__()
        self.reference = copy.deepcopy(reference).requires_grad_(False)
        self.delta = nn.Linear(reference.in_features, reference.out_features).to(reference.weight)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.register_buffer('limit', torch.as_tensor(limit).to(reference.weight))

    def forward(self, features):
        # Bound geometric deviation in the pretrained FLAME coordinates, even for
        # inputs that were not present during the recognition fine-tuning.
        return self.reference(features) + self.limit * torch.tanh(self.delta(features) / self.limit)


def apply_expression_adapter(expression_encoder, state):
    # DEFENSE: --expression-checkpoint can name a checkpoint with a different public schema.
    if state.get('schema') != 'lip3d.spectre-expression.v1':
        raise ValueError('Unknown SPECTRE expression checkpoint schema')
    limit = torch.as_tensor(state['limit'])
    # DEFENSE: external limits enter a 53-coordinate division and must be finite and positive.
    if limit.shape != (53,) or not torch.isfinite(limit).all() or (limit <= 0).any():
        raise ValueError('Expression checkpoint requires 53 finite positive coefficient limits')
    head = BoundedExpressionHead(expression_encoder.layers[0], limit)
    head.delta.load_state_dict({'weight': state['delta_weight'], 'bias': state['delta_bias']}, strict=True)
    expression_encoder.layers = nn.Sequential(head)
    return head


def expression_checkpoint(head, spectre_sha256, metadata):
    return dict(
        schema='lip3d.spectre-expression.v1', spectre_sha256=spectre_sha256,
        delta_weight=head.delta.weight.detach().cpu().clone(),
        delta_bias=head.delta.bias.detach().cpu().clone(),
        limit=head.limit.detach().cpu().clone(),
        **metadata,
    )


def load_expression_encoder(checkpoint):
    from .spectre import ExpressionEncoder
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    encoder = ExpressionEncoder()
    encoder.load_state_dict(state['E_expression'], strict=True)
    return encoder.eval().requires_grad_(False)


def load_cached(rows, encoder, profile, expected_sha256):
    items = []
    for row in rows:
        with np.load(row['features'], allow_pickle=False) as cache:
            metadata = json.loads(str(cache['metadata']))
            # DEFENSE: cached spatial outputs cannot be combined with different upstream weights.
            if metadata['checkpoint_sha256'] != expected_sha256:
                raise ValueError(f'SPECTRE cache/checkpoint mismatch: {row["id"]}')
            # DEFENSE: geometry-change measurements require original, unadapted reference coefficients.
            if metadata.get('expression_checkpoint_sha256') is not None:
                raise ValueError(f'Joint training requires an original SPECTRE cache: {row["id"]}')
            # DEFENSE: ordinary extraction omits the optional encoder arrays needed to update the first stage.
            if 'spectre_spatial' not in cache or 'spectre_base' not in cache:
                raise ValueError(f'{row["id"]}: re-extract with --cache-encoder-features before expression calibration')
            spatial = torch.from_numpy(np.asarray(cache['spectre_spatial'], np.float32))
            base = torch.from_numpy(np.asarray(cache['spectre_base'], np.float32))
            reference = torch.from_numpy(np.concatenate([cache['expression'], cache['pose'][:, 3:]], axis=-1).astype(np.float32))
            times = np.asarray(cache['timestamps'], np.float64)
        # DEFENSE: this trained time convolution has a 25 Hz contract; imported caches can violate it.
        if spatial.shape != (len(base), 1280) or base.shape[1:] != (236,) or not np.allclose(np.diff(times), 1 / 25, rtol=0, atol=1e-6):
            raise ValueError(f'Expected 25 Hz SPECTRE encoder cache: {row["id"]}')
        targets = torch.tensor(encode_target(row['text'], 'phoneme', profile), dtype=torch.long)
        # DEFENSE: an imported transcript may require more CTC emissions than its video provides.
        if not len(targets) or len(targets) + int((targets[1:] == targets[:-1]).sum()) > len(base):
            raise ValueError(f'CTC impossible: {row["id"]}')
        with torch.no_grad():
            hidden = encoder.temporal_features(spatial)
        items.append((row['id'], hidden, base, reference, targets))
    return items


def forward_batch(batch, expression_encoder, recognizer, stats, with_deltas, device, augment=False):
    from lip3d.spectre import flame_from_spectre
    raw_lengths = [len(item[1]) for item in batch]
    hidden = torch.cat([item[1] for item in batch]).to(device)
    base = torch.cat([item[2] for item in batch]).to(device)
    output = expression_encoder.layers(hidden)
    residual = torch.cat([output[:, :50], output[:, 50:51].relu(), output[:, 51:]], dim=-1)
    flame = flame_from_spectre(base, residual)
    raw = torch.cat([flame['expression'], flame['pose'][:, 3:]], dim=-1)
    sequences = []
    for x, item in zip(raw.split(raw_lengths), batch):
        if augment:
            target = item[4]
            required = len(target) + int((target[1:] == target[:-1]).sum())
            sequences.append(training_features(x, stats, required, with_deltas))
        else:
            sequences.append(features(x, stats, with_deltas))
    lengths = torch.tensor([len(x) for x in sequences])
    logits = recognizer(pad_sequence(sequences, batch_first=True), lengths.to(device))
    targets = torch.cat([item[4] for item in batch]).to(device)
    target_lengths = torch.tensor([len(item[4]) for item in batch])
    loss = torch.nn.functional.ctc_loss(
        logits.float().log_softmax(-1).transpose(0, 1), targets,
        lengths, target_lengths, reduction='sum', zero_infinity=False,
    )
    return logits, loss, target_lengths.sum().item(), lengths, raw
