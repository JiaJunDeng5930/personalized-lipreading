"""Lossless, anonymous transport of the IPA model's CTC distribution."""
from __future__ import annotations

import numpy as np

from .common import save_json
from .ctc import validate


PROBABILITY_SEMANTICS = (
    'CTC model posterior, not a verified prior-free visual likelihood. '
    'The complete frame distribution is preserved without language-model '
    'rescoring, prior correction, candidate pruning, or probability renormalization. '
    'Any displayed complete-sequence candidates are summaries only; their '
    'conditional weights are not empirical correctness probabilities.'
)

HISTORY_POSTERIOR_SCHEMA = 'lip3d.ipa-history-posterior.v1'
HISTORY_PROBABILITY_SEMANTICS = (
    'Model probabilities sum all alignments of history-conditioned CTC. The '
    'blank and continuation events follow visual CTC; new phone identities '
    'depend on current visual features and the last emitted IPA phone. '
    'Conditional candidate weights are relative to the retained list.'
)


def validate_ipa_distribution(log_probs, symbols, timestamps, sample_id):
    """Validate array dimensions and identities shared by export and scoring."""
    validate(log_probs)
    # DEFENSE: imported NPZ columns must name unique symbols with the model's
    # blank in column zero; otherwise the same matrix denotes different paths.
    if (len(symbols) != log_probs.shape[1] or symbols[0] != '<blank>'
            or any(not isinstance(symbol, str) or not symbol for symbol in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError('Expected unique symbols matching columns, with <blank> first')
    # DEFENSE: an external NPZ may pair the posterior with another frame clock.
    if (timestamps.shape != (len(log_probs),) or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)):
        raise ValueError('Expected one finite, strictly increasing timestamp per frame')
    # DEFENSE: the public exporter accepts its anonymous identifier from the CLI.
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError('A nonempty anonymous sample ID is required')


def ipa_evidence_payload(log_probs, symbols, timestamps, sample_id):
    """Keep all frame paths so linguistic decoding can retain local ambiguity."""
    log_probs = np.asarray(log_probs)
    timestamps = np.asarray(timestamps)
    symbols = list(symbols)
    validate_ipa_distribution(log_probs, symbols, timestamps, sample_id)

    return dict(
        schema='lip3d.ipa-evidence.v1', id=sample_id, unit='ipa',
        alphabet='International Phonetic Alphabet (IPA) segments',
        probability_semantics=PROBABILITY_SEMANTICS,
        ctc_lattice=dict(
            symbols=symbols, blank_index=0,
            timestamps_seconds=timestamps.tolist(),
            log_probabilities=[
                [None if np.isneginf(value) else float(value) for value in row]
                for row in log_probs
            ],
            null_semantics='null represents negative infinity: an impossible frame symbol',
            collapse_semantics=(
                'For each frame path, first merge consecutive identical symbols, '
                'then remove blank. Sum the probabilities of all frame paths '
                'collapsing to the same IPA sequence. Blank is an alignment '
                'symbol, not an IPA phone or a measured silence interval.'
            ),
            probability_semantics=(
                'Natural-log frame probabilities, including every symbol and '
                'every frame. Frame paths have the CTC product distribution; '
                'frames are not independent phoneme positions. No path is pruned.'
            ),
        ),
    )


def save_history_posterior(path, distribution, symbols, timestamps, sample_id):
    """Write complete transition data; the text handoff can stay compact."""
    base, after_blank, after_phone = (tensor.detach().cpu().numpy()
                                     for tensor in (distribution.base, distribution.after_blank,
                                                    distribution.after_phone))
    validate_ipa_distribution(base, symbols, timestamps, sample_id)
    _validate_history_tables(base, after_blank, after_phone)
    np.savez_compressed(path, schema=HISTORY_POSTERIOR_SCHEMA, id=sample_id,
                        base=base, after_blank=after_blank, after_phone=after_phone,
                        symbols=np.asarray(symbols), timestamps=timestamps)


def unsupported_ranges(support, timestamps):
    """Return inclusive frame-index and clock spans without visual support."""
    changes = np.flatnonzero(np.diff(np.r_[False, ~support, False]))
    return [dict(first_frame=int(start), last_frame=int(stop - 1),
                 first_seconds=float(timestamps[start]), last_seconds=float(timestamps[stop - 1]))
            for start, stop in zip(changes[::2], changes[1::2], strict=True)]


def read_history_posterior(path, sample_id):
    import torch

    from .history_ctc import HistoryDistribution

    with np.load(path, allow_pickle=False) as data:
        if str(data['schema']) != HISTORY_POSTERIOR_SCHEMA or str(data['id']) != sample_id:
            raise ValueError(f'Expected matching history CTC posterior for {sample_id}')
        base, after_blank, after_phone = [np.asarray(data[name], dtype=np.float64)
                                         for name in ('base', 'after_blank', 'after_phone')]
        symbols = data['symbols'].tolist()
        validate_ipa_distribution(base, symbols, data['timestamps'], sample_id)
    _validate_history_tables(base, after_blank, after_phone)
    return HistoryDistribution(*(torch.from_numpy(x) for x in (base, after_blank, after_phone))), symbols


def _validate_history_tables(base, after_blank, after_phone):
    frames, count = base.shape
    if count < 3 or after_blank.shape != (frames, count, count - 1) or after_phone.shape != after_blank.shape:
        raise ValueError('History CTC posterior has mismatched transition shape')
    ids = np.arange(1, count)
    base_mass = np.exp(base)
    blank_mass, continuation = base_mass[:, :1], base_mass[:, 1:]
    if (not np.isneginf(after_phone[:, ids, ids - 1]).all()
            or not np.allclose(after_blank[:, 0], after_phone[:, 0], atol=1.e-5)
            or not np.allclose(np.exp(after_blank).sum(-1) + blank_mass, 1., atol=1.e-5)
            or not np.allclose(np.exp(after_phone[:, 1:]).sum(-1) + blank_mass + continuation, 1., atol=1.e-5)):
        raise ValueError('History CTC posterior transitions do not conserve probability')


def export_evidence(posterior, sample_id, output):
    with np.load(posterior, allow_pickle=False) as data:
        payload = ipa_evidence_payload(
            data['log_probs'], data['symbols'].tolist(), data['timestamps'], sample_id)
    save_json(output, payload)
    return dict(id=sample_id, frames=len(payload['ctc_lattice']['timestamps_seconds']),
                symbols=len(payload['ctc_lattice']['symbols']))
