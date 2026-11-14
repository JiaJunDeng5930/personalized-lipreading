"""Read uncertain IPA positions from the complete CTC path distribution.

The state records the number of emitted phones and the previous frame label.
It never records a reference transcript or a pruned phone prefix. Conditioning
on a predicted length makes the position marginals readable without treating a
greedy blank decision as evidence that no phone occurred.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .common import save_json
from .ipa_evidence import validate_ipa_distribution


def excluding_self(values):
    """Sum other labels without subtracting almost equal probabilities."""
    zeros = np.zeros_like(values[..., :1])
    left = np.concatenate([zeros, values[..., :-1].cumsum(-1)], -1)
    right = np.concatenate([values[..., :0:-1].cumsum(-1)[..., ::-1], zeros], -1)
    return left + right


def phone_marginals(log_probs, symbols, timestamps, count=None):
    log_probs = np.asarray(log_probs, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    validate_ipa_distribution(log_probs, list(symbols), timestamps, 'query')
    probability = np.exp(log_probs)
    # Float32 log-softmax caches have small row-sum rounding errors. Removing
    # the common scale preserves all odds and keeps the path measure normalized.
    probability /= probability.sum(-1, keepdims=True)
    frames, classes = probability.shape
    forward = np.zeros((frames + 1, frames + 1, classes), dtype=np.float64)
    forward[0, 0, 0] = 1.
    for t, p in enumerate(probability):
        previous = forward[t, :t+1]
        forward[t+1, :t+1, 0] = p[0] * previous.sum(-1)
        forward[t+1, :t+1, 1:] = p[1:] * previous[:, 1:]
        forward[t+1, 1:t+2, 1:] += p[1:] * excluding_self(previous)[:, 1:]
    count_probability = forward[-1].sum(-1)
    lengths = np.arange(frames + 1)
    expected = float(lengths @ count_probability)
    variance = float((lengths-expected)**2 @ count_probability)
    chosen = int(count_probability.argmax()) if count is None else count
    # DEFENSE: a caller can request an impossible length through --count;
    # conditioning on its zero probability would create undefined marginals.
    if chosen < 0 or chosen > frames or count_probability[chosen] == 0:
        raise ValueError('Requested phone count has zero probability under the CTC input')
    normalizer = count_probability[chosen]
    backward = np.zeros((chosen + 1, classes), dtype=np.float64)
    backward[chosen] = 1.
    phones = np.zeros((chosen, classes-1), dtype=np.float64)
    event_times = np.zeros(chosen, dtype=np.float64)
    time_variance = np.zeros(chosen, dtype=np.float64)
    for t in range(frames-1, -1, -1):
        p = probability[t]
        before = forward[t, :chosen]
        event = excluding_self(before)[:, 1:] * p[1:] * backward[1:, 1:] / normalizer
        phones += event
        time_mass = event.sum(-1)
        event_times += time_mass * timestamps[t]
        time_variance += time_mass * timestamps[t]**2
        # Emission increments the count exactly when a nonblank differs from
        # the previous frame label. A repeated label after blank emits again.
        new = np.zeros_like(backward[:, 1:])
        new[:-1] = p[1:] * backward[1:, 1:]
        blank = p[0] * backward[:, :1]
        continuation = p[1:] * backward[:, 1:]
        backward = np.concatenate([blank + new.sum(-1, keepdims=True),
            blank + continuation + excluding_self(new)], -1)
    time_variance -= event_times**2
    return dict(
        schema='lip3d.ctc-phone-marginals.v1',
        symbols=list(symbols[1:]),
        count_probabilities=count_probability.tolist(),
        expected_count=expected,
        count_variance=variance,
        conditioned_count=int(chosen),
        count_probability=float(normalizer),
        positions=[dict(index=j+1, time_seconds=float(t),
                        time_variance_seconds_squared=float(v), probabilities=p.tolist())
                   for j, (t, v, p) in enumerate(zip(event_times, time_variance, phones))],
        mode_tokens=[symbols[int(k)+1] for k in phones.argmax(-1)],
        interpretation=(
            'Exact position marginals conditional on the stated output length, '
            'summed over all CTC paths. Positions are dependent; multiplying '
            'these marginals is not a sequence probability. Marginal modes are '
            'a display summary, not a joint MAP path. The original frame CTC '
            'distribution remains the source for complete-candidate scoring. '
            'No language model or phone-frequency correction is added; learned '
            'priors in the original neural posterior are unchanged.'),
    )


def export_marginals(posterior, output, count=None):
    with np.load(posterior, allow_pickle=False) as data:
        result = phone_marginals(data['log_probs'], data['symbols'].tolist(),
                                 data['timestamps'], count)
    result['source_posterior'] = Path(posterior).name
    save_json(output, result)
    return {key: result[key] for key in
            ('expected_count', 'count_variance', 'conditioned_count', 'count_probability')}
