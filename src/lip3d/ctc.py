"""CTC sequence posteriors. Candidate summaries do not imply independent slots."""
from dataclasses import dataclass
from collections import defaultdict
import math
import numpy as np
NEG_INF = float('-inf')

def logadd(*values):
    m = max(values)
    return m if m == NEG_INF else m + math.log(sum((math.exp(v - m) for v in values)))

def log_softmax(logits, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Invalid temperature')
    x = np.asarray(logits, dtype=np.float64) / temperature
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite logits [T,C]')
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))

def validate(logp):
    if logp.ndim != 2 or not len(logp) or logp.shape[1] < 2:
        raise ValueError('Expected nonempty log probabilities [T,C]')
    if np.isnan(logp).any() or np.isposinf(logp).any() or (not np.allclose(np.exp(logp).sum(-1), 1, atol=1e-05)):
        raise ValueError('Invalid probability rows')

def collapse(path, blank=0):
    result = []
    last = blank
    for c in path:
        if c != blank and c != last:
            result.append(int(c))
        last = c
    return tuple(result)

def greedy(logp, blank=0):
    return collapse(np.argmax(logp, axis=-1), blank)


def emission_count_probabilities(logp):
    """Sum CTC paths by the number of emitted units after collapse."""
    logp = np.asarray(logp, dtype=np.float64)
    validate(logp)
    frames, symbols = logp.shape
    previous = np.zeros((frames + 1, symbols))
    previous[0, 0] = 1.
    for frame, probabilities in enumerate(np.exp(logp), start=1):
        current = previous[:frame + 1]
        total = current.sum(axis=1)
        following = current * probabilities
        following[:, 0] = total * probabilities[0]
        new_phone = np.maximum(0., total[:-1, None] - current[:-1, 1:])
        following[1:, 1:] += new_phone * probabilities[1:]
        previous[:frame + 1] = following
    return previous.sum(axis=1)

def ctc_sequence_logprobs(logp, sequences, blank=0):
    """Sum the alignment probabilities of each fixed sequence, with gradients."""
    import torch
    targets = torch.tensor([token for sequence in sequences for token in sequence],
                           dtype=torch.long, device=logp.device)
    target_lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    emissions = logp.unsqueeze(1).expand(-1, len(sequences), -1).contiguous()
    input_lengths = torch.full((len(sequences),), len(logp), dtype=torch.long)
    return -torch.nn.functional.ctc_loss(emissions, targets, input_lengths, target_lengths,
                                         blank=blank, reduction='none', zero_infinity=False)

def _sequence_logprobs(logp, sequences, blank=0):
    """Batch exact alignment sums in PyTorch's native CTC implementation."""
    if isinstance(logp, tuple):
        # Different speaking speeds do not share CTC frame alignments.
        scores = np.stack([_sequence_logprobs(view, sequences, blank) for view in logp])
        return np.logaddexp.reduce(scores, axis=0) - math.log(len(logp))
    import torch
    validate(logp)
    return ctc_sequence_logprobs(torch.from_numpy(np.ascontiguousarray(logp, dtype=np.float64)),
                                 sequences, blank).numpy()

def ctc_expected_edit_count(logp, sequences, edit_counts, log_prior=None, blank=0):
    """Return the expected edit count conditional on the supplied unique hypotheses."""
    scores = ctc_sequence_logprobs(logp, sequences, blank)
    if log_prior is not None:
        scores = scores + logp.new_tensor(log_prior)
    return (scores.softmax(dim=0) * logp.new_tensor(edit_counts)).sum()


def sequence_logprob(logp, tokens, blank=0):
    """Exact CTC sequence probability, or an equal mixture of CTC distributions."""
    view = logp[0] if isinstance(logp, tuple) else logp
    # DEFENSE: imported text candidates must map to real nonblank target symbols.
    if any(t == blank or t < 0 or t >= view.shape[1] for t in tokens):
        raise ValueError('Invalid target symbol')
    return float(_sequence_logprobs(logp, [tokens], blank)[0])

@dataclass(frozen=True)
class Hypothesis:
    tokens: tuple
    log_probability: float

def prefix_beam_search(logp, width=64, top_n=16, blank=0):
    from flashlight.lib.text.decoder import (
        CriterionType, LexiconFreeDecoder, LexiconFreeDecoderOptions, ZeroLM,
    )
    validate(logp)
    # DEFENSE: public CLI beam sizes must leave at least one candidate to summarize.
    if width < 1 or top_n < 1:
        raise ValueError('Positive beam sizes required')
    emissions = np.ascontiguousarray(logp, dtype=np.float32)
    options = LexiconFreeDecoderOptions(
        beam_size=width, beam_size_token=emissions.shape[1], beam_threshold=100.0,
        lm_weight=0.0, sil_score=0.0, log_add=True, criterion_type=CriterionType.CTC,
    )
    language_model = ZeroLM()
    decoder = LexiconFreeDecoder(options, language_model, -1, blank, [])
    paths = decoder.decode(emissions.ctypes.data, *emissions.shape)
    # Flashlight includes a non-emitting sentinel at each end of its frame path.
    candidates = {collapse(path.tokens[1:-1], blank) for path in paths}
    candidates.add(greedy(logp, blank))
    # Beam scores omit pruned alignments. Recompute every retained sequence on the
    # complete posterior before publishing probability mass or relative weights.
    candidates = sorted(candidates)
    scores = _sequence_logprobs(logp, candidates, blank)
    scored = [Hypothesis(tokens, float(score)) for tokens, score in zip(candidates, scores)]
    return sorted(scored, key=lambda h: (-h.log_probability, h.tokens))[:top_n]

def align_to_base(base, seq):
    n, m = (len(base), len(seq))
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j - 1] + (base[i - 1] != seq[j - 1]), dp[i - 1, j] + 1, dp[i, j - 1] + 1)
    i, j = (n, m)
    ops = []
    while i or j:
        if i and j and (dp[i, j] == dp[i - 1, j - 1] + (base[i - 1] != seq[j - 1])):
            ops.append(('at', i - 1, seq[j - 1]))
            i -= 1
            j -= 1
        elif i and dp[i, j] == dp[i - 1, j] + 1:
            ops.append(('at', i - 1, None))
            i -= 1
        else:
            ops.append(('before', i, seq[j - 1]))
            j -= 1
    at = {}
    before = defaultdict(list)
    for kind, pos, value in reversed(ops):
        if kind == 'at':
            at[pos] = value
        else:
            before[pos].append(value)
    return (at, before)

def sparse_frame_evidence(logp, symbols, top_k=5):
    """Unconditional frame probabilities, separate from candidate-conditioned slots."""
    probabilities = np.exp(logp)
    rows = []
    for frame, p in enumerate(probabilities):
        indices = np.argsort(-p[1:], kind="stable")[:top_k] + 1
        rows.append({
            "frame": frame,
            "blank": float(p[0]),
            "phones": [{"phone": symbols[int(i)], "probability": float(p[i])} for i in indices],
            "other_phone_mass": max(0.0, float(1.0 - p[0] - p[indices].sum())),
        })
    return rows


def posterior_payload(logp, symbols, sample_id, width=64, top_n=16, temperature=1.0):
    views = logp if isinstance(logp, tuple) else (logp,)
    if len(symbols) != views[0].shape[1]:
        raise ValueError('Symbol count mismatch')
    if len(views) == 1:
        hs = prefix_beam_search(views[0], width, top_n)
    else:
        proposals = {h.tokens for view in views for h in prefix_beam_search(view, width, top_n)}
        proposals = sorted(proposals)
        scores = _sequence_logprobs(views, proposals)
        scored = [Hypothesis(tokens, float(score)) for tokens, score in zip(proposals, scores)]
        hs = sorted(scored, key=lambda h: (-h.log_probability, h.tokens))[:top_n]
    mass = logadd(*(h.log_probability for h in hs))
    weights = [math.exp(h.log_probability - mass) for h in hs]
    base = hs[0].tokens
    aligns = [align_to_base(base, h.tokens) for h in hs]
    slots = []
    for i in range(len(base) + 1):
        ins_count = max((len(ins.get(i, [])) for _, ins in aligns), default=0)
        for kind, j in [('before', j) for j in range(ins_count)] + ([('at', 0)] if i < len(base) else []):
            dist = defaultdict(float)
            for (at, ins), w in zip(aligns, weights):
                t = at.get(i) if kind == 'at' else ins[i][j] if j < len(ins.get(i, [])) else None
                dist['<epsilon>' if t is None else symbols[t]] += w
            ordered = sorted(dist.items(), key=lambda x: (-x[1], x[0]))
            slots.append(dict(index=len(slots), insertion=kind == 'before', position_in_best=i, alternatives=[dict(phone=p, probability=round(w, 6)) for p, w in ordered], dominant_over_0_9=ordered[0][1] >= 0.9))
    payload = dict(schema='lip3d.phoneme-posterior.v1', id=sample_id, alphabet='ARPABET without stress', frames=len(views[0]), frame_evidence=sparse_frame_evidence(views[0], symbols), beam_width=width, temperature=temperature, probability_semantics='CTC model posterior; slot scores CONDITIONAL on retained candidates, not empirical correctness', retained_sequence_probability_mass=math.exp(mass), greedy_phones=[symbols[t] for t in greedy(views[0])], candidates=[dict(phones=[symbols[t] for t in h.tokens], log_probability=h.log_probability, conditional_probability=weights[i]) for i, h in enumerate(hs)], slots=slots, warning='Candidates preserve dependencies and length uncertainty; do not combine independent slot maxima or hard-commit 0.9 scores.')
    if len(views) > 1:
        payload.update(
            schema='lip3d.phoneme-mixture.v1',
            probability_semantics='Equal mixture of complete CTC sequence distributions; slot scores CONDITIONAL on retained candidates, not empirical correctness',
            frame_evidence=[dict(view=i, frames=sparse_frame_evidence(view, symbols)) for i, view in enumerate(views)],
            frame_evidence_semantics='Each view has a separate frame clock. Frames are not averaged across views.',
        )
        payload['unwarped_greedy_phones'] = payload.pop('greedy_phones')
    return payload
