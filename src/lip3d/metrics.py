from collections import Counter
import numpy as np
from .phones import normalize_text

def edit_counts(ref, hyp):
    n, m = (len(ref), len(hyp))
    dp = np.zeros((n + 1, m + 1), dtype=int)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), dp[i - 1, j] + 1, dp[i, j - 1] + 1)
    i, j = (n, m)
    s = d = ins = 0
    while i or j:
        if i and j and (dp[i, j] == dp[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])):
            s += ref[i - 1] != hyp[j - 1]
            i -= 1
            j -= 1
        elif i and dp[i, j] == dp[i - 1, j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return dict(substitutions=int(s), deletions=d, insertions=ins, reference_units=n, errors=int(s + d + ins))

def corpus_metric(pairs):
    counts = Counter()
    exact = 0
    for r, h in pairs:
        c = edit_counts(r, h)
        counts.update(c)
        exact += c['errors'] == 0
    return dict(counts, error_rate=counts['errors'] / counts['reference_units'] if counts['reference_units'] else None, samples=len(pairs), exact_matches=exact)

def evaluate_texts(refs, preds):
    if set(preds) - set(refs):
        raise ValueError('Unexpected prediction IDs')
    wp = []
    cp = []
    for i, ref in refs.items():
        r = normalize_text(ref)
        h = normalize_text(preds.get(i, ''))
        wp.append((r.split(), h.split()))
        cp.append((list(r.replace(' ', '')), list(h.replace(' ', ''))))
    return dict(WER=corpus_metric(wp), CER=corpus_metric(cp), missing_predictions=len(set(refs) - set(preds)))

def paired_bootstrap_wer(refs, a, b, repeats=2000, seed=13):
    x = []
    for i, text in refs.items():
        r = normalize_text(text).split()
        x.append((edit_counts(r, normalize_text(a.get(i, '')).split())['errors'], edit_counts(r, normalize_text(b.get(i, '')).split())['errors'], len(r)))
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(repeats, len(x)))
    v = x[draws].sum(1)
    delta = (v[:, 1] - v[:, 0]) / v[:, 2]
    return dict(delta_second_minus_first=float((x[:, 1] - x[:, 0]).sum() / x[:, 2].sum()), percentile_95_interval=np.quantile(delta, [0.025, 0.975]).tolist(), resampling_unit='utterance', repeats=repeats)
