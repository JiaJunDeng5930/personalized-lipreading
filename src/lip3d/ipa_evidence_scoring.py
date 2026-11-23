"""Score complete IPA distributions independently of candidate summaries."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .common import read_jsonl, save_json, sha256
from .ctc import sequence_logprob
from .ipa_evidence import read_history_posterior, validate_ipa_distribution


def _read_lattice(path, sample_id):
    evidence = json.loads(path.read_text(encoding='utf-8'))
    # DEFENSE: this public scorer accepts exported IPA evidence, not an English
    # posterior, another recording's evidence, or a differently indexed blank.
    if (evidence['schema'] != 'lip3d.ipa-evidence.v1' or evidence['unit'] != 'ipa'
            or evidence['id'] != sample_id):
        raise ValueError(f'Expected matching IPA evidence for {sample_id}')
    lattice = evidence['ctc_lattice']
    if lattice['blank_index'] != 0:
        # DEFENSE: a changed blank index changes which paths spell a target.
        raise ValueError('IPA evidence requires blank_index=0')
    log_probs = np.asarray([
        [-np.inf if value is None else value for value in row]
        for row in lattice['log_probabilities']
    ], dtype=np.float64)
    symbols = lattice['symbols']
    timestamps = np.asarray(lattice['timestamps_seconds'], dtype=np.float64)
    validate_ipa_distribution(log_probs, symbols, timestamps, sample_id)
    return log_probs, symbols


def score_evidence(manifest, output):
    manifest = Path(manifest)
    references = read_jsonl(manifest)
    # DEFENSE: an empty external manifest has no proper-score denominator.
    if not references:
        raise ValueError('A nonempty reference manifest is required')

    records, evidence_hashes = [], {}
    for reference in references:
        evidence_path = manifest.parent / reference['evidence']
        history = evidence_path.suffix == '.npz'
        if history:
            distribution, symbols = read_history_posterior(evidence_path, reference['id'])
        else:
            log_probs, symbols = _read_lattice(evidence_path, reference['id'])
        tokens = reference['tokens']
        # DEFENSE: imported references must be token lists from this IPA alphabet;
        # a blank token or a text string would score a different event.
        if (not isinstance(tokens, list)
                or any(not isinstance(token, str) or token not in symbols[1:]
                       for token in tokens)):
            raise ValueError(f'Expected nonblank IPA reference tokens for {reference["id"]}')
        lookup = {symbol: index for index, symbol in enumerate(symbols)}
        target = [lookup[token] for token in tokens]
        log_probability = (float(distribution.sequence_logprobs([target])[0]) if history
                           else sequence_logprob(log_probs, target))
        # DEFENSE: a target can have no CTC path, for example more repeated
        # reference phones than available frames. Its log loss is infinite.
        if not math.isfinite(log_probability):
            raise ValueError(f'Zero-probability reference sequence: {reference["id"]}')
        records.append(dict(
            id=reference['id'], reference_phones=len(tokens),
            log_probability=log_probability,
            negative_log_likelihood=-log_probability,
        ))
        evidence_hashes[reference['id']] = sha256(evidence_path)

    total_nll = math.fsum(row['negative_log_likelihood'] for row in records)
    reference_phones = sum(row['reference_phones'] for row in records)
    report = dict(
        schema='lip3d.ipa-evidence-score.v1', queries=len(records),
        reference_phones=reference_phones,
        total_negative_log_likelihood=total_nll,
        mean_sequence_nll=total_nll / len(records),
        # Empty IPA sequences are legal CTC targets but supply no phone denominator.
        nll_per_reference_phone=total_nll / reference_phones if reference_phones else None,
        score_semantics=(
            'Negative natural log of each reference sequence probability under '
            'the complete CTC model posterior, summing all alignments. '
            'Mean sequence NLL weights queries equally; lower is better. '
            'The per-reference-phone value rescales the same total on a fixed corpus. '
            'This score neither verifies a prior-free visual likelihood nor '
            'measures text CER or establishes the 5% end-to-end goal.'
        ),
        manifest_sha256=sha256(manifest), evidence_sha256=evidence_hashes,
        records=records,
    )
    save_json(output, report)
    return report
