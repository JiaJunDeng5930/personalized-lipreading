"""Measure corpus IPA unit error on a frozen query set."""
from __future__ import annotations

import argparse
import json
import unicodedata

from lip3d.common import read_jsonl, save_json, sha256
from lip3d.metrics import edit_counts


def units(sequence, sample_id):
    # DEFENSE: joining or splitting a rendered string would change unit boundaries.
    if (not isinstance(sequence, list) or
            any(not isinstance(unit, str) or not unit or unit == '<blank>' or any(c.isspace() for c in unit)
                for unit in sequence)):
        raise ValueError(f'Expected an array of IPA units for {sample_id}')
    return [unicodedata.normalize('NFC', unit) for unit in sequence]


def evaluate(manifest, predictions):
    references = read_jsonl(manifest)
    indexed = {row['id']: row for row in read_jsonl(predictions)}
    # DEFENSE: foreign predictions may refer to a different frozen query set.
    if set(indexed) - {row['id'] for row in references}:
        raise ValueError('Predictions contain IDs outside the frozen query set')
    details = []
    for row in references:
        sample_id = row['id']
        reference = units(row['ipa'], sample_id)
        prediction = indexed.get(sample_id)
        missing = prediction is None
        failed = not missing and prediction.get('status', 'ok') == 'failed'
        if missing or failed:
            hypothesis = []
        elif 'ipa' in prediction:
            hypothesis = units(prediction['ipa'], sample_id)
        else:
            # `duration_ipa predict` puts the chosen sequence first.
            candidates = prediction.get('candidates')
            # DEFENSE: a successful result must identify one sequence, which may be empty.
            if not candidates:
                raise ValueError(f'No IPA sequence in successful prediction for {sample_id}')
            hypothesis = units(candidates[0]['ipa'], sample_id)
        counts = edit_counts(reference, hypothesis)
        details.append(dict(id=sample_id, missing=missing, failed=failed, **counts))
    totals = {key: sum(row[key] for row in details) for key in
              ('substitutions', 'deletions', 'insertions', 'reference_units', 'errors')}
    # DEFENSE: a corpus consisting only of silence cannot establish an error rate.
    if not totals['reference_units']:
        raise ValueError('The frozen query set must contain reference IPA units')
    return dict(totals, queries=len(details),
                missing_predictions=sum(row['missing'] for row in details),
                failed_predictions=sum(row['failed'] for row in details),
                per=totals['errors'] / totals['reference_units'],
                below_ten_percent=totals['errors'] * 10 < totals['reference_units'],
                manifest_sha256=sha256(manifest), predictions_sha256=sha256(predictions),
                records=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = evaluate(args.manifest, args.predictions)
    save_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != 'records'}))


if __name__ == '__main__':
    main()
