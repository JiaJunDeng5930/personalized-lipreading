"""Score every frozen Mandarin query, retaining missing and failed predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jieba
import jiwer
from lip3d.mandarin import normalize_text as normalize


def indexed(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [row['id'] for row in rows]
    # DEFENSE: duplicate external IDs can overwrite a failed or incorrect query.
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate query ID')
    return {row['id']: row for row in rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--id-map', help='Private opaque-to-original ID JSON for saved blind text answers')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    refs, preds = indexed(args.manifest), indexed(args.predictions)
    if args.id_map:
        mapping = json.loads(Path(args.id_map).read_text())
        # DEFENSE: an imported blind-answer map can otherwise overwrite two
        # different queries or assign an answer to an unannounced recording.
        if (len(mapping.values()) != len(set(mapping.values())) or
                set(mapping.values()) - set(refs) or set(preds) - set(mapping)):
            raise ValueError('Blind ID map must uniquely identify known queries')
        preds = {mapping[key]: row for key, row in preds.items()}
    # DEFENSE: empty references or foreign prediction IDs cannot define this frozen benchmark.
    if not refs or set(preds) - set(refs):
        raise ValueError('Nonempty references and known prediction IDs required')
    jieba.setLogLevel(40)
    tokenizer = jieba.Tokenizer()
    tokenizer.initialize()
    rows = []
    totals = dict(character_errors=0, reference_characters=0, substitutions=0, deletions=0,
                  insertions=0, missing_predictions=0, failed_predictions=0,
                  reference_words=0, word_errors=0, exact_sentences=0)
    for key, reference in refs.items():
        missing = key not in preds
        prediction = preds.get(key, {})
        failed = not missing and prediction.get('status', 'ok') not in ('ok', 'success')
        truth = normalize(reference['text'])
        # DEFENSE: a punctuation-only reference contributes no denominator and hides unusable labels.
        if not truth:
            raise ValueError(f'Empty normalized reference: {key}')
        hypothesis = '' if missing or failed else normalize(prediction.get('text', ''))
        chars = jiwer.process_characters(truth, hypothesis)
        words = jiwer.process_words(' '.join(tokenizer.cut(truth, HMM=False)),
                                   ' '.join(tokenizer.cut(hypothesis, HMM=False)))
        error = chars.substitutions + chars.deletions + chars.insertions
        word_error = words.substitutions + words.deletions + words.insertions
        detail = dict(id=key, reference=truth, hypothesis=hypothesis, missing=missing, failed=failed,
                      character_errors=error, reference_characters=len(truth), cer=error/len(truth),
                      substitutions=chars.substitutions, deletions=chars.deletions, insertions=chars.insertions,
                      word_errors=word_error, reference_words=words.hits+words.substitutions+words.deletions)
        rows.append(detail)
        for name in ('character_errors', 'reference_characters', 'substitutions', 'deletions', 'insertions',
                     'reference_words', 'word_errors'):
            totals[name] += detail[name]
        totals['missing_predictions'] += missing
        totals['failed_predictions'] += failed
        totals['exact_sentences'] += error == 0
    result = dict(totals, queries=len(refs), cer=totals['character_errors']/totals['reference_characters'],
                  wer=totals['word_errors']/totals['reference_words'],
                  target_passed=totals['character_errors']*20 < totals['reference_characters']
                  and totals['missing_predictions'] == totals['failed_predictions'] == 0,
                  word_target_passed=totals['word_errors']*20 < totals['reference_words']
                  and totals['missing_predictions'] == totals['failed_predictions'] == 0,
                  text_thresholds_passed=totals['character_errors']*20 < totals['reference_characters']
                  and totals['word_errors']*20 < totals['reference_words']
                  and totals['missing_predictions'] == totals['failed_predictions'] == 0,
                  measurement_scope='Text predictions only; upstream video and pronunciation provenance must be established by the run protocol',
                  normalization='Unicode NFKC; remove whitespace, punctuation and Cf format controls; retain all other characters',
                  word_tokenizer='jieba 0.42.1 default dictionary, HMM=False',
                  manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                  predictions_sha256=hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(), rows=rows)
    if args.id_map:
        result['id_map_sha256'] = hashlib.sha256(Path(args.id_map).read_bytes()).hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
