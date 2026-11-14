import argparse
from lip3d.common import read_jsonl, save_json
from lip3d.metrics import evaluate_texts, corpus_metric, paired_bootstrap_wer
from lip3d.phones import text_to_phones
p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--predictions', required=True)
p.add_argument('--output', required=True)
p.add_argument('--split', default='test')
p.add_argument('--profile', default='english')
p.add_argument('--compare')
a = p.parse_args()
rows = [r for r in read_jsonl(a.manifest) if r['split'] == a.split]
# DEFENSE: a mismatched --split previously produced a successful score report with no reference words.
if not rows:
    p.error(f"No records for requested split '{a.split}'")
refs = {r['id']: r['text'] for r in rows}
ps = {r['id']: r for r in read_jsonl(a.predictions)}
if set(ps) - set(refs):
    raise ValueError('Unexpected prediction IDs')
result = dict(split=a.split, samples=len(refs), failed_or_missing=sum((i not in ps or ps[i].get('status') != 'ok' for i in refs)))
if any(('phones' in r for r in ps.values())):
    result['PER_dictionary_reference'] = corpus_metric([(text_to_phones(t, a.profile), ps.get(i, {}).get('phones', [])) for i, t in refs.items()])
else:
    hypotheses = {i: r.get('text', '') if r.get('status') == 'ok' else '' for i, r in ps.items()}
    result.update(evaluate_texts(refs, hypotheses))
    if any(('llm_first' in r for r in ps.values())):
        result['LLM_first'] = evaluate_texts(refs, {i: r.get('llm_first', '') for i, r in ps.items()})
    if any('phonetic_reranked' in r for r in ps.values()):
        result['CTC_reranked'] = evaluate_texts(refs, {i: r.get('phonetic_reranked', '') for i, r in ps.items()})
    if a.compare:
        other = {r['id']: r.get('text', '') if r.get('status') == 'ok' else '' for r in read_jsonl(a.compare)}
        result['paired_comparison'] = paired_bootstrap_wer(refs, other, hypotheses)
result['pronunciation_profile'] = a.profile
result['declared_speakers'] = sorted({row['speaker'] for row in rows if 'speaker' in row})
save_json(a.output, result)
print(result)
