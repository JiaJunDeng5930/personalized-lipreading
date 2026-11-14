"""Post-evaluation diagnostics. This script does not alter predictions or models."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from lip3d.common import read_jsonl, save_json
from lip3d.metrics import edit_counts, corpus_metric
from lip3d.phones import normalize_text, text_to_phones


def categorize(reference, hypothesis):
    categories = ['command', 'color', 'preposition', 'letter', 'number', 'adverb']
    n, m = len(reference), len(hypothesis)
    dp = np.zeros((n+1,m+1), dtype=int)
    dp[:,0] = np.arange(n+1); dp[0,:] = np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i,j] = min(dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]), dp[i-1,j]+1, dp[i,j-1]+1)
    counts = Counter(); i,j=n,m
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]):
            if reference[i-1] != hypothesis[j-1]: counts[categories[i-1]] += 1
            i-=1; j-=1
        elif i and dp[i,j] == dp[i-1,j]+1:
            counts[categories[i-1]] += 1; i-=1
        else:
            counts['insertion'] += 1; j-=1
    return counts


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True);p.add_argument('--runs',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();runs=Path(a.runs)
    refs={r['id']:r['text'] for r in read_jsonl(a.manifest) if r['split']=='test'}
    hard={r['id']:r for r in read_jsonl(runs/'hard_llm/predictions.jsonl')}
    soft={r['id']:r for r in read_jsonl(runs/'posterior_llm/predictions.jsonl')}
    mapping=json.loads((runs/'phone_test/private_id_map.json').read_text())
    payloads=read_jsonl(runs/'phone_test/blind_payloads.jsonl')
    counts=Counter(); comparisons=[];pairs=[];oracle_pairs=[];retained=[]
    for i,r in refs.items():
        reference=normalize_text(r).split()
        old=edit_counts(reference,normalize_text(hard[i]['text']).split())['errors']
        new=edit_counts(reference,normalize_text(soft[i]['text']).split())['errors']
        counts.update(categorize(reference,normalize_text(soft[i]['text']).split()))
        comparisons.append(dict(id=i,hard_errors=old,posterior_errors=new,delta=new-old))
    for p in payloads:
        gold=text_to_phones(refs[mapping[p['id']]],'grid')
        pairs.append((gold,p['candidates'][0]['phones']))
        best=min(p['candidates'],key=lambda c:edit_counts(gold,c['phones'])['errors'])
        oracle_pairs.append((gold,best['phones']))
        retained.append(p['retained_sequence_probability_mass'])
    save_json(a.output,dict(
        substitutions_and_deletions_by_reference_slot=dict(counts),
        per_utterance_comparison=comparisons,
        utterances_improved=sum(r['delta']<0 for r in comparisons),
        utterances_worsened=sum(r['delta']>0 for r in comparisons),
        utterances_unchanged=sum(r['delta']==0 for r in comparisons),
        beam_top1_dictionary_PER=corpus_metric(pairs),
        oracle_top16_dictionary_PER=corpus_metric(oracle_pairs),
        oracle_warning='Uses reference labels to select a candidate; diagnostic upper bound only, not an inference result.',
        retained_top16_model_probability=dict(min=float(min(retained)),median=float(np.median(retained)),max=float(max(retained))),
        candidate_probability_warning='Slot scores are conditional on these retained hypotheses, not empirical correctness probabilities.'))

if __name__=='__main__':main()
