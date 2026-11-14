"""Audit sample and file duplication; never send the audit or references to the LLM."""
import argparse
from collections import defaultdict,Counter
from lip3d.common import read_jsonl,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
rows=read_jsonl(a.manifest);by_hash=defaultdict(list);by_text=defaultdict(list)
for r in rows:
    by_hash[sha256(r['video'])].append(dict(id=r['id'],split=r['split']))
    by_text[r['text']].append(dict(id=r['id'],split=r['split']))
file_duplicates=[items for items in by_hash.values() if len(items)>1]
text_overlap=[items for items in by_text.values() if len(set(r['split'] for r in items))>1]
save_json(a.output,dict(total=len(rows),split_counts=dict(Counter(r['split'] for r in rows)),speaker_counts=dict(Counter(r['speaker'] for r in rows)),duplicate_video_groups=file_duplicates,cross_split_duplicate_text_groups=text_overlap,claim_scope='Single-speaker pilot; NOT speaker-independent'))
if file_duplicates:raise ValueError('Duplicate video content detected')
print('Audited',len(rows),'clips; cross-split repeated texts:',len(text_overlap))
