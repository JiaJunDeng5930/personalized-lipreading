"""Align only source/calibration audio to its prescribed Chinese transcript."""
import argparse
import json
from pathlib import Path
import time

from lip3d.common import read_jsonl, save_json, write_jsonl
from lip3d.mandarin_alignment import MandarinAligner
from lip3d.mandarin_phone_alignment import MandarinPhoneAligner

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--manifest', required=True)
p.add_argument('--model-directory', required=True)
p.add_argument('--acoustic-model', choices=('zipformer', 'charsiu'), default='zipformer',
               help='Use Charsiu for separate initial and final timing at 10 ms resolution')
p.add_argument('--output', required=True)
args = p.parse_args()
rows = read_jsonl(args.manifest)
# DEFENSE: a query transcript must never acquire training-only acoustic supervision.
if not rows or any(r['split'] not in {'train', 'calibration'} for r in rows):
    raise ValueError('Alignment accepts only nonempty source train or calibration records')
aligner = (MandarinPhoneAligner if args.acoustic_model == 'charsiu' else MandarinAligner)(args.model_directory)
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
aligned, reports = [], []
started = time.perf_counter()
for row in rows:
    spans, report = aligner.align(row['audio'], row['text'])
    aligned.append(dict(row, syllable_spans=spans))
    reports.append(dict(id=row['id'], **report))
    write_jsonl(output/'manifest.jsonl', aligned)
    if len(aligned) % 20 == 0:
        print(json.dumps(dict(aligned=len(aligned), total=len(rows), seconds=time.perf_counter()-started)), flush=True)
save_json(output/'run.json', dict(identity=aligner.identity, recordings=reports,
                                  seconds=time.perf_counter()-started,
                                  input_contract='known prescribed text and same-recording audio; no queries'))
