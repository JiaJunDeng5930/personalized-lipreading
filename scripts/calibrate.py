import argparse
import torch
from lip3d.common import read_jsonl, save_json, sha256
from lip3d.inference import MotionRecognizer
from lip3d.phones import encode_target
from lip3d.ctc import log_softmax, sequence_logprob
p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
torch.set_num_threads(1)
r = MotionRecognizer(a.checkpoint)
rows = [v for v in read_jsonl(a.manifest) if v['split'] == 'calibration']
if not rows:
    raise ValueError('No calibration split')
items = [(r.logits(row['features']), encode_target(row['text'], r.state['target'], r.state['profile'])) for row in rows]
result = []
for t in [0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.8, 2.2]:
    loss = -sum((sequence_logprob(log_softmax(x, t), y) for x, y in items)) / sum((len(y) for _, y in items))
    result.append(dict(temperature=t, nll_per_target=loss))
best = min(result, key=lambda q: q['nll_per_target'])
save_json(a.output, dict(**best, search=result, calibration_ids=[r['id'] for r in rows], checkpoint_sha256=sha256(a.checkpoint), interpretation='Fits sequence CTC NLL, not empirical 90%-correct phoneme calibration'))
print(best)
