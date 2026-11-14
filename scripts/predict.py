import argparse, json, hashlib, traceback
from pathlib import Path
import numpy as np
import torch
from lip3d.common import read_jsonl, write_jsonl, save_json, sha256
from lip3d.inference import MotionRecognizer
from lip3d.ctc import log_softmax, greedy
p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--output', required=True)
p.add_argument('--split', default='test')
probability = p.add_mutually_exclusive_group()
probability.add_argument('--calibration', help='Probability calibration fitted to this exact checkpoint')
probability.add_argument('--temperature', type=float, default=1.0,
                         help='Fixed probability temperature selected on development speakers')
p.add_argument('--beam', type=int, default=64)
p.add_argument('--top-n', type=int, default=16)
p.add_argument('--speed-ensemble', action='store_true', help='Equal CTC sequence mixture at 1.0, 0.9 and 1.1 speaking speeds')
a = p.parse_args()
torch.set_num_threads(1)
r = MotionRecognizer(a.checkpoint)
rows = [v for v in read_jsonl(a.manifest) if v['split'] == a.split]
# DEFENSE: selecting test from a validation-only manifest previously reported successful prediction of zero queries.
if not rows:
    p.error(f"No records for requested split '{a.split}'")
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
temp = a.temperature
if a.calibration:
    cal = json.loads(Path(a.calibration).read_text())
    temp = cal['temperature']
    if cal['checkpoint_sha256'] != sha256(a.checkpoint):
        raise ValueError('Calibration/checkpoint mismatch')
results = []
blind = []
mapping = {}
for row in rows:
    opaque = hashlib.sha256(('lip3d-blind:' + row['id']).encode()).hexdigest()[:12]
    mapping[opaque] = row['id']
    try:
        if r.state['target'] == 'phoneme':
            payload, arrays, lp, phones = r.predict(row['features'], opaque, temp, a.beam, a.top_n, a.speed_ensemble)
            np.savez_compressed(out / (opaque + '.npz'), **arrays)
            payload['pronunciation_profile'] = r.state['profile']
            save_json(out / (opaque + '.json'), payload)
            blind.append(payload)
            results.append(dict(id=row['id'], opaque_id=opaque, status='ok', phones=phones))
        else:
            # DEFENSE: the retained character baseline has no phoneme-mixture contract.
            if a.speed_ensemble:
                raise ValueError('--speed-ensemble requires a phoneme checkpoint')
            logits = r.logits(row['features'])
            lp = log_softmax(logits, temp)
            np.savez_compressed(out / (opaque + '.npz'), logits=logits, log_probs=lp.astype(np.float32), symbols=np.asarray(r.symbols))
            results.append(dict(id=row['id'], opaque_id=opaque, status='ok', text=''.join((r.symbols[t] for t in greedy(lp)))))
    # DEFENSE: an external batch may contain missing/corrupt motion or incompatible
    # feature metadata. Preserve the failed row while processing the other inputs.
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        traceback.print_exc()
        results.append(dict(id=row['id'], opaque_id=opaque, status='failed', text='', error=repr(e)))
write_jsonl(out / 'predictions.jsonl', results)
write_jsonl(out / 'blind_payloads.jsonl', blind)
save_json(out / 'private_id_map.json', mapping)
save_json(out / 'run.json', dict(checkpoint_sha256=sha256(a.checkpoint), split=a.split, temperature=temp, beam=a.beam, top_n=a.top_n, speed_ensemble=a.speed_ensemble, phone_decision='maximum retained mixture sequence probability' if a.speed_ensemble else 'greedy CTC path', total=len(rows), failed=sum((r['status'] != 'ok' for r in results))))
print('predicted', len(rows))
