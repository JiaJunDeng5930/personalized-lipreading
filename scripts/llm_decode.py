"""Export requests, call a user-provided local LLM, or import saved LLM responses."""
import argparse, json, traceback
from pathlib import Path
import numpy as np
from lip3d.common import read_jsonl, write_jsonl, save_json
from lip3d.llm import make_request, call_ollama, call_chat_completions, validate_response, rescore_candidates
from lip3d.inference import read_posteriors
p = argparse.ArgumentParser()
p.add_argument('--posterior-dir', required=True)
p.add_argument('--output', required=True)
p.add_argument('--mode', choices=['hard', 'posterior', 'compact'], default='compact')
p.add_argument('--context', default='')
p.add_argument('--model')
p.add_argument('--url', default='http://localhost:11434/api/chat')
p.add_argument('--backend', choices=['ollama', 'chat-completions'], default='ollama')
p.add_argument('--workers', type=int, default=1)
p.add_argument('--timeout', type=float, default=120)
p.add_argument('--responses')
p.add_argument('--policy', choices=['llm', 'phonetic'], default='llm')
a = p.parse_args()
# DEFENSE: public CLI concurrency and timeout settings must bound actual network calls.
if a.workers < 1 or a.timeout <= 0:
    p.error('--workers and --timeout must be positive')
root = Path(a.posterior_dir)
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
payloads = read_jsonl(root / 'blind_payloads.jsonl')
requests = [make_request(q, a.mode, a.context) for q in payloads]
write_jsonl(out / 'requests.jsonl', requests)
if not a.responses and (not a.model):
    print('Requests exported; no LLM was called.')
    raise SystemExit(0)
if a.responses:
    responses = read_jsonl(a.responses)
else:
    from concurrent.futures import ThreadPoolExecutor
    def decode(req):
        try:
            backend = call_ollama if a.backend == 'ollama' else call_chat_completions
            response, receipt = backend(req, a.model, a.url, a.timeout)
            response['status'] = 'ok'
            save_json(out / (req['id'] + '.receipt.json'), receipt)
        # DEFENSE: per-recording network/protocol failures must remain in the scoring denominator.
        except (OSError, ValueError, KeyError, TypeError) as e:
            traceback.print_exc()
            response = dict(id=req['id'], status='failed', error=repr(e), candidates=[])
        return response
    responses = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for response in pool.map(decode, requests):
            responses.append(response)
            write_jsonl(out / 'responses.jsonl', responses)
            print(f'LLM completed {len(responses)}/{len(requests)}: {response["status"]}', flush=True)
lookup = {r['id']: r for r in responses}
mapping = json.loads((root / 'private_id_map.json').read_text())
payload_map = {r['id']: r for r in payloads}
if set(lookup) - set(mapping):
    raise ValueError('Unexpected response IDs')
results = []
for opaque, original in mapping.items():
    try:
        raw = lookup[opaque]
        if raw.get('status', 'ok') != 'ok':
            raise ValueError(raw.get('error', 'LLM failed'))
        response = validate_response(raw, opaque)
        with np.load(root / (opaque + '.npz'), allow_pickle=False) as z:
            result = rescore_candidates(response, read_posteriors(z), z['symbols'].tolist(), payload_map[opaque]['pronunciation_profile'])
        result['phonetic_reranked'] = result['text']
        result['text'] = result['llm_first'] if a.policy == 'llm' else result['phonetic_reranked']
        result['selection_policy'] = a.policy
        if a.policy == 'phonetic' and result.get('rerank_status') == 'failed':
            result['status'] = 'failed'
        result['opaque_id'] = opaque
        result['id'] = original
    # DEFENSE: missing responses, malformed imported JSON, or missing posterior files
    # are failed recordings and remain in the full evaluation denominator.
    except (KeyError, ValueError, TypeError, OSError) as e:
        result = dict(id=original, opaque_id=opaque, text='', llm_first='', status='failed', error=repr(e))
    results.append(result)
write_jsonl(out / 'predictions.jsonl', results)
