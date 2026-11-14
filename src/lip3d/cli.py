import argparse, json, time
from pathlib import Path
import torch
import numpy as np
from .common import save_json, choose_device, sha256
from .inference import MotionRecognizer
from .llm import make_request, call_ollama, call_chat_completions, rescore_candidates

def main():
    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--motion', help='Previously extracted FLAME motion NPZ')
    source.add_argument('--video', help='Video file, sampled at the training rate of 25 fps')
    p.add_argument('--spectre-checkpoint', help='Official SPECTRE weights, required with --video')
    p.add_argument('--expression-checkpoint', help='Jointly trained SPECTRE expression head, used with --video')
    p.add_argument('--landmarks', help='dlib 68-point predictor, required with --video')
    p.add_argument('--batch-size', type=int, default=16, help='Maximum face images in one encoder batch')
    p.add_argument('--precision', choices=['float32', 'bfloat16'], default='float32',
                   help='Spatial video encoder precision; coefficients and phoneme inference remain float32')
    p.add_argument('--cache-encoder-features', action='store_true',
                   help='Also save spatial SPECTRE outputs for training; the recognizer does not read them')
    p.add_argument('--recognizer', required=True)
    p.add_argument('--output', required=True)
    probability = p.add_mutually_exclusive_group()
    probability.add_argument('--calibration', help='Probability calibration fitted to this exact checkpoint')
    probability.add_argument('--temperature', type=float, default=1.0,
                             help='Fixed probability temperature selected on development speakers')
    p.add_argument('--device', default='auto')
    p.add_argument('--beam', type=int, default=64)
    p.add_argument('--top-n', type=int, default=16)
    llm = p.add_mutually_exclusive_group()
    llm.add_argument('--ollama-model')
    llm.add_argument('--llm-model', help='Ordinary model served by a chat-completions endpoint')
    p.add_argument('--llm-url', default='http://127.0.0.1:18080/v1/chat/completions')
    p.add_argument('--llm-timeout', type=float, default=120)
    p.add_argument('--llm-mode', choices=['hard', 'posterior', 'compact'], default='compact')
    decoding = p.add_mutually_exclusive_group()
    decoding.add_argument('--lexicon', help='Optional declared vocabulary, one word per line')
    decoding.add_argument('--speed-ensemble', action='store_true', help='Average complete CTC sequence probabilities at 1.0, 0.9 and 1.1 speaking speeds')
    p.add_argument('--word-score', type=float, default=-1.0)
    p.add_argument('--ollama-url', default='http://localhost:11434/api/chat')
    p.add_argument('--context', default='')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--policy', choices=['llm', 'phonetic'], default='llm')
    a = p.parse_args()
    # DEFENSE: --video requires both external pretrained assets to produce motion.
    if a.video and (not a.spectre_checkpoint or not a.landmarks):
        p.error('--video requires --spectre-checkpoint and --landmarks')
    # DEFENSE: an already extracted motion file cannot be updated by a video head.
    if a.expression_checkpoint and not a.video:
        p.error('--expression-checkpoint requires --video')
    # DEFENSE: nonpositive CLI batch/thread counts cannot execute a bounded run.
    if a.batch_size < 1 or a.threads < 1:
        p.error('--batch-size and --threads must be positive')
    torch.set_num_threads(a.threads)
    device = choose_device(a.device)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    # Reusing an output directory starts a new transcript attempt. A request-only
    # run must not retain a successful transcript from an earlier LLM call.
    for name in ['text.json', 'llm_receipt.json']:
        (out / name).unlink(missing_ok=True)
    started = time.perf_counter()
    run = dict(status='running', input_kind='video' if a.video else 'motion',
               recognizer_sha256=sha256(a.recognizer), device=device, timings={})
    save_json(out / 'run.json', run)
    tick = time.perf_counter()
    r = MotionRecognizer(a.recognizer, device)
    # DEFENSE: the user may select the bundled character baseline as a recognizer.
    if r.state['target'] != 'phoneme':
        raise ValueError('Need a phoneme recognizer checkpoint')
    run['timings']['recognizer_load_seconds'] = time.perf_counter() - tick
    expected_head = r.state.get('expression_checkpoint_sha256')
    # DEFENSE: jointly trained recognition weights require their paired video head.
    if a.video and expected_head and (not a.expression_checkpoint or sha256(a.expression_checkpoint) != expected_head):
        raise ValueError('Recognizer requires its matching --expression-checkpoint')
    motion = a.motion
    if a.video:
        from .spectre import SpectreEncoder, FaceCropper, export_motion, extraction_provenance
        tick = time.perf_counter()
        encoder = SpectreEncoder(a.spectre_checkpoint, device, a.precision, a.expression_checkpoint)
        cropper = FaceCropper(a.landmarks)
        provenance = extraction_provenance(a.spectre_checkpoint, a.landmarks, a.precision, a.expression_checkpoint)
        run['timings']['video_model_load_seconds'] = time.perf_counter() - tick
        tick = time.perf_counter()
        motion = out / 'motion.npz'
        run['video'] = export_motion(encoder, cropper, a.video, motion, provenance, a.batch_size,
                                    a.cache_encoder_features)
        run['timings']['video_extraction_seconds'] = time.perf_counter() - tick
        del encoder, cropper
    temp = a.temperature
    if a.calibration:
        cal = json.loads(Path(a.calibration).read_text())
        temp = cal['temperature']
        # DEFENSE: temperature fitted to another checkpoint changes its probabilities.
        if cal['checkpoint_sha256'] != run['recognizer_sha256']:
            raise ValueError('Calibration mismatch')
    tick = time.perf_counter()
    payload, arrays, lp, _ = r.predict(motion, 'input', temp, a.beam, a.top_n, a.speed_ensemble)
    run['timings']['phoneme_inference_and_search_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    run['temperature'] = temp
    run['speed_ensemble'] = a.speed_ensemble
    np.savez_compressed(out / 'posterior.npz', **arrays)
    if a.lexicon:
        from .lexicon import WordDecoder
        decoder = WordDecoder(a.lexicon, r.symbols, r.state['profile'], word_score=a.word_score)
        payload['phonetic_word_candidates'] = decoder.decode(lp)
        payload['word_candidate_semantics'] = 'Vocabulary-constrained CTC beam scores including a word insertion penalty; not probabilities'
        run['lexicon_sha256'] = sha256(a.lexicon)
    save_json(out / 'phonemes.json', payload)
    request = make_request(payload, a.llm_mode, a.context)
    save_json(out / 'llm_request.json', request)
    run['timings']['posterior_export_seconds'] = time.perf_counter() - tick
    run['frames'] = payload['frames']
    if a.ollama_model or a.llm_model:
        tick = time.perf_counter()
        if a.llm_model:
            response, receipt = call_chat_completions(request, a.llm_model, a.llm_url, a.llm_timeout)
        else:
            response, receipt = call_ollama(request, a.ollama_model, a.ollama_url, a.llm_timeout)
        save_json(out / 'llm_receipt.json', receipt)
        result = rescore_candidates(response, lp, r.symbols, r.state['profile'])
        result['phonetic_reranked'] = result['text']
        result['text'] = result['llm_first'] if a.policy == 'llm' else result['phonetic_reranked']
        result['selection_policy'] = a.policy
        if a.policy == 'phonetic' and result.get('rerank_status') == 'failed':
            result['status'] = 'failed'
        save_json(out / 'text.json', result)
        run['timings']['llm_seconds'] = time.perf_counter() - tick
        run['status'] = result['status']
        print(result['text'])
    else:
        run['status'] = 'request_exported'
        print('Saved phoneme probabilities and an LLM request. No LLM call was made.')
    run['timings']['total_seconds'] = time.perf_counter() - started
    save_json(out / 'run.json', run)
if __name__ == '__main__':
    main()
