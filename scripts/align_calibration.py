"""Align known reading text to calibration audio; never process query recordings."""
import argparse
import time
from pathlib import Path

import torch

from lip3d.alignment import CalibrationAligner
from lip3d.common import read_jsonl, save_json, sha256, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--model-directory', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--profile', choices=['english', 'grid'], default='english')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row['split'] == 'calibration']
    # DEFENSE: a query-only manifest must not accidentally become acoustic recognition input.
    if not rows:
        parser.error('No calibration recordings in manifest')
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    aligner = CalibrationAligner(args.model_directory)
    aligned, trace = [], []
    for row in rows:
        before = time.perf_counter()
        spans = aligner.word_spans(row['video'], row['text'], args.profile)
        aligned.append(dict(row, word_spans=spans))
        trace.append(dict(id=row['id'], words=len(spans), seconds=time.perf_counter() - before,
                          video_sha256=sha256(row['video'])))
        print(dict(completed=len(aligned), total=len(rows), **trace[-1]), flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / 'manifest.jsonl', aligned)
    model_files = {path.name: sha256(path) for path in Path(args.model_directory).iterdir()
                   if path.name in {'model.safetensors', 'config.json', 'preprocessor_config.json',
                                    'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json'}}
    save_json(output / 'alignment.json', dict(
        source_manifest_sha256=sha256(args.manifest), model_files=model_files,
        profile=args.profile, recordings=len(aligned), words=sum(row['words'] for row in trace),
        seconds=time.perf_counter() - started, alignment='known-text CTC forced alignment',
        reference_boundaries_used=False, processed_split='calibration', rows=trace,
    ))


if __name__ == '__main__':
    main()
