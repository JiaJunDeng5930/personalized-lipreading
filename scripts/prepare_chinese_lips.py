"""Fetch a frozen speaker-separated Chinese-LiPS subset by HTTP ZIP ranges."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time

import cv2
import requests
from remotezip import RemoteZip

REVISION = 'db96948538811029011eee44602438a26710ecd9'
BASE = f'https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/{REVISION}/'
SOURCES = ('060', '070', '113', '119', '127', '139', '155', '168')
DEVELOPMENT = ('175', '189')
FINAL = ('019', '041')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def sentence(text):
    return ''.join(re.findall(r'[\u3400-\u9fff]', text))


def ordered(rows, seed):
    return sorted(rows, key=lambda r: hashlib.sha256(f'{seed}:{r["ID"]}'.encode()).digest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source-per-speaker', type=int, default=80)
    parser.add_argument('--candidates-per-speaker', type=int, default=60)
    parser.add_argument('--queries-per-speaker', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261102)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    metadata = []
    for split in ('valid', 'test'):
        path = out / f'meta_{split}.csv'
        if not path.exists():
            response = requests.get(BASE + path.name, timeout=45)
            response.raise_for_status()
            path.write_bytes(response.content)
        for row in csv.DictReader(path.open()):
            # DEFENSE: this Mandarin benchmark excludes mixed-script reading;
            # its pronunciation contract explicitly rejects unspoken numerals/Latin text.
            if re.search(r'[A-Za-z0-9]', row['TEXT']) or not 8 <= len(sentence(row['TEXT'])) <= 65:
                continue
            row['archive'] = 'val' if split == 'valid' else 'test'
            row['speaker'] = row['ID'].split('_')[0]
            metadata.append(row)
    chosen = []
    query_texts = set()
    for speaker in DEVELOPMENT + FINAL:
        rows = ordered([r for r in metadata if r['speaker'] == speaker], args.seed)
        selected = []
        for row in rows:
            if sentence(row['TEXT']) not in query_texts:
                selected.append(dict(row, split='validation' if speaker in DEVELOPMENT else 'test'))
                query_texts.add(sentence(row['TEXT']))
            if len(selected) == args.queries_per_speaker:
                break
        chosen.extend(selected)
    for speaker in SOURCES + DEVELOPMENT + FINAL:
        rows = [r for r in metadata if r['speaker'] == speaker and sentence(r['TEXT']) not in query_texts]
        count = args.source_per_speaker if speaker in SOURCES else args.candidates_per_speaker
        rows = ordered(rows, args.seed)[:count]
        # DEFENSE: insufficient public recordings must not silently change the frozen sample size.
        if len(rows) != count:
            raise ValueError(f'Insufficient eligible recordings for {speaker}')
        chosen.extend(dict(r, split='train' if speaker in SOURCES else 'calibration_candidate') for r in rows)
    protocol = dict(dataset='BAAI/Chinese-LiPS', revision=REVISION, seed=args.seed, source_speakers=SOURCES,
                    development_speakers=DEVELOPMENT, final_speakers=FINAL,
                    source_per_speaker=args.source_per_speaker, candidates_per_speaker=args.candidates_per_speaker,
                    queries_per_speaker=args.queries_per_speaker,
                    selection='SHA256(seed:id); 8..65 Han characters; no Arabic numerals/Latin letters',
                    excluded_query_texts_from_training=True,
                    recordings=[dict(id=r['ID'], speaker=r['speaker'], split=r['split']) for r in chosen])
    protocol_path = out / 'protocol.json'
    if protocol_path.exists():
        # DEFENSE: resuming a data run may not silently replace its already fixed held-out set.
        if json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError('Frozen data protocol differs; use a new output directory')
    else:
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    write_jsonl(out / 'private' / 'references.jsonl', [dict(id=r['ID'], speaker=r['speaker'], split=r['split'], text=r['TEXT'])
                                                     for r in chosen if r['split'] in ('validation', 'test')])
    local = threading.local()
    readers = []
    lock = threading.Lock()

    def fetch(row):
        archive = row['archive']
        if not hasattr(local, 'readers'):
            local.readers = {}
        if archive not in local.readers:
            local.readers[archive] = RemoteZip(BASE + archive + '.zip', initial_buffer_size=2097152, timeout=60)
            with lock:
                readers.append(local.readers[archive])
        z = local.readers[archive]
        speaker_dir = '_'.join(row['ID'].split('_')[:-1])
        base = f'{archive}/{speaker_dir}'
        video = out / 'video' / (row['ID'] + '.mp4')
        audio = out / 'audio' / (row['ID'] + '.wav')
        members = [(f'{base}/FACE/{row["ID"]}_FACE.mp4', video)]
        if row['split'] not in ('validation', 'test'):
            members.append((f'{base}/WAV/{row["ID"]}.wav', audio))
        for member, destination in members:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                data = z.read(member)
                temporary = destination.with_suffix(destination.suffix + '.part')
                temporary.write_bytes(data)
                temporary.replace(destination)
        cap = cv2.VideoCapture(str(video))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        # DEFENSE: HTTP bytes must decode as a timed video before entering the reading budget.
        if fps <= 0 or frames <= 0:
            raise ValueError(f'Undecodable video {video}')
        result = dict(id=row['ID'], speaker=row['speaker'], split=row['split'], video=str(video),
                      duration_seconds=math.ceil(frames / fps * 25) / 25,
                      video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
        if row['split'] not in ('validation', 'test'):
            result.update(text=row['TEXT'], audio=str(audio))
        return result

    started = time.perf_counter()
    # Pilot records and short source batches become available while independent downloads continue.
    chosen.sort(key=lambda r: (r['speaker'] not in ('139', '175'), r['split'] != 'train', r['ID']))
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = []
            for row in pool.map(fetch, chosen):
                rows.append(row)
                write_jsonl(out / 'downloaded.jsonl', rows)
                if len(rows) % 20 == 0:
                    print(json.dumps(dict(downloaded=len(rows), total=len(chosen), seconds=time.perf_counter()-started)), flush=True)
    finally:
        for reader in readers:
            reader.close()
    write_jsonl(out / 'source.jsonl', [r for r in rows if r['split'] == 'train'])
    for speaker in DEVELOPMENT + FINAL:
        own = [r for r in rows if r['speaker'] == speaker]
        write_jsonl(out / f'{speaker}_candidates.jsonl', [r for r in own if r['split'] == 'calibration_candidate'])
        write_jsonl(out / f'{speaker}_query.jsonl', [r for r in own if r['split'] in ('validation', 'test')])
    print(json.dumps(dict(recordings=len(rows), video_seconds=sum(r['duration_seconds'] for r in rows),
                          elapsed_seconds=time.perf_counter()-started)), flush=True)


if __name__ == '__main__':
    main()
