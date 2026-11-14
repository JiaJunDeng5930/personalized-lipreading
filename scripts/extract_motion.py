import argparse, time, traceback, json, signal
from pathlib import Path
import torch
from lip3d.common import read_jsonl, write_jsonl, save_json, sha256, choose_device, MIN_MOTION_FRAMES
from lip3d.spectre import SpectreEncoder, FaceCropper, export_motion, extraction_provenance
p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--expression-checkpoint')
p.add_argument('--landmarks', required=True)
p.add_argument('--status', required=True)
p.add_argument('--device', default='auto')
p.add_argument('--threads', type=int, default=4)
p.add_argument('--batch-size', type=int, default=16)
p.add_argument('--precision', choices=['float32', 'bfloat16'], default='float32')
p.add_argument('--cache-encoder-features', action='store_true')
p.add_argument('--stop-file', help='Finish the current video and stop when this file exists')
p.add_argument('--overwrite', action='store_true')
a = p.parse_args()
torch.set_num_threads(a.threads)
device = choose_device(a.device)
encoder = SpectreEncoder(a.checkpoint, device, a.precision, a.expression_checkpoint)
cropper = FaceCropper(a.landmarks)
rows = read_jsonl(a.manifest)
status = []
start = time.time()
provenance = extraction_provenance(a.checkpoint, a.landmarks, a.precision, a.expression_checkpoint)
stop_requested = False

def request_stop(signum, frame):
    global stop_requested
    stop_requested = True

# A queue can be replaced after its current video commits, without leaving two
# processes writing the same temporary motion file.
signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)
for row in rows:
    if a.stop_file and Path(a.stop_file).exists():
        stop_requested = True
    if stop_requested:
        break
    t = time.time()
    try:
        extract = a.overwrite or not Path(row['features']).exists()
        if not extract:
            import numpy as np
            with np.load(row['features'], allow_pickle=False) as cached:
                # DEFENSE: earlier extractions may have cached a truncated video as successful.
                if len(cached['timestamps']) < MIN_MOTION_FRAMES:
                    raise ValueError(f'Cached video has fewer than {MIN_MOTION_FRAMES} usable motion frames')
                metadata = json.loads(str(cached['metadata']))
                extract = a.cache_encoder_features and not {'spectre_spatial', 'spectre_base'} <= set(cached.files)
            expected = dict(provenance, video_sha256=sha256(row['video']))
            # DEFENSE: this path is reused when an earlier extraction is resumed.
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError('Cache provenance mismatch; use --overwrite to re-extract')
        if extract:
            export_motion(encoder, cropper, row['video'], row['features'], provenance, a.batch_size,
                          a.cache_encoder_features)
        item = dict(id=row['id'], status='ok', seconds=time.time() - t)
    # DEFENSE: manifest rows can point to missing/corrupt videos or stale caches.
    # Record that row's failure while finishing the other independent videos.
    except (ValueError, OSError, RuntimeError, KeyError) as e:
        traceback.print_exc()
        item = dict(id=row['id'], status='failed', error=repr(e), seconds=time.time() - t)
    status.append(item)
    write_jsonl(a.status, status)
    print(json.dumps(dict(completed=len(status), total=len(rows), split=row['split'], status=item['status'], seconds=round(time.time() - t, 2), total_seconds=round(time.time() - start, 1))), flush=True)
failed = sum(item['status'] == 'failed' for item in status)
save_json(a.status + '.summary.json', dict(status='stopped' if stop_requested else 'failed' if failed else 'completed',
          total=len(rows), processed=len(status), succeeded=len(status) - failed, failed=failed,
          seconds=time.time() - start, cache_encoder_features=a.cache_encoder_features))
if failed:
    raise SystemExit(1)
