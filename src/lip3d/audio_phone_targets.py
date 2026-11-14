"""Training-only phone timing from a known reading and an IPA audio teacher."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import read_jsonl
from .data import load_motion
from .mandarin import symbols, text_tokens


def canonical_phone(phone):
    return phone.replace('\u0361', '').replace('ʈʂ', 'tʂ')


def interval_occupancy(centers, target, timestamps, classes):
    boundaries = (centers[:-1] + centers[1:]) / 2
    labels = target[np.searchsorted(boundaries, timestamps)]
    for boundary in boundaries[np.diff(target) == 0]:
        labels[np.abs(timestamps - boundary).argmin()] = 0
    if len(centers) == 1:
        start, end = timestamps[0], timestamps[-1]
    else:
        start = centers[0] - (centers[1] - centers[0]) / 2
        end = centers[-1] + (centers[-1] - centers[-2]) / 2
    # The earlier character aligner ended before the final acoustic phone in
    # 37/62 recordings. Phone intervals must include their own event centers.
    labels[(timestamps < start) | (timestamps > end)] = 0
    return np.eye(classes, dtype=np.float32)[labels]


def duration_targets(logp, target, timestamps, alphabet, step, center_offset):
    import ctc_segmentation as ctc

    config = ctc.CtcSegmentationParameters(char_list=alphabet, blank=0,
                                           index_duration=step)
    truth, _ = ctc.prepare_token_list(config, [target.numpy()])
    timings, _, _ = ctc.ctc_segmentation(config, logp, truth)
    centers = timings[2:-1] + center_offset
    # A CTC emission is an alignment event, not the duration of articulation.
    # Expand events into neighboring motion intervals; do not label every
    # intervening alignment blank as a physically silent mouth.
    # KNOWN LIMITATION: internal pauses are not localized by this interval
    # approximation; it describes contiguous readings between phone events.
    return interval_occupancy(centers, target.numpy(), timestamps, len(alphabet)), centers


def prepare(manifest, audio_directory, output, model_name='uni2005', target_mode='occupancy'):
    from allosaurus.app import read_recognizer
    from allosaurus.audio import read_audio

    started = time.perf_counter()
    recognizer = read_recognizer(model_name)
    recognizer.am.eval()
    alphabet = symbols('ipa')
    lookup = {phone: index for index, phone in enumerate(alphabet)}
    inventory = recognizer.lm.unit.id_to_unit
    groups = [[0]] + [[index for index, name in inventory.items()
                      if canonical_phone(name) == canonical_phone(phone)]
                     for phone in alphabet[1:]]
    items = []
    for row in read_jsonl(manifest):
        raw, timestamps = load_motion(row['features'])
        target = torch.tensor([lookup[p] for p in text_tokens(row['text'], 'ipa')])
        audio = read_audio(str(Path(audio_directory) / (row['id'] + '.wav')))
        acoustic = recognizer.pm.compute(audio)
        with torch.inference_mode():
            logits = recognizer.am(torch.from_numpy(acoustic[None]),
                                   torch.tensor([len(acoustic)]))[0]
            logits = torch.stack([logits[:, group].logsumexp(-1) for group in groups], -1)
        logp = logits.double().log_softmax(-1)
        timing = {}
        if target_mode == 'duration':
            aligned, centers = duration_targets(logp.numpy(), target, timestamps, alphabet,
                recognizer.config.window_shift, recognizer.pm.config.window_size / 2)
            timing['token_centers_frames'] = torch.from_numpy(
                np.interp(centers, timestamps, np.arange(len(timestamps))).astype(np.float32))
        else:
            logp.requires_grad_()
            loss = F.ctc_loss(logp[:, None], target, torch.tensor([len(logp)]),
                              torch.tensor([len(target)]), reduction='sum')
            gradient, = torch.autograd.grad(loss, logp)
            # CTCLoss's log-emission gradient yields the known-reading posterior
            # over alignment paths. The text and audio never enter visual inference.
            occupancy = (logp.detach().exp() - gradient).clamp_min(0).numpy()
            occupancy /= occupancy.sum(-1, keepdims=True)
            # Allosaurus centers each 25 ms MFCC at 12.5 ms and keeps every third
            # 10 ms frame. Its +/- one-frame stacking does not move that center.
            audio_times = (np.arange(len(occupancy)) * recognizer.config.window_shift
                           + recognizer.pm.config.window_size / 2)
            aligned = np.stack([np.interp(timestamps, audio_times, occupancy[:, phone])
                                for phone in range(len(alphabet))], -1).astype(np.float32)
            aligned /= aligned.sum(-1, keepdims=True)
        items.append(dict(id=row['id'], speaker=row['speaker'], raw=torch.from_numpy(raw),
                          target=target, occupancy=torch.from_numpy(aligned),
                          seconds=float(row['duration_seconds']), **timing))
        if len(items) % 16 == 0:
            print(f'aligned {len(items)} recordings in {time.perf_counter()-started:.1f}s', flush=True)
    torch.save(dict(items=items, symbols=alphabet, teacher=f'allosaurus/{model_name}',
                    supervision='known-reading-constrained audio CTC', target_mode=target_mode), output)
    return dict(recordings=len(items), speakers=sorted({x['speaker'] for x in items}),
                frames=sum(len(x['raw']) for x in items),
                alignment_seconds=time.perf_counter()-started)
