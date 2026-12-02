"""Locate the sounds of a known Mandarin reading with Charsiu frame probabilities."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.special import softmax

from .common import sha256
from .mandarin import normalize_text, pronunciation


def acoustic_units(syllable):
    """Map the project's pinyin reading to Charsiu's initial and final labels."""
    initial, final = syllable['initial'], syllable['final']
    if syllable['pinyin'] == 'er':
        return ['e', 'rr']
    final = {'uen': 'un', 'uei': 'ui', 'ê': 'e'}.get(final, final)
    if final == 'i' and initial in ('zh', 'ch', 'sh'):
        final = 'iii'
    if final == 'i' and initial in ('z', 'c', 's'):
        final = 'ii'
    vowels = {'ueng': ['u', 'eng'], 'io': ['i', 'o']}.get(final, [final])
    return ([initial] if initial else []) + vowels


def _state_path(probabilities, labels, owners):
    # Every pronounced state consumes a frame. Each silence can be skipped,
    # including the silences before and after the reading.
    previous_frame = np.maximum(np.arange(len(probabilities)) - 1, 0)
    next_frame = np.minimum(np.arange(len(probabilities)) + 1, len(probabilities) - 1)
    smoothed = (.90 * probabilities + .05 * probabilities[previous_frame]
                + .05 * probabilities[next_frame])
    log_prob = np.log(smoothed + 1e-5)
    score = np.full(len(labels), -np.inf)
    score[:2] = log_prob[0, labels[:2]]
    edges = np.full((3, len(labels)), -np.inf)
    history = np.zeros((len(probabilities), len(labels)), dtype=np.uint8)
    indices = np.arange(len(labels))
    for frame in range(1, len(probabilities)):
        edges[0] = score - .10
        edges[1, 1:] = score[:-1] - 1.65
        edges[2, 2:] = np.where(owners[1:-1] < 0, score[:-2] - 1.65, -np.inf)
        move = np.argmax(edges, axis=0)
        score = log_prob[frame, labels] + edges[move, indices]
        history[frame] = move
    last = len(labels) - 2 + int(score[-1] > score[-2])
    if not np.isfinite(score[last]):
        raise ValueError('Recording has too few measured frames for the prescribed reading')
    path = np.empty(len(probabilities), dtype=np.int32)
    path[-1] = last
    for frame in range(len(path) - 1, 0, -1):
        path[frame - 1] = path[frame] - int(history[frame, path[frame]])
    return path


def align_phone_frames(probabilities, names, text, first_boundary_seconds=0.):
    """Align a time-ordered array of broad phone probabilities sampled every 10 ms."""
    q = np.asarray(probabilities, dtype=np.float32)
    if (q.ndim != 2 or not len(q) or q.shape[1] != len(names)
            or len(set(names)) != len(names) or '[SIL]' not in names or '[UNK]' not in names
            or not np.isfinite(q).all() or np.any(q < 0)
            or not np.allclose(q.sum(axis=1), 1., atol=.002)
            or not np.isfinite(first_boundary_seconds)):
        raise ValueError('Expected normalized 10 ms phone probabilities and their vocabulary')
    characters = normalize_text(text)
    index = {name: i for i, name in enumerate(names)}
    labels, owners = [index['[SIL]']], [-1]
    for position, syllable in enumerate(pronunciation(characters)):
        for unit in acoustic_units(syllable):
            labels.append(index.get(unit, index['[UNK]']))
            owners.append(position)
        labels.append(index['[SIL]'])
        owners.append(-1)
    labels, owners = np.array(labels), np.array(owners)
    path = _state_path(q, labels, owners)
    confidence = q[np.arange(len(path)), labels[path]]
    spoken = owners[path] >= 0
    changes = np.flatnonzero(np.diff(path)) + 1
    starts, ends = np.r_[0, changes], np.r_[changes, len(path)]
    spans = []
    for first, end in zip(starts, ends, strict=True):
        state = path[first]
        position = int(owners[state])
        if position < 0:
            continue
        start_time = float(first * .01 + first_boundary_seconds)
        end_time = float(end * .01 + first_boundary_seconds)
        if position == len(spans):
            spans.append(dict(text=characters[position], char_start=position, char_end=position + 1,
                              start=start_time, phones=[]))
        span = spans[position]
        span['end'] = end_time
        span['phones'].append(dict(unit=names[labels[state]], start=start_time, end=end_time,
                                  probability=float(confidence[first:end].mean())))
    for i, span in enumerate(spans):
        measured = confidence[owners[path] == i]
        span['alignment_log_score'] = float(np.log(np.maximum(measured, 1e-12)).mean())
    diagnostics = dict(normalized_characters=len(characters),
                       mean_alignment_log_score=float(np.mean([s['alignment_log_score'] for s in spans])),
                       mean_acoustic_probability=float(confidence[spoken].mean()),
                       forced_matches_frame_argmax=float(np.mean(labels[path[spoken]] == q[spoken].argmax(1))),
                       unknown=int(np.sum((owners >= 0) & (labels == index['[UNK]']))))
    return spans, diagnostics


class MandarinPhoneAligner:
    """Use the 10 ms Mandarin frame classifier to measure known recordings."""

    def __init__(self, model_directory):
        import onnxruntime as ort

        directory = Path(model_directory)
        weights, tokenizer = directory / 'chinese-phones.onnx', directory / 'pinyin.json'
        vocabulary = json.loads(tokenizer.read_text())
        if sorted(vocabulary.values()) != list(range(len(vocabulary))):
            raise ValueError('Expected one acoustic token per classifier output')
        by_id = sorted(vocabulary, key=vocabulary.get)
        broad = [re.sub(r'[0-9]+$', '', token) for token in by_id]
        self.names = sorted(set(broad))
        self.mapping = np.array([self.names.index(name) for name in broad])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.identity = dict(model='charsiu/zh_w2v2_tiny_fc_10ms',
                             model_sha256=sha256(weights), tokenizer_sha256=sha256(tokenizer),
                             frame_step_seconds=.01, method='known-reading phone alignment')

    def frame_posteriors(self, samples, sample_rate):
        waveform = np.asarray(samples, dtype=np.float32)
        if (waveform.ndim != 1 or not len(waveform) or sample_rate <= 0
                or not np.isfinite(waveform).all() or waveform.max() == waveform.min()):
            raise ValueError('Phone measurement requires finite, nonconstant mono audio')
        if sample_rate != 16000:
            divisor = math.gcd(sample_rate, 16000)
            waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor)
        if len(waveform) < 400:
            raise ValueError('Recording is shorter than the 25 ms acoustic receptive field')
        waveform = (waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-7)
        logits = self.session.run(None, {self.input_name: waveform[None]})[0][0]
        if logits.shape[1] != len(self.mapping):
            raise ValueError('The acoustic classifier and tokenizer have different label counts')
        broad = np.zeros((len(self.names), len(logits)), dtype=np.float32)
        np.add.at(broad, self.mapping, softmax(logits, axis=1).T)
        return broad.T

    def align(self, audio, text):
        import soundfile as sf

        samples, rate = sf.read(audio, dtype='float32', always_2d=True)
        posterior = self.frame_posteriors(samples.mean(axis=1), rate)
        # First receptive field spans 25 ms, subsequent centers are 10 ms apart.
        spans, report = align_phone_frames(posterior, self.names, text, first_boundary_seconds=.0075)
        return spans, dict(report, audio_sha256=sha256(audio), audio_seconds=len(samples) / rate,
                           model=self.identity)
