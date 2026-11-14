"""Use calibration audio and known text to supervise visual word segments."""
from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import torch

from .phones import normalize_text


# A character acoustic model must align the spoken name of an isolated letter,
# while the visual recognizer's label remains the original GRID letter.
LETTER_SPELLINGS = dict(zip('abcdefghijklmnopqrstuvwxyz', [
    'AY', 'BEE', 'SEE', 'DEE', 'EE', 'EFF', 'GEE', 'AITCH', 'EYE', 'JAY',
    'KAY', 'ELL', 'EM', 'EN', 'OH', 'PEE', 'CUE', 'ARE', 'ESS', 'TEE',
    'YOU', 'VEE', 'DOUBLE YOU', 'EX', 'WHY', 'ZEE',
]))


def read_calibration_audio(video):
    metadata = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,start_time',
        '-of', 'json', str(video),
    ]))
    starts = {}
    for stream in metadata['streams']:
        if stream['codec_type'] in {'audio', 'video'}:
            starts.setdefault(stream['codec_type'], float(stream['start_time']))
    # DEFENSE: a calibration video without an audio track cannot provide acoustic word boundaries.
    if 'audio' not in starts or 'video' not in starts:
        raise ValueError('Calibration alignment requires a video with an audio track')
    offset = starts['audio'] - starts['video']
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-threads', '1', '-i', str(video), '-map', '0:a:0',
        '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1',
    ])
    waveform = np.frombuffer(raw, dtype=np.float32)
    # DEFENSE: muted or empty recordings cannot establish an alignment to the displayed words.
    if not len(waveform) or not np.isfinite(waveform).all() or np.max(np.abs(waveform)) == 0:
        raise ValueError('Calibration audio is empty, muted or nonfinite')
    return waveform, offset


class CalibrationAligner:
    """Load one local CTC acoustic model for a complete calibration session."""

    def __init__(self, model_directory):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.processor = Wav2Vec2Processor.from_pretrained(model_directory, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_directory, local_files_only=True).eval()
        vocabulary = self.processor.tokenizer.get_vocab()
        self.symbols = [symbol for symbol, index in sorted(vocabulary.items(), key=lambda item: item[1])]

    @torch.inference_mode()
    def word_spans(self, video, text, profile='english'):
        import ctc_segmentation as ctc

        words = normalize_text(text).split()
        # DEFENSE: unsupported profiles or an empty transcript cannot define the requested word labels.
        if profile not in {'english', 'grid'} or not words:
            raise ValueError('Alignment requires a nonempty English or GRID transcript')
        spoken = [LETTER_SPELLINGS.get(word, word.upper()) if profile == 'grid' else word.upper()
                  for word in words]
        tokenizer = self.processor.tokenizer
        tokens = [np.asarray(tokenizer(word, add_special_tokens=False).input_ids, dtype=np.int64)
                  for word in spoken]
        # DEFENSE: the English acoustic vocabulary cannot align unsupported script characters.
        if any(tokenizer.unk_token_id in token for token in tokens):
            raise ValueError('Calibration transcript contains characters unsupported by the acoustic model')
        waveform, offset = read_calibration_audio(video)
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors='pt')
        probabilities = self.model(inputs.input_values).logits[0].float().log_softmax(-1).numpy()
        config = ctc.CtcSegmentationParameters(
            char_list=self.symbols, blank=tokenizer.pad_token_id,
            index_duration=len(waveform) / 16000 / len(probabilities),
        )
        targets, beginnings = ctc.prepare_token_list(config, tokens)
        timings, scores, _ = ctc.ctc_segmentation(config, probabilities, targets)
        # The library's utterance-segment helper gives half the leading silence
        # to the first word. Character transitions locate actual word intervals.
        boundaries = ([float(timings[beginnings[0]])]
                      + [float((timings[index - 1] + timings[index + 1]) / 2)
                         for index in beginnings[1:-1]]
                      + [float(timings[beginnings[-1]])])
        spans = []
        for index, word in enumerate(words):
            start, end = boundaries[index] + offset, boundaries[index + 1] + offset
            # DEFENSE: an unalignable transcript must not yield reversed or nonfinite training intervals.
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f'Invalid acoustic word alignment for {word!r}')
            first = int(round(boundaries[index] / config.index_duration))
            last = max(first + 1, int(round(boundaries[index + 1] / config.index_duration)))
            spans.append(dict(text=word, start=start, end=end,
                              alignment_log_score=float(np.mean(scores[first:last]))))
        return spans
