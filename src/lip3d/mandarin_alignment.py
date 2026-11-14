"""Known-text Chinese calibration alignment; no acoustic input to recognition."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .common import sha256
from .mandarin import normalize_text
from ._vendor.icefall_byte_utils import byte_encode


class MandarinAligner:
    def __init__(self, model_directory):
        import onnxruntime as ort
        import sentencepiece as spm

        directory = Path(model_directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(directory/'model.int8.onnx'),
                                            sess_options=options, providers=['CPUExecutionProvider'])
        self.tokenizer = spm.SentencePieceProcessor(model_file=str(directory/'bbpe.model'))
        self.symbols = [self.tokenizer.id_to_piece(i) for i in range(self.tokenizer.vocab_size())]
        self.identity = dict(model='sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03',
                             model_sha256=sha256(directory/'model.int8.onnx'),
                             tokenizer_sha256=sha256(directory/'bbpe.model'),
                             frame_step_seconds=.04, method='known-text CTC segmentation')

    def align(self, audio, text):
        import ctc_segmentation as ctc
        import kaldi_native_fbank as knf
        import soundfile as sf

        waveform, rate = sf.read(audio, dtype='float32', always_2d=True)
        waveform = waveform.mean(axis=1)
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            waveform = resample_poly(waveform, 16000//divisor, rate//divisor).astype(np.float32)
        # DEFENSE: external muted/empty/nonfinite audio cannot supply timing supervision.
        if not len(waveform) or not np.isfinite(waveform).all() or not np.any(waveform):
            raise ValueError('Known-text alignment requires finite, non-muted audio')
        normalized = normalize_text(text)
        # DEFENSE: punctuation-only labels cannot define an acoustic target.
        if not normalized:
            raise ValueError('Empty known-text transcript')
        options = knf.FbankOptions()
        options.frame_opts.dither = 0
        options.frame_opts.snip_edges = False
        options.frame_opts.samp_freq = 16000
        options.mel_opts.num_bins = 80
        options.mel_opts.high_freq = -400
        fbank = knf.OnlineFbank(options)
        fbank.accept_waveform(16000, waveform.tolist())
        fbank.input_finished()
        inputs = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        log_probs, lengths = self.session.run(None, dict(x=inputs[None], x_lens=np.array([len(inputs)], np.int64)))
        log_probs = log_probs[0, :int(lengths[0])]
        tokens = [np.asarray(self.tokenizer.encode(byte_encode(c), out_type=int), dtype=np.int64)
                  for c in normalized]
        # DEFENSE: unsupported byte tokens cannot be replaced by a pronunciation guessed from the audio.
        if any(not len(row) or 2 in row for row in tokens):
            raise ValueError('Known text is outside the acoustic tokenizer')
        config = ctc.CtcSegmentationParameters(char_list=self.symbols, blank=0, index_duration=.04)
        ground_truth, beginnings = ctc.prepare_token_list(config, tokens)
        timings, scores, _ = ctc.ctc_segmentation(config, log_probs, ground_truth)
        boundaries = ([float(timings[beginnings[0]])]
                      + [float((timings[index-1]+timings[index+1])/2) for index in beginnings[1:-1]]
                      + [float(timings[beginnings[-1]])])
        spans = []
        for i, character in enumerate(normalized):
            start, end = boundaries[i:i+2]
            # DEFENSE: an incompatible recording/transcript may produce reversed acoustic intervals.
            if not math.isfinite(start+end) or start < 0 or end <= start:
                raise ValueError(f'Invalid alignment at character {i}')
            lo, hi = int(start/.04), max(int(start/.04)+1, int(end/.04))
            spans.append(dict(text=character, char_start=i, char_end=i+1, start=start, end=end,
                              alignment_log_score=float(np.mean(scores[lo:hi]))))
        return spans, dict(audio_sha256=sha256(audio), audio_seconds=len(waveform)/16000,
                           model=self.identity, normalized_characters=len(normalized),
                           mean_alignment_log_score=float(np.mean([s['alignment_log_score'] for s in spans])))
