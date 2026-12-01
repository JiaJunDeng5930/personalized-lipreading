"""Conditional next-syllable and end probabilities from a frame CTC model."""

from __future__ import annotations

import numpy as np


class SyllableCTCPrefix:
    """Forward states at every frame, conditional on reaching each prefix.

    Column zero precedes the video. A new emission can follow either terminal
    state, except that adjacent equal syllables must have a blank between them.
    """

    def __init__(self, log_frames):
        frames = np.asarray(log_frames, dtype=np.float64)
        if (frames.ndim != 2 or not len(frames) or frames.shape[1] < 2
                or np.isnan(frames).any() or np.isposinf(frames).any()
                or not np.allclose(np.logaddexp.reduce(frames, axis=1), 0., atol=1e-5)):
            raise ValueError('Expected normalized CTC log probabilities with blank first')
        self.frames = frames
        self.blank_sum = np.cumsum(frames[:, 0])
        maxima = frames[:, 1:].max(axis=0)
        self.frame_scale = np.where(np.isfinite(maxima), maxima, 0.)
        self.scaled_frames = np.exp(frames[:, 1:] - self.frame_scale)
        self.blank = np.r_[0., self.blank_sum][None, :]
        self.emission = np.full_like(self.blank, -np.inf)
        self.last = np.array([-1])

    def extensions(self):
        """Return log probabilities of the next syllable and of stopping here."""
        before = np.logaddexp(self.blank[:, :-1], self.emission[:, :-1])
        # Scale both factors before the matrix product. Usually the BLAS
        # reduction suffices, even after many unlikely prefix extensions.
        frame = self.frames[:, 1:]
        scale = np.max(before, axis=1, keepdims=True)
        reachable = np.isfinite(scale)
        scale = np.where(np.isfinite(scale), scale, 0.)
        masses = np.exp(before - scale) @ self.scaled_frames
        with np.errstate(divide='ignore'):
            logs = np.log(masses) + scale + self.frame_scale
        for row, symbol in zip(*np.where((masses == 0.) & reachable), strict=True):
            logs[row, symbol] = np.logaddexp.reduce(before[row] + frame[:, symbol])
        for row, last in enumerate(self.last):
            if last >= 0:
                logs[row, last] = np.logaddexp.reduce(self.blank[row, :-1] + frame[:, last])
        return logs, np.logaddexp(self.blank[:, -1], self.emission[:, -1])

    def extend(self, parents, symbols, log_masses):
        """Advance a batch of chosen branches without modifying their parents."""
        parents, symbols = np.asarray(parents, dtype=int), np.asarray(symbols, dtype=int)
        if not np.isfinite(log_masses).all():
            raise ValueError('A zero-probability CTC prefix cannot be extended')
        origin = self.blank[parents, :-1]
        other = np.logaddexp(origin, self.emission[parents, :-1])
        origin = np.where((symbols == self.last[parents])[:, None], origin, other)
        frame = self.frames[:, symbols + 1].T
        first = origin + frame - np.asarray(log_masses)[:, None]
        blank = np.full((len(symbols), len(self.frames) + 1), -np.inf)
        emission = np.full_like(blank, -np.inf)
        if np.isfinite(self.blank_sum[-1]) and np.isfinite(frame).all():
            # After the first emission the path can repeat the chosen symbol,
            # then remain blank. Remove each run's cumulative frame weight so
            # both forward recurrences reduce to inclusive log-sum scans.
            running = np.cumsum(frame, axis=1)
            emission[:, 1:] = running + np.logaddexp.accumulate(first - running, axis=1)
            enter_blank = emission[:, :-1] + self.frames[:, 0] - self.blank_sum
            blank[:, 1:] = self.blank_sum + np.logaddexp.accumulate(enter_blank, axis=1)
        else:
            # A zero-probability frame breaks a run and needs no division.
            for time in range(len(self.frames)):
                blank[:, time + 1] = np.logaddexp(blank[:, time], emission[:, time]) + self.frames[time, 0]
                emission[:, time + 1] = np.logaddexp(emission[:, time] + frame[:, time], first[:, time])
        child = object.__new__(type(self))
        child.frames, child.blank, child.emission, child.last = self.frames, blank, emission, symbols
        child.scaled_frames, child.frame_scale, child.blank_sum = self.scaled_frames, self.frame_scale, self.blank_sum
        return child
