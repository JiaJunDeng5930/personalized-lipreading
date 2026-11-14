"""Optional compiled forward-backward for the factorized duration graph."""
from __future__ import annotations

from math import exp, inf, log1p

import numpy as np
import torch

try:
    from numba import njit
except ImportError:
    njit = None


if njit is not None:
    @njit(inline='always')
    def add(a, b):
        if a == -inf:
            return b
        if b == -inf:
            return a
        return max(a, b) + log1p(exp(-abs(a - b)))


    @njit(inline='always')
    def relax(src, dst, i, j, k, wj, wk, values, forward, backward, gradient, normalizer, reverse):
        if forward[src] == -inf or (reverse and backward[dst] == -inf):
            return
        score = values[i] if i >= 0 else 0.
        if j >= 0:
            score += values[j] * wj
        if k >= 0:
            score += values[k] * wk
        if not reverse:
            forward[dst] = add(forward[dst], forward[src] + score)
            return
        score += backward[dst]
        backward[src] = add(backward[src], score)
        mass = exp(forward[src] + score - normalizer)
        if i >= 0:
            gradient[i] += mass
        if j >= 0:
            gradient[j] += mass * wj
        if k >= 0:
            gradient[k] += mass * wk


    @njit(cache=True)
    def partition(values, clock, offsets, origins, units, targets, accepting,
                  size, phases, limit, cap, states, gradients):
        last = len(clock) - 1
        age_counts = np.zeros(len(clock), dtype=np.int64)
        left = 0
        for t in range(len(clock)):
            while clock[left] <= clock[t] - limit:
                left += 1
            age_counts[t] = t - left
        edge_count = len(units)
        open_size = (np.max(age_counts) + 1) * edge_count
        period = open_size + (cap + 1) * states
        terminal = len(clock) * period
        forward = np.full(terminal + 1, -inf)
        backward = np.full(terminal + 1, -inf) if gradients else np.empty(0)
        gradient = np.zeros(len(values), dtype=np.float64)
        forward[open_size] = 0.

        # All open states have advanced at least once. The next layers are
        # idle states ordered by the number of emissions at this boundary.
        for direction in range(2 if gradients else 1):
            reverse = direction == 1
            normalizer = forward[terminal]
            if reverse:
                if normalizer == -inf:
                    break
                backward[terminal] = 0.
            for step in range(len(clock)):
                t = last - step if reverse else step
                current = t * period
                start = offsets[1] + t * size
                end = offsets[2] + t * size
                hold = offsets[3] + t * (phases + 1) * size
                delta = clock[t + 1] - clock[t] if t < last else 0.
                for rank in range(cap + 2):
                    layer = cap + 1 - rank if reverse else rank
                    if layer == 0:
                        for slot in range(age_counts[t] + 1):
                            age = limit if slot == 0 else clock[t] - clock[t - slot]
                            position = min(age / limit * phases, phases)
                            phase = int(position)
                            fraction = position - phase
                            tail = max(0., age + delta - limit)
                            next_slot = 0
                            if t < last and slot != 0 and slot < age_counts[t + 1]:
                                next_slot = slot + 1
                            for e in range(edge_count):
                                unit = units[e]
                                src = current + slot * edge_count + e
                                dst = current + open_size + states + targets[e]
                                relax(src, dst, end + unit, offsets[4] + phase * size + unit,
                                      offsets[4] + min(phase + 1, phases) * size + unit,
                                      1. - fraction, fraction, values, forward, backward, gradient,
                                      normalizer, reverse)
                                if t < last:
                                    dst = current + period + next_slot * edge_count + e
                                    relax(src, dst, hold + phase * size + unit, offsets[5] + unit,
                                          -1, tail, 0., values, forward, backward, gradient,
                                          normalizer, reverse)
                    else:
                        counter = layer - 1
                        idle = current + open_size + counter * states
                        if t < last:
                            next_idle = current + period + open_size
                            for q in range(states):
                                relax(idle + q, next_idle + q, offsets[0] + t, -1, -1, 0., 0.,
                                      values, forward, backward, gradient, normalizer, reverse)
                        else:
                            for q in accepting:
                                relax(idle + q, terminal, -1, -1, -1, 0., 0., values, forward,
                                      backward, gradient, normalizer, reverse)
                        for e in range(edge_count):
                            unit = units[e]
                            src = idle + origins[e]
                            if counter < cap:
                                dst = idle + states + targets[e]
                                relax(src, dst, start + unit, end + unit, offsets[4] + unit, 1., 1.,
                                      values, forward, backward, gradient, normalizer, reverse)
                            if t < last:
                                slot = 1 if age_counts[t + 1] else 0
                                dst = current + period + slot * edge_count + e
                                relax(src, dst, start + unit, hold + unit, offsets[5] + unit,
                                      1., max(0., delta - limit), values, forward, backward,
                                      gradient, normalizer, reverse)
        return forward[terminal], gradient

class Partition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, clock, offsets, edges, accepting, size, phases, limit, cap, states):
        origins, units, targets = np.ascontiguousarray(edges.T)
        result, gradient = partition(scores.detach().numpy(), clock, offsets, origins, units,
                                     targets, accepting, size, phases, limit, cap, states,
                                     ctx.needs_input_grad[0])
        ctx.save_for_backward(torch.from_numpy(gradient).to(scores.dtype))
        return scores.new_tensor(result)

    @staticmethod
    def backward(ctx, upstream):
        gradient, = ctx.saved_tensors
        return (upstream * gradient, *([None] * 9))


def accelerated(graph, acceptor):
    tables = tuple(vars(graph.scores).values())
    offsets = np.cumsum((0, *(value.numel() for value in tables[:-1])), dtype=np.int64)
    values = torch.cat([value.reshape(-1) for value in tables])
    return Partition.apply(values, graph.clock, offsets, np.asarray(acceptor.edges, dtype=np.int64),
                           np.asarray(acceptor.accepting, dtype=np.int64), len(graph.symbols),
                           graph.phases, graph.duration_limit, graph.max_emissions, acceptor.states)
