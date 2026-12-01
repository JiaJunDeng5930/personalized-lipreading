"""ViSpeR's relative-position encoder for direct, video-only IPA recognition."""

from __future__ import annotations

from math import sqrt

import numpy as np


def linear(x, tensors, name):
    result = x @ tensors[f'{name}.weight'].T
    bias = tensors.get(f'{name}.bias')
    if bias is not None:
        result += bias
    return result


def layer_norm(x, tensors, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    normalized = centered / np.sqrt(variance + np.float32(1.e-12))
    return normalized * tensors[f'{name}.weight'] + tensors[f'{name}.bias']


def feed_forward(x, tensors, name):
    hidden = linear(x, tensors, f'{name}.w_1')
    np.maximum(hidden, 0, out=hidden)
    return linear(hidden, tensors, f'{name}.w_2')


def relative_positions(count, width):
    offsets = np.arange(count - 1, -count, -1, dtype=np.float32)
    frequencies = np.exp(np.arange(0, width, 2, dtype=np.float32) * np.float32(-np.log(10000.) / width))
    phases = offsets[:, None] * frequencies
    result = np.empty((len(offsets), width), dtype=np.float32)
    result[:, 0::2] = np.sin(phases)
    result[:, 1::2] = np.cos(phases)
    return result


def attention(x, tensors, positions, visible, block_size):
    count, width = x.shape
    bias_u = tensors['self_attn.pos_bias_u']
    bias_v = tensors['self_attn.pos_bias_v']
    heads, depth = bias_u.shape

    def project(values, projection):
        name = f'self_attn.linear_{projection}'
        return linear(values, tensors, name).reshape(-1, heads, depth).transpose(1, 0, 2)

    q, k, v = (project(x, name) for name in ('q', 'k', 'v'))
    pos = project(positions, 'pos')
    k = k.transpose(0, 2, 1)
    output = np.empty_like(x)
    keys = np.arange(count)
    for left in range(0, count, block_size):
        right = min(left + block_size, count)
        query = q[:, left:right]
        scores = (query + bias_u[:, None]) @ k
        # Compute only the relative offsets used by this block of queries. Every
        # query still reads the same keys in the original whole-clip order.
        relative = pos[:, count - right:2 * count - 1 - left]
        position_scores = (query + bias_v[:, None]) @ relative.transpose(0, 2, 1)
        indexes = right - left - 1 + keys[None, :] - np.arange(right - left)[:, None]
        scores += np.take_along_axis(position_scores, indexes[None], axis=-1)
        scores *= np.float32(1 / sqrt(depth))
        scores[:, :, ~visible] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        output[left:right] = (scores @ v).transpose(1, 0, 2).reshape(right - left, width)
    return linear(output, tensors, 'self_attn.linear_out')


def convolution(x, tensors, visible):
    prefix = 'conv_module.'

    def pointwise(values, name):
        return values @ tensors[f'{prefix}{name}.weight'][:, :, 0].T + tensors[f'{prefix}{name}.bias']

    value, gate = np.split(pointwise(x, 'pointwise_cov1'), 2, axis=-1)
    gated = value * (1 / (1 + np.exp(-gate)))
    gated[~visible] = 0
    kernel = tensors[prefix + 'depthwise_conv.weight'][:, 0, :]
    radius = kernel.shape[1] // 2
    padded = np.pad(gated, ((radius, radius), (0, 0)))
    filtered = np.zeros_like(gated)
    for offset, weight in enumerate(kernel.T):
        filtered += padded[offset:offset + len(x)] * weight
    filtered += tensors[prefix + 'depthwise_conv.bias']
    norm = prefix + 'norm.'
    variance = tensors[norm + 'running_var'] + np.float32(1.e-5)
    normalized = (filtered - tensors[norm + 'running_mean']) / np.sqrt(variance)
    normalized = normalized * tensors[norm + 'weight'] + tensors[norm + 'bias']
    activated = normalized * (1 / (1 + np.exp(-normalized)))
    return pointwise(activated, 'pointwise_cov2')


def encode_appearance(appearance, visible, tensors, layers, block_size, float16_boundaries=(), *, final_norm=True):
    """Read a whole clip with bounded attention workspace and explicit missing frames."""
    if (appearance.ndim != 2 or visible.shape != (len(appearance),)
            or not visible.any() or block_size < 1):
        raise ValueError('Expected observed mouth appearance and a positive attention block size')
    x = linear(np.where(visible[:, None], appearance, 0), tensors, 'embed.0')
    x *= np.float32(sqrt(x.shape[1]))
    positions = relative_positions(len(appearance), x.shape[1])
    for boundary, layer in enumerate(layers, 1):
        x += .5 * feed_forward(layer_norm(x, layer, 'norm_ff_macaron'), layer, 'feed_forward_macaron')
        x += attention(layer_norm(x, layer, 'norm_mha'), layer, positions, visible, block_size)
        x += convolution(layer_norm(x, layer, 'norm_conv'), layer, visible)
        x += .5 * feed_forward(layer_norm(x, layer, 'norm_ff'), layer, 'feed_forward')
        x = layer_norm(x, layer, 'norm_final')
        if boundary in float16_boundaries:
            x = x.astype(np.float16).astype(np.float32)
    if not final_norm:
        return x
    x = layer_norm(x, tensors, 'after_norm')
    if len(layers) + 1 in float16_boundaries:
        x = x.astype(np.float16).astype(np.float32)
    return x
