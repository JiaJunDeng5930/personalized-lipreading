import numpy as np

from lip3d.visual_ctc_encoder import attention, relative_positions


def test_relative_attention_blocks_keep_the_same_visible_keys_and_offsets():
    rng = np.random.default_rng(803)
    width, frames, heads = 8, 9, 2
    depth = width // heads
    current = rng.standard_normal((frames, width), dtype=np.float32)
    visible = np.array([True, False, True, True, False, False, True, True, True])
    position = relative_positions(frames, width)
    tensors = {
        f'self_attn.linear_{name}.weight': rng.standard_normal((width, width), dtype=np.float32)
        for name in ('q', 'k', 'v', 'pos', 'out')
    }
    tensors['self_attn.pos_bias_u'] = rng.standard_normal((heads, depth), dtype=np.float32)
    tensors['self_attn.pos_bias_v'] = rng.standard_normal((heads, depth), dtype=np.float32)

    def projected(rows, name):
        return (rows @ tensors[f'self_attn.linear_{name}.weight'].T).reshape(-1, heads, depth)

    query, key, value = (projected(current, name) for name in ('q', 'k', 'v'))
    position = projected(position, 'pos')
    direct = []
    for i in range(frames):
        visible_keys = np.flatnonzero(visible)
        distance = frames - 1 + visible_keys - i
        content = query[i] + tensors['self_attn.pos_bias_u']
        relative = query[i] + tensors['self_attn.pos_bias_v']
        scores = (np.einsum('hd,khd->hk', content, key[visible_keys])
                  + np.einsum('hd,khd->hk', relative, position[distance])) / np.sqrt(depth)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        direct.append(np.einsum('hk,khd->hd', weights, value[visible_keys]).reshape(width))
    expected = np.stack(direct) @ tensors['self_attn.linear_out.weight'].T

    for block_size in (1, 3, frames, frames + 1):
        actual = attention(current, tensors, relative_positions(frames, width), visible, block_size)
        np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=1.e-6)
