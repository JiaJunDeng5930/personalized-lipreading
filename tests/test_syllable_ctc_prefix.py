from collections import defaultdict
from itertools import groupby, product

import numpy as np
import pytest

from lip3d.syllable_ctc_prefix import SyllableCTCPrefix


@pytest.mark.parametrize('frames', [
    [[.02, .9, .08], [.8, .1, .1], [.05, .8, .15], [.2, .2, .6]],
    [[0., .9, .1], [.8, .2, 0.], [.05, .8, .15], [.2, 0., .8]],
])
def test_prefix_conditionals_equal_complete_alignment_enumeration(frames):
    frames = np.array(frames)
    complete = defaultdict(float)
    for path in product(range(3), repeat=len(frames)):
        syllables = tuple(k - 1 for k, _ in groupby(path) if k)
        complete[syllables] += np.prod(frames[np.arange(len(frames)), path])

    with np.errstate(divide='ignore'):
        queue = [((), SyllableCTCPrefix(np.log(frames)))]
    while queue:
        prefix, state = queue.pop()
        next_symbols, end = state.extensions()
        surviving = {k: p for k, p in complete.items() if k[:len(prefix)] == prefix}
        mass = sum(surviving.values())
        assert np.exp(end[0]) == pytest.approx(surviving.get(prefix, 0.) / mass)
        for g, log_mass in enumerate(next_symbols[0]):
            child = (*prefix, g)
            expected = sum(p for k, p in surviving.items() if k[:len(child)] == child) / mass
            assert np.exp(log_mass) == pytest.approx(expected)
            if expected:
                queue.append((child, state.extend([0], [g], [log_mass])))


def test_late_first_emission_after_a_long_unlikely_blank_run():
    frames = np.log(np.array([[.02, .97, .01]] * 400))
    state = SyllableCTCPrefix(frames)
    _, end = state.extensions()
    assert end[0] == pytest.approx(400 * np.log(.02))
