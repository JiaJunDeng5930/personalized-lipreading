from collections import defaultdict
import math

import numpy as np
import pytest
import torch

from lip3d.ipa_component_decoder import IPAComponentDecoder, PairedPronunciationDistribution, PronunciationDistribution
from lip3d.ipa_syllable_search import SyllableInventory


@pytest.mark.parametrize('views', [1, 2, 3, 4])
def test_video_conditioned_flat_ipa_probability_includes_unproposed_syllabifications(views):
    rng = torch.Generator().manual_seed(534)
    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float64) * .4

    width = 4
    p = {}
    def linear(name, outgoing, incoming):
        p[name + '.weight'], p[name + '.bias'] = rand(outgoing, incoming), rand(outgoing)
    def norm(name):
        p[name + '.weight'], p[name + '.bias'] = torch.ones(width, dtype=torch.float64), rand(width)
    norm('after_norm')
    for i in (1, 2, 3):
        norm(f'decoders.0.norm{i}')
    for layer in ('self_attn', 'src_attn'):
        for kind in ('q', 'k', 'v', 'out'):
            linear(f'decoders.0.{layer}.linear_{kind}', width, width)
    linear('decoders.0.feed_forward.w_1', 8, width)
    linear('decoders.0.feed_forward.w_2', width, 8)
    linear('output_layer', 6, width)
    linear('frame_layer', 6, width)
    p['component_embedding'], p['initial_embedding'] = rand(4, width), rand(3, width)
    decoder = IPAComponentDecoder(p, torch.tensor([0, 0, 1, 2]), torch.tensor([1, 1, 2, 3, 0, 0]), heads=2)
    inventory = SyllableInventory([('a',), ('b',), ('a', 'b')])
    video = rand(3, width)
    dist = PronunciationDistribution(decoder, inventory, video, torch.ones(3, dtype=torch.bool), .3)
    if views >= 2:
        alt = PronunciationDistribution(decoder, inventory, rand(4, width), torch.ones(4, dtype=torch.bool), .3)
        left, _, _ = dist.next_symbols(dist.start)
        right, _, _ = alt.next_symbols(alt.start)
        dist = PairedPronunciationDistribution(dist, alt)
        mixed, _, _ = dist.next_symbols(dist.start)
        product = np.sqrt(np.exp(left) * np.exp(right))
        np.testing.assert_allclose(np.exp(mixed), product / product.sum())
    if views >= 3:
        third = PronunciationDistribution(decoder, inventory, rand(5, width), torch.ones(5, dtype=torch.bool), .3)
        other, _, _ = third.next_symbols(third.start)
        dist = PairedPronunciationDistribution(dist, third, .35)
        combined, _, _ = dist.next_symbols(dist.start)
        expected = np.exp(.65 * mixed + .35 * other)
        np.testing.assert_allclose(np.exp(combined), expected / expected.sum())
    if views == 4:
        personal = PronunciationDistribution(decoder, inventory, rand(4, width), torch.ones(4, dtype=torch.bool), .3)
        fitted, _, _ = personal.next_symbols(personal.start)
        with pytest.raises(ValueError, match='calibration count'):
            PairedPronunciationDistribution.from_calibration_counts(dist, personal, [0, -1, 3])
        dist = PairedPronunciationDistribution.from_calibration_counts(dist, personal, [0, 1, 3])
        pooled, _, _ = dist.next_symbols(dist.start)
        weights = np.array([.30, .65, .825, 1. - .70 / 10001.])
        expected = np.exp((1. - weights) * combined + weights * fitted)
        np.testing.assert_allclose(np.exp(pooled), expected / expected.sum())
    scores = dist.search(beam=128, top=128)
    mass = defaultdict(float)
    for path, score in scores.items():
        mass[inventory.render(path)] += math.exp(score)
    assert sum(mass.values()) == pytest.approx(1.)
    assert (0, 1) in scores and (2,) in scores
    for ipa, expected in mass.items():
        assert math.exp(dist.sequence_log_probability(ipa, batch_size=2)) == pytest.approx(expected)
    assert dist.sequence_log_probability(('x',)) == -np.inf
    for c in dist.candidates(beam=1, top=3):
        assert math.exp(c['log_probability']) == pytest.approx(mass[tuple(c['ipa'])])
