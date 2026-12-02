"""The calibration clock must preserve pauses and repeated sounds in a known reading."""

import numpy as np
import pytest

from lip3d.mandarin import pronunciation
from lip3d.mandarin_phone_alignment import acoustic_units, align_phone_frames


def test_tone_free_phone_clock_keeps_silence_out_of_known_syllables():
    labels = ['[UNK]', '[SIL]', 'm', 'a']
    sequence = ['[SIL]'] * 3 + ['m'] * 3 + ['a'] * 5 + ['[SIL]'] * 8 + ['a'] * 4
    posterior = np.eye(len(labels))[np.array([labels.index(unit) for unit in sequence])]
    spans, report = align_phone_frames(posterior, labels, '妈，啊', first_boundary_seconds=.0075)

    assert [(s['text'], s['char_start'], s['char_end']) for s in spans] == [('妈', 0, 1), ('啊', 1, 2)]
    assert [(p['unit'], p['start'], p['end']) for p in spans[0]['phones']] == [
        ('m', pytest.approx(.0375), pytest.approx(.0675)), ('a', pytest.approx(.0675), pytest.approx(.1175))]
    assert (spans[1]['start'], spans[1]['end']) == pytest.approx((.1975, .2375))
    assert report['forced_matches_frame_argmax'] == 1


def test_repeated_phones_can_use_adjacent_frames_without_silence():
    q = np.array([[0., 0., 1.], [0., 0., 1.]])
    spans, _ = align_phone_frames(q, ['[UNK]', '[SIL]', 'a'], '啊啊')
    assert [(s['start'], s['end']) for s in spans] == [(0., .01), (.01, .02)]
    with pytest.raises(ValueError, match='too few'):
        align_phone_frames(q[:1], ['[UNK]', '[SIL]', 'a'], '啊啊')


def test_acoustic_tokenizer_finals_and_inflected_rimes():
    readings = pronunciation('知资日儿翁约球')
    assert [acoustic_units(r) for r in readings] == [
        ['zh', 'iii'], ['z', 'ii'], ['r', 'i'], ['e', 'rr'], ['u', 'eng'], ['ve'], ['q', 'iou']]
