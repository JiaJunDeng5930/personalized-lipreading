import json

import numpy as np
import pytest

from lip3d.ipa_component_workflow import _available_views
from lip3d.smoothed_appearance import sampling_clock


def test_nearest_distinct_frames_at_25_hz_on_a_30_hz_recording():
    timestamps = np.arange(60) / 30.
    clock, selected, start, end = sampling_clock(timestamps, 30., 2.)
    assert (start, end) == (0., 2.)
    np.testing.assert_allclose(clock, np.arange(50) / 25.)
    expected = np.floor(clock * 30. + .5).astype(int)
    assert selected == {source: target for target, source in enumerate(expected)}


def test_missing_and_duplicate_presentation_times_do_not_create_visual_evidence():
    clock, selected, _, _ = sampling_clock([0., .037, .085, .30, .30, .339], 25., .36)
    assert len(clock) == 9
    assert selected == {0: 0, 1: 1, 2: 2, 3: 7, 5: 8}


def test_one_good_capture_recovers_the_recording_and_a_mismatched_camera_is_rejected(tmp_path):
    path = tmp_path / 'observed.npz'
    np.savez(path, metadata=json.dumps(dict(video_sha256='original')))
    good = dict(id='clip', speaker='one', observations=path)
    failed = dict(id='clip', speaker='one', video_sha256='original', status='failed')
    assert _available_views(good, failed) == ([good], dict(primary_status='ok', alternate_status='failed'))
    assert _available_views(failed, good) == ([good], dict(primary_status='failed', alternate_status='ok'))
    with pytest.raises(ValueError, match='same video'):
        _available_views(dict(failed, video_sha256='different'), good)
    with pytest.raises(ValueError, match='Both views failed'):
        _available_views(failed, failed)
