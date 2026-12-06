"""Layer Mixer compositing and the Flare trigger."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ledfx.effects.flare import FlareAudioEffect
from ledfx.effects.layer_mixer import LayerMixer, composite, resample

RED = [255, 0, 0]
BLUE = [0, 0, 255]
BLACK = [0, 0, 0]


def test_black_is_transparent_and_upper_layers_cover_lower():
    bottom = np.array([RED, RED, RED], dtype=float)
    top = np.array([BLACK, BLUE, BLUE], dtype=float)
    out = composite([(bottom, 1.0), (top, 1.0)], 3)
    np.testing.assert_array_equal(out, [RED, BLUE, BLUE])


def test_opacity_blends_and_zero_opacity_hides_a_layer():
    bottom = np.array([RED], dtype=float)
    top = np.array([BLUE], dtype=float)
    np.testing.assert_allclose(
        composite([(bottom, 1.0), (top, 0.5)], 1), [[127.5, 0, 127.5]]
    )
    np.testing.assert_array_equal(composite([(bottom, 1.0), (top, 0.0)], 1), [RED])
    np.testing.assert_array_equal(composite([], 2), [BLACK, BLACK])


def test_resample_stretches_to_the_target_length():
    frame = np.array([BLACK, [255, 255, 255]], dtype=float)
    out = resample(frame, 3)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out[1], [127.5, 127.5, 127.5])
    assert resample(frame, 2) is frame


def test_mixer_skips_missing_inactive_and_own_layers_and_undoes_global_brightness():
    def virtual(active, frame):
        return SimpleNamespace(active=active, assembled_frame=np.array(frame, float))

    ledfx = SimpleNamespace(
        config=SimpleNamespace(global_brightness=0.5),
        virtuals=SimpleNamespace(
            _virtuals={
                "a": virtual(True, [[100, 0, 0]] * 4),
                "off": virtual(False, [BLUE] * 4),
                "out": virtual(True, [BLUE] * 4),
            }
        ),
    )
    config = {"layer_1": "a", "layer_2": "off", "layer_3": "out", "layer_4": "missing"}
    mixer = LayerMixer(ledfx, LayerMixer.config_model().model_validate(config))
    mixer._virtual = SimpleNamespace(id="out")
    mixer.pixels = np.zeros((4, 3))

    frames = mixer._layer_frames()

    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0][0], [[200, 0, 0]] * 4)


def test_flare_trigger_fills_the_strip_and_fades_out():
    effect = FlareAudioEffect(
        MagicMock(), FlareAudioEffect.config_model().model_validate({"speed": 0})
    )
    effect.pixels = np.zeros((60, 3))
    effect.on_activate(60)
    effect.now, effect.passed = 0.0, 0.0

    effect.trigger()
    effect.render()
    assert (effect.pixels.max(axis=1) > 0).all()

    effect.now = effect.config.flash_time + 0.01
    effect.render()
    np.testing.assert_array_equal(effect.pixels, np.zeros((60, 3)))


def test_flare_beat_spawns_behind_the_scan_eye():
    scan = SimpleNamespace(
        scan_pos=30.0,
        returning=False,
        scan_width_pixels=10,
        pixel_count=60,
        config=SimpleNamespace(flip=False),
    )
    ledfx = MagicMock()
    ledfx.virtuals._virtuals = {"scan": SimpleNamespace(active_effect=scan)}
    effect = FlareAudioEffect(
        ledfx,
        FlareAudioEffect.config_model().model_validate({"scan_virtual": "scan"}),
    )
    effect.pixels = np.zeros((60, 3))
    effect.on_activate(60)

    assert effect._scan_eye(2) == (28, 1)  # trailing edge, moving forward
    scan.returning = True
    assert effect._scan_eye(2) == (40, -1)  # behind the eye on the way back
    scan.config.flip = True
    assert effect._scan_eye(2) == (18, 1)  # eye drawn flipped: mirror the spawn
    ledfx.virtuals._virtuals = {}
    assert effect._scan_eye(2) is None  # Scan gone: random places
