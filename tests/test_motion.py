"""Synthetic pose signals. No camera, no MediaPipe, runs in under a second."""
import math

import pytest

from bedsheet.motion import (NO_PERSON, OTHER, SHAKE, UNFOLD, Params,
                             SheetMotionAnalyzer, segments)

FPS = 20
SHOULDER = 100.0   # pixels between the shoulders, so 1 shoulder width = 100 px


def lm(lw, rw, vis=1.0):
    return {"left_shoulder": (300, 200, vis), "right_shoulder": (300 + SHOULDER, 200, vis),
            "left_wrist": (lw[0], lw[1], vis), "right_wrist": (rw[0], rw[1], vis)}


def run(fn, seconds=6, params=None):
    an, rows = SheetMotionAnalyzer(params), []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        rows.append(an.push_landmarks(t, fn(t)))
    return rows


def labels(rows):
    return {r["label"] for r in rows}


def shake_fn(hz, amp_px=40, half_gap=130):
    def f(t):
        y = 260 + amp_px * math.sin(2 * math.pi * hz * t)
        return lm((350 - half_gap, y), (350 + half_gap, y))
    return f


def test_shake_detected():
    rows = run(shake_fn(2.5))
    assert SHAKE in labels(rows)
    ev = segments(rows)
    assert ev and ev[0]["label"] == SHAKE and ev[0]["duration"] >= 0.5


@pytest.mark.parametrize("hz", [1.2, 2.0, 3.5])
def test_shake_over_the_speed_range(hz):
    assert SHAKE in labels(run(shake_fn(hz)))


def test_standing_still_is_other():
    assert labels(run(lambda t: lm((300, 300), (420, 300)))) <= {OTHER}


def test_slow_drift_is_not_a_shake():
    assert SHAKE not in labels(run(shake_fn(0.2)))


def test_tiny_jitter_is_not_a_shake():
    assert SHAKE not in labels(run(shake_fn(2.5, amp_px=6)))


def test_hands_close_together_is_not_a_shake():
    # same up-and-down rhythm but no sheet held open between the hands
    assert SHAKE not in labels(run(shake_fn(2.5, half_gap=20)))


def test_hands_out_of_step_is_not_a_shake():
    def f(t):
        d = 40 * math.sin(2 * math.pi * 2.5 * t)
        return lm((220, 260 + d), (480, 260 - d))
    assert SHAKE not in labels(run(f))


def test_unfold_detected():
    def f(t):
        s = min(1.0, max(0.0, (t - 1.0) / 1.5))
        return lm((350 - 130 * s, 290), (350 + 130 * s, 290))
    rows = run(f, 5)
    assert UNFOLD in labels(rows)
    assert SHAKE not in labels(rows)


def test_no_person_and_hidden_landmarks():
    assert labels(run(lambda t: None, 3)) == {NO_PERSON}
    assert labels(run(lambda t: lm((300, 300), (420, 300), vis=0.2), 3)) == {NO_PERSON}


def test_distance_from_camera_does_not_change_the_result():
    """The same motion, filmed from twice as far away, must still be a shake."""
    def far(t):
        y = 130 + 20 * math.sin(2 * math.pi * 2.5 * t)
        return {"left_shoulder": (150, 100, 1.0), "right_shoulder": (200, 100, 1.0),
                "left_wrist": (110, y, 1.0), "right_wrist": (240, y, 1.0)}
    assert SHAKE in labels(run(far))


def test_cloth_gate_can_block_a_bare_handed_wave():
    p = Params(min_cloth=0.05)
    an, rows = SheetMotionAnalyzer(p), []
    f = shake_fn(2.5)
    for i in range(6 * FPS):
        t = i / FPS
        rows.append(an.push_landmarks(t, f(t), cloth=0.001))   # almost nothing moving
    assert SHAKE not in {r["label"] for r in rows}


def test_params_copy_keeps_other_values():
    p = Params().copy(shake_min_amp=0.2)
    assert p.shake_min_amp == 0.2 and p.window_s == Params().window_s
