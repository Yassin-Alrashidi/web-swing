"""Tests for webswing.py - run with:  python tests\\test_webswing.py

No camera, no model download and no Windows needed: the hand geometry, the
firing state machine, the key timing and the hotkey wiring are all exercised
directly. The landmark fixtures are real hand poses captured from photographs.
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import webswing as ws
import real_hand_fixtures as fx


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fixture_points(name):
    rec = fx.__dict__[name]
    lms = [type("LM", (), {"x": x, "y": y})() for x, y in rec["landmarks"]]
    return ws.landmarks_to_points(lms, rec["width"], rec["height"])


def classify_fixture(name):
    return ws.classify(fixture_points(name), frame_width=fx.__dict__[name]["width"])


def transform(pts, rotate_deg=0.0, scale=1.0, dx=0.0, dy=0.0, jitter=0.0, seed=0):
    """Rotate/scale/translate/jitter a landmark set about its own centroid."""
    c = pts.mean(axis=0)
    out = (pts - c) * scale
    if rotate_deg:
        t = np.radians(rotate_deg)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        out = out @ rot.T
    out = out + c + np.array([dx, dy])
    if jitter:
        rng = np.random.default_rng(seed)
        out = out + rng.normal(0.0, jitter, out.shape)
    return out


def bend_finger(pts, finger, angle_deg):
    """Rebuild one finger at a chosen bend angle at its knuckle (180 = straight)."""
    out = pts.copy()
    mcp, pip, tip = ws.FINGERS[finger]
    u = out[mcp] - out[pip]
    length = np.linalg.norm(u)
    current = np.linalg.norm(out[tip] - out[pip])
    th = np.radians(angle_deg)
    v = np.array([u[0] * np.cos(th) - u[1] * np.sin(th),
                  u[0] * np.sin(th) + u[1] * np.cos(th)]) * (current / length)
    out[pip + 1] = out[pip] + v * 0.5
    out[tip] = out[pip] + v
    return out


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


# ---------------------------------------------------------------------------
# gesture classifier - real hands
# ---------------------------------------------------------------------------

class TestRealHands(unittest.TestCase):
    def test_web_shooter_photo_fires(self):
        v = classify_fixture("HORNS_PHOTO")
        self.assertTrue(v.hand_present)
        self.assertTrue(v.is_web_shooter, v.detail)

    def test_web_shooter_drawing_fires(self):
        v = classify_fixture("HORNS_DRAWING")
        self.assertTrue(v.is_web_shooter, v.detail)

    def test_fist_does_not_fire(self):
        for name in ("FIST_PHOTO", "FIST_DRAWING"):
            v = classify_fixture(name)
            self.assertFalse(v.is_web_shooter, f"{name}: {v.detail}")

    def test_open_palm_does_not_fire(self):
        v = classify_fixture("OPEN_PALM")
        self.assertFalse(v.is_web_shooter, v.detail)

    def test_pointing_index_does_not_fire(self):
        # index up, middle/ring/pinky folded: one finger away from the gesture
        v = classify_fixture("POINT_INDEX_ONLY")
        self.assertFalse(v.is_web_shooter, v.detail)

    def test_no_hand(self):
        v = ws.classify(None)
        self.assertFalse(v.hand_present)
        self.assertFalse(v.is_web_shooter)

    def test_finger_states_are_sane(self):
        v = classify_fixture("HORNS_PHOTO")
        self.assertEqual(v.fingers["index"], ws.EXTENDED)
        self.assertEqual(v.fingers["pinky"], ws.EXTENDED)
        self.assertEqual(v.fingers["middle"], ws.FOLDED)
        self.assertEqual(v.fingers["ring"], ws.FOLDED)


# ---------------------------------------------------------------------------
# gesture classifier - invariance and edges
# ---------------------------------------------------------------------------

class TestInvariance(unittest.TestCase):
    W = fx.HORNS_PHOTO["width"]

    def test_web_shooter_survives_rotation(self):
        base = fixture_points("HORNS_PHOTO")
        for deg in (-120, -60, -30, 30, 60, 120, 180):
            v = ws.classify(transform(base, rotate_deg=deg), frame_width=self.W)
            self.assertTrue(v.is_web_shooter, f"rotated {deg} deg: {v.detail}")

    def test_web_shooter_survives_scale(self):
        base = fixture_points("HORNS_PHOTO")
        for scale in (0.4, 0.6, 0.8, 1.3, 2.0):
            v = ws.classify(transform(base, scale=scale), frame_width=self.W)
            self.assertTrue(v.is_web_shooter, f"scale {scale}: {v.detail}")

    def test_web_shooter_survives_translation(self):
        base = fixture_points("HORNS_PHOTO")
        for dx, dy in ((-200, 0), (200, 0), (0, -150), (0, 150)):
            v = ws.classify(transform(base, dx=dx, dy=dy), frame_width=self.W)
            self.assertTrue(v.is_web_shooter, f"shift {dx},{dy}: {v.detail}")

    def test_web_shooter_survives_camera_noise(self):
        base = fixture_points("HORNS_PHOTO")
        for seed in range(20):
            v = ws.classify(transform(base, jitter=1.5, seed=seed), frame_width=self.W)
            self.assertTrue(v.is_web_shooter, f"seed {seed}: {v.detail}")

    def test_fist_and_palm_survive_rotation(self):
        for name in ("FIST_PHOTO", "OPEN_PALM"):
            base = fixture_points(name)
            width = fx.__dict__[name]["width"]
            for deg in (-90, -45, 45, 90, 180):
                v = ws.classify(transform(base, rotate_deg=deg), frame_width=width)
                self.assertFalse(v.is_web_shooter, f"{name} rotated {deg}: {v.detail}")

    def test_middle_finger_in_between_does_not_fire(self):
        # neither tucked nor straight: the middle ground must never fire
        base = fixture_points("HORNS_PHOTO")
        for angle in (110, 120, 130, 140, 145):
            pts = bend_finger(base, "middle", angle)
            v = ws.classify(pts, frame_width=self.W)
            self.assertFalse(v.is_web_shooter, f"middle at {angle} deg: {v.detail}")

    def test_pinky_in_between_does_not_fire(self):
        base = fixture_points("HORNS_PHOTO")
        for angle in (110, 120, 130, 140, 145):
            pts = bend_finger(base, "pinky", angle)
            v = ws.classify(pts, frame_width=self.W)
            self.assertFalse(v.is_web_shooter, f"pinky at {angle} deg: {v.detail}")

    def test_properly_folded_middle_still_fires(self):
        pts = bend_finger(fixture_points("HORNS_PHOTO"), "middle", 95)
        v = ws.classify(pts, frame_width=self.W)
        self.assertTrue(v.is_web_shooter, v.detail)

    def test_straightened_pinky_still_fires(self):
        pts = bend_finger(fixture_points("HORNS_PHOTO"), "pinky", 175)
        v = ws.classify(pts, frame_width=self.W)
        self.assertTrue(v.is_web_shooter, v.detail)

    def test_hand_too_far_is_ignored(self):
        small = transform(fixture_points("HORNS_PHOTO"), scale=0.05)
        v = ws.classify(small, frame_width=self.W)
        self.assertFalse(v.is_web_shooter)
        self.assertTrue(v.hand_present)

    def test_same_hand_reads_the_same_at_320x240(self):
        # the model runs on a 320x240 downscale; the gesture must survive it
        base = transform(fixture_points("HORNS_PHOTO"), scale=320.0 / self.W)
        v = ws.classify(base, frame_width=320)
        self.assertTrue(v.is_web_shooter, v.detail)

    def test_degenerate_input_never_crashes(self):
        self.assertFalse(ws.classify(np.zeros((21, 2))).is_web_shooter)
        self.assertFalse(ws.classify(np.ones((21, 2)) * 3.0).is_web_shooter)
        self.assertFalse(ws.classify(np.zeros((5, 2))).is_web_shooter)


# ---------------------------------------------------------------------------
# firing state machine
# ---------------------------------------------------------------------------

class TestStateMachine(unittest.TestCase):
    def make(self):
        return ws.GestureStateMachine(confirm_frames=2, cooldown_ms=600, rearm_frames=3)

    def test_single_frame_does_not_fire(self):
        m = self.make()
        self.assertFalse(m.update(True, 0.0))

    def test_fires_on_second_confirming_frame(self):
        m = self.make()
        self.assertFalse(m.update(True, 0.000))
        self.assertTrue(m.update(True, 0.033))
        self.assertEqual(m.fire_count, 1)

    def test_flicker_never_fires(self):
        m = self.make()
        fires = sum(m.update(i % 2 == 0, i * 0.033) for i in range(200))
        self.assertEqual(fires, 0)

    def test_held_pose_fires_once(self):
        m = self.make()
        fires = sum(m.update(True, i * 0.033) for i in range(200))
        self.assertEqual(fires, 1)

    def test_second_gesture_fires_after_cooldown_and_release(self):
        m = self.make()
        t, step, fires = 0.0, 0.033, []
        for _ in range(6):
            fires.append(m.update(True, t)); t += step
        for _ in range(30):
            fires.append(m.update(False, t)); t += step
        for _ in range(6):
            fires.append(m.update(True, t)); t += step
        self.assertEqual(sum(fires), 2)

    def test_no_fire_during_cooldown(self):
        m = self.make()
        m.update(True, 0.0)
        self.assertTrue(m.update(True, 0.033))
        for t in (0.066, 0.100, 0.130):
            self.assertFalse(m.update(False, t))
        self.assertFalse(m.update(True, 0.300))
        self.assertFalse(m.update(True, 0.330))
        self.assertEqual(m.fire_count, 1)

    def test_rearm_requires_the_pose_to_be_released(self):
        m = self.make()
        t = 0.0
        m.update(True, t); t += 0.033
        self.assertTrue(m.update(True, t)); t += 0.033
        while t < 2.0:
            self.assertFalse(m.update(True, t))
            t += 0.033
        self.assertEqual(m.fire_count, 1)
        for _ in range(3):
            m.update(False, t); t += 0.033
        self.assertFalse(m.update(True, t)); t += 0.033
        self.assertTrue(m.update(True, t))

    def test_reset_clears_pending_confirm(self):
        m = self.make()
        m.update(True, 0.0)
        m.reset()
        self.assertFalse(m.update(True, 0.033))
        self.assertEqual(m.fire_count, 0)

    def test_one_frame_gap_breaks_confirmation(self):
        m = self.make()
        self.assertFalse(m.update(True, 0.0))
        self.assertFalse(m.update(False, 0.033))
        self.assertFalse(m.update(True, 0.066))
        self.assertTrue(m.update(True, 0.100))


# ---------------------------------------------------------------------------
# key sequence
# ---------------------------------------------------------------------------

class TestKeySequence(unittest.TestCase):
    def make(self, **kw):
        clock = FakeClock()
        backend = ws.RecordingKeyBackend(clock)
        return clock, backend, ws.KeySequencer(backend, sleep_fn=clock.sleep, **kw)

    def test_sequence_order_and_timing(self):
        clock, backend, seq = self.make(delay_ms=220, hold_ms=350, tap_ms=30)
        seq.run_sequence()
        self.assertEqual([(k, a) for k, a, _ in backend.events],
                         [("space", "down"), ("space", "up"),
                          ("shift", "down"), ("shift", "up")])
        t = {f"{k}-{a}": ts for k, a, ts in backend.events}
        self.assertAlmostEqual(t["space-down"], 0.0, places=6)
        self.assertAlmostEqual(t["space-up"], 0.030, places=6)
        self.assertAlmostEqual(t["shift-down"], 0.250, places=6)
        self.assertAlmostEqual(t["shift-up"], 0.600, places=6)

    def test_shift_comes_after_the_jump(self):
        clock, backend, seq = self.make(delay_ms=220, hold_ms=350, tap_ms=30)
        seq.run_sequence()
        times = {(k, a): ts for k, a, ts in backend.events}
        gap = times[("shift", "down")] - times[("space", "up")]
        self.assertGreaterEqual(gap, ws.JUMP_TO_SWING_DELAY_MS / 1000.0 - 1e-9)

    def test_swing_only_mode_sends_no_space(self):
        clock, backend, seq = self.make(delay_ms=220, hold_ms=350, tap_ms=30,
                                        send_jump=False)
        seq.run_sequence()
        self.assertEqual([(k, a) for k, a, _ in backend.events],
                         [("shift", "down"), ("shift", "up")])
        self.assertAlmostEqual(backend.events[1][2] - backend.events[0][2], 0.350,
                               places=6)

    def test_queue_holds_only_one_swing(self):
        clock, backend, seq = self.make()
        self.assertTrue(seq.fire())
        self.assertFalse(seq.fire())

    def test_custom_keys(self):
        clock, backend, seq = self.make(jump_key="space", swing_key="ctrl",
                                        delay_ms=100, hold_ms=100, tap_ms=10)
        seq.run_sequence()
        self.assertEqual([k for k, _, _ in backend.events],
                         ["space", "space", "ctrl", "ctrl"])


# ---------------------------------------------------------------------------
# hotkeys and switches
# ---------------------------------------------------------------------------

class FakeHotkeyBackend(ws.HotkeyBackend):
    def __init__(self, fail=False, failed=None, registered=None):
        self.added = []
        self.removed = []
        self.fail = fail
        self.failed = dict(failed or {})
        self.registered = registered
        self.started = False
        self.stopped = False

    def add(self, key, callback):
        if self.fail:
            raise RuntimeError("hook refused")
        handle = (key, callback)
        self.added.append(handle)
        return key

    def start(self):
        self.started = True

    def remove(self, handle):
        self.removed.append(handle)

    def stop(self):
        self.stopped = True


class TestHotkeys(unittest.TestCase):
    def make(self, backend=None):
        calls = []
        backend = backend or FakeHotkeyBackend()
        listener = ws.HotkeyListener(
            backend,
            on_toggle_preview=lambda: calls.append("preview"),
            on_toggle_pause=lambda: calls.append("pause"),
            on_quit=lambda: calls.append("quit"),
            on_toggle_look=lambda: calls.append("look"))
        return backend, listener, calls

    def test_binds_the_four_keys(self):
        backend, listener, _ = self.make()
        self.assertTrue(listener.start())
        self.assertEqual([k for k, _ in backend.added], ["f7", "f8", "f9", "f10"])
        self.assertTrue(backend.started)

    def test_each_key_calls_its_own_action(self):
        backend, listener, calls = self.make()
        listener.start()
        for _, callback in backend.added:
            callback()
        self.assertEqual(calls, ["look", "preview", "pause", "quit"])

    def test_stop_releases_everything(self):
        backend, listener, _ = self.make()
        listener.start()
        listener.stop()
        self.assertEqual(len(backend.removed), 4)
        self.assertTrue(backend.stopped)
        self.assertFalse(listener.available)

    def test_a_key_another_program_owns_is_reported_not_fatal(self):
        backend = FakeHotkeyBackend(failed={"f8": "another program may own it"})
        _, listener, _ = self.make(backend)
        self.assertTrue(listener.start())
        self.assertIn("f8", listener.failed)
        self.assertIn("another program", listener.failed["f8"])

    def test_no_key_registered_means_hotkeys_are_unavailable(self):
        # e.g. another program owns all four: say so instead of pretending
        backend = FakeHotkeyBackend(registered=[],
                                    failed={"f8": "another program may own it"})
        _, listener, _ = self.make(backend)
        self.assertFalse(listener.start())
        self.assertIn("f8", listener.failed)

    def test_backend_that_raises_reports_instead_of_crashing(self):
        listener = ws.HotkeyListener(FakeHotkeyBackend(fail=True),
                                     lambda: None, lambda: None, lambda: None,
                                     lambda: None)
        self.assertFalse(listener.start())
        self.assertIn("hook refused", listener.error)

    def test_no_backend(self):
        listener = ws.HotkeyListener(None, lambda: None, lambda: None, lambda: None,
                                     lambda: None)
        self.assertFalse(listener.start())

    def test_look_callback_is_optional(self):
        backend = FakeHotkeyBackend()
        listener = ws.HotkeyListener(backend, lambda: None, lambda: None, lambda: None)
        self.assertTrue(listener.start())
        backend.added[0][1]()


class TestFlags(unittest.TestCase):
    def test_preview_toggles(self):
        flags = ws.Flags(preview_visible=True)
        self.assertTrue(flags.preview_visible)
        self.assertFalse(flags.toggle_preview())
        self.assertTrue(flags.toggle_preview())

    def test_look_toggles(self):
        flags = ws.Flags(look_enabled=False)
        self.assertFalse(flags.look_enabled)
        self.assertTrue(flags.toggle_look())
        flags.set_look(False)
        self.assertFalse(flags.look_enabled)

    def test_pause_toggles(self):
        flags = ws.Flags()
        self.assertFalse(flags.paused)
        self.assertTrue(flags.toggle_pause())
        self.assertFalse(flags.toggle_pause())

    def test_quit_request(self):
        flags = ws.Flags()
        self.assertFalse(flags.quit_requested)
        flags.request_quit()
        self.assertTrue(flags.quit_requested)


class TestLatestFrame(unittest.TestCase):
    def test_waits_for_a_newer_frame(self):
        latest = ws.LatestFrame()
        latest.put("a", 1.0)
        frame, seq, _ = latest.wait_newer_than(-1, timeout=0.1)
        self.assertEqual((frame, seq), ("a", 1))
        # nothing newer: returns the same frame after the timeout, no spin
        frame, seq, _ = latest.wait_newer_than(1, timeout=0.05)
        self.assertEqual((frame, seq), ("a", 1))

    def test_close_unblocks_a_waiter(self):
        latest = ws.LatestFrame()
        latest.put("a", 1.0)

        def closer():
            time.sleep(0.05)
            latest.close()

        threading.Thread(target=closer, daemon=True).start()
        t0 = time.monotonic()
        latest.wait_newer_than(1, timeout=5.0)
        self.assertLess(time.monotonic() - t0, 1.0)


# ---------------------------------------------------------------------------
# downscale target
# ---------------------------------------------------------------------------

class TestInferSize(unittest.TestCase):
    def test_keeps_the_frame_aspect_ratio(self):
        for w, h in ((640, 480), (1280, 720), (1920, 1080), (480, 640), (800, 600)):
            iw, ih = ws.infer_size_for(w, h)
            self.assertAlmostEqual(iw / ih, w / h, places=1, msg=f"{w}x{h}")

    def test_fits_inside_the_box(self):
        for w, h in ((640, 480), (1280, 720), (3840, 2160), (480, 640)):
            iw, ih = ws.infer_size_for(w, h)
            self.assertLessEqual(iw, ws.INFER_WIDTH)
            self.assertLessEqual(ih, ws.INFER_HEIGHT)

    def test_never_upscales_a_small_frame(self):
        self.assertEqual(ws.infer_size_for(320, 240), (320, 240))
        self.assertEqual(ws.infer_size_for(160, 120), (160, 120))

    def test_a_16_9_camera_is_not_squashed_into_4_3(self):
        self.assertEqual(ws.infer_size_for(1280, 720), (320, 180))


# ---------------------------------------------------------------------------
# preview state text
# ---------------------------------------------------------------------------

class TestStateLabel(unittest.TestCase):
    def test_paused_wins(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                  0.0, -1e9, True, True)
        self.assertIn("PAUSED", label)

    def test_not_focused(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                  0.0, -1e9, False, False)
        self.assertIn("NOT IN FRONT", label)

    def test_fire_flash(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.COOLDOWN,
                                  0.5, time.monotonic(), True, False)
        self.assertEqual(label, "FIRE")

    def test_cooldown(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.COOLDOWN,
                                  0.4, -1e9, True, False)
        self.assertIn("COOLDOWN", label)

    def test_ready(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                  0.0, -1e9, True, False)
        self.assertIn("READY", label)


# ---------------------------------------------------------------------------
# two hands: roles
# ---------------------------------------------------------------------------

def make_hand(label="", is_web=False, palm=(0.5, 0.5)):
    verdict = ws.HandVerdict(hand_present=True, is_web_shooter=is_web)
    return ws.Hand(np.zeros((21, 2)), label, verdict, palm)


class TestHandedness(unittest.TestCase):
    def test_labels_are_swapped_by_default(self):
        # the model assumes a mirrored image; ours is not mirrored
        self.assertEqual(ws.resolved_label("Left", swap=True), "right")
        self.assertEqual(ws.resolved_label("Right", swap=True), "left")

    def test_no_swap_keeps_the_labels(self):
        self.assertEqual(ws.resolved_label("Left", swap=False), "left")
        self.assertEqual(ws.resolved_label("Right", swap=False), "right")

    def test_unknown_labels(self):
        self.assertIsNone(ws.resolved_label(""))
        self.assertIsNone(ws.resolved_label("hand"))


class TestRoles(unittest.TestCase):
    def test_pose_decides_the_swing_hand(self):
        # with the swap, a model "Left" label is his right hand
        his_right = make_hand("Left", is_web=True)
        his_left = make_hand("Right", is_web=False)
        swing, look = ws.assign_roles([his_left, his_right])
        self.assertIs(swing, his_right)
        self.assertIs(look, his_left)

    def test_labels_decide_when_nobody_is_posing(self):
        # after the swap, a model "Left" is his right hand
        his_right = make_hand("Left", is_web=False)
        his_left = make_hand("Right", is_web=False)
        swing, look = ws.assign_roles([his_right, his_left])
        self.assertIs(swing, his_right)
        self.assertIs(look, his_left)

    def test_swing_hand_never_drives_the_camera(self):
        his_right = make_hand("Left", is_web=False)
        swing, look = ws.assign_roles([his_right])
        self.assertIs(swing, his_right)
        self.assertIsNone(look)

    def test_one_left_hand_drives_the_camera(self):
        his_left = make_hand("Right", is_web=False)
        swing, look = ws.assign_roles([his_left])
        self.assertIsNone(swing)
        self.assertIs(look, his_left)

    def test_pose_wins_even_when_the_label_is_wrong(self):
        posing = make_hand("Right", is_web=True)   # label says his left hand
        other = make_hand("Left", is_web=False)
        swing, look = ws.assign_roles([other, posing])
        self.assertIs(swing, posing)
        self.assertIs(look, other)   # two hands: the other one is the look hand

    def test_no_hands(self):
        self.assertEqual(ws.assign_roles([]), (None, None))


class TestPalmCentre(unittest.TestCase):
    def test_centre_is_normalised(self):
        pts = np.zeros((21, 2))
        for i in ws.PALM_INDICES:
            pts[i] = (320.0, 240.0)
        cx, cy = ws.palm_centre(pts, 640, 480)
        self.assertAlmostEqual(cx, 0.5)
        self.assertAlmostEqual(cy, 0.5)

    def test_centre_follows_the_palm(self):
        pts = np.zeros((21, 2))
        for i in ws.PALM_INDICES:
            pts[i] = (160.0, 120.0)
        cx, cy = ws.palm_centre(pts, 320, 240)
        self.assertAlmostEqual(cx, 0.5)
        self.assertAlmostEqual(cy, 0.5)


# ---------------------------------------------------------------------------
# left hand camera look
# ---------------------------------------------------------------------------

class TestCameraLook(unittest.TestCase):
    def make(self, **kw):
        look = ws.CameraLook(**kw)
        look.enable(0.0)
        return look

    def settle(self, look, palm, start_t=0.0, frames=25, step=0.033):
        out = None
        for i in range(frames):
            delta = look.update(palm, start_t + step * (i + 1))
            if delta is not None:
                out = delta
        return out

    def test_off_by_default(self):
        look = ws.CameraLook()
        self.assertIsNone(look.update((0.9, 0.5), 0.0))

    def test_first_palm_becomes_the_neutral_point(self):
        look = self.make(smoothing=1.0)
        self.assertIsNone(look.update((0.3, 0.4), 0.0))
        self.assertIsNone(look.update((0.32, 0.40), 0.033))

    def test_inside_the_dead_zone_nothing_moves(self):
        look = self.make(dead_zone=0.06, smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        for i in range(10):
            self.assertIsNone(look.update((0.54, 0.5), 0.033 * (i + 1)))

    def test_hand_right_moves_the_view_right(self):
        look = self.make(invert_x=True, invert_y=False, smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        dx, dy = self.settle(look, (0.80, 0.5))
        self.assertLess(dx, 0)
        self.assertEqual(dy, 0)

    def test_hand_up_moves_the_view_up(self):
        look = self.make(invert_x=True, invert_y=False, smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        dx, dy = self.settle(look, (0.5, 0.20))
        self.assertLess(dy, 0)
        self.assertEqual(dx, 0)

    def test_inversion_flags_flip_both_axes(self):
        look = self.make(invert_x=False, invert_y=True, smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        dx, dy = self.settle(look, (0.80, 0.20))
        self.assertGreater(dx, 0)
        self.assertGreater(dy, 0)

    def test_further_from_centre_is_faster(self):
        near = self.make(smoothing=1.0)
        far = self.make(smoothing=1.0)
        near.update((0.5, 0.5), 0.0)
        far.update((0.5, 0.5), 0.0)
        d_near = self.settle(near, (0.62, 0.5))
        d_far = self.settle(far, (0.90, 0.5))
        self.assertGreater(abs(d_far[0]), abs(d_near[0]))

    def test_step_never_exceeds_the_cap(self):
        look = self.make(max_step=7, max_speed=100000.0, smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        for i in range(10):
            delta = look.update((0.99, 0.99), 0.033 * (i + 1))
            if delta is not None:
                self.assertLessEqual(abs(delta[0]), 7)
                self.assertLessEqual(abs(delta[1]), 7)

    def test_suspension_stops_the_camera(self):
        look = self.make(smoothing=1.0)
        look.update((0.5, 0.5), 0.0)
        look.suspend(0.033)
        for i in range(6):
            self.assertIsNone(look.update((0.95, 0.5), 0.033 + 0.033 * i))

    def test_no_jump_when_look_resumes(self):
        look = self.make(smoothing=1.0, yield_s=0.5)
        look.update((0.5, 0.5), 0.0)
        look.suspend(0.033)
        for i in range(15):
            look.update((0.60, 0.5), 0.033 + 0.033 * i)
        self.assertIsNone(look.update((0.60, 0.5), 0.60))
        self.assertIsNone(look.update((0.60, 0.5), 0.633))
        self.assertIsNotNone(self.settle(look, (0.95, 0.5), start_t=0.633))

    def test_hand_lost_then_back_recentres(self):
        look = self.make(recenter_after=0.5)
        look.update((0.5, 0.5), 0.0)
        self.assertIsNone(look.update(None, 0.1))
        self.assertIsNone(look.update(None, 1.1))
        self.assertIsNone(look.update((0.8, 0.2), 1.2))
        self.assertIsNone(look.update((0.8, 0.2), 1.233))

    def test_disable_stops_everything(self):
        look = self.make()
        look.update((0.5, 0.5), 0.0)
        look.disable()
        self.assertIsNone(look.update((0.99, 0.5), 0.033))

    def test_smoothing_spreads_the_first_move(self):
        raw = self.make(smoothing=1.0)
        smooth = self.make(smoothing=0.2)
        raw.update((0.5, 0.5), 0.0)
        smooth.update((0.5, 0.5), 0.0)
        d_raw = raw.update((0.9, 0.5), 0.033)
        d_smooth = smooth.update((0.9, 0.5), 0.033)
        self.assertGreater(abs(d_raw[0]), abs(d_smooth[0]))


class TestLookLabel(unittest.TestCase):
    def test_states(self):
        self.assertIn("OFF", ws.look_label(False, False, True)[0])
        self.assertIn("MOUSE", ws.look_label(True, True, True)[0])
        self.assertIn("NO LEFT HAND", ws.look_label(True, False, False)[0])
        self.assertIn("ON", ws.look_label(True, False, True)[0])


# ---------------------------------------------------------------------------
# focus guard
# ---------------------------------------------------------------------------

class TestFocusGuard(unittest.TestCase):
    def test_game_titles_match(self):
        for title in ("Marvel's Spider-Man Remastered",
                      "Marvel's Spider-Man Remastered ",
                      "SPIDER-MAN REMASTERED",
                      "Marvel's Spider-Man: Miles Morales"):
            self.assertTrue(ws.title_matches(title), title)

    def test_other_windows_do_not_match(self):
        for title in ("", "Untitled - Notepad", "Chrome", "Discord", "Spider Solitaire"):
            self.assertFalse(ws.title_matches(title), title)

    def test_custom_keyword(self):
        self.assertTrue(ws.title_matches("Spider-Man Remastered", ("spider-man",)))
        self.assertFalse(ws.title_matches("Spider-Man Remastered", ("notepad",)))


# ---------------------------------------------------------------------------
# the model file must be found wherever the tool is started from
# ---------------------------------------------------------------------------

class TestModelPath(unittest.TestCase):
    def test_path_is_absolute_and_next_to_the_script(self):
        self.assertTrue(os.path.isabs(ws.MODEL_FILENAME))
        self.assertEqual(ws.BASE_DIR, os.path.dirname(os.path.abspath(ws.__file__)))
        self.assertEqual(os.path.dirname(ws.MODEL_FILENAME),
                         os.path.join(ws.BASE_DIR, "models"))

    def test_bundled_model_is_found_without_downloading(self):
        with mock.patch("urllib.request.urlretrieve") as download:
            path = ws.ensure_model()
            download.assert_not_called()
        self.assertTrue(os.path.exists(path))

    def test_missing_model_is_downloaded_once(self):
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, "models", "hand_landmarker.task")

            def fake_download(url, dest):
                with open(dest, "wb") as fh:
                    fh.write(b"model")

            with mock.patch("urllib.request.urlretrieve",
                            side_effect=fake_download) as download:
                path = ws.ensure_model(target)
                self.assertEqual(download.call_count, 1)
                self.assertEqual(download.call_args[0][0], ws.MODEL_URL)
                self.assertTrue(os.path.exists(path))
                ws.ensure_model(target)
                self.assertEqual(download.call_count, 1)


# ---------------------------------------------------------------------------
# stopping never leaves a key held
# ---------------------------------------------------------------------------

class TrackingKeyBackend(ws.KeyBackend):
    def __init__(self):
        self.events = []
        self.held = set()

    def press(self, key):
        self.events.append((key, "down"))
        self.held.add(key)

    def release(self, key):
        self.events.append((key, "up"))
        self.held.discard(key)

    def release_all(self):
        for key in list(self.held):
            self.release(key)


class TestStoppingWithKeysDown(unittest.TestCase):
    def test_swing_key_is_released_when_stopped_mid_sequence(self):
        backend = TrackingKeyBackend()
        seq = ws.KeySequencer(backend, tap_ms=20, delay_ms=200, hold_ms=400)
        seq.start()
        seq.fire()
        time.sleep(0.35)                      # shift is down by now (down at 220 ms)
        self.assertIn(ws.KEY_SWING, backend.held)
        seq.stop()
        self.assertEqual(backend.held, set())
        self.assertEqual(backend.events[-1], (ws.KEY_SWING, "up"))

    def test_nothing_is_pressed_if_stopped_before_the_swing(self):
        backend = TrackingKeyBackend()
        seq = ws.KeySequencer(backend, tap_ms=20, delay_ms=400, hold_ms=200)
        seq.start()
        seq.fire()
        time.sleep(0.10)                      # still inside the jump-to-swing gap
        seq.stop()
        self.assertEqual(backend.held, set())
        self.assertNotIn(ws.KEY_SWING, [k for k, _ in backend.events])


# ---------------------------------------------------------------------------
# enabling the camera look must never jump
# ---------------------------------------------------------------------------

class TestLookEnabling(unittest.TestCase):
    def test_hand_far_off_centre_at_enable_time_sends_nothing(self):
        look = ws.CameraLook()
        look.enable(0.0)
        self.assertIsNone(look.update((0.95, 0.05), 0.033))
        self.assertIsNone(look.update((0.95, 0.05), 0.066))
        self.assertEqual(look.moves_sent, 0)

    def test_neutral_can_be_given_at_enable_time(self):
        look = ws.CameraLook()
        look.enable(0.0, palm=(0.9, 0.1))
        self.assertIsNone(look.update((0.9, 0.1), 0.033))
        self.assertEqual(look.moves_sent, 0)

    def test_movement_after_enabling_still_works(self):
        look = ws.CameraLook(smoothing=1.0)
        look.enable(0.0)
        look.update((0.95, 0.05), 0.033)
        out = None
        for i in range(10):
            out = look.update((0.55, 0.05), 0.066 + 0.033 * i) or out
        self.assertIsNotNone(out)


# ---------------------------------------------------------------------------
# the mouse hook stays trivial
# ---------------------------------------------------------------------------

class TestCursorMove(unittest.TestCase):
    """The pointer is watched by reading its position, never by hooking input."""

    def test_no_previous_sample(self):
        self.assertFalse(ws.cursor_moved_by_other(None, (100, 100), (0, 0)))

    def test_our_own_move_is_not_his(self):
        self.assertFalse(ws.cursor_moved_by_other((100, 100), (105, 100), (5, 0)))

    def test_a_move_that_has_not_landed_yet_is_not_his(self):
        self.assertFalse(ws.cursor_moved_by_other((100, 100), (100, 100), (5, 0)))

    def test_his_move_on_top_of_ours_counts(self):
        self.assertTrue(ws.cursor_moved_by_other((100, 100), (140, 100), (5, 0)))

    def test_his_move_with_no_injection_counts(self):
        self.assertTrue(ws.cursor_moved_by_other((100, 100), (110, 100), (0, 0)))

    def test_one_pixel_of_jitter_is_ignored(self):
        self.assertFalse(ws.cursor_moved_by_other((100, 100), (101, 100), (0, 0)))

    def test_vertical_move_counts(self):
        self.assertTrue(ws.cursor_moved_by_other((100, 100), (100, 60), (0, 0)))


class TestCursorWatcher(unittest.TestCase):
    def test_unavailable_platform_is_safe(self):
        watcher = ws.CursorWatcher()
        if sys.platform != "win32":
            self.assertFalse(watcher.available)
        self.assertFalse(watcher.poll())
        watcher.note_injected(4, -3)
        self.assertFalse(watcher.poll())
        watcher.stop()


class FakeCv2:
    CAP_DSHOW = 700
    CAP_MSMF = 1400


class TestCameraBackends(unittest.TestCase):
    def names(self, module, backend):
        return [name for name, _ in ws.camera_backend_candidates(module, backend)]

    def test_dshow_then_msmf_then_default(self):
        self.assertEqual(self.names(FakeCv2, "dshow"), ["dshow", "msmf", "default"])

    def test_any_means_default_only(self):
        self.assertEqual(self.names(FakeCv2, "any"), ["default"])

    def test_missing_constants_are_skipped(self):
        class Bare:
            pass
        self.assertEqual(self.names(Bare, "dshow"), ["default"])


class TestQuitEvent(unittest.TestCase):
    def test_quit_wakes_a_waiter(self):
        flags = ws.Flags()
        threading.Timer(0.05, flags.request_quit).start()
        start = time.monotonic()
        flags.quit_event.wait(2.0)
        self.assertLess(time.monotonic() - start, 1.0)
        self.assertTrue(flags.quit_requested)


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------

class TestHolderShutdown(unittest.TestCase):
    def test_a_closed_holder_hands_out_nothing(self):
        holder = ws.LandmarkerHolder("unused.task", 1)
        holder._landmarker = object()
        holder.close()
        self.assertIsNone(holder.ensure())

    def test_the_inference_loop_stops_when_the_model_is_gone(self):
        class DeadHolder:
            def ensure(self):
                return None
            def request(self, n):
                pass
        class Camera:
            latest = ws.LatestFrame()
        stop = threading.Event()
        keys = ws.RecordingKeyBackend()
        seq = ws.KeySequencer(keys); seq.start()
        machine = ws.GestureStateMachine()
        thread = threading.Thread(
            target=ws.inference_loop,
            args=(Camera(), DeadHolder(), machine, seq, ws.CameraLook(),
                  ws.RecordingMouseBackend(), None, ws.SharedState(),
                  ws.Flags(), stop),
            kwargs={"require_focus": False})
        thread.start()
        thread.join(timeout=3.0)
        stop.set(); seq.stop()
        self.assertFalse(thread.is_alive(), "loop should exit when the model is gone")
        self.assertEqual(machine.fire_count, 0)


class TestArguments(unittest.TestCase):
    def test_safe_mode_is_off_by_default(self):
        args = ws.parse_args([])
        self.assertFalse(args.safe)

    def test_safe_mode_can_be_asked_for(self):
        args = ws.parse_args(["--safe"])
        self.assertTrue(args.safe)

    def test_camera_and_flags_still_parse(self):
        args = ws.parse_args(["--camera", "2", "--no-preview", "--debug",
                              "--no-focus-check"])
        self.assertEqual(args.camera, 2)
        self.assertTrue(args.no_preview)
        self.assertTrue(args.debug)
        self.assertTrue(args.no_focus_check)


class TestModuleSurface(unittest.TestCase):
    def test_imports_without_camera_libraries(self):
        self.assertNotIn("cv2", sys.modules)
        self.assertNotIn("mediapipe", sys.modules)

    def test_config_values_are_sane(self):
        self.assertEqual(ws.FRAME_WIDTH, 640)
        self.assertEqual(ws.FRAME_HEIGHT, 480)
        self.assertLess(ws.INFER_WIDTH * ws.INFER_HEIGHT, ws.FRAME_WIDTH * ws.FRAME_HEIGHT)
        self.assertLess(ws.CONFIRM_FRAMES / ws.CAPTURE_FPS, 0.100)
        self.assertGreaterEqual(ws.COOLDOWN_MS, 400)
        self.assertIn(ws.KEY_JUMP, ws.SCANCODES)
        self.assertIn(ws.KEY_SWING, ws.SCANCODES)
        self.assertEqual(ws.HOTKEY_TOGGLE_PREVIEW, "f8")
        self.assertEqual(ws.HOTKEY_TOGGLE_PAUSE, "f9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
