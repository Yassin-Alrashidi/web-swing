"""Tests for webswing.py - run with:  python tests\\test_webswing.py

No camera, no model download and no Windows needed: the hand geometry, the
firing state machine, the key timing and the hotkey wiring are all exercised
directly. The landmark fixtures are real hand poses captured from photographs.
"""

import ctypes
import os
import re
import shutil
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
import stage as staging


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fixture_points(name):
    rec = fx.__dict__[name]
    lms = [type("LM", (), {"x": x, "y": y})() for x, y in rec["landmarks"]]
    return ws.landmarks_to_points(lms, rec["width"], rec["height"])


def classify_fixture(name):
    return ws.classify(fixture_points(name), frame_width=fx.__dict__[name]["width"])


def make_look(**kw):
    """CameraLook that has finished learning, for the tests that are not about it.

    range_est is pinned so a test can talk about "half way out" without depending
    on what the learning phase would have measured.
    """
    kw.setdefault("learn_s", 0)
    kw.setdefault("learn_samples", 1)
    kw.setdefault("range_est", 0.5)
    return ws.CameraLook(**kw)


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
    """The pose is a hold, not a trigger: one swing per engagement."""

    def make(self, **kw):
        kw.setdefault("confirm_frames", 2)
        kw.setdefault("cooldown_ms", 600)
        return ws.GestureStateMachine(**kw)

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

    def test_the_pose_stays_held_for_as_long_as_he_holds_it(self):
        m = self.make()
        m.update(True, 0.0)
        m.update(True, 0.033)
        for i in range(300):                       # ten seconds of holding
            t = 0.066 + i * 0.033
            self.assertFalse(m.update(True, t))
            self.assertTrue(m.held, f"let go at {t:.2f}s while the pose was there")
        self.assertAlmostEqual(m.hold_for(0.066 + 299 * 0.033),
                               0.066 + 299 * 0.033 - 0.033, places=6)

    def test_a_dropped_frame_or_two_does_not_end_the_swing(self):
        m = self.make()
        m.update(True, 0.0)
        m.update(True, 0.033)
        m.update(False, 0.066)
        m.update(False, 0.100)                     # 67 ms under RELEASE_MS
        self.assertTrue(m.held, "a flicker must not cut his swing short")
        self.assertFalse(m.update(True, 0.133))
        self.assertEqual(m.fire_count, 1)

    def test_letting_go_ends_the_hold_and_never_fires(self):
        m = self.make()
        m.update(True, 0.0)
        m.update(True, 0.033)
        fires = 0
        for i in range(10):                        # 330 ms without the pose
            fires += m.update(False, 0.066 + i * 0.033)
        self.assertEqual(fires, 0)
        self.assertFalse(m.held)
        self.assertEqual(m.fire_count, 1)

    def test_coming_back_too_soon_does_not_fire_again(self):
        m = self.make()
        m.update(True, 0.0)
        m.update(True, 0.033)
        now = 0.066
        while now < 0.033 + m.commit_s + 0.1:       # the pair goes out first
            m.update(False, now)
            now += 0.033
        m.update(False, now + 0.2)                  # gone long enough: released
        self.assertFalse(m.held)
        self.assertEqual(m.fire_count, 1)
        fires = sum(m.update(True, now + 0.233 + i * 0.033) for i in range(6))
        self.assertEqual(fires, 0, "the hand came back inside the resume window")
        self.assertTrue(m.held, "and that is the same swing carrying on")
        self.assertEqual(m.resumed, 1)

    def test_a_real_release_then_a_new_pose_is_one_more_swing(self):
        m = self.make()
        m.update(True, 0.0)
        self.assertTrue(m.update(True, 0.033))
        gone = 0.066
        while gone < 0.066 + m.commit_s + 0.1:      # past the pair, then released
            m.update(False, gone)
            gone += 0.033
        self.assertFalse(m.held)
        gone += ws.SWING_RESUME_S + 0.1             # and past the resume window
        fires = sum(m.update(True, gone + i * 0.033) for i in range(12))
        self.assertEqual(fires, 1)
        self.assertEqual(m.fire_count, 2)

    def test_no_fire_inside_the_cooldown(self):
        m = self.make(cooldown_ms=600)
        m.update(True, 0.0)
        self.assertTrue(m.update(True, 0.033))     # cooldown until 0.633
        m.update(False, 0.066)
        m.update(False, 0.400)                     # released, but still cooling
        fires = sum(m.update(True, 0.433 + i * 0.033) for i in range(4))
        self.assertEqual(fires, 0)

    def test_reset_clears_pending_confirm(self):
        m = self.make()
        m.update(True, 0.0)
        m.reset()
        self.assertFalse(m.update(True, 0.033))
        self.assertEqual(m.fire_count, 0)

    def test_reset_with_a_time_makes_him_show_the_pose_again(self):
        m = self.make()
        m.reset(1.0)
        fires = sum(m.update(True, 1.0 + i * 0.033) for i in range(4))
        self.assertEqual(fires, 0)                 # not while it is still in front
        fires = sum(m.update(True, 1.3 + i * 0.033) for i in range(4))
        self.assertEqual(fires, 1)

    def test_one_frame_gap_breaks_confirmation(self):
        m = self.make()
        self.assertFalse(m.update(True, 0.0))
        self.assertFalse(m.update(False, 0.033))
        self.assertFalse(m.update(True, 0.066))
        self.assertTrue(m.update(True, 0.100))


# ---------------------------------------------------------------------------
# key sequence: a jump tap, then Shift held for as long as he holds the pose
# ---------------------------------------------------------------------------

class KeyLog(ws.KeyBackend):
    """What the game would see: every press and release, with a real timestamp."""

    def __init__(self):
        self.events = []
        self._down = {}
        self._lock = threading.Lock()

    def press(self, key):
        with self._lock:
            self.events.append((time.monotonic(), key, "down"))
            self._down[key] = self._down.get(key, 0) + 1

    def release(self, key):
        with self._lock:
            self.events.append((time.monotonic(), key, "up"))
            self._down[key] = max(0, self._down.get(key, 0) - 1)

    def release_all(self):
        with self._lock:
            held = [k for k, n in self._down.items() if n]
        for key in held:
            self.release(key)

    def keys_down(self):
        with self._lock:
            return {k for k, n in self._down.items() if n}

    def sequence(self):
        with self._lock:
            return [(k, a) for _t, k, a in self.events]

    def span(self, key, action):
        with self._lock:
            return [t for t, k, a in self.events if k == key and a == action]


class TestKeyRouter(unittest.TestCase):
    """The keys themselves, on a real thread, with real time.

    Three gestures, one owner: this is where they must not fight over a key.
    """

    def make(self, **kw):
        kw.setdefault("tap_ms", 20)
        kw.setdefault("delay_ms", 120)
        backend = KeyLog()
        router = ws.KeyRouter(backend, **kw)
        router.start()
        self.addCleanup(router.stop)
        return backend, router

    def wait_for(self, predicate, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def test_a_closed_fist_holds_space_and_opening_it_lets_go(self):
        backend, router = self.make()
        router.request(fist=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_JUMP}))
        time.sleep(0.3)                              # he keeps the fist closed
        self.assertEqual(backend.keys_down(), {ws.KEY_JUMP},
                         "space came up on its own while the fist was closed")
        router.request(fist=False)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))

    def test_opening_the_hand_lets_go_of_space_before_walk_goes_down(self):
        backend, router = self.make()
        router.request(fist=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_JUMP}))
        router.request(walk=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_WALK}))
        sequence = backend.sequence()
        self.assertLess(sequence.index((ws.KEY_JUMP, "up")),
                        sequence.index((ws.KEY_WALK, "down")),
                        "walk was pressed before jump was let go")

    def test_the_open_hand_holds_walk_and_lets_go_when_it_closes(self):
        backend, router = self.make()
        router.request(walk=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_WALK}))
        time.sleep(0.3)
        self.assertEqual(backend.keys_down(), {ws.KEY_WALK})
        router.request(walk=False)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))

    def test_the_pose_taps_space_then_holds_the_swing(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        self.assertEqual(backend.sequence(),
                         [(ws.KEY_JUMP, "down"), (ws.KEY_JUMP, "up"),
                          (ws.KEY_SWING, "down")])
        self.assertLess(backend.span(ws.KEY_JUMP, "up")[0],
                        backend.span(ws.KEY_SWING, "down")[0])

    def test_the_two_keys_are_never_down_together(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            self.assertFalse({ws.KEY_JUMP, ws.KEY_SWING} <= backend.keys_down())
            time.sleep(0.002)
        router.request(swing=False)

    def test_the_swing_key_stays_down_for_as_long_as_he_holds_the_pose(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        for _ in range(100):                         # he is still holding the pose
            router.request(swing=True)
            time.sleep(0.01)
        self.assertEqual(backend.keys_down(), {ws.KEY_SWING},
                         "shift came up on its own while the pose was held")
        self.assertNotIn((ws.KEY_SWING, "up"), backend.sequence())

    def test_letting_go_of_the_pose_lets_go_of_the_swing(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        router.request(swing=False)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 1)

    def test_letting_go_during_the_gap_still_sends_the_web(self):
        """He reported a jump with no swing. The jump is tapped first, so a hand
        that relaxes inside the gap used to cancel the web and leave the jump on
        its own. The pair is committed now: the web always follows."""
        backend, router = self.make(tap_ms=10, delay_ms=400)
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: (ws.KEY_JUMP, "up") in backend.sequence()))
        router.request(swing=False)                 # his hand relaxed in the gap
        time.sleep(0.8)
        sequence = backend.sequence()
        self.assertIn((ws.KEY_SWING, "down"), sequence,
                      "the jump went out alone: the web has to follow it")
        self.assertEqual(backend.keys_down(), set(), "and it has to come back up")
        self.assertLess(sequence.index((ws.KEY_JUMP, "down")),
                        sequence.index((ws.KEY_SWING, "down")))

    def test_a_fist_cancels_a_swing_and_takes_the_jump_key(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        router.request(fist=True)                    # he closed his hand
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_JUMP}))
        sequence = backend.sequence()
        swing_up = sequence.index((ws.KEY_SWING, "up"))
        self.assertIn((ws.KEY_JUMP, "down"), sequence[swing_up + 1:],
                      "the jump key never went down after the swing key came up")

    def test_a_fist_never_gets_the_swing_key(self):
        backend, router = self.make()
        for _ in range(20):
            router.request(fist=True, swing=True, fire=True)
            time.sleep(0.01)
        self.assertNotIn(ws.KEY_SWING, [k for k, _ in backend.sequence()])
        self.assertEqual(backend.keys_down(), {ws.KEY_JUMP})

    def test_walk_is_off_while_the_swing_is_held(self):
        backend, router = self.make()
        router.request(swing=True, fire=True, walk=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        time.sleep(0.2)
        self.assertNotIn((ws.KEY_WALK, "down"), backend.sequence())

    def test_custom_keys(self):
        backend, router = self.make(jump_key="space", swing_key="ctrl", walk_key="w")
        router.request(fist=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {"space"}))
        router.request(swing=True, fire=True, fist=False)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {"ctrl"}))

    def test_the_safety_cap_lets_go_by_itself(self):
        backend, router = self.make(max_hold_ms=150)
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set(), timeout=2.0))

    def test_stop_releases_everything(self):
        backend, router = self.make()
        router.request(fist=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_JUMP}))
        router.stop()
        self.assertEqual(backend.keys_down(), set())


# ---------------------------------------------------------------------------
# the control decision the frame loop actually runs
# ---------------------------------------------------------------------------

class TestControls(unittest.TestCase):
    """Drive the real frame decision with a real key router on a real thread.

    This is the behaviour he described, not the arguments: a fist holds the jump
    key, an open hand walks, the pose taps once and holds the swing, and nothing
    is left down when the pose, the focus or the tool goes away.
    """

    STEP = 0.033

    def make(self, **kw):
        kw.setdefault("tap_ms", 20)
        kw.setdefault("delay_ms", 120)
        backend = KeyLog()
        router = ws.KeyRouter(backend, **kw)
        router.start()
        self.addCleanup(router.stop)
        machine = ws.GestureStateMachine()
        return backend, router, machine

    def drive(self, router, machine, seconds, pose=False, fist=False, walk=False,
              focused=True):
        fired = 0
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if ws.route_gestures(machine, router, pose=pose, fist=fist, walk=walk,
                                 focused=focused, now=time.monotonic()):
                fired += 1
            time.sleep(self.STEP)
        return fired

    def wait_for(self, predicate, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def test_one_gesture_is_one_jump_and_one_held_swing(self):
        backend, router, machine = self.make()
        fired = self.drive(router, machine, 1.5, pose=True)
        self.assertEqual(fired, 1)
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 1)
        self.assertEqual(backend.sequence().count((ws.KEY_SWING, "down")), 1)
        self.assertEqual(backend.keys_down(), {ws.KEY_SWING})
        self.assertEqual(machine.fire_count, 1)

    def test_letting_go_lands_the_swing_and_nothing_fires(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.6, pose=True)
        self.assertEqual(backend.keys_down(), {ws.KEY_SWING})
        fired = self.drive(router, machine, 0.6)
        self.assertEqual(fired, 0)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 1)

    def test_a_flicker_does_not_cut_the_swing_and_does_not_repeat_it(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.5, pose=True)
        self.drive(router, machine, 0.066)               # two dropped frames
        self.assertEqual(backend.keys_down(), {ws.KEY_SWING},
                         "a dropped frame cut the swing")
        fired = self.drive(router, machine, 0.6, pose=True)
        self.assertEqual(fired, 0, "the pose re-fired by itself")
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 1)

    def test_losing_the_game_window_releases_the_swing(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.5, pose=True)
        self.assertEqual(backend.keys_down(), {ws.KEY_SWING})
        fired = self.drive(router, machine, 0.3, pose=True, focused=False)
        self.assertEqual(fired, 0)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()),
                        "shift stayed down while he was in another window")

    def test_losing_the_game_window_releases_a_closed_fist(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.3, fist=True)
        self.assertEqual(backend.keys_down(), {ws.KEY_JUMP})
        self.drive(router, machine, 0.2, fist=True, focused=False)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()),
                        "space stayed down while he was in another window")

    def test_two_separate_gestures_are_two_swings(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.5, pose=True)
        # the pose has to be gone longer than the resume window, or it is the same
        # swing carrying on and it must not jump a second time
        self.drive(router, machine, ws.SWING_RESUME_S + 0.2)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))
        self.drive(router, machine, 0.5, pose=True)
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 2)
        self.assertEqual(backend.sequence().count((ws.KEY_SWING, "down")), 2)
        self.assertEqual(backend.sequence()[:6],
                         [(ws.KEY_JUMP, "down"), (ws.KEY_JUMP, "up"),
                          (ws.KEY_SWING, "down"), (ws.KEY_SWING, "up"),
                          (ws.KEY_JUMP, "down"), (ws.KEY_JUMP, "up")])

    def test_walking_holds_walk_for_as_long_as_the_hand_is_open(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 1.0, walk=True)
        self.assertEqual(backend.keys_down(), {ws.KEY_WALK})
        self.drive(router, machine, 0.3)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))

    def test_a_fist_does_not_start_a_swing(self):
        backend, router, machine = self.make()
        fired = self.drive(router, machine, 0.8, fist=True, pose=True)
        self.assertEqual(fired, 0)
        self.assertNotIn(ws.KEY_SWING, [k for k, _ in backend.sequence()])

    def test_walking_then_closing_the_fist_jumps_and_stops_walking(self):
        backend, router, machine = self.make()
        self.drive(router, machine, 0.5, walk=True)
        self.assertEqual(backend.keys_down(), {ws.KEY_WALK})
        self.drive(router, machine, 0.4, fist=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_JUMP}))
        sequence = backend.sequence()
        self.assertLess(sequence.index((ws.KEY_WALK, "up")),
                        sequence.index((ws.KEY_JUMP, "down")))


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
            on_toggle_look=lambda: calls.append("look"),
            on_toggle_sound=lambda: calls.append("sound"))
        return backend, listener, calls

    def test_binds_the_five_keys(self):
        backend, listener, _ = self.make()
        self.assertTrue(listener.start())
        self.assertEqual([k for k, _ in backend.added],
                         ["f6", "f7", "f8", "f9", "f10"])
        self.assertTrue(backend.started)

    def test_each_key_calls_its_own_action(self):
        backend, listener, calls = self.make()
        listener.start()
        for _, callback in backend.added:
            callback()
        self.assertEqual(calls, ["sound", "look", "preview", "pause", "quit"])

    def test_stop_releases_everything(self):
        backend, listener, _ = self.make()
        listener.start()
        listener.stop()
        self.assertEqual(len(backend.removed), 5)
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

    def test_the_sound_key_is_optional(self):
        backend = FakeHotkeyBackend()
        listener = ws.HotkeyListener(backend, lambda: None, lambda: None, lambda: None)
        self.assertTrue(listener.start())
        backend.added[0][1]()      # f6 with no callback must not raise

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
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.HELD,
                                  0.5, time.monotonic(), True, False)
        self.assertEqual(label, "FIRE")

    def test_held_swing_says_let_go(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.HELD,
                                  0.0, -1e9, True, False, 2.5)
        self.assertIn("SWING HELD", label)
        self.assertIn("LET GO", label)
        self.assertFalse(any(ch.isdigit() for ch in label), label)

    def test_cooldown(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                  0.4, -1e9, True, False)
        self.assertIn("COOLDOWN", label)

    def test_ready(self):
        label, _ = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                  0.0, -1e9, True, False)
        self.assertIn("READY", label)


# ---------------------------------------------------------------------------
# two hands: roles
# ---------------------------------------------------------------------------

def make_hand(label="", is_web=False, palm=(0.5, 0.5), shape=None):
    verdict = ws.HandVerdict(hand_present=True, is_web_shooter=is_web)
    if shape is None:
        shape = ws.SHAPE_POSE if is_web else ws.SHAPE_OTHER
    return ws.Hand(np.zeros((21, 2)), label, verdict, palm, shape)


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
    """A hand that is making a gesture owns the keys; the other one looks."""

    def test_the_pose_hand_is_the_gesture_hand_and_the_other_looks(self):
        his_right = make_hand("Left", is_web=True)          # swapped label
        his_left = make_hand("Right", is_web=False)
        gesture, look = ws.assign_roles([his_left, his_right])
        self.assertIs(gesture, his_right)
        self.assertIs(look, his_left)

    def test_a_closed_fist_is_a_gesture_and_never_looks(self):
        fist = make_hand("Left", shape=ws.SHAPE_FIST)
        other = make_hand("Right")
        gesture, look = ws.assign_roles([other, fist])
        self.assertIs(gesture, fist)
        self.assertIs(look, other)

    def test_an_open_hand_pushed_forward_is_the_gesture_hand(self):
        walking = make_hand("Left", shape=ws.SHAPE_WALK)
        other = make_hand("Right")
        gesture, look = ws.assign_roles([other, walking])
        self.assertIs(gesture, walking)
        self.assertIs(look, other)

    def test_the_pose_beats_a_fist_and_a_fist_beats_walking(self):
        pose = make_hand("Left", shape=ws.SHAPE_POSE)
        fist = make_hand("Right", shape=ws.SHAPE_FIST)
        self.assertIs(ws.assign_roles([fist, pose])[0], pose)
        walk = make_hand("Right", shape=ws.SHAPE_WALK)
        self.assertIs(ws.assign_roles([walk, fist])[0], fist)

    def test_a_gesture_hand_never_drives_the_camera(self):
        pose = make_hand("Left", shape=ws.SHAPE_POSE)
        gesture, look = ws.assign_roles([pose])
        self.assertIs(gesture, pose)
        self.assertIsNone(look)

    def test_one_hand_not_doing_a_gesture_drives_the_camera(self):
        hand = make_hand("Right")                    # swapped: his left hand
        gesture, look = ws.assign_roles([hand])
        self.assertIsNone(gesture)
        self.assertIs(look, hand)

    def test_a_single_hand_can_do_both_in_turn(self):
        """One hand: the pose swings it, anything else turns the camera with it."""
        hand = make_hand("Left", shape=ws.SHAPE_POSE)
        self.assertIs(ws.assign_roles([hand])[0], hand)
        hand.shape = ws.SHAPE_OTHER
        gesture, look = ws.assign_roles([hand])
        self.assertIsNone(gesture)
        self.assertIs(look, hand)

    def test_no_look_when_the_camera_look_is_off(self):
        hand = make_hand("Right")
        _gesture, look = ws.assign_roles([hand], look_wanted=False)
        self.assertIsNone(look)

    def test_no_hands(self):
        self.assertEqual(ws.assign_roles([]), (None, None))


class TestLookHandAlone(unittest.TestCase):
    """His left hand on its own must still turn the camera."""

    def test_one_hand_not_doing_the_pose_drives_the_camera(self):
        hand = make_hand(label="Left")
        gesture, look = ws.assign_roles([hand], look_wanted=True)
        self.assertIsNone(gesture)
        self.assertIs(look, hand)

    def test_one_hand_doing_the_pose_still_swings(self):
        hand = make_hand(label="Right", is_web=True)
        gesture, look = ws.assign_roles([hand], look_wanted=True)
        self.assertIs(gesture, hand)
        self.assertIsNone(look, "the gesture hand must never drive the camera")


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
        look = make_look(**kw)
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
        look = make_look()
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

    def test_the_view_comes_back_where_the_hand_is_without_a_jump(self):
        look = self.make(smoothing=1.0, yield_s=0.5)
        look.update((0.5, 0.5), 0.0)          # neutral
        look.suspend(0.033)
        for i in range(15):                    # he uses the mouse, hand held out
            look.update((0.60, 0.5), 0.033 + 0.033 * i)
        delta = look.update((0.60, 0.5), 0.60)
        self.assertIsNotNone(delta, "the view must pick up where his hand is")
        self.assertLessEqual(abs(delta[0]), look.max_step, "that would be a jump")
        self.assertLess(delta[0], 0)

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


class TestLookLearning(unittest.TestCase):
    """It watches how he moves and takes its numbers from that. He tunes nothing."""

    def test_the_centre_is_the_middle_of_where_he_keeps_his_hand(self):
        look = ws.CameraLook(learn_s=1.0, learn_samples=5)
        look.enable(0.0)
        for i in range(40):                      # hand wandering either side of 0.45
            look.update((0.45 + 0.04 * ((i % 5) - 2), 0.50), i * 0.033)
        self.assertFalse(look.learning)
        self.assertAlmostEqual(float(look.neutral[0]), 0.45, delta=0.02)
        self.assertAlmostEqual(float(look.neutral[1]), 0.50, delta=0.02)

    def test_the_range_comes_from_how_far_he_actually_moves(self):
        small = ws.CameraLook(learn_s=0.6, learn_samples=5)
        big = ws.CameraLook(learn_s=0.6, learn_samples=5)
        small.enable(0.0)
        big.enable(0.0)
        for i in range(40):
            small.update((0.5 + 0.02 * (i % 3), 0.5), i * 0.033)
            big.update((0.5 + 0.18 * (i % 3), 0.5), i * 0.033)
        self.assertLess(small.range_est, big.range_est)
        self.assertGreaterEqual(small.range_est, ws.LOOK_RANGE_MIN)
        self.assertLessEqual(big.range_est, ws.LOOK_RANGE_MAX)

    def test_the_still_circle_covers_his_shake(self):
        shaky = ws.CameraLook(learn_s=0.6, learn_samples=5)
        steady = ws.CameraLook(learn_s=0.6, learn_samples=5)
        shaky.enable(0.0)
        steady.enable(0.0)
        rng = __import__("random").Random(7)
        for i in range(40):
            shaky.update((0.5 + rng.uniform(-0.02, 0.02), 0.5), i * 0.033)
            steady.update((0.5, 0.5), i * 0.033)
        self.assertGreater(shaky.dead_zone_eff, steady.dead_zone_eff)
        self.assertGreaterEqual(shaky.dead_zone_eff, ws.LOOK_DEAD_MIN)

    def test_nothing_moves_while_it_is_watching_him(self):
        look = ws.CameraLook(learn_s=1.0, learn_samples=5, smoothing=1.0)
        look.enable(0.0)
        for i in range(20):                      # 660 ms: still watching
            self.assertTrue(look.learning)
            self.assertIsNone(look.update((0.2 + 0.02 * i, 0.5), i * 0.033))
        self.assertEqual(look.moves_sent, 0)

    def test_it_goes_live_even_if_he_never_holds_still(self):
        look = ws.CameraLook(learn_s=0.5, learn_samples=5, smoothing=1.0)
        look.enable(0.0)
        moved = None
        for i in range(40):
            moved = look.update((0.10 + 0.01 * i, 0.50), i * 0.033) or moved
        self.assertFalse(look.learning, "watching him must not go on forever")
        self.assertIsNotNone(look.neutral)
        self.assertIsNotNone(moved, "once it has watched him the view must move")

    def test_f7_learns_him_again(self):
        look = make_look()
        look.enable(0.0)
        for i in range(10):
            look.update((0.30, 0.50), i * 0.033)
        self.assertAlmostEqual(float(look.neutral[0]), 0.30, delta=0.01)
        look.relearn(0.40)
        for i in range(10):
            look.update((0.70, 0.50), 0.40 + i * 0.033)
        self.assertAlmostEqual(float(look.neutral[0]), 0.70, delta=0.01)

    def test_coming_back_after_a_long_absence_learns_the_new_spot(self):
        look = make_look(recenter_after=0.5)
        look.enable(0.0)
        for i in range(10):
            look.update((0.30, 0.50), i * 0.033)
        look.update(None, 0.40)
        look.update(None, 1.20)
        look.update((0.70, 0.50), 1.30)          # came back somewhere else
        self.assertIsNone(look.neutral)
        for i in range(10):
            look.update((0.70, 0.50), 1.35 + i * 0.033)
        self.assertAlmostEqual(float(look.neutral[0]), 0.70, delta=0.01)

    def test_a_dropped_detection_frame_does_not_stop_the_turn(self):
        look = make_look(smoothing=1.0, hold_last_s=0.25)
        look.enable(0.0)
        look.update((0.5, 0.5), 0.0)
        first = look.update((0.9, 0.5), 0.033)
        self.assertIsNotNone(first)
        look.update(None, 0.066)                 # the model lost the hand
        still_turning = look.step(0.100)
        self.assertIsNotNone(still_turning, "one dropped frame is not a stop")
        look.update(None, 0.400)                 # really gone now
        self.assertIsNone(look.step(0.500))

    def test_the_hud_says_it_is_learning_without_numbers(self):
        text, _colour = ws.look_label(True, False, True, True)
        self.assertIn("LEARNING", text)
        self.assertFalse(any(ch.isdigit() for ch in text))
        self.assertIn("ON", ws.look_label(True, False, True, False)[0])


class TestLookLabel(unittest.TestCase):
    def test_states(self):
        self.assertIn("OFF", ws.look_label(False, False, True)[0])
        self.assertIn("MOUSE", ws.look_label(True, True, True)[0])
        self.assertIn("NO OTHER HAND", ws.look_label(True, False, False)[0])
        self.assertIn("ON", ws.look_label(True, False, True)[0])

    def test_no_numbers_on_screen(self):
        for label in (ws.look_label(False, False, True),
                      ws.look_label(True, True, True),
                      ws.look_label(True, False, False),
                      ws.look_label(True, False, True),
                      ws.look_label(True, False, True, True)):
            text = re.sub(r"F\d+", "", label[0])      # a key name is not a number
            self.assertFalse(any(ch.isdigit() for ch in text), label[0])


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
        router = ws.KeyRouter(backend, tap_ms=20, delay_ms=200)
        router.start()
        router.request(swing=True, fire=True)
        time.sleep(0.35)                      # shift is down by now (down at 220 ms)
        self.assertIn(ws.KEY_SWING, backend.held)
        router.stop()
        self.assertEqual(backend.held, set())
        self.assertEqual(backend.events[-1], (ws.KEY_SWING, "up"))

    def test_nothing_is_pressed_if_stopped_before_the_swing(self):
        backend = TrackingKeyBackend()
        router = ws.KeyRouter(backend, tap_ms=20, delay_ms=400)
        router.start()
        router.request(swing=True, fire=True)
        time.sleep(0.10)                      # still inside the jump-to-swing gap
        router.stop()
        self.assertEqual(backend.held, set())
        self.assertNotIn(ws.KEY_SWING, [k for k, _ in backend.events])


# ---------------------------------------------------------------------------
# enabling the camera look must never jump
# ---------------------------------------------------------------------------

class TestLookEnabling(unittest.TestCase):
    def test_hand_far_off_centre_at_enable_time_sends_nothing(self):
        look = make_look()
        look.enable(0.0)
        self.assertIsNone(look.update((0.95, 0.05), 0.033))
        self.assertIsNone(look.update((0.95, 0.05), 0.066))
        self.assertEqual(look.moves_sent, 0)

    def test_neutral_can_be_given_at_enable_time(self):
        look = make_look()
        look.enable(0.0, palm=(0.9, 0.1))
        self.assertIsNone(look.update((0.9, 0.1), 0.033))
        self.assertEqual(look.moves_sent, 0)

    def test_movement_after_enabling_still_works(self):
        look = make_look(smoothing=1.0)
        look.enable(0.0)
        look.update((0.95, 0.05), 0.033)
        out = None
        for i in range(10):
            out = look.update((0.55, 0.05), 0.066 + 0.033 * i) or out
        self.assertIsNotNone(out)


# ---------------------------------------------------------------------------
# the mouse hook stays trivial
# ---------------------------------------------------------------------------

class FakePoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class FakePointer:
    """Stands in for user32: a cursor position we can move, and screen metrics."""

    def __init__(self, x=100, y=100, width=1920, height=1080):
        self.point = (x, y)
        self.screen = (width, height)

    def GetCursorPos(self, ref):
        ref._obj.x, ref._obj.y = self.point
        return 1

    def GetSystemMetrics(self, index):
        return self.screen[0] if index == 0 else self.screen[1]


def make_watcher(pointer):
    watcher = ws.CursorWatcher()
    watcher.available = True
    watcher._user32 = pointer
    watcher._point_type = FakePoint
    return watcher


class TestCursorWatcher(unittest.TestCase):
    """Our own injected motion must never be mistaken for his."""

    def test_the_first_poll_never_blames_him(self):
        pointer = FakePointer(100, 100)
        watcher = make_watcher(pointer)
        self.assertFalse(watcher.poll())
        self.assertFalse(watcher.poll())

    def test_our_own_move_is_not_his(self):
        pointer = FakePointer(100, 100)
        watcher = make_watcher(pointer)
        watcher.poll()
        pointer.point = (110, 100)          # the injection landed
        watcher.note_injected(10, 0)
        self.assertFalse(watcher.poll())

    def test_his_move_on_top_of_ours_is_his(self):
        pointer = FakePointer(100, 100)
        watcher = make_watcher(pointer)
        watcher.poll()
        watcher.note_injected(10, 0)
        pointer.point = (140, 100)          # 10 ours + 30 his
        self.assertTrue(watcher.poll())

    def test_a_small_jitter_is_not_him(self):
        pointer = FakePointer(100, 100)
        watcher = make_watcher(pointer)
        watcher.poll()
        pointer.point = (101, 100)
        self.assertFalse(watcher.poll())

    def test_running_into_the_screen_edge_is_not_him(self):
        pointer = FakePointer(1915, 100)
        watcher = make_watcher(pointer)
        watcher.poll()
        watcher.note_injected(40, 0)        # clamped at the edge: the pointer stays
        self.assertFalse(watcher.poll())

    def test_a_game_that_pins_the_cursor_is_not_him(self):
        pointer = FakePointer(960, 540)
        watcher = make_watcher(pointer)
        watcher.poll()
        for _ in range(5):
            watcher.note_injected(-6, 2)        # the game recentres every frame
            self.assertFalse(watcher.poll())

    def test_unavailable_platform_is_safe(self):
        watcher = ws.CursorWatcher()
        if sys.platform != "win32":
            self.assertFalse(watcher.available)
        self.assertFalse(watcher.poll())
        watcher.note_injected(4, -3)
        self.assertFalse(watcher.poll())
        watcher.stop()


class TestLookPilot(unittest.TestCase):
    """The look runs on its own thread, so a slow model cannot make it stutter."""

    def make(self, mode="stick", hz=90, **kw):
        look = make_look(mode=mode, **kw)
        mouse = ws.RecordingMouseBackend()
        pilot = ws.LookPilot(look, mouse, None, hz=hz)
        return look, mouse, pilot

    def test_the_view_keeps_turning_while_the_hand_is_off_centre(self):
        look, mouse, pilot = self.make()
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)       # neutral
        look.set_palm((0.85, 0.5), 0.033)    # hand held out to the side
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.35)
        self.assertGreaterEqual(len(mouse.moves), 10,
                                "the view stopped turning while the hand was held out")
        self.assertTrue(all(dx < 0 for dx, _dy in mouse.moves))

    def test_it_keeps_turning_between_model_frames(self):
        """One model frame every 100 ms must not mean one mouse move every 100 ms."""
        look, mouse, pilot = self.make(hz=90)
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)
        look.set_palm((0.85, 0.5), 0.05)     # and then no new model frame at all
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.30)
        self.assertGreaterEqual(len(mouse.moves), 10,
                                "the look only moved when the model did")

    def test_a_still_hand_in_the_middle_does_not_move_anything(self):
        look, mouse, pilot = self.make()
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)
        look.set_palm((0.52, 0.5), 0.033)    # inside the dead zone
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.2)
        self.assertEqual(mouse.moves, [])

    def test_direct_mode_is_mouse_like(self):
        look, mouse, pilot = self.make(mode="direct", gain=1000.0)
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.05)
        look.set_palm((0.6, 0.5), 0.1)       # a tenth of the frame to his left
        time.sleep(0.35)
        total = sum(dx for dx, _dy in mouse.moves)
        self.assertLess(total, -40, f"expected a big left turn, got {total}")
        self.assertGreater(total, -200, "direct mode must not keep turning")
        moved = len(mouse.moves)
        time.sleep(0.2)
        self.assertEqual(len(mouse.moves), moved, "it kept moving with a still hand")

    def test_nothing_moves_while_suspended(self):
        look, mouse, pilot = self.make()
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)
        look.set_palm((0.9, 0.5), 0.033)
        look.suspend(time.monotonic())
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.2)
        self.assertEqual(mouse.moves, [])

    def test_a_mouse_error_turns_the_look_off_and_says_so(self):
        class Broken:
            def move(self, dx, dy):
                raise OSError("SendInput failed")
        look = make_look()
        seen = []
        pilot = ws.LookPilot(look, Broken(), None, on_error=seen.append)
        look.enable(0.0)
        look.set_palm((0.5, 0.5), 0.0)
        look.set_palm((0.9, 0.5), 0.033)
        pilot.start()
        self.addCleanup(pilot.stop)
        time.sleep(0.2)
        self.assertTrue(seen)
        self.assertFalse(look.enabled)


class TestPerfLines(unittest.TestCase):
    def test_it_reports_where_the_time_went(self):
        shared = ws.SharedState()
        for i in range(20):
            ws.note_frame_time(shared, 10.0, 1.0, 20.0 + i, 32.0)
        lines = ws.perf_lines(shared.perf, shared.slow_frames)
        self.assertEqual(len(lines), 2)
        self.assertIn("fps", lines[0])
        self.assertIn("model", lines[1])
        self.assertEqual(shared.slow_frames, 0)

    def test_a_slow_frame_is_counted(self):
        shared = ws.SharedState()
        ws.note_frame_time(shared, 10.0, 1.0, 300.0, 320.0)
        self.assertEqual(shared.slow_frames, 1)

    def test_percentiles(self):
        self.assertAlmostEqual(ws.percentile([1, 2, 3, 4, 5], 0.5), 3.0)
        self.assertAlmostEqual(ws.percentile([1, 2, 3, 4, 5], 1.0), 5.0)
        self.assertAlmostEqual(ws.percentile([], 0.5), 0.0)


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
        router = ws.KeyRouter(keys); router.start()
        machine = ws.GestureStateMachine()
        thread = threading.Thread(
            target=ws.inference_loop,
            args=(Camera(), DeadHolder(), machine, router, make_look(),
                  ws.SharedState(), ws.Flags(), stop),
            kwargs={"require_focus": False})
        thread.start()
        thread.join(timeout=3.0)
        stop.set(); router.stop()
        self.assertFalse(thread.is_alive(), "loop should exit when the model is gone")
        self.assertEqual(machine.fire_count, 0)


class TestAdaptsToTheFrameRate(unittest.TestCase):
    """Nothing he has to raise: the tool notices a slow camera and compensates."""

    def test_the_pose_window_is_a_number_of_frames(self):
        fast = ws.GestureStateMachine()
        slow = ws.GestureStateMachine()
        fast.adapt_to_frame_interval(1 / 30.0)
        slow.adapt_to_frame_interval(1 / 12.0)
        self.assertLess(fast.release_s, slow.release_s,
                        "a slow camera must widen the window, not make it twitchy")
        self.assertAlmostEqual(fast.release_s, ws.RELEASE_FRAMES / 30.0, places=6)
        self.assertAlmostEqual(slow.release_s, ws.RELEASE_FRAMES / 12.0, places=6)
        self.assertGreaterEqual(slow.rearm_s, slow.release_s)

    def test_a_held_pose_survives_one_dropped_detection_frame_at_any_rate(self):
        for fps in (30.0, 12.0, 8.0):
            machine = ws.GestureStateMachine()
            machine.adapt_to_frame_interval(1 / fps)
            now = 0.0
            for _ in range(4):
                machine.update(True, now)
                now += 1 / fps
            self.assertTrue(machine.held)
            machine.update(False, now)               # one frame lost
            now += 1 / fps
            self.assertTrue(machine.held, f"dropped at {fps} fps")
            for _ in range(int(fps)):
                machine.update(False, now)
                now += 1 / fps
            self.assertFalse(machine.held, f"never let go at {fps} fps")

    def test_the_camera_can_change_its_own_rate(self):
        class Capture:
            def set(self, *a):
                return True
            def release(self):
                pass
        camera = ws.Camera.__new__(ws.Camera)
        camera.latest = ws.LatestFrame()
        camera.fps = 0.0
        camera.fps_cap = 30.0
        camera.frame_interval = 1 / 30.0
        camera.set_fps(60)
        self.assertEqual(camera.fps_cap, 60.0)
        self.assertAlmostEqual(camera.frame_interval, 1 / 60.0)
        camera.set_fps(1000)
        self.assertEqual(camera.fps_cap, 120.0)

    def run_loop(self, model_ms, fps_cap):
        frames = ws.LatestFrame()
        frame = np.zeros((ws.FRAME_HEIGHT, ws.FRAME_WIDTH, 3), dtype=np.uint8)

        class Result:
            hand_landmarks = []
            handedness = []

        class Holder:
            def ensure(self):
                return self
            def detect_for_video(self, image, ts):
                time.sleep(model_ms / 1000.0)
                return Result()
            def request(self, n):
                pass

        class Camera:
            latest = frames
            fps_cap = 30.0
            changes = []

            def set_fps(self, value):
                self.fps_cap = value
                self.changes.append(value)

        camera = Camera()
        camera.fps_cap = fps_cap
        stop = threading.Event()
        keys = ws.RecordingKeyBackend()
        router = ws.KeyRouter(keys)
        router.start()
        flags = ws.Flags(preview_visible=False)
        flags.set_look(False)
        thread = threading.Thread(
            target=ws.inference_loop,
            args=(camera, Holder(), ws.GestureStateMachine(), router, make_look(),
                  ws.SharedState(), flags, stop),
            kwargs={"require_focus": False})
        with mock.patch.object(ws, "TUNE_EVERY_S", 0.08):
            thread.start()
            end_at = time.monotonic() + 0.6
            while time.monotonic() < end_at:
                frames.put(frame, time.monotonic())
                time.sleep(0.01)
            stop.set()
            frames.close()
            thread.join(timeout=3.0)
            router.stop()
        return camera

    def test_a_quick_model_earns_a_faster_camera(self):
        camera = self.run_loop(model_ms=1.0, fps_cap=30.0)
        self.assertEqual(camera.fps_cap, 60.0, camera.changes)

    def test_a_slow_model_gets_the_camera_back_to_30(self):
        camera = self.run_loop(model_ms=45.0, fps_cap=60.0)
        self.assertEqual(camera.fps_cap, 30.0, camera.changes)


class TestFocusStopsTheLook(unittest.TestCase):
    """A hand left up while the game is not in front must stop turning the view."""

    def test_the_stale_hand_is_dropped_when_the_game_goes_away(self):
        rec = fx.OPEN_PALM

        class LM:
            def __init__(self, x, y):
                self.x, self.y = x, y

        class Cat:
            category_name = "Right"          # mirrored frame: this is his left hand

        landmarks = [LM(x, y) for x, y in rec["landmarks"]]

        class Result:
            hand_landmarks = [landmarks]
            handedness = [[Cat()]]

        class Holder:
            def ensure(self):
                return self
            def detect_for_video(self, image, ts):
                return Result()
            def request(self, n):
                pass

        frames = ws.LatestFrame()
        frame = np.zeros((ws.FRAME_HEIGHT, ws.FRAME_WIDTH, 3), dtype=np.uint8)

        class Camera:
            latest = frames

        stop = threading.Event()
        keys = ws.RecordingKeyBackend()
        router = ws.KeyRouter(keys)
        router.start()
        machine = ws.GestureStateMachine()
        look = make_look()
        shared = ws.SharedState()
        flags = ws.Flags(preview_visible=False)
        flags.set_look(True)

        def feed(seconds):
            end_at = time.monotonic() + seconds
            while time.monotonic() < end_at:
                frames.put(frame, time.monotonic())
                time.sleep(0.015)

        thread = threading.Thread(
            target=ws.inference_loop,
            args=(Camera(), Holder(), machine, router, look, shared, flags, stop),
            kwargs={"require_focus": True})
        thread.start()
        try:
            with mock.patch.object(ws, "game_is_focused", return_value=True):
                feed(0.3)
            self.assertIsNotNone(look.palm, "the hand should be driving the look")
            with mock.patch.object(ws, "game_is_focused", return_value=False):
                feed(0.6)
            self.assertIsNotNone(look.lost_at, "the hand must be dropped as soon as "
                                               "the game is not in front")
            self.assertIsNone(look.step(time.monotonic()),
                              "a hand left up while he is away must stop turning "
                              "the view")
            self.assertEqual(machine.fire_count, 0)
        finally:
            stop.set()
            frames.close()
            thread.join(timeout=3.0)
            router.stop()
        self.assertFalse(thread.is_alive())


class TestArguments(unittest.TestCase):
    def test_the_camera_look_is_on_from_a_fresh_start(self):
        self.assertTrue(ws.CAMERA_LOOK_ON_START,
                        "he should not have to switch the look on")
        self.assertTrue(ws.parse_args([]).fps > 0)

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

    def test_the_capture_cap_defaults_to_the_config_value(self):
        self.assertEqual(ws.parse_args([]).fps, ws.CAPTURE_FPS)
        self.assertEqual(ws.parse_args(["--fps", "60"]).fps, 60)


# ---------------------------------------------------------------------------
# the fun layer: sound, combo, ring, warnings, summary
# ---------------------------------------------------------------------------

class FakeWinSound:
    """Mimics CPython's winsound, including what it refuses to do."""

    SND_MEMORY = 0x0004
    SND_ASYNC = 0x0001
    SND_FILENAME = 0x00020000

    def __init__(self, explode_times=0, seconds=0.0):
        self.calls = []
        self.explode_times = explode_times
        self.seconds = seconds

    def PlaySound(self, data, flags):
        if (flags & self.SND_MEMORY) and (flags & self.SND_ASYNC):
            # exactly what PC/winsound.c does, before it ever reaches the API
            raise RuntimeError("Cannot play asynchronously from memory")
        if self.explode_times > 0:
            self.explode_times -= 1
            raise RuntimeError("no audio device")
        if self.seconds:
            time.sleep(self.seconds)
        self.calls.append((data, flags))


def wait_for(predicate, timeout=2.0):
    """Give the sound thread a moment to do its work."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class TestThwip(unittest.TestCase):
    def test_it_is_a_real_wav(self):
        data = ws.make_thwip()
        self.assertEqual(data[:4], b"RIFF")
        self.assertEqual(data[8:12], b"WAVE")
        frames = int(ws.SOUND_SAMPLE_RATE * ws.SOUND_MS / 1000.0)
        self.assertEqual(len(data), 44 + frames * 2)

    def test_it_makes_sound_and_does_not_clip(self):
        samples = np.frombuffer(ws.make_thwip() [44:], dtype="<i2")
        peak = int(np.max(np.abs(samples)))
        self.assertGreater(peak, 1000)
        self.assertLessEqual(peak, 32767)

    def test_the_same_every_run(self):
        self.assertEqual(ws.make_thwip(), ws.make_thwip())

    def test_volume_scales_the_samples(self):
        loud = np.frombuffer(ws.make_thwip(volume=1.0)[44:], dtype="<i2")
        quiet = np.frombuffer(ws.make_thwip(volume=0.25)[44:], dtype="<i2")
        self.assertGreater(int(np.max(np.abs(loud))), int(np.max(np.abs(quiet))) * 2)

    def test_the_energy_falls_away(self):
        samples = np.abs(np.frombuffer(ws.make_thwip()[44:], dtype="<i2").astype(float))
        head = samples[: len(samples) // 5].mean()
        tail = samples[-len(samples) // 5:].mean()
        self.assertGreater(head, tail * 2)


class TestSoundPlayer(unittest.TestCase):
    def test_it_actually_plays_through_a_winssound_that_refuses_memory_plus_async(self):
        # the fake raises on SND_MEMORY|SND_ASYNC, exactly like CPython does
        fake = FakeWinSound()
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        self.assertTrue(player.play())
        self.assertTrue(wait_for(lambda: player.plays == 1),
                        "the sound never reached the device")
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(player.failures, 0)

    def test_memory_and_async_are_never_asked_for_together(self):
        fake = FakeWinSound()
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        for _ in range(3):
            player.play()
            wait_for(lambda: player.plays >= 1)
        self.assertTrue(fake.calls)
        for _data, flags in fake.calls:
            self.assertTrue(flags & fake.SND_MEMORY)
            self.assertFalse(flags & fake.SND_ASYNC,
                             "SND_MEMORY|SND_ASYNC raises RuntimeError in CPython")

    def test_the_fire_path_does_not_wait_for_the_sound(self):
        fake = FakeWinSound(seconds=0.2)
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        start = time.monotonic()
        self.assertTrue(player.play())
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 0.05, "play() blocked the swing")
        self.assertTrue(wait_for(lambda: player.plays == 1), "the sound never played")

    def test_one_failed_play_does_not_mute_the_tool(self):
        fake = FakeWinSound(explode_times=1)
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        player.play()
        self.assertTrue(wait_for(lambda: player.failures == 1))
        self.assertTrue(player.available, "a single failure must not disable sound")
        self.assertTrue(player.play())
        self.assertTrue(wait_for(lambda: player.plays == 1), "the next swing was silent")
        self.assertEqual(player.failures, 1)

    def test_muted_means_nothing_is_played(self):
        fake = FakeWinSound()
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        self.assertFalse(player.toggle())
        self.assertFalse(player.play())
        time.sleep(0.05)
        self.assertEqual(fake.calls, [])
        self.assertTrue(player.toggle())
        self.assertTrue(player.play())
        self.assertTrue(wait_for(lambda: player.plays == 1))

    def test_no_winsound_module_is_not_fatal(self):
        player = ws.SoundPlayer(enabled=True, winsound_module=None)
        if sys.platform == "win32":
            self.skipTest("this box has winsound")
        self.assertFalse(player.available)
        self.assertFalse(player.play())

    def test_the_default_is_off(self):
        player = ws.SoundPlayer(winsound_module=FakeWinSound())
        self.assertFalse(player.enabled)
        self.assertFalse(ws.SOUND_ON, "the game has its own audio: muted by default")
        self.assertFalse(player.play())

    def test_f6_turns_a_default_player_on(self):
        fake = FakeWinSound()
        player = ws.SoundPlayer(winsound_module=fake)
        self.assertTrue(player.toggle(), "F6 on a muted player must turn it on")
        self.assertTrue(player.play())
        self.assertTrue(wait_for(lambda: player.plays == 1))
        self.assertFalse(player.toggle(), "F6 again must mute it")
        self.assertEqual(len(fake.calls), 1)

    def test_the_worker_is_a_daemon_and_stops_cleanly(self):
        fake = FakeWinSound()
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        player.play()
        self.assertTrue(wait_for(lambda: player.plays == 1))
        worker = player._worker
        self.assertTrue(worker.daemon, "a non-daemon worker would hold the process open")
        player.stop()
        self.assertTrue(wait_for(lambda: not worker.is_alive(), timeout=1.0))
        self.assertTrue(player._stop.is_set())


class TestFunLayerWiring(unittest.TestCase):
    """What main() builds: the player exists even when it starts muted."""

    def test_a_muted_player_is_still_built_and_reachable(self):
        sound, fun = ws.build_fun_layer(sound_on=False, fun_on=True)
        self.assertIsNotNone(sound, "F6 would have nothing to turn on")
        self.assertIs(fun.sound, sound)
        self.assertFalse(sound.enabled)
        self.assertTrue(sound.toggle())
        self.assertTrue(sound.enabled)

    def test_fun_off_builds_nothing(self):
        sound, fun = ws.build_fun_layer(sound_on=True, fun_on=False)
        self.assertIsNone(sound)
        self.assertIsNone(fun)

    def test_the_default_layer_is_silent_but_present(self):
        sound, fun = ws.build_fun_layer()
        self.assertIsNotNone(sound)
        self.assertFalse(sound.enabled)

    def test_the_status_line_matches_the_state(self):
        class Fake:
            def __init__(self, enabled, available=True, error=None):
                self.enabled, self.available, self.error = enabled, available, error
        self.assertIn("F6", ws.sound_status_line(Fake(False)))
        self.assertIn("off", ws.sound_status_line(Fake(False)))
        self.assertIn("on", ws.sound_status_line(Fake(True)))
        self.assertIn("F6 mutes", ws.sound_status_line(Fake(True)))
        self.assertIn("sound off", ws.sound_status_line(Fake(True, available=False,
                                                           error="no device")))
        self.assertIn("FUN is off", ws.sound_status_line(None))


class TestCombo(unittest.TestCase):
    def test_first_swing_is_one(self):
        self.assertEqual(ws.combo_after(0, -1e9, 10.0), 1)

    def test_a_quick_swing_extends_it(self):
        self.assertEqual(ws.combo_after(1, 10.0, 11.0), 2)

    def test_a_slow_swing_starts_over(self):
        self.assertEqual(ws.combo_after(4, 10.0, 10.0 + ws.COMBO_WINDOW_S + 0.1), 1)

    def test_exactly_at_the_window_still_counts(self):
        self.assertEqual(ws.combo_after(2, 10.0, 10.0 + ws.COMBO_WINDOW_S), 3)

    def test_alpha_is_full_then_fades_then_goes(self):
        self.assertEqual(ws.combo_alpha(0.0, 0.0), 1.0)
        self.assertAlmostEqual(ws.combo_alpha(0.7, 0.0), 1.0 / 3.0, places=3)
        self.assertEqual(ws.combo_alpha(0.9, 0.0), 0.0)
        self.assertEqual(ws.combo_alpha(-1.0, 0.0), 0.0)

    def test_state_counts_and_keeps_the_best(self):
        fake = FakeWinSound()
        player = ws.SoundPlayer(enabled=True, winsound_module=fake)
        fun = ws.FunState(player)
        for now in (10.0, 11.0, 12.0, 20.0):
            fun.on_fire(now)
        self.assertEqual(fun.session_swings, 4)
        self.assertEqual(fun.best_combo, 3)
        self.assertEqual(fun.combo, 1)
        self.assertTrue(wait_for(lambda: player.plays >= 1), "no sound came out")

    def test_tick_expires_a_stale_combo(self):
        fun = ws.FunState(None)
        fun.on_fire(10.0)
        fun.on_fire(11.0)
        self.assertEqual(fun.combo, 2)
        fun.tick(11.0 + ws.COMBO_WINDOW_S + 0.2)
        self.assertEqual(fun.combo, 0)
        self.assertEqual(fun.best_combo, 2)

    def test_no_sound_is_fine(self):
        fun = ws.FunState(None)
        self.assertEqual(fun.on_fire(1.0), 1)

    def test_combo_can_be_off(self):
        fun = ws.FunState(None, combo_on=False)
        fun.on_fire(1.0)
        fun.on_fire(2.0)
        self.assertEqual(fun.combo, 0)
        self.assertEqual(fun.session_swings, 2)


class TestCooldownProgress(unittest.TestCase):
    def test_just_fired_is_zero(self):
        self.assertEqual(ws.cooldown_progress(0.6, 0.6), 0.0)

    def test_half_way(self):
        self.assertAlmostEqual(ws.cooldown_progress(0.3, 0.6), 0.5)

    def test_drained_is_one(self):
        self.assertEqual(ws.cooldown_progress(0.0, 0.6), 1.0)

    def test_nonsense_is_clamped(self):
        self.assertEqual(ws.cooldown_progress(-1.0, 0.6), 1.0)
        self.assertEqual(ws.cooldown_progress(9.0, 0.6), 0.0)
        self.assertEqual(ws.cooldown_progress(0.1, 0.0), 1.0)


class TestSummary(unittest.TestCase):
    def test_the_two_lines_carry_the_numbers(self):
        arabic, english = ws.summary_lines(12, 4, 95)
        self.assertIn("12", arabic)
        self.assertIn("4", arabic)
        self.assertIn("12", english)
        self.assertIn("1m 35s", english)

    def test_no_em_dash(self):
        for line in ws.summary_lines(3, 1, 5):
            self.assertNotIn("\u2014", line)

    def test_a_console_that_cannot_encode_arabic_does_not_crash(self):
        class Picky:
            def __init__(self):
                self.written = []
            def write(self, text):
                if any(ord(c) > 127 for c in text):
                    raise UnicodeEncodeError("cp1252", text, 0, 1, "no")
                self.written.append(text)
            def flush(self):
                pass
        stream = Picky()
        ws.safe_print("قفلت بعد 3 سوينج", stream=stream)
        self.assertTrue(stream.written, "something should still be printed")
        self.assertNotIn("سوينج", "".join(stream.written))

    def test_durations(self):
        self.assertEqual(ws.arabic_duration(30), "30 ثانية")
        self.assertEqual(ws.arabic_duration(60), "دقيقة و0 ثانية")
        self.assertEqual(ws.arabic_duration(120), "دقيقتين و0 ثانية")
        self.assertEqual(ws.arabic_duration(185), "3 دقايق و5 ثانية")


class TestBlit(unittest.TestCase):
    def test_alpha_pastes_the_colour(self):
        frame = np.zeros((20, 20, 3), np.uint8)
        overlay = np.zeros((4, 4, 4), np.uint8)
        overlay[:, :, 0] = 255        # blue in BGR
        overlay[:, :, 3] = 255
        ws.blit_rgba(frame, overlay, 2, 3)
        self.assertEqual(tuple(frame[3, 2]), (255, 0, 0))

    def test_a_fade_is_partial(self):
        frame = np.zeros((20, 20, 3), np.uint8)
        overlay = np.zeros((4, 4, 4), np.uint8)
        overlay[:, :, 0] = 200
        overlay[:, :, 3] = 255
        ws.blit_rgba(frame, overlay, 0, 0, alpha=0.5)
        self.assertTrue(90 < int(frame[0, 0][0]) < 110)

    def test_alpha_zero_changes_nothing(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        overlay = np.full((4, 4, 4), 255, np.uint8)
        ws.blit_rgba(frame, overlay, 0, 0, alpha=0.0)
        self.assertEqual(int(frame.sum()), 0)

    def test_off_the_edge_is_clipped_not_a_crash(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        overlay = np.full((6, 6, 4), 255, np.uint8)
        ws.blit_rgba(frame, overlay, 8, 8)
        ws.blit_rgba(frame, overlay, -5, -5)
        ws.blit_rgba(frame, overlay, 40, 40)
        self.assertTrue(True)

    def test_no_overlay_is_a_no_op(self):
        frame = np.zeros((10, 10, 3), np.uint8)
        ws.blit_rgba(frame, None, 0, 0)


class FakeDrawCv2:
    FONT_HERSHEY_SIMPLEX = 0
    FONT_HERSHEY_PLAIN = 1
    FONT_HERSHEY_DUPLEX = 2
    IMREAD_UNCHANGED = -1

    def __init__(self, overlay=None):
        self.texts = []
        self.arcs = []
        self.rects = []
        self.overlay = overlay

    def flip(self, frame, code):
        return frame[:, ::-1].copy()

    def line(self, *a, **k):
        pass

    def circle(self, *a, **k):
        pass

    def putText(self, frame, text, org, font, scale, colour, thickness=1):
        self.texts.append(text)

    def rectangle(self, frame, p1, p2, colour, thickness=1):
        self.rects.append((p1, p2, tuple(colour), thickness))
        x1, y1 = max(0, p1[0]), max(0, p1[1])
        x2, y2 = min(frame.shape[1] - 1, p2[0]), min(frame.shape[0] - 1, p2[1])
        if thickness < 0:
            frame[y1:y2 + 1, x1:x2 + 1] = colour
            return
        for i in range(max(1, thickness)):
            frame[min(y1 + i, y2), x1:x2 + 1] = colour
            frame[max(y2 - i, y1), x1:x2 + 1] = colour
            frame[y1:y2 + 1, min(x1 + i, x2)] = colour
            frame[y1:y2 + 1, max(x2 - i, x1)] = colour

    def getTextSize(self, text, font, scale, thickness=1):
        return (len(text) * 9, 14), 4

    def ellipse(self, frame, centre, axes, angle, start, end, colour, thickness=1):
        self.arcs.append((start, end, thickness))

    def imread(self, path, flag):
        return self.overlay


def hand_points(cx=320.0, cy=240.0, size=90.0):
    pts = np.zeros((21, 2))
    pts[0] = (cx, cy + size * 0.5)
    for i, (mx, my) in zip((5, 9, 13, 17),
                           ((-0.4, 0.0), (-0.13, -0.1), (0.13, -0.1), (0.4, 0.0))):
        pts[i] = (cx + mx * size, cy + my * size)
    for base, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        pts[base + 1] = pts[base] + (0, -size * 0.25)
        pts[tip] = pts[base] + (0, -size * 0.5)
    return pts


def shared_with(pose=True, focused=True, state=ws.GestureStateMachine.ARMED,
                cooldown_left=0.0, combo=0, session=0, last_fire_at=-1e9):
    shared = ws.SharedState()
    shared.frame_size = (320, 240)
    shared.hands = [(hand_points(), "Right", ws.Role.SWING, pose)]
    shared.verdict = ws.HandVerdict(hand_present=True, is_web_shooter=pose,
                                    palm_px=90.0)
    shared.focused = focused
    shared.machine_state = state
    shared.cooldown_left = cooldown_left
    shared.combo = combo
    shared.session_swings = session
    shared.last_fire_at = last_fire_at
    return shared


class TestFunDrawing(unittest.TestCase):
    def setUp(self):
        ws._OVERLAY_CACHE.clear()

    def tearDown(self):
        ws._OVERLAY_CACHE.clear()

    def draw(self, shared, cv2=None, paused=False):
        cv2 = cv2 or FakeDrawCv2()
        frame = np.zeros((480, 640, 3), np.uint8)
        return cv2, ws.draw_overlay(cv2, frame, shared, 30.0, paused)

    def test_the_amber_border_appears_when_the_game_is_not_in_front(self):
        cv2, frame = self.draw(shared_with(pose=True, focused=False))
        self.assertEqual(tuple(int(v) for v in frame[0, 0]), (0, 165, 255))

    def test_no_border_when_the_game_is_in_front(self):
        cv2, frame = self.draw(shared_with(pose=True, focused=True))
        self.assertNotEqual(tuple(int(v) for v in frame[0, 0]), (0, 165, 255))

    def test_no_border_without_the_pose(self):
        cv2, frame = self.draw(shared_with(pose=False, focused=False))
        self.assertNotEqual(tuple(int(v) for v in frame[0, 0]), (0, 165, 255))

    def test_the_cooldown_ring_draws_a_track_and_a_fill(self):
        cv2, _ = self.draw(shared_with(state=ws.GestureStateMachine.ARMED,
                                       cooldown_left=0.3))
        self.assertEqual(len(cv2.arcs), 2)
        track, fill = cv2.arcs
        self.assertEqual(track[2], 1)
        self.assertEqual(fill[2], 3)
        self.assertGreater(fill[1], fill[0])

    def test_no_ring_outside_the_cooldown(self):
        cv2, _ = self.draw(shared_with(state=ws.GestureStateMachine.ARMED))
        self.assertEqual(cv2.arcs, [])

    def test_the_ring_is_full_while_he_holds_the_swing(self):
        cv2, _ = self.draw(shared_with(state=ws.GestureStateMachine.HELD))
        self.assertEqual(len(cv2.arcs), 2)
        track, fill = cv2.arcs
        self.assertEqual(fill[1] - fill[0], 360)

    def test_the_session_count_is_always_there(self):
        cv2, _ = self.draw(shared_with(session=7))
        self.assertIn("007", cv2.texts)

    def test_the_big_combo_shows_while_it_is_fresh(self):
        cv2, _ = self.draw(shared_with(combo=5, session=5, last_fire_at=time.monotonic()))
        self.assertIn("x5", cv2.texts)

    def test_the_big_combo_goes_when_it_is_old(self):
        cv2, _ = self.draw(shared_with(combo=5, session=5,
                                       last_fire_at=time.monotonic() - 5.0))
        self.assertNotIn("x5", cv2.texts)

    def test_a_single_swing_is_not_a_combo(self):
        cv2, _ = self.draw(shared_with(combo=1, session=1, last_fire_at=time.monotonic()))
        self.assertNotIn("x1", cv2.texts)

    def test_missing_assets_do_not_break_the_preview(self):
        old = ws.ASSET_DIR
        ws.ASSET_DIR = "/nonexistent-assets"
        ws._OVERLAY_CACHE.clear()
        try:
            cv2, frame = self.draw(shared_with(pose=True, focused=False))
            self.assertEqual(tuple(int(v) for v in frame[0, 0]), (0, 165, 255))
        finally:
            ws.ASSET_DIR = old
            ws._OVERLAY_CACHE.clear()

    def test_the_whole_layer_can_be_switched_off(self):
        old = ws.FUN
        ws.FUN = False
        try:
            cv2, frame = self.draw(shared_with(pose=True, focused=False, session=9,
                                               combo=4, last_fire_at=time.monotonic()))
            self.assertEqual(cv2.arcs, [])
            self.assertNotIn("x4", cv2.texts)
            self.assertNotIn("009", cv2.texts)
            self.assertNotEqual(tuple(int(v) for v in frame[0, 0]), (0, 165, 255))
        finally:
            ws.FUN = old

    def test_the_shipped_overlays_load(self):
        from PIL import Image
        for name in ("not_in_front", "combo"):
            path = os.path.join(ws.ASSET_DIR, f"{name}.png")
            self.assertTrue(os.path.exists(path), f"{name}.png is missing")
            image = Image.open(path)
            self.assertEqual(image.mode, "RGBA")
            self.assertGreater(image.width, 20)
            self.assertGreater(image.height, 10)

    def test_the_overlay_loader_uses_imread_and_caches(self):
        frame = np.zeros((6, 6, 4), np.uint8)
        calls = []
        def imread(path, flag):
            calls.append(path)
            return frame
        ws._OVERLAY_CACHE.clear()
        first = ws.load_overlay("combo", imread=imread)
        second = ws.load_overlay("combo", imread=imread)
        self.assertIs(first, frame)
        self.assertIs(second, frame)
        self.assertEqual(len(calls), 1, "an overlay should be read once")


class TestCloseModelWhenIdle(unittest.TestCase):
    class FakeHolder:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class FakeThread:
        def __init__(self, alive):
            self.alive = alive
            self.joined = None

        def join(self, timeout=None):
            self.joined = timeout
            return None

        def is_alive(self):
            return self.alive

    def test_a_finished_thread_lets_the_model_go(self):
        holder, thread = self.FakeHolder(), self.FakeThread(alive=False)
        self.assertTrue(ws.close_model_when_idle(holder, thread, timeout=1.5))
        self.assertTrue(holder.closed)
        self.assertEqual(thread.joined, 1.5)

    def test_a_thread_that_will_not_stop_keeps_the_model(self):
        holder, thread = self.FakeHolder(), self.FakeThread(alive=True)
        self.assertFalse(ws.close_model_when_idle(holder, thread, timeout=0.01))
        self.assertFalse(holder.closed, "freeing the model here aborts the process")

    def test_a_thread_that_raises_on_join_is_treated_as_alive(self):
        class Angry(self.FakeThread):
            def join(self, timeout=None):
                raise RuntimeError("cannot join")
        holder, thread = self.FakeHolder(), Angry(alive=True)
        self.assertFalse(ws.close_model_when_idle(holder, thread))
        self.assertFalse(holder.closed)

    def test_no_thread_at_all_closes_it(self):
        holder = self.FakeHolder()
        self.assertTrue(ws.close_model_when_idle(holder, None))
        self.assertTrue(holder.closed)


# ---------------------------------------------------------------------------
# the launcher: MediaPipe cannot read a non-ASCII path
# ---------------------------------------------------------------------------

class TestStagingPaths(unittest.TestCase):
    def test_ascii_is_ascii(self):
        self.assertTrue(staging.is_ascii_path("C:\\Users\\DELL\\AppData\\Local\\WebSwing"))
        self.assertTrue(staging.is_ascii_path("/tmp/WebSwing"))

    def test_arabic_anywhere_is_not(self):
        self.assertFalse(staging.is_ascii_path(
            "C:\\Users\\DELL\\OneDrive\\Desktop\\Projects\\العاب\\web-swing"))
        self.assertFalse(staging.is_ascii_path("/tmp/أ/game"))

    def test_arabic_in_a_parent_counts(self):
        self.assertFalse(staging.is_ascii_path("C:\\مشروع\\web-swing\\models"))

    def test_empty_is_ascii(self):
        self.assertTrue(staging.is_ascii_path(""))

    def test_a_path_like_object_works(self):
        import pathlib
        self.assertTrue(staging.is_ascii_path(pathlib.PurePath("/tmp/x")))


class TestStagingRoot(unittest.TestCase):
    def env(self, **kw):
        base = {"LOCALAPPDATA": os.path.join("srv", "local"),
                "PROGRAMDATA": os.path.join("srv", "programdata"),
                "TEMP": os.path.join("srv", "temp")}
        base.update(kw)
        return base

    def test_local_app_data_is_used_when_it_is_ascii(self):
        root, note = staging.pick_root(self.env(), can_write=lambda p: True)
        self.assertEqual(root, os.path.join("srv", "local", "WebSwing"))
        self.assertEqual(note, "")

    def test_an_arabic_local_app_data_falls_back_to_program_data(self):
        root, note = staging.pick_root(
            self.env(LOCALAPPDATA=os.path.join("srv", "ملفات")),
            can_write=lambda p: True)
        self.assertEqual(root, os.path.join("srv", "programdata", "WebSwing"))
        self.assertIn("non-ASCII", note)

    def test_an_unwritable_local_app_data_falls_back(self):
        root, note = staging.pick_root(
            self.env(), can_write=lambda p: "programdata" in p)
        self.assertEqual(root, os.path.join("srv", "programdata", "WebSwing"))
        self.assertIn("not writable", note)

    def test_everything_arabic_falls_back_to_temp(self):
        root, note = staging.pick_root(
            self.env(LOCALAPPDATA=os.path.join("srv", "عربي"),
                     PROGRAMDATA=os.path.join("srv", "بيانات")),
            can_write=lambda p: True)
        self.assertEqual(root, os.path.join("srv", "temp", "WebSwing"))
        self.assertTrue(staging.is_ascii_path(root))

    def test_nothing_usable_raises_with_a_readable_message(self):
        with self.assertRaises(RuntimeError) as caught:
            staging.pick_root(self.env(LOCALAPPDATA=os.path.join("srv", "ع"),
                                       PROGRAMDATA=os.path.join("srv", "ع"),
                                       TEMP=os.path.join("srv", "ع")),
                              can_write=lambda p: True)
        self.assertIn("no usable staging folder", str(caught.exception))

    def test_no_windows_default_is_invented_off_windows(self):
        if os.name == "nt":
            self.skipTest("this is the Windows case")
        roots = staging._candidate_roots({"LOCALAPPDATA": os.path.join("srv", "ع"),
                                          "TEMP": os.path.join("srv", "temp")})
        self.assertFalse(any("ProgramData" in r for r in roots),
                         "a Windows-only default must not be invented here")

    def test_a_real_arabic_folder_is_refused_and_an_ascii_one_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            arabic = os.path.join(tmp, "العاب سوينج")
            ascii_dir = os.path.join(tmp, "games")
            os.makedirs(arabic)
            os.makedirs(ascii_dir)
            env = {"LOCALAPPDATA": arabic, "PROGRAMDATA": ascii_dir, "TEMP": tmp}
            root, note = staging.pick_root(env)
            self.assertTrue(staging.is_ascii_path(root))
            self.assertTrue(root.startswith(ascii_dir))


class TestStagingCopy(unittest.TestCase):
    def make_source(self, tmp, name="web-swing"):
        source = os.path.join(tmp, name)
        os.makedirs(os.path.join(source, "models"))
        os.makedirs(os.path.join(source, "assets"))
        with open(os.path.join(source, "webswing.py"), "w", encoding="utf-8") as f:
            f.write("FUN = True\n")
        with open(os.path.join(source, "requirements.txt"), "w", encoding="utf-8") as f:
            f.write("numpy\n")
        with open(os.path.join(source, "models", "hand_landmarker.task"), "wb") as f:
            f.write(b"model-bytes")
        with open(os.path.join(source, "assets", "combo.png"), "wb") as f:
            f.write(b"png")
        return source

    def test_an_arabic_folder_with_a_space_stages_to_an_ascii_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self.make_source(tmp, "مشروعي الجديد")
            root = os.path.join(tmp, "WebSwing")
            copied = staging.stage_app(source, root)
            app = os.path.join(root, "app")
            self.assertTrue(staging.is_ascii_path(app))
            self.assertEqual(sorted(copied),
                             ["assets", "models", "requirements.txt", "webswing.py"])
            self.assertTrue(os.path.isfile(os.path.join(app, "webswing.py")))
            self.assertTrue(os.path.isfile(os.path.join(app, "models",
                                                        "hand_landmarker.task")))
            self.assertTrue(os.path.isfile(os.path.join(app, "assets", "combo.png")))

    def test_an_ascii_folder_stages_the_same_way(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self.make_source(tmp, "web-swing")
            root = os.path.join(tmp, "WebSwing")
            staging.stage_app(source, root)
            self.assertTrue(os.path.isfile(os.path.join(root, "app", "webswing.py")))

    def test_a_stale_staged_copy_is_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self.make_source(tmp)
            root = os.path.join(tmp, "WebSwing")
            staging.stage_app(source, root)
            staged = os.path.join(root, "app", "webswing.py")
            with open(os.path.join(source, "webswing.py"), "w", encoding="utf-8") as f:
                f.write("FUN = False  # he edited his config\n")
            staging.stage_app(source, root)
            with open(staged, encoding="utf-8") as f:
                self.assertIn("he edited his config", f.read())

    def test_a_missing_item_does_not_wipe_the_staged_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = self.make_source(tmp)
            root = os.path.join(tmp, "WebSwing")
            staging.stage_app(source, root)
            shutil.rmtree(os.path.join(source, "models"))
            copied = staging.stage_app(source, root)
            self.assertNotIn("models", copied)
            self.assertTrue(os.path.isfile(os.path.join(root, "app", "models",
                                                        "hand_landmarker.task")))

    def test_no_webswing_py_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            with self.assertRaises(FileNotFoundError) as caught:
                staging.stage_app(empty, os.path.join(tmp, "WebSwing"))
            self.assertIn("unzip the whole folder", str(caught.exception))

    def test_the_copy_list_is_what_mediapipe_needs(self):
        self.assertIn("webswing.py", staging.STAGE_ITEMS)
        self.assertIn("models", staging.STAGE_ITEMS)
        self.assertIn("assets", staging.STAGE_ITEMS)


class TestStagingRun(unittest.TestCase):
    def test_the_venv_is_created_once_and_reused(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            def runner(argv):
                calls.append(argv)
                target = staging.venv_python(tmp)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w", encoding="utf-8") as f:
                    f.write("")
                return 0
            first = staging.ensure_venv(tmp, "C:\\Python\\python.exe", runner=runner)
            second = staging.ensure_venv(tmp, "C:\\Python\\python.exe", runner=runner)
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)
            self.assertIn("-m", calls[0])
            self.assertIn("venv", calls[0])

    def test_a_failed_venv_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as caught:
                staging.ensure_venv(tmp, "python", runner=lambda argv: 1)
            self.assertIn("could not create", str(caught.exception))

    def test_deps_are_installed_only_when_missing(self):
        calls = []
        ok = staging.ensure_deps("py.exe", "req.txt",
                                 runner=lambda argv: calls.append(argv) or 0)
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertIn("-c", calls[0])

        calls = []
        results = iter([1, 0, 0])
        staging.ensure_deps("py.exe", "req.txt",
                            runner=lambda argv: calls.append(argv) or next(results))
        self.assertEqual(len(calls), 3, "import, install, then confirm the import")
        self.assertIn("pip", calls[1])
        self.assertIn("install", calls[1])

    def test_pip_is_not_silenced_so_he_can_see_it_working(self):
        calls = []
        results = iter([1, 0, 0])
        staging.ensure_deps("py.exe", "req.txt",
                            runner=lambda argv: calls.append(argv) or next(results))
        self.assertNotIn("--quiet", calls[1])

    def test_the_first_install_is_announced_before_pip_runs(self):
        order = []
        results = iter([1, 0, 0])
        staging.ensure_deps("py.exe", "req.txt",
                            runner=lambda argv: order.append("run") or next(results),
                            on_first_install=lambda: order.append("announce"))
        self.assertEqual(order, ["run", "announce", "run", "run"],
                         "the message must come after the import check and before pip")

    def test_no_announcement_when_the_packages_are_already_there(self):
        told = []
        staging.ensure_deps("py.exe", "req.txt", runner=lambda argv: 0,
                            on_first_install=lambda: told.append(1))
        self.assertEqual(told, [])

    def test_a_failed_install_is_reported(self):
        results = iter([1, 1])
        with self.assertRaises(RuntimeError) as caught:
            staging.ensure_deps("py.exe", "req.txt",
                                runner=lambda argv: next(results))
        self.assertIn("internet", str(caught.exception))

    def test_pip_that_lies_is_caught(self):
        # pip returns 0 but the import still fails
        results = iter([1, 0, 1])
        with self.assertRaises(staging.DepsError) as caught:
            staging.ensure_deps("py.exe", "req.txt",
                                runner=lambda argv: next(results))
        self.assertIn("cannot be imported", str(caught.exception))

    def test_a_half_built_environment_is_removed_not_inherited(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = os.path.join(tmp, staging.VENV_DIR_NAME)
            os.makedirs(os.path.dirname(staging.venv_python(tmp)), exist_ok=True)
            with open(staging.venv_python(tmp), "w", encoding="utf-8") as f:
                f.write("")
            results = iter([1, 1])          # import fails, pip fails
            with self.assertRaises(RuntimeError) as caught:
                staging.prepare_environment(
                    tmp, "python", "req.txt",
                    runner=lambda argv: next(results), out=lambda line: None)
            self.assertIn("removed", str(caught.exception))
            self.assertFalse(os.path.isdir(venv),
                             "the wreck must be gone so the next run starts clean")

    def test_a_working_environment_is_never_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = os.path.join(tmp, staging.VENV_DIR_NAME)
            os.makedirs(os.path.dirname(staging.venv_python(tmp)), exist_ok=True)
            with open(staging.venv_python(tmp), "w", encoding="utf-8") as f:
                f.write("")
            python = staging.prepare_environment(tmp, "python", "req.txt",
                                                runner=lambda argv: 0,
                                                out=lambda line: None)
            self.assertEqual(python, staging.venv_python(tmp))
            self.assertTrue(os.path.isdir(venv))

    def test_a_fresh_environment_is_built_then_announced(self):
        with tempfile.TemporaryDirectory() as tmp:
            said = []
            state = {"installed": False}
            def runner(argv):
                if argv[1:3] == ["-m", "venv"]:
                    os.makedirs(os.path.dirname(staging.venv_python(tmp)),
                                exist_ok=True)
                    open(staging.venv_python(tmp), "w").close()
                    return 0
                if "-c" in argv:
                    return 0 if state["installed"] else 1
                said.append("pip")
                state["installed"] = True
                return 0
            python = staging.prepare_environment(tmp, "python", "req.txt",
                                                runner=runner, out=said.append)
            self.assertEqual(python, staging.venv_python(tmp))
            self.assertTrue(any("first run" in str(line) for line in said),
                            "he must be told the install is happening")
            self.assertIn("pip", said)

    def test_remove_venv_is_a_no_op_when_there_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(staging.remove_venv(tmp))

    def test_the_app_is_launched_from_the_staged_folder(self):
        seen = {}
        def runner(argv, cwd=None):
            seen["argv"] = argv
            seen["cwd"] = cwd
            return 0
        code = staging.launch("py.exe", "C:\\stage\\app\\webswing.py",
                              ["--safe"], "C:\\stage\\app", runner=runner)
        self.assertEqual(code, 0)
        self.assertEqual(seen["argv"][-1], "--safe")
        self.assertEqual(seen["cwd"], "C:\\stage\\app")


class TestModuleSurface(unittest.TestCase):
    def test_imports_without_camera_libraries(self):
        """Importing webswing must not pull cv2 or mediapipe in.

        Checked in a fresh interpreter: other tests in this file import the real
        libraries on purpose (the drawing and inference tests), so looking at
        this process's sys.modules would only report on test order.
        """
        import subprocess
        code = (
            "import sys, webswing;"
            "print(int('cv2' in sys.modules), int('mediapipe' in sys.modules))"
        )
        root = os.path.dirname(HERE)
        out = subprocess.run([sys.executable, "-c", code], cwd=root,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "0 0", out.stdout)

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


class TestFistReleaseGuard(unittest.TestCase):
    """Opening the hand out of a fist must press nothing on the way."""

    def test_the_walk_is_held_off_while_the_fist_opens(self):
        guard = ws.FistReleaseGuard(quiet_s=0.4)
        self.assertTrue(guard.update(False, 0.0))
        self.assertTrue(guard.update(True, 0.1), "a fist is not the walk anyway")
        self.assertFalse(guard.update(False, 1.0),
                         "the frame that opens the hand pressed the walk key")
        self.assertFalse(guard.update(False, 1.3))
        self.assertTrue(guard.update(False, 1.45), "the walk must come back")

    def test_an_open_hand_that_was_never_a_fist_is_not_held_off(self):
        guard = ws.FistReleaseGuard(quiet_s=0.4)
        self.assertTrue(guard.update(False, 0.0))
        self.assertTrue(guard.update(False, 0.1))


class TestPalmBaseline(unittest.TestCase):
    """Walking must not teach the tool that walking is normal."""

    def test_a_hand_pushed_forward_reads_as_forward(self):
        base = ws.PalmBaseline()
        for _ in range(40):
            base.update([40.0])
        self.assertFalse(base.is_forward(40.0))
        self.assertFalse(base.is_forward(48.0),
                         "a hand a fifth bigger than usual is not a push any more")
        self.assertFalse(base.is_forward(52.0))
        self.assertTrue(base.is_forward(54.0),
                        "a real push towards the camera still has to read as one")

    def test_a_long_walk_does_not_become_the_new_normal(self):
        base = ws.PalmBaseline(samples=60)
        for _ in range(40):
            base.update([40.0])
        for _ in range(400):                    # over ten seconds of walking
            forward = base.is_forward(60.0)
            self.assertTrue(forward, "the walk turned itself off while he was walking")
            base.update([60.0], [forward])
        self.assertLess(base.baseline, 60.0)

    def test_the_first_size_it_sees_is_what_normal_means(self):
        base = ws.PalmBaseline()
        base.update([70.0])
        self.assertFalse(base.is_forward(70.0),
                         "a hand held forward at startup must not fire on the first frame")


# ---------------------------------------------------------------------------
# the four additions: release the web, dive, wall crawl, and the "sees" line
# ---------------------------------------------------------------------------

class TestPalmOrientation(unittest.TestCase):
    """A flat palm is the wall crawl; a palm at the camera is not."""

    @staticmethod
    def hand(palm_normal):
        """A hand whose palm faces `palm_normal`, in pixels."""
        pts = np.zeros((21, 3), dtype=float)
        pts[ws.WRIST] = (100.0, 100.0, 0.0)
        if abs(palm_normal[1]) > abs(palm_normal[2]):
            # palm facing the floor: the knuckles are level and reach away
            pts[ws.INDEX_MCP] = (70.0, 100.0, -40.0)
            pts[ws.PINKY_MCP] = (130.0, 100.0, -40.0)
        else:
            # palm facing the camera: the knuckles are side by side, same depth
            pts[ws.INDEX_MCP] = (80.0, 60.0, 0.0)
            pts[ws.PINKY_MCP] = (140.0, 70.0, 0.0)
        return pts

    def test_a_palm_facing_the_floor_reads_flat(self):
        pts = self.hand((0.0, 1.0, 0.0))
        self.assertTrue(ws.palm_is_flat(ws.palm_normal(pts)))

    def test_a_palm_facing_the_camera_does_not(self):
        pts = self.hand((0.0, 0.0, 1.0))
        self.assertFalse(ws.palm_is_flat(ws.palm_normal(pts)),
                         "a hand held up at the camera must not be a wall crawl")

    def test_an_edge_on_hand_is_not_flat_either(self):
        pts = np.zeros((21, 3), dtype=float)
        pts[ws.WRIST] = (100.0, 100.0, 0.0)
        pts[ws.INDEX_MCP] = (100.0, 100.0, 0.0)     # degenerate: no plane at all
        pts[ws.PINKY_MCP] = (100.0, 100.0, 0.0)
        self.assertFalse(ws.palm_is_flat(ws.palm_normal(pts)))


class TestSwipeDown(unittest.TestCase):
    """One dive per drop of the hand, never a stream of them."""

    def feed(self, swipe, ys, dt=0.03, start=0.0):
        out = []
        for i, y in enumerate(ys):
            out.append(swipe.update((0.5, y), start + i * dt))
        return out

    def test_a_fast_drop_is_one_dive(self):
        swipe = ws.SwipeDown(share=0.20, window_s=0.22, cooldown_s=0.8)
        fired = self.feed(swipe, [0.30, 0.33, 0.38, 0.46, 0.55, 0.62, 0.68, 0.72])
        self.assertEqual(sum(fired), 1, "a drop must press the dive key exactly once")

    def test_a_slow_drift_down_is_not_a_dive(self):
        swipe = ws.SwipeDown(share=0.20, window_s=0.22, cooldown_s=0.8)
        fired = self.feed(swipe, [0.30 + i * 0.004 for i in range(30)])
        self.assertFalse(any(fired), "lowering the hand slowly is not a swipe")

    def test_the_next_drop_counts_only_after_the_hand_comes_back_up(self):
        swipe = ws.SwipeDown(share=0.20, window_s=0.22, cooldown_s=0.0)
        self.assertEqual(sum(self.feed(swipe, [0.30, 0.34, 0.40, 0.48, 0.56])), 1)
        # still falling, straight through the cooldown: no second dive
        self.assertEqual(sum(self.feed(swipe, [0.62, 0.68, 0.74, 0.80], start=0.6)), 0)
        # his hand comes back up, then drops again: that is a new dive
        self.assertEqual(sum(self.feed(swipe, [0.60, 0.45, 0.40], start=1.2)), 0)
        self.assertEqual(sum(self.feed(swipe, [0.40, 0.48, 0.56, 0.64], start=1.4)), 1)


class TestTheFourAdditions(unittest.TestCase):
    """Each addition against the scheme that was already working."""

    def make(self):
        backend = KeyLog()
        router = ws.KeyRouter(backend, tap_ms=20, delay_ms=60)
        router.start()
        self.addCleanup(router.stop)
        return backend, router

    def wait_for(self, predicate, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def test_spreading_the_fingers_lets_the_web_go_on_that_frame(self):
        machine = ws.GestureStateMachine(release_frames=30, rearm_frames=30)
        backend, router = self.make()
        ws.route_gestures(machine, router, pose=True, fist=False, walk=False, now=0.0)
        ws.route_gestures(machine, router, pose=True, fist=False, walk=False, now=0.04)
        self.assertTrue(self.wait_for(lambda: ws.KEY_SWING in backend.keys_down()))
        # he opens his hand once the pair is out: the swing goes now, not thirty
        # frames from now
        ws.route_gestures(machine, router, pose=False, fist=False, walk=False,
                          release=True, now=0.04 + machine.commit_s + 0.02)
        self.assertFalse(machine.held, "the swing must be let go on the frame he opens")
        self.assertTrue(self.wait_for(lambda: ws.KEY_SWING not in backend.keys_down()))
        self.assertNotIn(ws.KEY_WALK, backend.keys_down(),
                         "opening the hand to drop the web must not start a walk")

    def test_a_dive_never_disturbs_a_swing_or_a_fist(self):
        machine = ws.GestureStateMachine()
        backend, router = self.make()
        ws.route_gestures(machine, router, pose=True, fist=False, walk=False, now=0.0)
        ws.route_gestures(machine, router, pose=True, fist=False, walk=False, now=0.04)
        ws.route_gestures(machine, router, pose=True, fist=False, walk=False, dive=True,
                          now=0.08)
        self.assertTrue(self.wait_for(lambda: ws.KEY_SWING in backend.keys_down()))
        self.assertNotIn(ws.KEY_DIVE, backend.keys_down(),
                         "a dive must not fire while the swing pose is held")
        self.assertNotIn((ws.KEY_DIVE, "down"), backend.sequence())

    def test_a_dive_presses_and_releases_the_dive_key(self):
        backend, router = self.make()
        router.request(dive=True)
        self.assertTrue(self.wait_for(lambda: (ws.KEY_DIVE, "down") in backend.sequence()))
        self.assertTrue(self.wait_for(lambda: ws.KEY_DIVE not in backend.keys_down()),
                        "the dive key must come straight back up")
        self.assertEqual(backend.sequence().count((ws.KEY_DIVE, "down")), 1)

    def test_the_walk_is_off_while_a_dive_is_going_out(self):
        machine = ws.GestureStateMachine()
        backend, router = self.make()
        ws.route_gestures(machine, router, pose=False, fist=False, walk=True, dive=True,
                          now=0.0)
        time.sleep(0.05)
        self.assertNotIn(ws.KEY_WALK, backend.keys_down(),
                         "the frame of a dive must not also hold the walk key")

    def test_a_flat_palm_holds_the_walk_key_like_a_hand_pushed_forward(self):
        machine = ws.GestureStateMachine()
        backend, router = self.make()
        ws.route_gestures(machine, router, pose=False, fist=False, walk=False,
                          crawl=True, now=0.0)
        self.assertTrue(self.wait_for(lambda: ws.KEY_WALK in backend.keys_down()),
                        "the wall crawl has to move him: the game crawls by moving")
        ws.route_gestures(machine, router, pose=False, fist=False, walk=False,
                          crawl=False, now=0.1)
        self.assertTrue(self.wait_for(lambda: ws.KEY_WALK not in backend.keys_down()))

    def test_a_crawl_hand_is_the_gesture_hand_not_the_look_hand(self):
        hand = make_hand("Right", shape=ws.SHAPE_CRAWL)
        gesture, look = ws.assign_roles([hand], swap=True, look_wanted=True)
        self.assertIs(gesture, hand)
        self.assertIsNone(look)

    def test_the_sees_line_names_every_gesture_without_a_number(self):
        for shape in (ws.SHAPE_POSE, ws.SHAPE_FIST, ws.SHAPE_CRAWL, ws.SHAPE_WALK,
                      ws.SHAPE_OPEN, ws.SHAPE_OTHER, ""):
            text, colour = ws.sees_label(shape)
            self.assertTrue(text.startswith("SEES:"), text)
            self.assertFalse(re.search(r"\d", text), text)
        self.assertEqual(ws.sees_label(ws.SHAPE_CRAWL)[0], "SEES: FLAT PALM")
        self.assertEqual(ws.sees_label(ws.SHAPE_POSE)[0], "SEES: SWING POSE")

    def test_the_state_line_says_crawling_for_a_flat_palm(self):
        text, colour = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                      0.0, -1e9, True, False, 0.0, True, False, True)
        self.assertEqual(text, "CRAWLING")
        text, colour = ws.state_label(ws.HandVerdict(), ws.GestureStateMachine.ARMED,
                                      0.0, -1e9, True, False, 0.0, True, False, False)
        self.assertEqual(text, "WALKING")

    def test_the_dive_key_is_a_key_the_game_knows(self):
        self.assertEqual(ws.KEY_DIVE, "x")
        self.assertIn(ws.KEY_DIVE, ws.SCANCODES)
        self.assertNotEqual(ws.KEY_DIVE, ws.KEY_WALK)
        self.assertNotEqual(ws.KEY_DIVE, ws.KEY_JUMP)
        self.assertNotEqual(ws.KEY_DIVE, ws.KEY_SWING)


class RecordingRouter:
    """Stands in for the key router: records what the frame loop asked for."""

    def __init__(self):
        self.calls = []

    def request(self, **kw):
        self.calls.append(kw)

    def last(self):
        return self.calls[-1] if self.calls else {}


class TestTheReleaseRegression(unittest.TestCase):
    """The bug that shipped in 1.8, driven through the real per-frame wiring.

    The release used to be read from the role-assigned verdict, and the frame he
    opens his hand the hand stops being a gesture hand at all: that verdict is
    empty, so the web never let go. These frames come from recorded landmarks
    (the real OPEN_PALM and HORNS_PHOTO captures), through read_hands and
    FrameGestures.decide, which is exactly what the camera loop runs.
    """

    @staticmethod
    def result(*hands):
        """(fixture name, label, dx, dy) -> something shaped like a model result."""
        landmarks, categories = [], []
        for name, label, dx, dy in hands:
            rec = fx.__dict__[name]
            landmarks.append([type("LM", (), {"x": x + dx, "y": y + dy, "z": 0.0})()
                              for x, y in rec["landmarks"]])
            categories.append([type("Cat", (), {"category_name": label})()])
        return type("Result", (), {"hand_landmarks": landmarks,
                                   "handedness": categories})()

    def frame(self, fg, machine, router, now, *hands):
        hands_read = ws.read_hands(self.result(*hands), 320, 240, fg.palm_baseline)
        decision = fg.decide(hands_read, machine, True, True, now)
        ws.route_gestures(machine, router, pose=decision["pose"], fist=decision["fist"],
                          walk=decision["walk"], crawl=decision["crawl"],
                          release=decision["release"], dive=decision["dive"],
                          focused=True, now=now)
        return decision

    def swing_first(self, fg, machine, router):
        t = 0.0
        # long enough for the pair of keys to be out and committed: before that a
        # release waits, because a jump on its own is the bug he reported
        for _ in range(14):
            t += 0.033
            self.frame(fg, machine, router, t, ("HORNS_PHOTO", "Right", 0.0, 0.0))
        self.assertTrue(machine.held, "the pose has to be holding before anything is released")
        return t

    def test_opening_the_pose_hand_releases_the_web(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = self.swing_first(fg, machine, router)
        t += 0.033
        decision = self.frame(fg, machine, router, t,
                              ("OPEN_PALM", "Right", 0.0, 0.0))
        self.assertTrue(decision["release"],
                        "opening the hand that holds the swing must let the web go, "
                        "even though that hand is no longer the gesture hand")
        self.assertFalse(machine.held)
        self.assertFalse(decision["walk"], "and it must not start a walk")

    def test_the_other_hand_opening_does_not_release_the_web(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = self.swing_first(fg, machine, router)
        t += 0.033
        decision = self.frame(fg, machine, router, t,
                              ("HORNS_PHOTO", "Right", 0.0, 0.0),
                              ("OPEN_PALM", "Left", 0.45, 0.0))
        self.assertFalse(decision["release"],
                         "the hand turning the camera must not drop the web")
        self.assertTrue(machine.held)

    def test_the_hand_falling_after_the_release_is_not_a_dive(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = self.swing_first(fg, machine, router)
        # he opens the hand and it drops away fast: that is letting go of a
        # swing, not a dive
        for step in range(6):
            t += 0.033
            decision = self.frame(fg, machine, router, t,
                                  ("OPEN_PALM", "Right", 0.0, 0.10 * step))
            self.assertFalse(decision["dive"],
                             "the hand falling out of a swing must not press dive")

    def test_a_drop_well_after_the_swing_is_still_a_dive(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = self.swing_first(fg, machine, router)
        t += 0.033
        self.frame(fg, machine, router, t, ("OPEN_PALM", "Right", 0.0, 0.0))
        t += 0.033
        self.frame(fg, machine, router, t, ("OPEN_PALM", "Right", 0.0, 0.0))
        # the swing has to be over, and the quiet window after it has to pass
        while machine.held:
            t += 0.033
            self.frame(fg, machine, router, t, ("OPEN_PALM", "Right", 0.0, 0.0))
        t += ws.DIVE_AFTER_SWING_S + 0.3
        dived = False
        for step in range(6):
            t += 0.033
            decision = self.frame(fg, machine, router, t,
                                  ("OPEN_PALM", "Right", 0.0, 0.10 * step))
            dived = dived or decision["dive"]
        self.assertTrue(dived, "a fresh drop later on must still dive")


class TestTheCrawlMustNotStealTheCamera(unittest.TestCase):
    """The crawl took the camera hand and pressed W on a palm he was only
    moving. A flat palm is now a nearly-still, nearly-level hand, and it never
    costs him the hand that turns the view."""

    def test_a_tilted_palm_is_not_flat(self):
        for normal, expected in (((0.0, 0.65, 0.76), False),
                                 ((0.0, 0.75, 0.66), False),
                                 ((0.0, 0.90, 0.44), True),
                                 ((0.0, 1.00, 0.05), True),
                                 ((0.0, -0.90, 0.44), True)):
            self.assertEqual(ws.palm_is_flat(normal), expected, normal)

    def test_the_open_palm_capture_is_not_flat_until_it_is_really_turned(self):
        import numpy as np
        rec = fx.OPEN_PALM
        pts = np.array([[x * 320.0, y * 240.0] for x, y in rec["landmarks"]])
        for degrees in (0, 15, 30, 45):
            rad = np.radians(degrees)
            # tilt the whole hand about the horizontal axis
            y = pts[:, 1] * np.cos(rad)
            z = pts[:, 1] * np.sin(rad)
            pts3 = np.column_stack([pts[:, 0], y, z])
            self.assertFalse(ws.palm_is_flat(ws.palm_normal(pts3)),
                             "a hand tilted %d degrees is not a flat palm" % degrees)

    def test_stillness_needs_the_hand_to_hold_its_place(self):
        still = ws.PalmStill(frames=4, share=0.025)
        self.assertFalse(still.update("Right", (0.5, 0.5)))
        self.assertFalse(still.update("Right", (0.5, 0.5)))
        self.assertFalse(still.update("Right", (0.5, 0.5)))
        self.assertTrue(still.update("Right", (0.5, 0.5)),
                        "a hand held still has to count as still")
        still.reset()
        for i in range(6):
            self.assertFalse(still.update("Right", (0.4 + i * 0.02, 0.5)),
                             "a hand sweeping sideways is not holding still")

    def test_two_hands_in_view_do_not_confuse_stillness(self):
        still = ws.PalmStill(frames=3, share=0.025)
        still.update("Right", (0.5, 0.5))
        still.update("Left", (0.1, 0.5))
        still.update("Right", (0.5, 0.5))
        still.update("Left", (0.1, 0.5))
        self.assertTrue(still.update("Right", (0.5, 0.5)))
        self.assertTrue(still.update("Left", (0.1, 0.5)))

    def test_the_hand_that_lost_the_keys_still_turns_the_camera(self):
        pose = make_hand("Right", shape=ws.SHAPE_POSE)
        crawl = make_hand("Left", shape=ws.SHAPE_CRAWL, palm=(0.2, 0.5))
        gesture, look = ws.assign_roles([pose, crawl], swap=True, look_wanted=True)
        self.assertIs(gesture, pose)
        self.assertIs(look, crawl,
                      "the swing is held by one hand: the other one has to keep "
                      "turning the camera, whatever shape it is in")

    def test_a_crawl_and_an_open_hand_both_leave_a_camera_hand(self):
        crawl = make_hand("Right", shape=ws.SHAPE_CRAWL, palm=(0.6, 0.5))
        other = make_hand("Left", shape=ws.SHAPE_OTHER, palm=(0.2, 0.5))
        gesture, look = ws.assign_roles([crawl, other], swap=True, look_wanted=True)
        self.assertIs(gesture, crawl)
        self.assertIs(look, other)

    def test_a_fist_never_turns_the_camera(self):
        pose = make_hand("Right", shape=ws.SHAPE_POSE)
        fist = make_hand("Left", shape=ws.SHAPE_FIST, palm=(0.2, 0.5))
        gesture, look = ws.assign_roles([pose, fist], swap=True, look_wanted=True)
        self.assertIsNone(look, "a closed fist is a fist, not a camera hand")


class TestTheSwingHandTracker(unittest.TestCase):
    """Which hand let the web go. The model can label both hands the same."""

    def test_it_follows_the_near_hand_not_the_one_sharing_its_label(self):
        pose = make_hand("Right", is_web=True, palm=(0.65, 0.5), shape=ws.SHAPE_POSE)
        open_far = make_hand("Right", palm=(0.20, 0.5), shape=ws.SHAPE_OTHER)
        tracker = ws.SwingHand()
        tracker.hold(pose)
        self.assertIs(tracker.find([open_far, pose]), pose,
                      "a hand across the frame must not be mistaken for the one "
                      "holding the swing, even with the same label")
        self.assertFalse(tracker.is_open_now([open_far, pose]))

    def test_it_finds_the_hand_where_it_left_it(self):
        pose = make_hand("Right", is_web=True, palm=(0.65, 0.5), shape=ws.SHAPE_POSE)
        opened = make_hand("Right", palm=(0.66, 0.5), shape=ws.SHAPE_OTHER)
        opened.verdict.is_open = True          # he has opened that same hand
        tracker = ws.SwingHand()
        tracker.hold(pose)
        self.assertTrue(tracker.is_open_now([opened]))

    def test_nothing_far_away_counts(self):
        pose = make_hand("Right", is_web=True, palm=(0.65, 0.5), shape=ws.SHAPE_POSE)
        elsewhere = make_hand("Left", palm=(0.10, 0.9), shape=ws.SHAPE_OTHER)
        tracker = ws.SwingHand()
        tracker.hold(pose)
        self.assertIsNone(tracker.find([elsewhere]))
        self.assertFalse(tracker.is_open_now([elsewhere]))


class TestTheCrawlThroughTheWiring(unittest.TestCase):
    """The same bug, driven through read_hands and FrameGestures.decide."""

    @staticmethod
    def result(*hands):
        landmarks, categories = [], []
        for name, label, dx, dy in hands:
            rec = fx.__dict__[name]
            landmarks.append([type("LM", (), {"x": x + dx, "y": y + dy, "z": 0.0})()
                              for x, y in rec["landmarks"]])
            categories.append([type("Cat", (), {"category_name": label})()])
        return type("Result", (), {"hand_landmarks": landmarks,
                                   "handedness": categories})()

    def frame(self, fg, machine, router, now, flat, *hands):
        hands_read = ws.read_hands(self.result(*hands), 320, 240, fg.palm_baseline,
                                   flat_test=(lambda pts3: flat))
        decision = fg.decide(hands_read, machine, True, True, now)
        ws.route_gestures(machine, router, pose=decision["pose"], fist=decision["fist"],
                          walk=decision["walk"], crawl=decision["crawl"],
                          release=decision["release"], dive=decision["dive"],
                          focused=True, now=now)
        return decision

    def test_a_palm_moving_sideways_never_presses_the_walk_key(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        for step in range(10):
            t += 0.033
            decision = self.frame(fg, machine, router, t, True,
                                  ("OPEN_PALM", "Right", 0.02 * step, 0.0))
            self.assertFalse(decision["crawl"], "a moving palm is not a crawl")
            self.assertFalse(decision["walk"], "and it must not hold the walk key")
        self.assertFalse(any(c.get("walk") for c in router.calls),
                         "the walk key was pressed for a hand that was only moving")

    def test_a_palm_held_level_and_still_is_the_crawl(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        crawls = []
        for _ in range(8):
            t += 0.033
            decision = self.frame(fg, machine, router, t, True,
                                  ("OPEN_PALM", "Right", 0.0, 0.0))
            crawls.append(decision["crawl"])
        self.assertTrue(crawls[-1], "a hand held level and still is the wall crawl")
        self.assertTrue(router.calls[-1].get("walk"),
                        "and the crawl has to hold the walk key")

    def test_a_palm_that_reads_flat_only_now_and_then_never_presses_the_walk_key(self):
        """A palm that flickers in and out of reading level is not a held crawl."""
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        for step in range(14):
            t += 0.033
            self.frame(fg, machine, router, t, step % 2 == 0,
                       ("OPEN_PALM", "Right", 0.0, 0.0))
        self.assertFalse(any(c.get("walk") or c.get("crawl") for c in router.calls),
                         "a flat palm that keeps flickering pressed the walk key")

    def test_a_dropped_frame_does_not_stop_a_flat_palm_he_is_holding(self):
        """The other half of it: a real held palm survives a frame the model missed."""
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        for _ in range(4):
            t += 0.033
            self.frame(fg, machine, router, t, True, ("OPEN_PALM", "Right", 0.0, 0.0))
        t += 0.033
        self.frame(fg, machine, router, t, True)          # the model missed one frame
        decision = None
        for _ in range(3):
            t += 0.033
            decision = self.frame(fg, machine, router, t, True,
                                  ("OPEN_PALM", "Right", 0.0, 0.0))
        self.assertTrue(decision["crawl"],
                        "one dropped frame must not lose a palm he is holding still")

    def test_the_swing_keeps_its_hand_and_the_other_one_still_looks(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        for _ in range(4):
            t += 0.033
            self.frame(fg, machine, router, t, True,
                       ("HORNS_PHOTO", "Right", 0.0, 0.0))
        self.assertTrue(machine.held)
        t += 0.033
        decision = self.frame(fg, machine, router, t, True,
                              ("HORNS_PHOTO", "Right", 0.0, 0.0),
                              ("OPEN_PALM", "Left", 0.45, 0.0))
        self.assertIsNotNone(decision["look_hand"],
                             "the camera hand must not be stolen in the middle of a swing")
        self.assertTrue(machine.held, "and the swing has to stay held")


class TestTheSwingOnAJitteryHand(unittest.TestCase):
    """What he reported: the pose fired the jump and the web never came.

    These frames are the real captures, fed the way the camera loop feeds them,
    with the hand dropping out and coming back the way it does on a cheap webcam
    at night, and the keys going to a real router on a real thread.
    """

    @staticmethod
    def result(*hands):
        landmarks, categories = [], []
        for name, label, dx, dy in hands:
            rec = fx.__dict__[name]
            landmarks.append([type("LM", (), {"x": x + dx, "y": y + dy, "z": 0.0})()
                              for x, y in rec["landmarks"]])
            categories.append([type("Cat", (), {"category_name": label})()])
        return type("Result", (), {"hand_landmarks": landmarks,
                                   "handedness": categories})()

    def make(self):
        backend = KeyLog()
        router = ws.KeyRouter(backend)
        router.start()
        self.addCleanup(router.stop)
        return backend, router

    def wait_for(self, predicate, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.005)
        return predicate()

    def feed(self, fg, machine, router, now, *hands):
        hands_read = ws.read_hands(self.result(*hands), 320, 240, fg.palm_baseline)
        decision = fg.decide(hands_read, machine, True, True, now)
        ws.route_gestures(machine, router, pose=decision["pose"], fist=decision["fist"],
                          walk=decision["walk"], crawl=decision["crawl"],
                          release=decision["release"], dive=decision["dive"],
                          focused=True, now=now)
        return decision

    def test_a_pose_that_jitters_still_sends_the_jump_and_the_web(self):
        backend, router = self.make()
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        t = 0.0
        plan = [("HORNS_PHOTO", "Right"), ("HORNS_PHOTO", "Right"),
                ("HORNS_PHOTO", "Right"), (None, None),
                ("HORNS_PHOTO", "Right"), ("OPEN_PALM", "Right"), (None, None),
                ("HORNS_PHOTO", "Right"), (None, None), ("HORNS_PHOTO", "Right")]
        for name, label in plan:
            t += 0.033
            if name is None:
                self.feed(fg, machine, router, t)          # a dropped frame
            else:
                self.feed(fg, machine, router, t, (name, label, 0.0, 0.0))
            time.sleep(0.033)
        self.assertTrue(self.wait_for(lambda: ws.KEY_SWING in backend.keys_down()
                                      or (ws.KEY_SWING, "down") in backend.sequence()))
        sequence = backend.sequence()
        self.assertIn((ws.KEY_JUMP, "down"), sequence, "the jump never went out")
        self.assertIn((ws.KEY_SWING, "down"), sequence,
                      "the jump went out on its own: the web has to follow it")
        self.assertLess(sequence.index((ws.KEY_JUMP, "down")),
                        sequence.index((ws.KEY_SWING, "down")))
        self.assertEqual(sequence.count((ws.KEY_JUMP, "down")), 1,
                         "the jitter fired a second jump")
        for _ in range(10):                                # he lets the hand drop
            t += 0.033
            self.feed(fg, machine, router, t)
            time.sleep(0.033)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()),
                        "a key stayed down after the hand went away")

    def test_the_pose_coming_back_holds_the_web_again_without_a_second_jump(self):
        backend, router = self.make()
        router.request(swing=True, fire=True)
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}))
        router.request(swing=False)                        # he let go
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == set()))
        router.request(swing=True)                         # and the pose is back
        self.assertTrue(self.wait_for(lambda: backend.keys_down() == {ws.KEY_SWING}),
                        "the pose came back and the web did not")
        self.assertEqual(backend.sequence().count((ws.KEY_JUMP, "down")), 1,
                         "coming back inside the resume window must not jump again")


class TestTheWalkAfterASwing(unittest.TestCase):
    """Letting the web go ends with an open hand, and an open hand walks."""

    @staticmethod
    def result(*hands):
        landmarks, categories = [], []
        for name, label, dx, dy in hands:
            rec = fx.__dict__[name]
            landmarks.append([type("LM", (), {"x": x + dx, "y": y + dy, "z": 0.0})()
                              for x, y in rec["landmarks"]])
            categories.append([type("Cat", (), {"category_name": label})()])
        return type("Result", (), {"hand_landmarks": landmarks,
                                   "handedness": categories})()

    def frame(self, fg, machine, router, now, *hands):
        hands_read = ws.read_hands(self.result(*hands), 320, 240, fg.palm_baseline,
                                   flat_test=(lambda pts3: True))
        decision = fg.decide(hands_read, machine, True, True, now)
        ws.route_gestures(machine, router, pose=decision["pose"], fist=decision["fist"],
                          walk=decision["walk"], crawl=decision["crawl"],
                          release=decision["release"], dive=decision["dive"],
                          focused=True, now=now)
        return decision

    def test_the_walk_waits_half_a_second_after_a_swing_ends(self):
        machine = ws.GestureStateMachine()
        fg = ws.FrameGestures()
        router = RecordingRouter()
        t = 0.0
        for _ in range(14):                    # a swing, held long enough to commit
            t += 0.033
            self.frame(fg, machine, router, t, ("HORNS_PHOTO", "Right", 0.0, 0.0))
        self.assertTrue(machine.held)
        released_at = None
        walked_at = None
        for _ in range(45):                    # he opens the hand and holds it flat
            t += 0.033
            decision = self.frame(fg, machine, router, t,
                                  ("OPEN_PALM", "Right", 0.0, 0.0))
            if released_at is None and not machine.held:
                released_at = t
            if walked_at is None and (decision["walk"] or decision["crawl"]):
                walked_at = t
        self.assertIsNotNone(released_at)
        self.assertIsNotNone(walked_at, "the flat palm never walked again at all")
        self.assertGreaterEqual(
            walked_at - released_at, ws.SWING_WALK_LOCKOUT_S - 0.02,
            "opening the hand to let go of the web walked him off the roof")


class TestTheDiagnosticLine(unittest.TestCase):
    """The line he asked for: palm size, baseline, the shape, the swing timer."""

    def test_the_diag_line_carries_the_numbers_and_the_shape(self):
        text = ws.diag_label(118.0, 96.0, ws.SHAPE_POSE, ws.KeyRouter.SWING_HELD,
                             1.4, 0.0)
        self.assertIn("118", text)
        self.assertIn("96", text)
        self.assertIn("x1.23", text)
        self.assertIn("pose", text)
        self.assertIn("held 1.4s", text)

    def test_the_diag_line_says_when_the_web_is_on_its_way(self):
        text = ws.diag_label(0.0, 0.0, "", ws.KeyRouter.SWING_PENDING, 0.0, 0.0)
        self.assertIn("arming", text)
        self.assertIn("no shape", text)

    def test_the_diag_line_is_not_a_setting(self):
        text = ws.diag_label(118.0, 96.0, ws.SHAPE_CRAWL, ws.KeyRouter.SWING_IDLE, 0.0, 0.0)
        self.assertNotIn("=", text)

    def test_the_roles_line_says_which_hand_plays_and_which_one_looks(self):
        hands = [((0, 0), "Right", ws.Role.SWING, False),
                 ((0, 0), "Left", ws.Role.LOOK, False)]
        text, colour = ws.roles_label(hands)
        self.assertIn("PLAYS", text)
        self.assertIn("TURNS THE VIEW", text)

    def test_one_hand_plays_and_turns_the_view(self):
        hands = [((0, 0), "Right", ws.Role.GESTURE, False)]
        text, colour = ws.roles_label(hands)
        self.assertIn("PLAYS AND TURNS THE VIEW", text)

    def test_with_no_hands_it_still_says_the_rule(self):
        text, colour = ws.roles_label([])
        self.assertIn("ONE HAND PLAYS", text)


class TestCameraChoice(unittest.TestCase):
    """He should never have to find out which number his webcam is."""

    def test_the_next_camera_is_used_when_the_first_will_not_open(self):
        calls = []

        def make(index):
            calls.append(index)
            if index == 0:
                raise RuntimeError("could not open camera 0")
            return "camera-%d" % index

        camera, index = ws.open_camera(make)
        self.assertEqual((camera, index), ("camera-1", 1))
        self.assertEqual(calls, [0, 1], "it must try the next camera only after a failure")

    def test_the_first_camera_that_opens_is_the_one_used(self):
        camera, index = ws.open_camera(lambda i: "camera-%d" % i)
        self.assertEqual((camera, index), ("camera-0", 0))

    def test_nothing_opening_reports_the_camera_it_was_asked_for(self):
        def make(index):
            raise RuntimeError("could not open camera %d" % index)

        with self.assertRaises(RuntimeError) as caught:
            ws.open_camera(make)
        self.assertIn("camera 0", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
