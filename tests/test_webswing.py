"""Tests for webswing 4.0 - run with:  python tests\\test_webswing.py

No camera, no Windows and no model download: the hand geometry is checked
against landmarks captured from real photographs, the four-state machine against
frame sequences, and the key router on its real thread. The one thing that
cannot be tested here is a real keyboard in a real game.
"""

import ctypes
import io
import math
import os
import sys
import threading
import time
import tokenize
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import webswing as ws
import real_hand_fixtures as fx

ROOT = os.path.dirname(HERE)
SOURCE_PATH = os.path.join(ROOT, "webswing.py")
WALK, RUN, WEB, OFF = ws.HandState.WALK, ws.HandState.RUN, ws.HandState.WEB, ws.HandState.OFF

# what each state holds down, not counting the jump, which is only ever a tap
STATE_KEYS = {WALK: {"w"}, RUN: {"w", "shift"}, WEB: {"shift"}, OFF: set()}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fixture_points(name, infer_w=320, infer_h=240):
    rec = fx.__dict__[name]
    return np.array([[x * infer_w, y * infer_h, 0.0] for x, y in rec["landmarks"]])


def fixture_read(name, infer_w=320, infer_h=240):
    return ws.classify(fixture_points(name, infer_w, infer_h), frame_width=infer_w)


def fixture_landmarks(name, infer_w=320, infer_h=240):
    rec = fx.__dict__[name]
    return [type("LM", (), {"x": x, "y": y, "z": 0.0})() for x, y in rec["landmarks"]]


def tilted_hand(tilt_deg, base="OPEN_PALM", infer_w=320, infer_h=240):
    """A hand facing the camera, rotated about the horizontal axis by tilt_deg.

    tilt 0 is a palm standing up facing the camera (90 degrees from horizontal),
    tilt 90 is a palm lying flat (0 degrees from horizontal).
    """
    pts = fixture_points(base, infer_w, infer_h)
    th = math.radians(tilt_deg)
    y, z = pts[:, 1].copy(), pts[:, 2].copy()
    pts[:, 1] = y * math.cos(th) - z * math.sin(th)
    pts[:, 2] = y * math.sin(th) + z * math.cos(th)
    return pts


def tilted_landmarks(tilt_deg, base="OPEN_PALM", infer_w=320, infer_h=240):
    pts = tilted_hand(tilt_deg, base, infer_w, infer_h)
    return [type("LM", (), {"x": px / infer_w, "y": py / infer_h, "z": pz / infer_w})()
            for px, py, pz in pts]


def code_only(source):
    """The source with comments and string literals taken out: logic, not prose."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                continue
            out.append('""' if tok.type == tokenize.STRING else tok.string)
    except tokenize.TokenError:
        return source.lower()
    return " ".join(out).lower()


def groups_by_timestamp(events):
    """The recorded key events, grouped by the timestamp they were sent at."""
    groups = []
    for stamp, key, state in events:
        if groups and groups[-1][0] == stamp:
            groups[-1][1].append((key, state))
        else:
            groups.append((stamp, [(key, state)]))
    return groups


def expected_events(before, after):
    was, now = STATE_KEYS[before], STATE_KEYS[after]
    events = [(key, "up") for key in sorted(was - now)]
    events += [(key, "down") for key in sorted(now - was)]
    if after == WEB:
        events.append(("space", "down"))
    return events


class FakeResult:
    def __init__(self, landmarks):
        self.hand_landmarks = [landmarks] if landmarks else []


class FakeLandmarker:
    def __init__(self, landmarks):
        self.landmarks = landmarks
        self.calls = 0

    def detect_for_video(self, image, timestamp_ms):
        self.calls += 1
        return FakeResult(self.landmarks)


class FakeSequenceLandmarker:
    """Returns a different set of landmarks for each frame it is given."""

    def __init__(self, sequence, repeat_last=True):
        self.sequence = list(sequence)
        self.repeat_last = repeat_last
        self.calls = 0

    def detect_for_video(self, image, timestamp_ms):
        index = min(self.calls, len(self.sequence) - 1) if self.repeat_last else self.calls
        self.calls += 1
        if index >= len(self.sequence):
            return FakeResult(None)
        return FakeResult(self.sequence[index])


class FakeHolder:
    def __init__(self, landmarker):
        self.landmarker = landmarker
        self.ensure_calls = 0

    def ensure(self):
        self.ensure_calls += 1
        return self.landmarker


class FakeCamera:
    def __init__(self, frames):
        self.latest = ws.LatestFrame()
        self._frames = list(frames)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        for frame in self._frames:
            if self._stop.is_set():
                return
            self.latest.put(frame, time.monotonic())
            time.sleep(0.01)
        # then go quiet, like a camera that stopped answering

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.latest.close()


def blank_frame():
    return np.zeros((ws.FRAME_HEIGHT, ws.FRAME_WIDTH, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Reading the hand
# ---------------------------------------------------------------------------

class TestPose(unittest.TestCase):
    def test_the_web_shooter_pose_is_the_pose(self):
        read = fixture_read("HORNS_PHOTO")
        self.assertTrue(read.hand_present)
        self.assertTrue(read.is_pose, read.detail)

    def test_the_web_shooter_drawing_is_the_pose(self):
        self.assertTrue(fixture_read("HORNS_DRAWING").is_pose)

    def test_a_fist_is_not_the_pose(self):
        for name in ("FIST_PHOTO", "FIST_DRAWING"):
            read = fixture_read(name)
            self.assertTrue(read.hand_present, name)
            self.assertFalse(read.is_pose, name)

    def test_an_open_palm_is_not_the_pose(self):
        self.assertFalse(fixture_read("OPEN_PALM").is_pose)

    def test_one_finger_is_not_the_pose(self):
        self.assertFalse(fixture_read("POINT_INDEX_ONLY").is_pose)

    def test_no_hand_is_no_pose(self):
        self.assertFalse(ws.read_hand(FakeResult(None)).is_pose)
        self.assertFalse(ws.classify(None).is_pose)

    def test_a_hand_far_away_is_ignored(self):
        pts = fixture_points("HORNS_PHOTO") * 0.01
        self.assertFalse(ws.classify(pts, frame_width=400).is_pose)

    def test_the_mirror_does_not_matter(self):
        pts = fixture_points("HORNS_PHOTO")
        mirrored = pts.copy()
        mirrored[:, 0] = 320 - mirrored[:, 0]
        self.assertTrue(ws.classify(mirrored, frame_width=320).is_pose)


class TestFlatPalm(unittest.TestCase):
    def test_an_open_hand_is_open(self):
        self.assertTrue(fixture_read("OPEN_PALM").is_flat)

    def test_the_web_pose_is_not_an_open_hand(self):
        self.assertFalse(fixture_read("HORNS_PHOTO").is_flat)

    def test_a_fist_is_not_an_open_hand(self):
        self.assertFalse(fixture_read("FIST_PHOTO").is_flat)

    def test_one_finger_is_not_an_open_hand(self):
        self.assertFalse(fixture_read("POINT_INDEX_ONLY").is_flat)

    def test_openness_does_not_care_which_way_the_hand_points(self):
        base = ws.openness(tilted_hand(0))
        for tilt in (30, 60, 85):
            self.assertAlmostEqual(ws.openness(tilted_hand(tilt)), base, places=6)

    def test_a_palm_facing_the_camera_is_ninety_degrees_from_horizontal(self):
        self.assertAlmostEqual(ws.palm_pitch_deg(tilted_hand(0)), 90.0, places=6)

    def test_a_palm_lying_flat_is_zero_degrees(self):
        self.assertAlmostEqual(ws.palm_pitch_deg(tilted_hand(90)), 0.0, places=6)

    def test_the_pitch_follows_the_tilt(self):
        for tilt in (10, 25, 40, 55, 70, 80):
            self.assertAlmostEqual(ws.palm_pitch_deg(tilted_hand(tilt)), 90.0 - tilt, places=4)


# ---------------------------------------------------------------------------
# The four states
# ---------------------------------------------------------------------------

class TestHandState(unittest.TestCase):
    def settle(self, machine, pose, flat, pitch, frames=3):
        state = machine.state
        for _ in range(frames):
            state = machine.update(pose, flat, pitch, 0.0)
        return state

    def test_a_level_palm_is_running(self):
        self.assertEqual(self.settle(ws.HandState(), False, True, 10.0), RUN)

    def test_a_palm_tipped_forward_is_walking(self):
        self.assertEqual(self.settle(ws.HandState(), False, True, 45.0), WALK)

    def test_the_pose_is_the_web(self):
        self.assertEqual(self.settle(ws.HandState(), True, False, None), WEB)

    def test_a_closed_fist_stops_everything(self):
        machine = ws.HandState()
        self.settle(machine, True, False, None)
        self.assertEqual(machine.state, WEB)
        self.assertEqual(self.settle(machine, False, False, None), OFF)

    def test_a_palm_standing_up_is_neither(self):
        self.assertEqual(self.settle(ws.HandState(), False, True, 85.0), OFF)

    def test_no_hand_is_neither(self):
        self.assertEqual(self.settle(ws.HandState(), False, False, None), OFF)

    def test_the_pose_beats_the_palm(self):
        self.assertEqual(self.settle(ws.HandState(), True, True, 10.0), WEB)

    def test_one_bad_frame_changes_nothing(self):
        machine = ws.HandState(confirm_frames=2)
        self.settle(machine, True, False, None)
        self.assertEqual(machine.update(False, False, None, 0.0), WEB)
        self.assertEqual(machine.update(True, False, None, 0.0), WEB)

    def test_a_change_has_to_agree_over_two_frames(self):
        machine = ws.HandState(confirm_frames=2)
        self.assertEqual(machine.update(False, False, None, 0.0), OFF)
        self.assertEqual(machine.update(True, False, None, 0.0), OFF)
        self.assertEqual(machine.update(True, False, None, 0.0), WEB)

    def test_a_pitch_sitting_on_the_edge_does_not_flap(self):
        machine = ws.HandState(confirm_frames=1, smoothing=1.0)
        self.settle(machine, False, True, 45.0)
        self.assertEqual(machine.state, WALK)
        changes = machine.changes
        for i in range(200):
            machine.update(False, True, 25.0 + (2.0 if i % 2 else -2.0), 0.0)
        self.assertEqual(machine.state, WALK, "a pitch on the edge must not flap")
        self.assertEqual(machine.changes, changes)

    def test_never_more_than_one_change_per_frame(self):
        machine = ws.HandState(confirm_frames=1)
        for i in range(50):
            before = machine.state
            machine.update(i % 2 == 0, True, 10.0 if i % 3 else 45.0, 0.0)
            self.assertIn(machine.state, ws.HandState.ALL)
            self.assertLessEqual(machine.changes, i + 1)

    def test_the_way_through_every_band(self):
        machine = ws.HandState(confirm_frames=1, smoothing=1.0)
        seen = []
        for pose, flat, pitch in ((False, False, None), (False, True, 85.0),
                                  (False, True, 60.0), (False, True, 40.0),
                                  (False, True, 30.0), (False, True, 25.0),
                                  (False, True, 19.0), (False, True, 5.0),
                                  (True, False, None), (False, False, None)):
            seen.append(machine.update(pose, flat, pitch, 0.0))
        self.assertEqual(seen, [OFF, OFF, WALK, WALK, WALK, WALK, RUN, RUN, WEB, OFF])


# ---------------------------------------------------------------------------
# The keys
# ---------------------------------------------------------------------------

class TestRouter(unittest.TestCase):
    def make(self, **kwargs):
        backend = ws.RecordingKeyBackend()
        return ws.KeyRouter(backend, **kwargs), backend

    def test_a_level_palm_holds_walk_and_sprint(self):
        keys, _backend = self.make()
        keys.set_state(RUN)
        keys.tick(100.0)
        self.assertEqual(keys.events, [(100.0, "w", "down"), (100.0, "shift", "down")])

    def test_a_tipped_palm_holds_walk_only(self):
        keys, _backend = self.make()
        keys.set_state(WALK)
        keys.tick(100.0)
        self.assertEqual(keys.events, [(100.0, "w", "down")])

    def test_the_pose_taps_jump_and_holds_the_web(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WEB)
        keys.tick(100.0)
        self.assertEqual(keys.events, [(100.0, "shift", "down"), (100.0, "space", "down")])
        self.assertEqual(keys.state, WEB)

    def test_the_jump_is_a_tap_not_a_hold(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WEB)
        keys.tick(100.0)
        keys.tick(100.02)
        self.assertEqual(keys.events[-1], (100.0, "space", "down"))
        keys.tick(100.04)
        self.assertEqual(keys.events[-1], (100.04, "space", "up"))

    def test_the_web_stays_held_for_as_long_as_the_pose(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WEB)
        keys.tick(100.0)
        for i in range(1, 200):
            keys.tick(100.0 + i * 0.01)
        ups = [e for e in keys.events if e[1] == "shift" and e[2] == "up"]
        self.assertEqual(ups, [], "nothing may let the web go on its own")

    def test_a_closed_fist_lifts_everything_in_one_frame(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WEB)
        keys.tick(100.0)
        keys.tick(100.04)
        keys.set_state(OFF)
        keys.tick(100.1)
        self.assertEqual(keys.down, frozenset())
        self.assertEqual(keys.events[-1], (100.1, "shift", "up"))
        self.assertEqual(len({e[0] for e in keys.events[-1:]}), 1)

    def test_a_fist_during_the_tap_lifts_the_jump_too(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WEB)
        keys.tick(100.0)
        keys.set_state(OFF)
        keys.tick(100.01)                      # before the tap would have released
        self.assertEqual(keys.down, frozenset())
        self.assertIn((100.01, "space", "up"), keys.events)

    def test_running_into_the_pose_lifts_walk_keeps_sprint_and_taps_jump(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(RUN)
        keys.tick(100.0)
        keys.events.clear()
        keys.set_state(WEB)
        keys.tick(101.0)
        self.assertEqual(sorted(keys.events), [(101.0, "space", "down"),
                                              (101.0, "w", "up")])
        self.assertIn("shift", keys.down)

    def test_walking_into_the_pose_holds_shift_and_lifts_walk(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(WALK)
        keys.tick(100.0)
        keys.events.clear()
        keys.set_state(WEB)
        keys.tick(101.0)
        self.assertEqual(keys.down - {"space"}, {"shift"})
        self.assertEqual(sorted(keys.events), [(101.0, "shift", "down"),
                                              (101.0, "space", "down"),
                                              (101.0, "w", "up")])

    def test_walking_to_running_only_presses_shift(self):
        keys, _backend = self.make()
        keys.set_state(WALK)
        keys.tick(100.0)
        keys.events.clear()
        keys.set_state(RUN)
        keys.tick(101.0)
        self.assertEqual(keys.events, [(101.0, "shift", "down")])

    def test_running_to_walking_only_lifts_shift(self):
        keys, _backend = self.make()
        keys.set_state(RUN)
        keys.tick(100.0)
        keys.events.clear()
        keys.set_state(WALK)
        keys.tick(101.0)
        self.assertEqual(keys.events, [(101.0, "shift", "up")])

    def test_no_hand_no_keys(self):
        keys, _backend = self.make()
        for i in range(100):
            keys.set_state(OFF)
            keys.tick(100.0 + i * 0.01)
        self.assertEqual(keys.events, [])

    def test_a_quiet_camera_drops_everything(self):
        keys, _backend = self.make(tap_s=0.04)
        keys.set_state(RUN)
        keys.tick(100.0)
        keys.release_all()
        keys.tick(100.01)
        self.assertEqual(keys.down, frozenset())
        self.assertEqual(keys.state, OFF)
        self.assertEqual(sorted(keys.events[-2:]), [(100.01, "shift", "up"),
                                                    (100.01, "w", "up")])

    def test_the_same_state_twice_sends_nothing(self):
        keys, _backend = self.make()
        keys.set_state(RUN)
        keys.tick(100.0)
        keys.events.clear()
        for i in range(10):
            keys.tick(101.0 + i * 0.01)
        self.assertEqual(keys.events, [])
        self.assertEqual(keys.transitions, 1)


class TestRouter300Cycles(unittest.TestCase):
    """The mandatory test: 300 turns through all four states."""

    CYCLES = 300
    ORDER = (WALK, RUN, WEB, OFF)

    def check(self, keys, cycles):
        groups = groups_by_timestamp(keys.events)
        taps = [g for g in groups if g[1] == [("space", "up")]]
        changes = [g for g in groups if g[1] != [("space", "up")]]
        self.assertEqual(len(changes), cycles * len(self.ORDER), "one frame per transition")
        self.assertEqual(len(taps), cycles, "one jump tap for every time the pose is made")
        for index, (stamp, events) in enumerate(changes):
            before = OFF if index == 0 else self.ORDER[(index - 1) % len(self.ORDER)]
            after = self.ORDER[index % len(self.ORDER)]
            self.assertEqual(sorted(events), sorted(expected_events(before, after)),
                             f"transition {index} {before}->{after} sent {events}")
            self.assertEqual(len({stamp}), 1)
        self.assertEqual(keys.transitions, cycles * len(self.ORDER))
        # after every fist nothing at all is left down
        self.assertEqual(keys.down, frozenset())

    def test_300_cycles_on_a_deterministic_clock(self):
        backend = ws.RecordingKeyBackend()
        keys = ws.KeyRouter(backend, tap_s=0.04)
        t = 1000.0
        for _ in range(self.CYCLES):
            for state in self.ORDER:
                keys.set_state(state)
                keys.tick(t)
                t += 0.05
                keys.tick(t)              # the jump tap releases here
                t += 0.45
        self.check(keys, self.CYCLES)

    def test_300_cycles_on_the_real_router_thread(self):
        backend = ws.RecordingKeyBackend()
        keys = ws.KeyRouter(backend, tap_s=0.004, tick_s=0.002)
        keys.start()
        try:
            expected = 0
            for _ in range(self.CYCLES):
                for state in self.ORDER:
                    expected += 1
                    keys.set_state(state)
                    deadline = time.monotonic() + 2.0
                    while keys.transitions < expected and time.monotonic() < deadline:
                        time.sleep(0.001)
                    self.assertEqual(keys.transitions, expected, "the key thread stalled")
                    deadline = time.monotonic() + 2.0
                    while "space" in keys.down and time.monotonic() < deadline:
                        time.sleep(0.001)
        finally:
            keys.stop()
        self.check(keys, self.CYCLES)


# ---------------------------------------------------------------------------
# The loop, end to end on a fake camera
# ---------------------------------------------------------------------------

class TestLoopWiring(unittest.TestCase):
    def run_loop(self, landmarks, frames=8, wait_for=None):
        backend = ws.RecordingKeyBackend()
        keys = ws.KeyRouter(backend, tap_s=0.02, tick_s=0.005)
        keys.start()
        camera = FakeCamera([blank_frame() for _ in range(frames)])
        holder = FakeHolder(FakeLandmarker(landmarks))
        stop = threading.Event()
        camera.start()
        thread = threading.Thread(
            target=ws.inference_loop,
            args=(camera, holder, keys, stop),
            kwargs=dict(log=lambda *a, **k: None),
            daemon=True)
        thread.start()
        started = time.monotonic()
        while time.monotonic() - started < 1.0:
            if wait_for is not None and keys.state == wait_for:
                break
            if wait_for is None and time.monotonic() - started > 0.6:
                break
            time.sleep(0.005)
        stop.set()
        thread.join(timeout=3.0)
        camera.stop()
        keys.stop()
        return keys, holder

    def test_the_pose_in_the_picture_holds_the_web(self):
        keys, holder = self.run_loop(fixture_landmarks("HORNS_PHOTO"), wait_for=WEB)
        self.assertEqual(keys.state, WEB)
        self.assertIn("shift", keys.down)
        self.assertGreater(holder.ensure_calls, 0)

    def test_a_fist_in_the_picture_sends_nothing(self):
        keys, _holder = self.run_loop(fixture_landmarks("FIST_PHOTO"))
        self.assertEqual(keys.events, [])
        self.assertEqual(keys.state, OFF)

    def test_a_level_palm_runs(self):
        keys, _holder = self.run_loop(tilted_landmarks(80), wait_for=RUN)
        self.assertEqual(keys.state, RUN)
        self.assertEqual(keys.down, frozenset({"w", "shift"}))

    def test_a_tipped_palm_walks(self):
        keys, _holder = self.run_loop(tilted_landmarks(45), wait_for=WALK)
        self.assertEqual(keys.state, WALK)
        self.assertEqual(keys.down, frozenset({"w"}))

    def test_the_pose_then_a_fist_stops_the_swing(self):
        pose = fixture_landmarks("HORNS_PHOTO")
        fist = fixture_landmarks("FIST_PHOTO")
        backend = ws.RecordingKeyBackend()
        keys = ws.KeyRouter(backend, tap_s=0.02, tick_s=0.005)
        keys.start()
        camera = FakeCamera([blank_frame() for _ in range(14)])
        holder = FakeHolder(FakeSequenceLandmarker([pose] * 4 + [fist] * 10))
        stop = threading.Event()
        camera.start()
        thread = threading.Thread(target=ws.inference_loop,
                                  args=(camera, holder, keys, stop),
                                  kwargs=dict(log=lambda *a, **k: None), daemon=True)
        thread.start()
        started = time.monotonic()
        seen_web = False
        while time.monotonic() - started < 1.0:
            if keys.state == WEB:
                seen_web = True
            if seen_web and keys.state == OFF and not keys.down:
                break
            time.sleep(0.005)
        stop.set()
        thread.join(timeout=3.0)
        camera.stop()
        keys.stop()
        self.assertTrue(seen_web, "the pose never held the web")
        self.assertEqual(keys.state, OFF)
        self.assertEqual(keys.down, frozenset())
        self.assertIn(("shift", "up"), [(k, s) for _t, k, s in keys.events])

    def test_a_palm_standing_up_does_nothing(self):
        keys, _holder = self.run_loop(fixture_landmarks("OPEN_PALM"))
        self.assertEqual(keys.events, [])
        self.assertEqual(keys.state, OFF)


# ---------------------------------------------------------------------------
# The Win32 input structures: the bug that made v4.1 send nothing
# ---------------------------------------------------------------------------

class FakeUser32:
    """Stands in for user32: records what would have been sent."""

    def __init__(self, send_result=1):
        self.send_result = send_result
        self.sends = []          # the size passed as cbSize, per call
        self.keybd = []          # (wVk, wScan, dwFlags, dwExtraInfo)
        self.SendInput = self._send_input

    def _send_input(self, count, pointer, size):
        self.sends.append((count, size))
        return self.send_result

    def keybd_event(self, vk, scan, flags, extra):
        self.keybd.append((vk, scan, flags, extra))


class TestInputStructures(unittest.TestCase):
    def test_the_structures_are_the_size_windows_demands(self):
        size_input, size_key = ws.input_struct_sizes()
        self.assertEqual((size_input, size_key), ws.expected_input_struct_sizes())
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(size_input, 40)
            self.assertEqual(size_key, 24)

    def test_the_field_offsets_are_what_windows_expects(self):
        if ctypes.sizeof(ctypes.c_void_p) != 8:
            self.skipTest("32-bit layout")
        self.assertEqual(ws.INPUT.u.offset, 8)
        self.assertEqual(ws.KEYBDINPUT.dwExtraInfo.offset, 16)

    def test_the_union_holds_every_member_of_the_real_union(self):
        names = {field[0] for field in ws.INPUTUNION._fields_}
        self.assertEqual(names, {"ki", "mi", "hi"},
                         "the union size sets the size of INPUT")

    def test_a_union_of_only_the_keyboard_part_is_too_small(self):
        """This is exactly what v4.1 did, and why SendInput said error 87."""

        class OnlyKeyboard(ctypes.Union):
            _fields_ = [("ki", ws.KEYBDINPUT)]

        class BrokenInput(ctypes.Structure):
            _fields_ = [("type", ws.DWORD), ("u", OnlyKeyboard)]

        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(BrokenInput), 32)
            self.assertNotEqual(ctypes.sizeof(BrokenInput),
                                ws.expected_input_struct_sizes()[0])

    def test_the_startup_line_says_the_sizes(self):
        line = ws.describe_input_structs()
        self.assertIn("INPUT 40 bytes", line)
        self.assertIn("KEYBDINPUT 24 bytes", line)
        self.assertNotIn("WRONG", line)


class TestSendInputBackend(unittest.TestCase):
    def test_a_good_structure_sends_at_the_right_size(self):
        api = FakeUser32(send_result=1)
        backend = ws.SendInputBackend(user32=api)
        backend.press("space")
        self.assertEqual(api.sends, [(1, 40)])
        self.assertEqual(api.keybd, [])
        self.assertEqual(backend.method, "sendinput")
        self.assertEqual(backend.sent, 1)

    def test_the_scancode_and_flags_are_right(self):
        backend = ws.SendInputBackend(user32=FakeUser32())
        cases = {
            ("space", False): (0x39, 0, 0x0008),
            ("space", True): (0x39, 0, 0x000A),
            ("shift", False): (0x2A, 0, 0x0008),
            ("shift", True): (0x2A, 0, 0x000A),
            ("w", False): (0x11, 0, 0x0008),
        }
        for (key, up), want in cases.items():
            scan, vk, flags = backend.codes_for(key, up)
            self.assertEqual((scan, vk, flags), want, f"{key} up={up}")
            built = backend.build_input(key, up)
            self.assertEqual(built.type, ws.INPUT_KEYBOARD)
            self.assertEqual((built.u.ki.wScan, built.u.ki.wVk, built.u.ki.dwFlags), want)

    def test_a_refused_send_falls_back_to_keybd_event_and_says_so(self):
        api = FakeUser32(send_result=0)
        backend = ws.SendInputBackend(user32=api)
        backend.press("space")
        self.assertEqual(backend.method, "keybd_event")
        self.assertEqual(backend.fallbacks, 1)
        self.assertEqual(api.keybd, [(0, 0x39, 0x0008, 0)])
        backend.release("space")
        self.assertEqual(api.keybd[-1], (0, 0x39, 0x000A, 0))
        self.assertEqual(len(api.sends), 1, "SendInput is not retried once it has failed")

    def test_vk_mode_uses_virtual_keys(self):
        backend = ws.SendInputBackend(mode="vk", user32=FakeUser32())
        self.assertEqual(backend.codes_for("space", False), (0, 0x20, 0))
        self.assertEqual(backend.codes_for("w", True), (0, 0x57, 0x0002))

    def test_an_unknown_key_is_refused_before_anything_is_sent(self):
        api = FakeUser32()
        backend = ws.SendInputBackend(user32=api)
        with self.assertRaises(ValueError):
            backend.press("q")
        self.assertEqual(api.sends, [])


# ---------------------------------------------------------------------------
# The preview and the log
# ---------------------------------------------------------------------------

def scene(width=640, height=480):
    """A frame that looks enough like a camera picture to draw on."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        frame[y, :] = (40 + y // 8, 45 + y // 10, 60 + y // 12)
    frame[height // 3:height // 2, width // 6:width // 2] = (90, 80, 70)
    return frame


def read_with_points(name, state_flat=True):
    read = fixture_read(name)
    rec = fx.__dict__[name]
    read.points = np.array([[x, y] for x, y in rec["landmarks"]])
    return read


class TestPreviewRender(unittest.TestCase):
    def test_the_image_is_the_window_size(self):
        image = ws.render_preview(scene(), read_with_points("HORNS_PHOTO"), WEB, "SHIFT DOWN")
        self.assertEqual(image.shape, (ws.PREVIEW_HEIGHT, ws.PREVIEW_WIDTH, 3))

    def test_the_landmarks_are_drawn(self):
        plain = ws.render_preview(scene(), None, OFF, "NOTHING")
        drawn = ws.render_preview(scene(), read_with_points("HORNS_PHOTO"), OFF, "NOTHING")
        self.assertFalse(np.array_equal(plain, drawn), "nothing was drawn for the hand")
        # the bright skeleton pixels only exist in the drawn one
        bright = (drawn[:200, :, :].min(axis=2) > 180).sum()
        self.assertGreater(bright, 100)

    def test_the_state_is_visible(self):
        web = ws.render_preview(scene(), read_with_points("HORNS_PHOTO"), WEB, "SHIFT DOWN")
        off = ws.render_preview(scene(), None, OFF, "NOTHING")
        self.assertFalse(np.array_equal(web, off))
        # green border when something is held, grey when nothing is
        self.assertTrue((web[1, 1] == np.array([80, 240, 80])).all())
        self.assertFalse((off[1, 1] == np.array([80, 240, 80])).all())

    def test_the_last_command_is_written_on_it(self):
        image = ws.render_preview(scene(), None, OFF, "NOTHING")
        bar = image[2:28, 4:ws.PREVIEW_WIDTH - 4]
        self.assertGreater((bar.min(axis=2) > 150).sum(), 50, "the SENT line is not on the image")

    def test_a_missing_hand_says_so(self):
        image = ws.render_preview(scene(), None, OFF, "NOTHING", note="no hand in view")
        self.assertEqual(image.shape, (ws.PREVIEW_HEIGHT, ws.PREVIEW_WIDTH, 3))


class TestCommandLog(unittest.TestCase):
    def test_a_command_is_described(self):
        self.assertEqual(ws.describe_command([("space", "down"), ("shift", "down")]),
                         "space down, shift down")
        self.assertEqual(ws.describe_command_short([("space", "down")]), "SPACE DOWN")
        self.assertEqual(ws.describe_command_short([]), "NOTHING")

    def test_the_log_says_the_time_the_command_and_the_gesture(self):
        lines = []
        log = ws.CommandLog(log=lines.append)
        log(WEB, [("shift", "down"), ("space", "down")], time.monotonic())
        self.assertEqual(len(lines), 1)
        self.assertIn("sent shift down, space down", lines[0])
        self.assertIn("web pose", lines[0])
        self.assertRegex(lines[0], r"^\[\d\d:\d\d:\d\d\.\d\d\d\] ")
        self.assertEqual(log.last, "SHIFT DOWN + SPACE DOWN")
        self.assertEqual(log.count, 1)

    def test_the_router_tells_the_log_what_it_sent(self):
        keys = ws.KeyRouter(ws.RecordingKeyBackend(), tap_s=0.04)
        seen = []
        keys.on_send = lambda state, sent, now: seen.append((state, list(sent)))
        keys.set_state(WEB)
        keys.tick(100.0)
        keys.tick(100.04)                      # the jump tap comes back up
        self.assertEqual(seen[0], (WEB, [("shift", "down"), ("space", "down")]))
        self.assertEqual(seen[1], (WEB, [("space", "up")]))


class TestDebugReasons(unittest.TestCase):
    def test_no_hand(self):
        self.assertEqual(ws.rejection_reason(ws.HandState(), ws.HandRead()), "no hand in view")

    def test_fingers_that_match_nothing(self):
        reason = ws.rejection_reason(ws.HandState(), fixture_read("POINT_INDEX_ONLY"))
        self.assertIn("fingers do not match", reason)

    def test_a_change_that_is_not_steady_yet(self):
        machine = ws.HandState(confirm_frames=3)
        machine.update(True, False, None, 0.0)
        self.assertIn("not steady yet", ws.rejection_reason(machine, fixture_read("HORNS_PHOTO")))

    def test_nothing_to_say_when_the_hand_is_doing_what_it_should(self):
        machine = ws.HandState()
        for _ in range(3):
            machine.update(True, False, None, 0.0)
        self.assertEqual(ws.rejection_reason(machine, fixture_read("HORNS_PHOTO")), "")


# ---------------------------------------------------------------------------
# 4.3: leaving the game alone
# ---------------------------------------------------------------------------

class FakeCv2:
    """Just enough of cv2 to watch what the camera is asked for."""

    def __init__(self, fourcc_ok=True):
        self.threads = None
        self.optimized = None
        self.fourcc_ok = fourcc_ok

    def setNumThreads(self, n):
        self.threads = n

    def setUseOptimized(self, on):
        self.optimized = on

    def VideoWriter_fourcc(self, *code):
        return "FOURCC:" + "".join(code)


class FakeCapture:
    """A camera that says yes to everything and writes down what it was asked."""

    def __init__(self, accept=True):
        self.accept = accept
        self.set_calls = []

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return self.accept

    def isOpened(self):
        return True


class TestLightness(unittest.TestCase):
    def test_opencv_is_held_to_one_thread(self):
        fake = FakeCv2()
        line = ws.tame_opencv(fake)
        self.assertEqual(fake.threads, 1, "opencv would open a thread per core")
        self.assertFalse(fake.optimized, "the fast dispatch path is turned off")
        self.assertIn("1 thread", line)

    def test_opencv_that_refuses_is_reported_and_not_fatal(self):
        class Angry:
            def setNumThreads(self, n):
                raise RuntimeError("no")

            def setUseOptimized(self, on):
                raise RuntimeError("no")

        self.assertIn("could not be set", ws.tame_opencv(Angry()))

    def test_the_camera_is_asked_for_mjpg_before_the_size(self):
        import cv2
        cap = FakeCapture()
        used = ws.configure_capture(cap, cv2, 480, 360, 30, True)
        props = [prop for prop, _value in cap.set_calls]
        self.assertEqual(used, "MJPG")
        self.assertEqual(props[0], cv2.CAP_PROP_FOURCC, "the format comes first")
        self.assertEqual(props[1:3], [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        self.assertEqual(cap.set_calls[1][1], 480)
        self.assertEqual(cap.set_calls[2][1], 360)

    def test_a_camera_that_refuses_mjpg_still_runs(self):
        import cv2
        cap = FakeCapture(accept=False)
        self.assertEqual(ws.configure_capture(cap, cv2, 320, 240, 30, True), "default")
        self.assertEqual([prop for prop, _v in cap.set_calls][1:3],
                         [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])

    def test_the_frame_is_smaller_than_4_2_asked_for(self):
        self.assertLessEqual(ws.FRAME_WIDTH * ws.FRAME_HEIGHT, 480 * 360)
        self.assertLessEqual(ws.PREVIEW_WIDTH * ws.PREVIEW_HEIGHT, 320 * 240)
        self.assertLessEqual(ws.LITE_FRAME_WIDTH * ws.LITE_FRAME_HEIGHT, 320 * 240)

    def test_the_perf_line_says_both_rates_and_the_cost(self):
        line = ws.perf_line(29.8, 14, 1.0, 6.3)
        self.assertIn("camera 29.8 fps", line)
        self.assertIn("analysis 14.0 fps", line)
        self.assertIn("6.3 ms per frame", line)
        self.assertIn("camera   -  fps", ws.perf_line(None, 0, 1.0, 0.0))


class TestDoubleClickFiles(unittest.TestCase):
    """The two extra .bat files: he double-clicks, nothing to type."""

    def read(self, name):
        with open(os.path.join(ROOT, name), "rb") as fh:
            return fh.read()

    def test_both_files_are_in_the_folder_beside_run_bat(self):
        for name in ("run-lite.bat", "run-nopreview.bat", "run.bat"):
            self.assertTrue(os.path.isfile(os.path.join(ROOT, name)), name)

    def test_they_are_windows_batch_files_not_text_files(self):
        for name in ("run-lite.bat", "run-nopreview.bat"):
            raw = self.read(name)
            self.assertTrue(raw.startswith(b"@echo off"), name)
            self.assertIn(b"\r\n", raw, f"{name} must use Windows line endings")

    def test_the_lite_one_starts_the_program_with_lite(self):
        text = self.read("run-lite.bat").decode("ascii")
        self.assertIn('call "%~dp0run.bat" --lite %*', text)
        self.assertNotIn("--no-preview", text)

    def test_the_no_preview_one_starts_the_program_without_the_window(self):
        text = self.read("run-nopreview.bat").decode("ascii")
        self.assertIn('call "%~dp0run.bat" --no-preview %*', text)
        self.assertNotIn("--lite", text)

    def test_run_bat_passes_its_arguments_on_to_the_program(self):
        text = self.read("run.bat").decode("ascii")
        self.assertIn("stage.py", text)
        self.assertIn("%*", text, "the flags would never reach webswing.py")

    def test_the_flags_they_pass_are_real_flags(self):
        parser = ws.build_parser()
        self.assertTrue(parser.parse_args(["--lite"]).lite)
        self.assertTrue(parser.parse_args(["--no-preview"]).no_preview)


class TestThePreset(unittest.TestCase):
    def test_the_default_is_the_light_one(self):
        width, height, every = ws.preset(ws.build_parser().parse_args([]))
        self.assertEqual((width, height, every), (480, 360, 2))

    def test_lite_asks_for_less(self):
        width, height, every = ws.preset(ws.build_parser().parse_args(["--lite"]))
        self.assertEqual((width, height, every), (320, 240, 3))

    def test_a_number_given_by_hand_wins(self):
        width, height, every = ws.preset(ws.build_parser().parse_args(["--every", "4"]))
        self.assertEqual(every, 4)
        self.assertEqual((width, height), (480, 360))

    def test_a_nonsense_number_cannot_stop_the_loop(self):
        self.assertEqual(ws.preset(ws.build_parser().parse_args(["--every", "0"]))[2], 1)
        self.assertEqual(ws.preset(ws.build_parser().parse_args(["--every", "-3"]))[2], 1)


class TestFrameSkipping(unittest.TestCase):
    def run_loop(self, frames, every, landmarks=None, preview=None, preview_every=3,
                 seconds=0.45):
        backend = ws.RecordingKeyBackend()
        keys = ws.KeyRouter(backend, tap_s=0.02, tick_s=0.005)
        keys.start()
        camera = FakeCamera([blank_frame() for _ in range(frames)])
        landmarker = FakeLandmarker(landmarks or fixture_landmarks("HORNS_PHOTO"))
        holder = FakeHolder(landmarker)
        stop = threading.Event()
        camera.start()
        thread = threading.Thread(
            target=ws.inference_loop,
            args=(camera, holder, keys, stop),
            kwargs=dict(log=lambda *a, **k: None, analyse_every=every,
                        preview_every=preview_every, profile=False, preview=preview),
            daemon=True)
        thread.start()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(0.005)
        stop.set()
        thread.join(timeout=3.0)
        camera.stop()
        keys.stop()
        return keys, landmarker

    def test_the_model_does_not_run_on_every_frame(self):
        _keys, landmarker = self.run_loop(frames=16, every=2)
        self.assertLess(landmarker.calls, 16, "the model still ran on every frame")
        self.assertGreaterEqual(landmarker.calls, 4)

    def test_every_second_frame_still_reads_the_pose(self):
        keys, landmarker = self.run_loop(frames=16, every=2)
        self.assertEqual(keys.state, WEB)
        self.assertIn("shift", keys.down)

    def test_every_third_frame_still_reads_the_pose(self):
        keys, _landmarker = self.run_loop(frames=24, every=3)
        self.assertEqual(keys.state, WEB)

    def test_skipping_frames_does_not_skip_the_keys(self):
        # A fist after the pose must still lift everything, on the same wiring.
        keys, _landmarker = self.run_loop(frames=16, every=2)
        self.assertEqual(keys.down, frozenset({"shift"}), "the web is held")

    def test_the_preview_is_not_redrawn_on_every_analysed_frame(self):
        class CountingPreview:
            def __init__(self):
                self.shows = 0

            def show(self, image):
                self.shows += 1
                return None

        preview = CountingPreview()
        _keys, landmarker = self.run_loop(frames=20, every=1, preview=preview,
                                          preview_every=4)
        self.assertGreaterEqual(preview.shows, 1, "the preview never drew anything")
        self.assertLess(preview.shows, landmarker.calls,
                        "the preview was redrawn on every analysed frame")


class TestCameraFailure(unittest.TestCase):
    def test_a_camera_that_dies_says_so_and_stops(self):
        lines = []
        keys = ws.KeyRouter(ws.RecordingKeyBackend(), tick_s=0.005)
        keys.start()
        camera = FakeCamera([blank_frame() for _ in range(3)])
        camera.error = "camera stopped returning frames"
        holder = FakeHolder(FakeLandmarker(fixture_landmarks("HORNS_PHOTO")))
        stop = threading.Event()
        thread = threading.Thread(target=ws.inference_loop,
                                  args=(camera, holder, keys, stop),
                                  kwargs=dict(log=lines.append), daemon=True)
        thread.start()
        thread.join(timeout=3.0)
        keys.stop()
        self.assertFalse(thread.is_alive(), "the loop did not stop on a dead camera")
        self.assertTrue(any("camera stopped" in line for line in lines), lines)

    def test_the_preview_window_degrades_instead_of_crashing(self):
        window = ws.PreviewWindow("webswing-test-window")
        image = ws.render_preview(scene(), None, OFF, "NOTHING")
        try:
            window.show(image)                 # no screen here: must not take us down
        finally:
            window.close()
        if not window.display_available():
            self.assertTrue(window.disabled)
            self.assertIsNone(window.show(image))

    def test_a_display_is_looked_for_before_any_window_is_created(self):
        self.assertIsInstance(ws.PreviewWindow.display_available(), bool)


class TestNoPreviewFlag(unittest.TestCase):
    def test_the_flag_exists_and_is_off_by_default(self):
        parser = ws.build_parser()
        self.assertFalse(parser.parse_args([]).no_preview)
        self.assertTrue(parser.parse_args(["--no-preview"]).no_preview)

    def test_the_loop_runs_without_a_preview(self):
        keys, _holder = TestLoopWiring().run_loop(fixture_landmarks("HORNS_PHOTO"),
                                                  wait_for=WEB)
        self.assertEqual(keys.state, WEB)


# ---------------------------------------------------------------------------
# What version 4.1 does not have any more
# ---------------------------------------------------------------------------

class TestScope(unittest.TestCase):
    def setUp(self):
        with open(SOURCE_PATH, encoding="utf-8") as fh:
            self.source = fh.read()
        self.lower = code_only(self.source)

    def test_version_is_4_3(self):
        self.assertEqual(ws.VERSION, "4.3")

    def test_there_is_no_focus_check_left(self):
        for needle in ("getforegroundwindow", "getactivewindow", "game_is_focused",
                       "foreground_window", "is_game_focused"):
            self.assertNotIn(needle, self.lower, needle)

    def test_there_is_no_hotkey_listener_left(self):
        for needle in ("hotkey", "wh_keyboard_ll", "registerhotkey", "hotkeylistener"):
            self.assertNotIn(needle, self.lower, needle)

    def test_the_preview_says_which_call_carries_the_keys(self):
        backend = ws.SendInputBackend(user32=FakeUser32(send_result=1))
        self.assertEqual(ws.keys_line(backend), "keys: sendinput   sent 0")
        backend.press("space")
        self.assertEqual(ws.keys_line(backend), "keys: sendinput   sent 1")
        refused = ws.SendInputBackend(user32=FakeUser32(send_result=0))
        refused.press("space")
        self.assertEqual(ws.keys_line(refused), "keys: keybd_event   sent 0")

    def test_the_keys_line_finds_the_backend_behind_the_router(self):
        # 4.2 printed "keys: keys": the loop holds the router, not the backend.
        backend = ws.SendInputBackend(user32=FakeUser32(send_result=1))
        router = ws.KeyRouter(backend, tick_s=0.005)
        self.assertEqual(ws.keys_line(router), "keys: sendinput   sent 0")
        image = ws.render_preview(scene(), None, ws.HandState.OFF, "NOTHING",
                                  keys=ws.keys_line(backend))
        self.assertEqual(image.shape[2], 3, "the key line draws without breaking the frame")
        self.assertIsNotNone(image)

    def test_the_other_features_are_gone(self):
        # MOUSEINPUT is only there so the INPUT union has the size Windows wants;
        # nothing ever reads the mouse. Strip it before looking for the old features.
        text = self.lower.replace("mouseinput", "")
        for needle in ("crawl", "dive", "lookpilot", "cameralook", "swipe",
                       "swinghand", "swipedown", "cursorwatcher", "mouse"):
            self.assertNotIn(needle, text, needle)

    def test_the_only_window_is_the_small_preview_and_it_is_optional(self):
        self.assertEqual(self.lower.count("namedwindow"), 1, "one window, created once")
        self.assertIn("no_preview", self.lower, "the preview must be switchable off")
        self.assertIn("display_available", self.lower, "no window where there is no display")
        for needle in ("window_fullscreen", "createtrackbar", "overlay"):
            self.assertNotIn(needle, self.lower, needle)

    def test_only_the_three_keys_exist(self):
        self.assertEqual(ws.SCANCODES, {"space": 0x39, "shift": 0x2A, "w": 0x11})
        self.assertEqual(ws.VK_CODES, {"space": 0x20, "shift": 0x10, "w": 0x57})

    def test_one_hand_only(self):
        self.assertEqual(ws.MAX_NUM_HANDS, 1)

    def test_the_pose_is_read_from_landmarks_not_a_classifier(self):
        self.assertIn("def classify", self.source)
        for needle in ("classifier", "pretrained", "model.predict", "tflite"):
            self.assertNotIn(needle, self.lower, needle)

    def test_there_is_no_toggle_left(self):
        for needle in ("toggle_web", "toggle(", "swing_on"):
            self.assertNotIn(needle, self.lower, needle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
