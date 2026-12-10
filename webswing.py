"""
Web Swing - hand gestures to the keys of Marvel's Spider-Man Remastered.

Five things his hand can do, all of them keys he would press by hand:

    open hand pushed forward    holds W      (walk)
    flat palm held level        holds W      (wall crawl - the game crawls by
                                              moving into the wall)
    closed fist                 holds Space  (jump - the fist stays closed as
                                              long as he wants to hold the jump)
    index + pinky up            Space once, then holds Shift (web swing), and
                                              opening the hand drops the web on
                                              that frame so the arc is his
    a fast drop of an open hand taps X       (dive)

The poses cannot collide: a fist is never a swing, opening the hand out of a
fist lets Space go before anything else is pressed, a dive never fires while a
swing or a fist is using the hand, and one hand can only hold one of them at a
time. The preview says which one it has read ("SEES: ...") so a missed gesture
has a reason on screen.

His other hand turns the camera. There is nothing to set up: the tool watches
how he moves for the first couple of seconds and takes the centre, the range and
the speed from that, and it always gives way to the real mouse. One hand is
enough - whichever hand is not making a gesture turns the view. F7 makes it
watch again if it ever feels off.

Hotkeys (work anywhere, including with the game in front):
    F6   sound on / off
    F7   learn my hand again
    F8   show / hide the camera preview
    F9   pause / resume the whole tool
    F10  quit

The CONFIG block below is the tool's own starting point, not a list of things to
tune: the defaults are what a fresh install uses and what he should never need
to open.
"""

from __future__ import annotations

import argparse
import ctypes
import io
import math
import os
import sys
import threading
import time
import urllib.request
import wave

import numpy as np

# ---------------------------------------------------------------------------
# CONFIG - every tunable number lives here
# ---------------------------------------------------------------------------

VERSION = "3.0"

# --- camera ---
CAMERA_INDEX = 0            # 0 = first webcam. Use --list-cameras to find another.
FRAME_WIDTH = 640           # what the camera is asked for
FRAME_HEIGHT = 480
CAPTURE_FPS = 30            # hard cap on the capture loop (a real sleep, never a spin)
CAMERA_BACKEND = "dshow"    # "dshow" (Windows, low latency) or "any"

# --- what the hand model sees ---
INFER_WIDTH = 320           # the frame is downscaled to this before the model runs.
INFER_HEIGHT = 240          # 320x240 is plenty for hand pose and is the main CPU saving.
MAX_NUM_HANDS = 1
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# --- the keys ---
SEND_JUMP = True            # False = only press the swing key, jump yourself
KEY_JUMP = "space"      # a closed fist holds it down
KEY_SWING = "shift"     # the web-shooter pose holds it down
KEY_WALK = "w"          # an open hand pushed forward holds it down
KEY_DIVE = "x"          # a fast drop of the hand taps it (the game's Perch/Dive)
KEY_SEND_MODE = "scancode"  # "scancode" (works with most games) or "vk"
JUMP_TO_SWING_DELAY_MS = 220    # Space up -> Shift down (~7 game frames at 30 fps)
TAP_HOLD_MS = 30                # Space is one tap: down this long, then up. Never held.
SWING_MIN_HOLD_MS = 250         # once Space is out, Shift holds at least this long
SWING_MAX_HOLD_MS = 20000       # safety cap: Shift can never stay down longer than this
SWING_RESUME_S = 1.0            # the pose back within this long continues the same swing
SWING_WALK_LOCKOUT_S = 0.5      # no walk for this long after a swing ends

# --- left hand: camera look ---
# Nothing here is for him to tune. The tool watches how he actually moves his hand
# for the first couple of seconds and takes its centre, its range, its dead zone
# and its speed from that; F7 makes it watch again.
CAMERA_LOOK_ON_START = True     # on from the start: he should not have to switch it on
LOOK_MODE = "stick"             # "stick" = hold the hand off centre and keep turning,
                                # "direct" = the hand is a mouse: move it, the view moves
LOOK_LEARN_S = 2.0              # watch him this long before the view goes live
LOOK_LEARN_MIN_SAMPLES = 12     # ... and this many frames of it
LOOK_RANGE_MIN = 0.08           # full speed no closer than this to the centre (of the frame)
LOOK_RANGE_MAX = 0.40           # ... and no further, however wildly he waves
LOOK_RANGE_SHARE = 0.85         # of the travel he actually uses, this much is full speed
LOOK_DEAD_SHARE = 0.12          # the still circle is this much of his range
LOOK_DEAD_MIN = 0.02            # ... and never smaller than this
LOOK_CENTRE_WINDOW_S = 0.5      # where his hand starts out is the middle of the view
LOOK_HOLD_LAST_S = 0.25         # a dropped detection frame keeps the hand where it was
LOOK_MAX_SPEED = 1400.0         # mouse pixels per second at full deflection
LOOK_CURVE = 1.0                # 1.0 = linear, above 1 = finer near the centre
LOOK_GAIN = 1600.0              # direct mode: mouse pixels for a full frame width of hand travel
LOOK_MOVE_DEAD_ZONE = 0.004     # direct mode: hand wobble smaller than this is ignored
LOOK_DIRECT_SHARE = 0.45        # direct mode: how much of the pending move goes out per tick
LOOK_SMOOTHING = 0.45           # 0 = frozen, 1 = raw and jittery (stick mode)
LOOK_MAX_STEP = 120             # hard cap on pixels moved in one tick
LOOK_INVERT_X = True            # a camera image is mirrored relative to you
LOOK_INVERT_Y = False
LOOK_HZ = 90                    # the look is injected on its own thread at this rate
CURSOR_TOLERANCE = 3            # pointer drift in pixels that is not "he moved the mouse"
LOOK_RECENTER_AFTER_S = 0.75    # hand out of view this long -> learn the new spot on return
LOOK_YIELD_MS = 500             # hand look pauses this long after real mouse movement
SWAP_HANDEDNESS = True          # the model's left/right labels assume a mirrored image

# --- a fast drop of the hand: dive ---
DIVE_TAP_MS = 40            # the dive key is a press, not a hold
DIVE_COOLDOWN_MS = 800      # one dive per swipe, and not again for this long
DIVE_SWIPE_SHARE = 0.20     # a drop of this much of the frame height ...
DIVE_SWIPE_WINDOW_S = 0.22  # ... inside this long is a swipe, not a drift

# --- a flat palm: wall crawl ---
CRAWL_FRAMES = 4            # frames the palm has to hold its place before it counts as still
CRAWL_CONFIRM_FRAMES = 2    # ... and then this many frames of it before the walk key
PALM_FLAT_MIN = 0.78        # how far the palm has to face the floor
CRAWL_STILL_SHARE = 0.035   # ... and it has to hold still this much of the frame
EDGE_MARGIN = 0.10          # a hand this close to the frame edge is leaving it
DIVE_WALK_QUIET_S = 0.5     # after a dive the walk stays off while the hand falls
DIVE_AFTER_SWING_S = 0.45   # letting go of a swing and dropping the hand is not a dive

# --- the three gestures ---
WALK_NEAR_SCALE = 1.35      # "pushed forward" = the hand reads this much bigger than usual
FIST_FRAMES = 2             # frames a fist has to agree before jump moves
WALK_FRAMES = 2             # frames an open hand has to agree before walk moves
PALM_BASELINE_SAMPLES = 240 # how much history "how big his hand usually looks" keeps

# --- firing rules ---
CONFIRM_FRAMES = 2          # consecutive frames that must agree before firing
COOLDOWN_MS = 600           # minimum gap between two swings
RELEASE_MS = 120            # pose gone this long -> let go of the swing key
REARM_MS = 250              # pose gone this long -> the next swing is allowed
# The two above are what those come to at CAPTURE_FPS. The real rule is in frames,
# so a slower camera (or a slower model) widens the window instead of turning a
# dropped detection frame into a broken swing.
RELEASE_FRAMES = 3
REARM_FRAMES = 6
STALE_FRAME_RELEASE_S = 0.5 # no new frame this long -> treat the pose as gone
SLOW_FRAME_MS = 150         # a frame slower than this gets a line in the console
TUNE_EVERY_S = 2.0          # how often the camera rate re-decides what it can afford

# --- gesture geometry (degrees / ratios) ---
EXTENDED_MIN_ANGLE = 150.0  # finger counts as straight above this bend angle at the knuckle
EXTENDED_MIN_RATIO = 1.10   # tip must be this much further from the wrist than the knuckle
FOLDED_MAX_ANGLE = 105.0    # finger counts as folded below this bend angle at the knuckle
FOLDED_MAX_RATIO = 1.02     # or if the tip is no further from the wrist than the knuckle
MIN_PALM_FRACTION = 0.066   # ignore hands smaller than this fraction of the frame width

# --- focus guard ---
REQUIRE_GAME_FOCUS = True   # only fire while the game window is in front
FOCUS_CHECK_INTERVAL_MS = 150   # how often the foreground window is re-read
FOCUS_FRESH_MS = 100        # ... and the fastest it is re-read while the pose is showing
GAME_WINDOW_KEYWORDS = ("spiderman", "spider-man", "marvel's spider")

# --- preview window ---
SHOW_PREVIEW_ON_START = True
PREVIEW_SCALE = 1.0
DRAW_LANDMARKS = True
MIRROR_PREVIEW = True       # show the preview like a mirror
FIRE_FLASH_MS = 260         # how long "FIRE" stays on screen
UI_REFRESH_HZ = 20          # preview redraw rate while the window is visible
BENCH_SECONDS = 8           # how long --bench measures for

# --- hotkeys ---
HOTKEY_TOGGLE_PREVIEW = "f8"
HOTKEY_TOGGLE_PAUSE = "f9"
HOTKEY_QUIT = "f10"
HOTKEY_TOGGLE_LOOK = "f7"
HOTKEY_TOGGLE_SOUND = "f6"

# --- the fun layer (one switch turns all of it off) ---
FUN = True                  # False = the bare tool: no sound, no ring, no combo, no summary
SOUND_ON = False            # the game has its own audio, so the thwip starts muted (F6)
SOUND_VOLUME = 0.65         # 0.0 - 1.0, baked into the samples (winsound has no volume)
SOUND_MS = 180              # how long the sound lasts
SOUND_SAMPLE_RATE = 22050
SOUND_START_HZ = 1700       # where the pitch sweep starts
SOUND_END_HZ = 240          # and where it lands
COOLDOWN_RING = True        # the arc that fills while the cooldown drains
COMBO_ON = True             # swings close together build a combo
COMBO_WINDOW_S = 3.0        # a swing this soon after the last one keeps the combo alive
COMBO_SHOW_MS = 800         # how long the big combo number stays on screen
COMBO_FADE_MS = 300         # the last of those milliseconds are the fade out
NOT_FOCUSED_WARNING = True  # amber border + a line saying the game is not in front
SESSION_SUMMARY = True      # a short Arabic summary when the tool quits

# --- model ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(BASE_DIR, "assets")
MODEL_FILENAME = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_DELEGATE = "cpu"      # "cpu" always works. "gpu" is worth one try: if this
                            # build cannot do it, the tool says so and carries on
                            # with the CPU.


# ---------------------------------------------------------------------------
# Hand geometry
# ---------------------------------------------------------------------------

WRIST = 0
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}
FINGER_ORDER = ("index", "middle", "ring", "pinky")

EXTENDED = "extended"
FOLDED = "folded"
AMBIGUOUS = "ambiguous"

# what a hand is doing, as far as the tool is concerned
SHAPE_POSE = "pose"         # index and pinky up: swing
SHAPE_FIST = "fist"         # closed: jump
SHAPE_OPEN = "open"         # all four up: walk, once it is pushed forward
SHAPE_WALK = "walk"         # open and pushed forward
SHAPE_CRAWL = "crawl"       # open and held flat: wall crawl
SHAPE_OTHER = "other"       # anything else: free to turn the camera
GESTURE_SHAPES = (SHAPE_POSE, SHAPE_FIST, SHAPE_CRAWL, SHAPE_WALK)


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _angle_at(a, b, c) -> float:
    """Angle in degrees at point b, between b->a and b->c. 180 = perfectly straight."""
    v1x, v1y = float(a[0]) - float(b[0]), float(a[1]) - float(b[1])
    v2x, v2y = float(c[0]) - float(b[0]), float(c[1]) - float(b[1])
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cosv = (v1x * v2x + v1y * v2y) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosv))))


def landmarks_to_points(landmarks, frame_w: int, frame_h: int) -> np.ndarray:
    """Normalized landmarks -> 21x2 pixel coordinates (aspect ratio preserved)."""
    pts = np.empty((21, 2), dtype=np.float64)
    for i in range(21):
        lm = landmarks[i]
        pts[i, 0] = float(lm.x) * frame_w
        pts[i, 1] = float(lm.y) * frame_h
    return pts


def landmarks_to_points3(landmarks, frame_w: int, frame_h: int) -> np.ndarray:
    """Normalized landmarks -> 21x3 points, depth kept.

    MediaPipe's z is roughly in the same units as x, so it is scaled by the
    frame width. That is not a measurement in millimetres, but it is enough to
    tell which way the palm is facing.
    """
    pts = np.empty((21, 3), dtype=np.float64)
    for i in range(21):
        lm = landmarks[i]
        pts[i, 0] = float(lm.x) * frame_w
        pts[i, 1] = float(lm.y) * frame_h
        pts[i, 2] = float(getattr(lm, "z", 0.0) or 0.0) * frame_w
    return pts


def palm_normal(pts3) -> np.ndarray:
    """Unit vector out of the palm, or zeros when the hand is edge-on."""
    wrist = np.asarray(pts3[WRIST], dtype=np.float64)
    a = np.asarray(pts3[INDEX_MCP], dtype=np.float64) - wrist
    b = np.asarray(pts3[PINKY_MCP], dtype=np.float64) - wrist
    n = np.cross(a, b)
    norm = float(np.linalg.norm(n))
    if norm < 1e-6:
        return np.zeros(3)
    return n / norm


def near_edge(centre, margin: float = EDGE_MARGIN) -> bool:
    """True when the middle of the hand is close enough to the frame edge that
    the hand is leaving (or entering) the picture."""
    x, y = float(centre[0]), float(centre[1])
    return x <= margin or x >= 1.0 - margin or y <= margin or y >= 1.0 - margin


def palm_is_flat(normal) -> bool:
    """True when the palm faces the floor (or the ceiling): the hand is level.

    Which of the two it faces depends on which hand it is, and it does not
    matter: a hand held flat is the wall-crawl gesture either way.
    """
    return abs(float(normal[1])) >= PALM_FLAT_MIN


def finger_state(pts: np.ndarray, finger: str) -> tuple[str, float, float]:
    """Classify one finger from knuckle geometry. Returns (state, bend_angle, reach_ratio)."""
    mcp, pip, tip = FINGERS[finger]
    bend = _angle_at(pts[mcp], pts[pip], pts[tip])
    d_pip = _dist(pts[WRIST], pts[pip])
    d_tip = _dist(pts[WRIST], pts[tip])
    reach = (d_tip / d_pip) if d_pip > 1e-6 else 0.0

    if bend >= EXTENDED_MIN_ANGLE and reach >= EXTENDED_MIN_RATIO:
        return EXTENDED, bend, reach
    if bend <= FOLDED_MAX_ANGLE or reach <= FOLDED_MAX_RATIO:
        return FOLDED, bend, reach
    return AMBIGUOUS, bend, reach


def palm_size(pts: np.ndarray) -> float:
    """Rough hand size in pixels: wrist to middle knuckle."""
    return _dist(pts[WRIST], pts[MIDDLE_MCP])


class HandVerdict:
    """Result of reading one frame."""

    __slots__ = ("hand_present", "is_web_shooter", "is_fist", "is_open", "shape",
                 "palm_px", "fingers", "detail")

    def __init__(self, hand_present=False, is_web_shooter=False, palm_px=0.0,
                 fingers=None, detail="", is_fist=False, is_open=False,
                 shape=SHAPE_OTHER):
        self.hand_present = hand_present
        self.is_web_shooter = is_web_shooter
        self.is_fist = is_fist
        self.is_open = is_open
        self.shape = shape
        self.palm_px = palm_px
        self.fingers = fingers or {}
        self.detail = detail


def classify(pts: np.ndarray | None, frame_width: int = FRAME_WIDTH) -> HandVerdict:
    """Read a hand pose. True only for index up + pinky up + middle and ring folded."""
    if pts is None or len(pts) < 21:
        return HandVerdict()
    size = palm_size(pts)
    if size < MIN_PALM_FRACTION * frame_width:
        return HandVerdict(hand_present=True, palm_px=size, detail="hand too far")

    states = {}
    detail = []
    for name in FINGER_ORDER:
        state, bend, reach = finger_state(pts, name)
        states[name] = state
        detail.append(f"{name}={state}({bend:.0f}deg,{reach:.2f})")

    web = (states["index"] == EXTENDED
           and states["pinky"] == EXTENDED
           and states["middle"] == FOLDED
           and states["ring"] == FOLDED)
    folded = all(states[name] == FOLDED for name in FINGER_ORDER)
    open_hand = all(states[name] == EXTENDED for name in FINGER_ORDER)
    # the order is the priority: a hand that could be read two ways is a swing
    # first, then a fist, then an open hand. A fist is never a swing.
    if web:
        shape = SHAPE_POSE
    elif folded:
        shape = SHAPE_FIST
    elif open_hand:
        shape = SHAPE_OPEN
    else:
        shape = SHAPE_OTHER
    return HandVerdict(hand_present=True, is_web_shooter=web, palm_px=size,
                       fingers=states, detail=" ".join(detail),
                       is_fist=shape == SHAPE_FIST, is_open=shape == SHAPE_OPEN,
                       shape=shape)


# ---------------------------------------------------------------------------
# Firing state machine
# ---------------------------------------------------------------------------

class GestureStateMachine:
    """Turns a held pose into one jump-and-swing, and letting go into letting go.

    The pose is an engagement, not a repeated trigger. It fires once when
    CONFIRM_FRAMES frames agree, then stays held for as long as the pose is
    there: the swing key is his to hold, not a timer's. The pose has to be gone
    for RELEASE_MS before the key is let go, and for REARM_MS before a new swing
    is allowed. That hysteresis is what stops a flicker in detection from
    cutting his swing short or starting a second one, and coming out of the pose
    never fires by itself.
    """

    ARMED = "ARMED"
    HELD = "HELD"

    def __init__(self, confirm_frames=CONFIRM_FRAMES, cooldown_ms=COOLDOWN_MS,
                 release_ms=RELEASE_MS, rearm_ms=REARM_MS,
                 release_frames=RELEASE_FRAMES, rearm_frames=REARM_FRAMES,
                 commit_ms=JUMP_TO_SWING_DELAY_MS + 80,
                 resume_s=SWING_RESUME_S):
        self.confirm_frames = max(1, int(confirm_frames))
        self.cooldown_s = max(0.0, float(cooldown_ms) / 1000.0)
        self.release_frames = max(1, int(release_frames))
        self.rearm_frames = max(1, int(rearm_frames))
        self.release_s = max(0.0, float(release_ms) / 1000.0)
        self.rearm_s = max(self.release_s, float(rearm_ms) / 1000.0)
        self.state = self.ARMED
        self.confirm_count = 0
        self.absent_since = None
        self.ready_at = 0.0
        self.cooldown_until = 0.0
        self.last_fire_at = -1e9
        self.held_at = 0.0
        self.fire_count = 0
        # a swing is a pair of keys. Until both have gone out, letting go must not
        # leave the jump on its own, so the release waits for the pair to finish
        self.commit_s = max(0.0, float(commit_ms) / 1000.0)
        self.resume_s = max(0.0, float(resume_s))
        self.released_at = None
        self.release_wanted = False
        self.resumed = 0

    @property
    def held(self) -> bool:
        return self.state == self.HELD

    def reset(self, now=None):
        """Forget the pose. With `now`, a pose already in front must be re-shown."""
        self.state = self.ARMED
        self.confirm_count = 0
        self.absent_since = None
        self.cooldown_until = 0.0
        self.released_at = None
        self.release_wanted = False
        self.ready_at = 0.0 if now is None else now + self.rearm_s

    def release(self, now: float):
        """Let the swing go this instant: he spread his fingers to drop the web.

        The normal release waits for the pose to be gone for a few frames, which
        is right for a flicker and wrong for this: when he opens his hand on
        purpose he wants the web let go on that frame, so the arc is his.

        One exception, and it is the whole reason this is not a plain flag: the
        swing is two keys, jump then the web. Opening the hand inside that first
        quarter of a second would send the jump and cancel the web, which is the
        bug he reported. So the release is held until the pair has gone out.
        """
        if self.state != self.HELD:
            return
        if now - self.held_at < self.commit_s:
            self.release_wanted = True
            return
        self._let_go(now)

    def _let_go(self, now: float):
        self.state = self.ARMED
        self.absent_since = None
        self.confirm_count = 0
        self.ready_at = now + self.rearm_s
        self.released_at = now
        self.release_wanted = False

    def adapt_to_frame_interval(self, dt: float):
        """Hold the same number of frames, whatever rate the frames arrive at.

        A dropped detection frame is one frame either way: at 15 frames a second
        the pose has to be gone for longer in milliseconds to count as gone, and
        that is what this keeps right without him touching anything.
        """
        dt = min(max(float(dt), 1.0 / 120.0), 1.0)
        self.release_s = min(max(self.release_frames * dt, 0.06), 0.40)
        self.rearm_s = min(max(self.rearm_frames * dt, self.release_s), 0.80)

    def cooldown_left(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)

    def hold_for(self, now: float) -> float:
        """How long the pose has been held, 0 when it is not."""
        return max(0.0, now - self.held_at) if self.held else 0.0

    def update(self, gesture_present: bool, now: float) -> bool:
        """Feed one frame. Returns True on the single frame a swing starts."""
        if gesture_present:
            self.absent_since = None
            if self.state == self.HELD:
                self.confirm_count = 0
                return False
            if self.released_at is not None and now - self.released_at <= self.resume_s:
                # the pose came back inside the resume window: that is the same
                # swing carrying on, not a new one, so it must not jump again
                self.state = self.HELD
                self.held_at = now
                self.released_at = None
                self.resumed += 1
                return False
            if now < self.ready_at or now < self.cooldown_until:
                self.confirm_count = 0
                return False
            self.confirm_count += 1
            if self.confirm_count >= self.confirm_frames:
                self.confirm_count = 0
                self.state = self.HELD
                self.held_at = now
                self.last_fire_at = now
                self.cooldown_until = now + self.cooldown_s
                self.fire_count += 1
                return True
            return False

        self.confirm_count = 0
        if self.absent_since is None:
            self.absent_since = now
        absent_for = now - self.absent_since
        if self.state == self.HELD and now - self.held_at >= self.commit_s:
            if self.release_wanted or absent_for >= self.release_s:
                self._let_go(now)
        return False


# ---------------------------------------------------------------------------
# Key sending
# ---------------------------------------------------------------------------

SCANCODES = {
    "space": 0x39, "shift": 0x2A, "lshift": 0x2A, "ctrl": 0x1D, "alt": 0x38,
    "enter": 0x1C, "tab": 0x0F, "esc": 0x01,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14, "y": 0x15, "u": 0x16,
    "i": 0x17, "o": 0x18, "p": 0x19, "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21,
    "g": 0x22, "h": 0x23, "j": 0x24, "k": 0x25, "l": 0x26, "z": 0x2C, "x": 0x2D,
    "c": 0x2E, "v": 0x2F, "b": 0x30, "n": 0x31, "m": 0x32,
}
VK_CODES = {
    "space": 0x20, "shift": 0x10, "lshift": 0xA0, "ctrl": 0x11, "alt": 0x12,
    "enter": 0x0D, "tab": 0x09, "esc": 0x1B,
}
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK_CODES[_c] = ord(_c.upper())


class KeyBackend:
    """Interface: press/release a named key."""

    def press(self, key: str) -> None:
        raise NotImplementedError

    def release(self, key: str) -> None:
        raise NotImplementedError

    def release_all(self) -> None:
        pass


class RecordingKeyBackend(KeyBackend):
    """Test double: records events against a clock instead of touching the keyboard."""

    def __init__(self, clock=None):
        self.events = []
        self._clock = clock

    def _now(self) -> float:
        return self._clock.now() if self._clock is not None else 0.0

    def press(self, key):
        self.events.append((key, "down", self._now()))

    def release(self, key):
        self.events.append((key, "up", self._now()))


class MouseBackend:
    """Interface: move the pointer by a relative amount, like a real mouse."""

    def move(self, dx: int, dy: int) -> None:
        raise NotImplementedError


class RecordingMouseBackend(MouseBackend):
    """Test double."""

    def __init__(self):
        self.moves = []

    def move(self, dx, dy):
        self.moves.append((dx, dy))


class WindowsInputBackend(KeyBackend, MouseBackend):
    """SendInput for both keys (scancodes) and relative mouse motion.

    Scancodes are the path DirectInput games read; MOUSEEVENTF_MOVE is the same
    input a real mouse produces, so the game cannot tell the two apart.
    """

    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_SCANCODE = 0x0008
    MOUSEEVENTF_MOVE = 0x0001
    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1

    def __init__(self, mode: str = KEY_SEND_MODE):
        if sys.platform != "win32":
            raise RuntimeError("input sending needs Windows")
        from ctypes import wintypes

        self.mode = mode if mode in ("scancode", "vk") else "scancode"
        self._held = set()

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                        ("wParamH", wintypes.WORD)]

        class _INPUTUNION(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

        self._KEYBDINPUT = KEYBDINPUT
        self._MOUSEINPUT = MOUSEINPUT
        self._INPUT = INPUT
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT),
                                           ctypes.c_int)
        self._user32.SendInput.restype = wintypes.UINT

    def _send(self, inp) -> None:
        sent = self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))
        if sent != 1:
            raise OSError(f"SendInput failed (error {ctypes.get_last_error()})")

    def _send_key(self, key: str, up: bool) -> None:
        name = key.lower()
        if name not in SCANCODES and name not in VK_CODES:
            raise ValueError(f"unknown key: {key}")
        flags = self.KEYEVENTF_KEYUP if up else 0
        if self.mode == "scancode":
            scan, vk = SCANCODES.get(name, 0), 0
            flags |= self.KEYEVENTF_SCANCODE
        else:
            scan, vk = 0, VK_CODES.get(name, 0)
        inp = self._INPUT(type=self.INPUT_KEYBOARD)
        inp.u.ki = self._KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0,
                                    dwExtraInfo=None)
        self._send(inp)
        if up:
            self._held.discard(name)
        else:
            self._held.add(name)

    def press(self, key: str) -> None:
        self._send_key(key, up=False)

    def release(self, key: str) -> None:
        self._send_key(key, up=True)

    def move(self, dx: int, dy: int) -> None:
        dx, dy = int(dx), int(dy)
        if dx == 0 and dy == 0:
            return
        inp = self._INPUT(type=self.INPUT_MOUSE)
        inp.u.mi = self._MOUSEINPUT(dx=dx, dy=dy, mouseData=0,
                                    dwFlags=self.MOUSEEVENTF_MOVE, time=0,
                                    dwExtraInfo=None)
        self._send(inp)

    def release_all(self) -> None:
        for name in list(self._held):
            try:
                self._send_key(name, up=True)
            except OSError:
                pass


class KeyRouter:
    """The only thing that touches the keyboard. Three keys, one owner.

    The frame loop only says what he is doing right now - walking, a closed
    fist, the swing pose - and this thread turns that into presses in a fixed
    order, so two gestures can never fight over a key:

      * everything that has to come up comes up first, in this order: the swing
        key, then jump, then walk;
      * nothing goes down in the same tick something came up, so the game
        always sees the release;
      * jump is down for exactly as long as the fist is closed, except for the
        one tap the swing needs before its key goes down;
      * a swing is one pair of keys, not two decisions: the moment the jump is
        tapped the web is committed, so it goes down on schedule whatever the
        hand does next. A jump on its own is the bug he reported, and it cannot
        happen from here any more;
      * a closed fist cancels a swing in flight, so the pose can never leave
        jump stuck down from a fist.
    """

    SWING_IDLE = "idle"
    SWING_PENDING = "pending"     # jump tapped, the web is on its way
    SWING_HELD = "held"           # the web key is down

    def __init__(self, backend: KeyBackend, tick_s: float = 0.01,
                 jump_key: str = KEY_JUMP, swing_key: str = KEY_SWING,
                 walk_key: str = KEY_WALK, tap_ms: int = TAP_HOLD_MS,
                 delay_ms: int = JUMP_TO_SWING_DELAY_MS,
                 max_hold_ms: int = SWING_MAX_HOLD_MS,
                 dive_key: str = KEY_DIVE, dive_tap_ms: int = DIVE_TAP_MS,
                 dive_cooldown_ms: int = DIVE_COOLDOWN_MS,
                 min_hold_ms: int = SWING_MIN_HOLD_MS):
        self.backend = backend
        self.jump_key = jump_key
        self.swing_key = swing_key
        self.walk_key = walk_key
        self.dive_key = dive_key
        self.dive_tap_s = dive_tap_ms / 1000.0
        self.dive_cooldown_s = dive_cooldown_ms / 1000.0
        self._dive = False
        self._dive_until = None
        self._dive_next = 0.0
        self.tick_s = max(0.002, float(tick_s))
        self.tap_s = tap_ms / 1000.0
        self.delay_s = delay_ms / 1000.0
        self.max_hold_s = max_hold_ms / 1000.0
        self.min_hold_s = max(0.0, min_hold_ms / 1000.0)
        self._swing_phase = self.SWING_IDLE
        self._release_wanted = False
        self._release = False
        self._resume_ok = True
        self.down = set()
        self.events = []
        self.sent = 0
        self._walk = False
        self._fist = False
        self._swing = False
        self._fire = False
        self._tap_until = None
        self._swing_at = None
        self._shift_from = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="keys", daemon=True)

    # -- what the frame loop says ------------------------------------------

    def request(self, walk: bool = False, fist: bool = False, swing: bool = False,
                fire: bool = False, dive: bool = False, release: bool = False):
        """Say what he is doing now. Never blocks, never sends anything itself."""
        with self._lock:
            self._walk = bool(walk)
            self._fist = bool(fist)
            self._swing = bool(swing)
            if fire:
                self._fire = True
            if dive:
                self._dive = True
            if release:
                self._release = True

    @property
    def keys_down(self) -> set:
        with self._lock:
            return set(self.down)

    @property
    def swing_phase(self) -> str:
        """For the diagnostic line: idle, pending (jump out, web on its way) or held."""
        with self._lock:
            return self._swing_phase

    # -- the decision ------------------------------------------------------

    def tick(self, now: float) -> None:
        with self._lock:
            walk, fist, swing = self._walk, self._fist, self._swing
            fire, self._fire = self._fire, False
            release, self._release = self._release, False
            if fire:
                # the jump and the web are one gesture: tapping the jump commits
                # the pair, and nothing he does in the next quarter of a second
                # takes the web back off it
                self._tap_until = now + self.tap_s
                self._swing_at = now + self.tap_s + self.delay_s
                self._swing_phase = self.SWING_PENDING
                self._release_wanted = False
                self._resume_ok = True
            if release and self.swing_key not in self.down:
                # he let go before the web key was down: the pair still finishes,
                # and the release lands the moment it has been held long enough
                self._release_wanted = True
            if self.swing_key in self.down and now - self._shift_from >= self.max_hold_s:
                self._tap_until = None                        # safety cap
                self._swing_at = None
                self._swing_phase = self.SWING_IDLE
                self._resume_ok = False
            want_tap = self._tap_until is not None and now < self._tap_until and not fist
            want_jump = fist
            want_shift = False
            if self._swing_phase == self.SWING_PENDING:
                # never in the same tick the jump comes up: the game has to see it
                if self._swing_at is not None and now >= self._swing_at \
                        and self.jump_key not in self.down:
                    want_shift = True
            elif self._swing_phase == self.SWING_HELD:
                if fist:
                    want_shift = False       # the fist is the jump: never both at once
                elif now - self._shift_from < self.min_hold_s:
                    want_shift = True        # the pair always completes
                elif self._release_wanted or not swing:
                    want_shift = False
                else:
                    want_shift = True
            elif swing and not fist and self._resume_ok:
                # the pose came back inside the resume window: the same swing
                # carries on, with no second jump
                want_shift = True
            want_walk = (walk and not fist and not swing and not want_tap
                         and not want_shift)

            # 1. everything that has to come up, in this order
            released = False
            if self.dive_key in self.down and (self._dive_until is None
                                               or now >= self._dive_until):
                self._send(self.dive_key, up=True)
                self._dive_until = None
                released = True
            if self.swing_key in self.down and not want_shift:
                self._send(self.swing_key, up=True)
                self._swing_phase = self.SWING_IDLE
                self._release_wanted = False
                released = True
            if self.jump_key in self.down and not (want_jump or want_tap):
                self._send(self.jump_key, up=True)
                released = True
            if self.walk_key in self.down and not want_walk:
                self._send(self.walk_key, up=True)
                released = True
            if released:
                return          # nothing goes down in the tick something came up

            # 2. and then what has to go down: jump, then the swing, then walk
            if (want_jump or want_tap) and self.jump_key not in self.down:
                self._send(self.jump_key, up=False)
            if want_shift and self.swing_key not in self.down \
                    and self.jump_key not in self.down:
                self._send(self.swing_key, up=False)
                self._shift_from = now
                self._swing_phase = self.SWING_HELD
                self._swing_at = None
            if want_walk and self.walk_key not in self.down:
                self._send(self.walk_key, up=False)
            if self._dive and now >= self._dive_next:
                self._dive = False
                self._dive_until = now + self.dive_tap_s
                self._dive_next = now + self.dive_cooldown_s
                if self.dive_key not in self.down:
                    self._send(self.dive_key, up=False)

    def _send(self, key: str, up: bool) -> None:
        if up:
            self.down.discard(key)
        else:
            self.down.add(key)
        self.sent += 1
        self.events.append((time.monotonic(), key, "up" if up else "down"))
        self.backend.press(key) if not up else self.backend.release(key)

    # -- the thread --------------------------------------------------------

    def _run(self) -> None:
        next_tick = time.monotonic()
        while not self._stop.is_set():
            try:
                self.tick(time.monotonic())
            except Exception as exc:      # a send error must never kill the thread
                print(f"[webswing] key send failed: {exc}", file=sys.stderr)
                try:
                    self.release_all()
                except Exception:
                    pass
            next_tick += self.tick_s
            slack = next_tick - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            else:
                next_tick = time.monotonic()

    def start(self) -> None:
        self._thread.start()

    def release_all(self) -> None:
        with self._lock:
            self._tap_until = None
            self._swing_at = None
            self._swing_phase = self.SWING_IDLE
            self._release_wanted = False
            self._release = False
            self._resume_ok = False
            self._dive = False
            self._dive_until = None
            for key in list(self.down):
                try:
                    self._send(key, up=True)
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        self.release_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


# ---------------------------------------------------------------------------
# Foreground window guard
# ---------------------------------------------------------------------------

def _normalize_title(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def title_matches(title: str, keywords=GAME_WINDOW_KEYWORDS) -> bool:
    if not title:
        return False
    norm = _normalize_title(title)
    for kw in keywords:
        nkw = _normalize_title(kw)
        if nkw and nkw in norm:
            return True
    return False


def foreground_window_title() -> str:
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 2)
        user32.GetWindowTextW(hwnd, buf, length + 2)
        return buf.value
    except Exception:
        return ""


def game_is_focused(keywords=GAME_WINDOW_KEYWORDS) -> bool:
    return title_matches(foreground_window_title(), keywords)


# ---------------------------------------------------------------------------
# Global hotkeys
# ---------------------------------------------------------------------------

class HotkeyBackend:
    """Interface over a system-wide hotkey source."""

    failed = {}

    def add(self, key: str, callback) -> object:
        raise NotImplementedError

    def start(self) -> None:
        pass

    def remove(self, handle) -> None:
        pass

    def stop(self) -> None:
        pass


HOTKEY_VK = {f"f{n}": 0x6F + n for n in range(1, 13)}


class WindowsHotkeyBackend(HotkeyBackend):
    """RegisterHotKey plus a GetMessage loop on its own thread.

    The OS owns the hotkey and posts WM_HOTKEY to the registering thread, so
    there is no hook and no Python anywhere in the input path. The cost is zero
    per keystroke, and the four keys are taken system-wide while the tool runs.
    """

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012
    MOD_NOREPEAT = 0x4000   # holding the key down must not toggle over and over

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("hotkeys need Windows")
        from ctypes import wintypes

        class MSG(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("message", wintypes.UINT),
                        ("wParam", wintypes.WPARAM), ("lParam", wintypes.LPARAM),
                        ("time", wintypes.DWORD), ("pt", wintypes.POINT)]

        self._MSG = MSG
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._lock = threading.Lock()
        self._bindings = []
        self._ids = {}
        self._next_id = 1
        self._thread = None
        self._thread_id = None
        self._ready = threading.Event()
        self.failed = {}
        self.registered = []
        self.error = None

    def add(self, key: str, callback) -> object:
        with self._lock:
            self._bindings.append((key.lower(), callback))
        return key.lower()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(2.0)

    def _register(self):
        user32 = self._user32
        with self._lock:
            bindings = list(self._bindings)
        for key, _callback in bindings:
            if key in [k for _vid, k in self._ids.items()]:
                continue
            vk = HOTKEY_VK.get(key)
            if vk is None:
                self.failed[key] = "not a function key this tool knows"
                continue
            hotkey_id = self._next_id
            self._next_id += 1
            if user32.RegisterHotKey(None, hotkey_id, self.MOD_NOREPEAT, vk):
                self._ids[hotkey_id] = key
            else:
                self.failed[key] = (f"another program may already own it "
                                    f"(error {ctypes.get_last_error()})")
        self.registered = list(self._ids.values())

    def _run(self):
        user32 = self._user32
        try:
            self._thread_id = self._kernel32.GetCurrentThreadId()
            self._register()
            self._ready.set()
            message = self._MSG()
            while True:
                got = user32.GetMessageW(ctypes.byref(message), None, 0, 0)
                if got in (0, -1):
                    break
                if message.message != self.WM_HOTKEY:
                    continue
                key = self._ids.get(int(message.wParam))
                if not key:
                    continue
                with self._lock:
                    bindings = list(self._bindings)
                for bound_key, callback in bindings:
                    if bound_key == key:
                        try:
                            callback()
                        except Exception:
                            pass
                        break
        except Exception as exc:
            self.error = str(exc)
            self._ready.set()
        finally:
            for hotkey_id in list(self._ids):
                try:
                    user32.UnregisterHotKey(None, hotkey_id)
                except Exception:
                    pass
            self._ids.clear()

    def remove(self, handle) -> None:
        # unregistering happens in one place, when the message loop ends
        pass

    def stop(self) -> None:
        if self._user32 is not None and self._thread_id:
            try:
                self._user32.PostThreadMessageW(self._thread_id, self.WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class HotkeyListener:
    """Binds F7/F8/F9/F10 to callbacks. Reports rather than raises when unavailable."""

    def __init__(self, backend: HotkeyBackend | None,
                 on_toggle_preview, on_toggle_pause, on_quit,
                 on_toggle_look=None, on_toggle_sound=None,
                 keys=(HOTKEY_TOGGLE_SOUND, HOTKEY_TOGGLE_LOOK, HOTKEY_TOGGLE_PREVIEW,
                       HOTKEY_TOGGLE_PAUSE, HOTKEY_QUIT)):
        self.backend = backend
        self.on_toggle_preview = on_toggle_preview
        self.on_toggle_pause = on_toggle_pause
        self.on_quit = on_quit
        self.on_toggle_look = on_toggle_look or (lambda: None)
        self.on_toggle_sound = on_toggle_sound or (lambda: None)
        self.keys = keys
        self.handles = []
        self.failed = {}
        self.error = None
        self.available = False

    def start(self) -> bool:
        if self.backend is None:
            self.error = "no hotkey backend"
            return False
        callbacks = (self.on_toggle_sound, self.on_toggle_look, self.on_toggle_preview,
                     self.on_toggle_pause, self.on_quit)
        try:
            for key, callback in zip(self.keys, callbacks):
                handle = self.backend.add(key, callback)
                if handle is not None:
                    self.handles.append(handle)
            self.backend.start()
        except Exception as exc:
            self.error = str(exc)
            self.stop()
            return False
        self.failed = dict(getattr(self.backend, "failed", {}) or {})
        # a backend that knows which keys it really took reports that; otherwise
        # binding is all we can check
        registered = getattr(self.backend, "registered", None)
        self.available = bool(self.handles) if registered is None else bool(registered)
        return self.available

    def stop(self):
        for handle in self.handles:
            try:
                self.backend.remove(handle)
            except Exception:
                pass
        self.handles = []
        try:
            self.backend.stop()
        except Exception:
            pass
        self.available = False


# ---------------------------------------------------------------------------
# Two hands: right hand swings, left hand turns the camera
# ---------------------------------------------------------------------------

PALM_INDICES = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)


class Hand:
    """One detected hand and what it is being used for."""

    __slots__ = ("points", "label", "verdict", "palm", "shape")

    def __init__(self, points, label, verdict, palm, shape=None):
        self.points = points
        self.label = label
        self.verdict = verdict
        self.palm = palm
        self.shape = shape or verdict.shape


class Role:
    SWING = "swing"      # the web-shooter pose: Shift
    GESTURE = "gesture"  # a fist or an open hand: jump or walk
    LOOK = "look"
    IDLE = "idle"


def palm_centre(pts: np.ndarray, frame_w: int, frame_h: int) -> tuple[float, float]:
    """Centre of the palm in normalised 0..1 frame coordinates."""
    cx = float(np.mean([pts[i][0] for i in PALM_INDICES])) / float(frame_w)
    cy = float(np.mean([pts[i][1] for i in PALM_INDICES])) / float(frame_h)
    return cx, cy


def resolved_label(label: str, swap: bool = SWAP_HANDEDNESS):
    """The model's left/right labels assume a mirrored image; ours is not mirrored."""
    if not label:
        return None
    low = label.strip().lower()
    if low not in ("left", "right"):
        return None
    if not swap:
        return low
    return "left" if low == "right" else "right"


def assign_roles(hands, swap: bool = SWAP_HANDEDNESS, look_wanted: bool = True):
    """Return (gesture_hand, look_hand). One hand in view can do both.

    A hand that is making a gesture owns the keys, in this order of priority:
    the swing pose, then a closed fist, then a flat palm, then an open hand
    pushed forward. Every other hand may turn the camera, whatever shape it is
    in: only one hand can hold the keys, and the other one is his camera hand
    whether it is open, level or making a gesture that lost the keys. A closed
    fist is the exception - it never turns the camera.
    """
    gesture = None
    for shape in GESTURE_SHAPES:
        for hand in hands:
            if hand.shape == shape:
                gesture = hand
                break
        if gesture is not None:
            break

    if not look_wanted:
        return gesture, None
    # any hand that is not working the keys may turn the camera - a hand that
    # happens to be shaped like a gesture but lost the keys to another hand is
    # still his camera hand. A closed fist is the one exception: it is a fist.
    candidates = [h for h in hands if h is not gesture and h.shape != SHAPE_FIST]
    look = None
    for hand in candidates:
        if resolved_label(hand.label, swap) == "left":
            look = hand
            break
    if look is None and candidates:
        look = candidates[0]
    return gesture, look


class Latch:
    """A yes/no that only changes when this many frames in a row agree.

    A gesture is a shape he holds, not a single frame: one dropped detection
    frame must not lift a key he is still holding down.
    """

    def __init__(self, frames: int = FIST_FRAMES):
        self.frames = max(1, int(frames))
        self.value = False
        self._count = 0

    def update(self, present: bool) -> bool:
        if bool(present) == self.value:
            self._count = 0
        else:
            self._count += 1
            if self._count >= self.frames:
                self.value = bool(present)
                self._count = 0
        return self.value

    def reset(self) -> None:
        self.value = False
        self._count = 0


class PalmStill:
    """Is that hand holding still? A palm moving sideways is turning the view.

    The wall crawl is a held position, not a movement: his hand sits flat and
    level. A hand sweeping sideways to turn the camera can pass through the same
    shape for a frame or two, and it must not take the walk key on the way. Each
    hand is followed by its label, so two hands in view do not confuse it.
    """

    def __init__(self, frames: int = CRAWL_FRAMES, share: float = CRAWL_STILL_SHARE):
        self.frames = max(2, int(frames))
        self.share = float(share)
        self._tracks = {}

    def reset(self, key=None) -> None:
        if key is None:
            self._tracks = {}
        else:
            self._tracks.pop(key, None)

    def update(self, key, centre) -> bool:
        if centre is None:
            self._tracks.pop(key, None)
            return False
        track = self._tracks.setdefault(key, [])
        track.append((float(centre[0]), float(centre[1])))
        if len(track) > self.frames:
            del track[:len(track) - self.frames]
        if len(track) < self.frames:
            return False
        xs = [p[0] for p in track]
        ys = [p[1] for p in track]
        return (max(xs) - min(xs) <= self.share) and (max(ys) - min(ys) <= self.share)


class SwingHand:
    """Follows the hand that is holding the swing, so opening it lets the web go.

    The pose hand stops being a gesture hand the moment he opens it, so the role
    assignment cannot answer "is that hand open now". This remembers which hand
    was making the pose - by the model's label, and by where it was - and says
    whether that hand has opened. A hand somewhere else is never it, so the other
    hand turning the camera cannot drop the web by accident.
    """

    def __init__(self, reach: float = 0.15):
        self.label = ""
        self.centre = None
        self.reach = float(reach)

    def hold(self, hand) -> None:
        self.label = hand.label or ""
        self.centre = hand.palm

    def clear(self) -> None:
        self.label = ""
        self.centre = None

    @property
    def following(self) -> bool:
        return bool(self.label) or self.centre is not None

    def find(self, hands):
        """The hand it is following, or None when that hand is not in view.

        Nearest first, then the label as a tie-breaker, and never a hand further
        away than `reach`: the model can label both hands the same, and a label
        on its own would hand it the wrong one.
        """
        if not hands:
            return None
        if self.centre is None:
            for hand in hands:
                if not self.label or hand.label == self.label:
                    return hand
            return None
        scored = []
        for hand in hands:
            d = math.hypot(hand.palm[0] - self.centre[0],
                           hand.palm[1] - self.centre[1])
            scored.append((d, 0 if (self.label and hand.label == self.label) else 1, hand))
        scored.sort(key=lambda item: (item[0], item[1]))
        d, _penalty, hand = scored[0]
        if d > self.reach:
            return None
        return hand

    def is_open_now(self, hands) -> bool:
        hand = self.find(hands)
        return bool(hand is not None and hand.verdict.is_open)


class SwipeDown:
    """A fast drop of the hand: one dive per swipe, however long he holds it.

    It is fed the middle of his palm, in frame coordinates, once per frame. A
    drop of DIVE_SWIPE_SHARE of the frame height inside DIVE_SWIPE_WINDOW_S is a
    swipe; drifting the hand down slowly is not. After a swipe it stays quiet
    until his hand has come back up (or the cooldown has passed and he has
    stopped moving), so one drop can never press the key twice.
    """

    def __init__(self, share=DIVE_SWIPE_SHARE, window_s=DIVE_SWIPE_WINDOW_S,
                 cooldown_s=DIVE_COOLDOWN_MS / 1000.0):
        self.share = float(share)
        self.window_s = max(0.02, float(window_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._samples = []
        self._armed = True
        self._free_at = 0.0
        self._fire_y = 0.0

    def reset(self) -> None:
        self._samples = []
        self._armed = True
        self._free_at = 0.0

    def update(self, centre, now: float) -> bool:
        """centre is (x, y) in 0..1 of the frame, or None when there is no hand."""
        if centre is None:
            self._samples = []
            self._armed = True
            return False
        y = float(centre[1])
        self._samples.append((now, y))
        while len(self._samples) > 1 and now - self._samples[0][0] > self.window_s:
            self._samples.pop(0)
        if not self._armed:
            # his hand has to come back up before another drop can count, so one
            # long fall through the air is one dive, not a stream of them
            if y <= self._fire_y - self.share * 0.35:
                self._armed = True
            return False
        if now < self._free_at:
            return False
        top = self._samples[0][1]
        if y - top >= self.share:       # y grows downwards
            self._armed = False
            self._free_at = now + self.cooldown_s
            self._fire_y = y
            return True
        return False


class FistReleaseGuard:
    """After a fist opens, the walk is held off for a moment.

    A fist and an open hand do not read the same size, and the frame that opens
    the hand must not be read as "pushed forward" and press the walk key. The
    fist has to be gone for this long before an open hand may mean anything else.
    """

    def __init__(self, quiet_s: float = 0.4):
        self.quiet_s = float(quiet_s)
        self._was_fist = False
        self._free_at = 0.0

    def update(self, fist: bool, now: float) -> bool:
        """True when an open hand is allowed to mean the walk right now."""
        if self._was_fist and not fist:
            self._free_at = now + self.quiet_s
        self._was_fist = bool(fist)
        return now >= self._free_at

    def reset(self) -> None:
        self._was_fist = False
        self._free_at = 0.0


class PalmBaseline:
    """How big his hand usually looks. Bigger than this means he pushed it forward.

    The open hand is the walking gesture, but an open hand at rest is also what
    a hand looks like while it turns the camera. The difference is that walking
    is done with the hand held out towards the camera, which makes it read
    bigger. This keeps the low end of what it has seen as "normal" and calls
    anything well above that forward.
    """

    def __init__(self, samples: int = PALM_BASELINE_SAMPLES, scale: float = WALK_NEAR_SCALE):
        self.samples = max(10, int(samples))
        self.scale = float(scale)
        self._sizes = []

    def update(self, sizes, forward=None) -> None:
        """Remember the sizes it saw. A hand it has already called forward is not
        learned: walking for a while must not teach it that walking is normal,
        or a long walk would quietly turn itself off."""
        for position, size in enumerate(sizes):
            if not size or size <= 0:
                continue
            if (forward is not None and position < len(forward) and forward[position]
                    and len(self._sizes) >= 10):
                continue
            self._sizes.append(float(size))
        if len(self._sizes) > self.samples:
            del self._sizes[:len(self._sizes) - self.samples]

    @property
    def baseline(self) -> float:
        if not self._sizes:
            return 0.0
        ordered = sorted(self._sizes)
        return ordered[int(0.25 * (len(ordered) - 1))]

    def is_forward(self, palm_px: float) -> bool:
        base = self.baseline
        return base > 0.0 and float(palm_px) >= base * self.scale


class CameraLook:
    """Turns his other hand into mouse motion. Pure math: no threads, no I/O.

    It learns him rather than being configured. For the first couple of seconds
    it only watches: the middle of where he actually keeps his hand becomes the
    centre, the spread of that movement becomes the range that means full speed,
    and the still circle and the curve follow from that range and from how much
    his hand shakes. Nothing here is a number he has to find and change; F7 just
    makes it watch again.

    While he holds his hand away from the centre the view keeps turning, for as
    long as he holds it. A detection frame that drops the hand does not stop it
    either: the hand is held where it was for a moment, so a flicker is not a
    stutter.

    `set_palm()` is fed at the model's rate; `step()` is called by the look
    thread at LOOK_HZ and returns the pixels to inject right now.
    """

    MODE_STICK = "stick"
    MODE_DIRECT = "direct"

    def __init__(self, dead_zone=None, max_speed=LOOK_MAX_SPEED, curve=LOOK_CURVE,
                 smoothing=LOOK_SMOOTHING, max_step=LOOK_MAX_STEP,
                 invert_x=LOOK_INVERT_X, invert_y=LOOK_INVERT_Y,
                 recenter_after=LOOK_RECENTER_AFTER_S,
                 yield_s=LOOK_YIELD_MS / 1000.0,
                 learn_s=LOOK_LEARN_S, learn_samples=LOOK_LEARN_MIN_SAMPLES,
                 range_est=None, mode=LOOK_MODE, gain=LOOK_GAIN,
                 move_dead_zone=LOOK_MOVE_DEAD_ZONE,
                 direct_share=LOOK_DIRECT_SHARE,
                 hold_last_s=LOOK_HOLD_LAST_S):
        self.max_speed = float(max_speed)
        self.curve = float(curve)
        self.smoothing = min(max(float(smoothing), 0.0), 1.0)
        self.max_step = float(max_step)
        self.invert_x = bool(invert_x)
        self.invert_y = bool(invert_y)
        self.recenter_after = float(recenter_after)
        self.yield_s = float(yield_s)
        self.mode = mode if mode in (self.MODE_STICK, self.MODE_DIRECT) else self.MODE_STICK
        self.gain = float(gain)
        self.move_dead_zone = float(move_dead_zone)
        self.direct_share = min(max(float(direct_share), 0.05), 1.0)
        self.hold_last_s = float(hold_last_s)
        self.learn_s = float(learn_s)
        self.learn_samples = max(1, int(learn_samples))
        self.enabled = False
        self.learning = False
        self.neutral = None
        self.palm = None
        self.palm_at = 0.0
        self.last_palm = None
        self.pending = np.zeros(2)
        self.ema = np.zeros(2)
        self.last_step = None
        self.lost_at = None
        self.suspended_until = 0.0
        self.moves_sent = 0
        # what it works out about him, and what a fixed setting would override
        self._fixed_dead_zone = None if dead_zone is None else float(dead_zone)
        self._fixed_range = None if range_est is None else float(range_est)
        self.range_est = float(range_est) if range_est is not None else LOOK_RANGE_MIN
        self.dead_zone_eff = (self._fixed_dead_zone if self._fixed_dead_zone is not None
                              else LOOK_DEAD_MIN)
        self._samples = []
        self._learn_from = 0.0
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def enable(self, now: float, palm=None):
        with self._lock:
            self.enabled = True
            self.palm = None if palm is None else np.array(palm, dtype=float)
            self.palm_at = now
            self._begin_learning(now)

    def disable(self):
        with self._lock:
            self.enabled = False
            self.learning = False
            self.neutral = None
            self.palm = None
            self.last_palm = None
            self.pending[:] = 0.0
            self.ema[:] = 0.0
            self.lost_at = None
            self._samples = []

    def relearn(self, now: float, palm=None):
        """Start watching him again (F7, or his hand came back somewhere else)."""
        with self._lock:
            if not self.enabled:
                return
            if palm is not None:
                self.palm = np.array(palm, dtype=float)
                self.palm_at = now
            self._begin_learning(now)

    def suspend(self, now: float):
        """He is using the real mouse: stand down, and come back without a jump."""
        with self._lock:
            self.suspended_until = now + self.yield_s
            self.ema[:] = 0.0
            self.pending[:] = 0.0

    @property
    def suspended(self) -> bool:
        return time.monotonic() < self.suspended_until

    # -- learning him ------------------------------------------------------

    def _begin_learning(self, now: float):
        self.neutral = None
        self.last_palm = None
        self.pending[:] = 0.0
        self.ema[:] = 0.0
        self.last_step = now
        self.lost_at = None
        self._samples = []
        self._learn_from = now
        # nothing to learn from: go live at once on the default range
        self.learning = self.learn_s > 0.0 and self.learn_samples > 1

    def _learn(self, now: float) -> None:
        """Finish watching: centre, range and still circle from what he did.

        The centre is where his hand was when it first showed up and stayed put
        for a moment - that is where he keeps it - and the range is how far he
        then travelled away from there. Taking the middle of everywhere he went
        instead would put the centre in the middle of his swing, and a hand
        parked at the edge would read as "no deflection at all".
        """
        points = np.array([sample for _when, sample in self._samples], dtype=float)
        opening = [(when, sample) for when, sample in self._samples
                   if when - self._samples[0][0] <= LOOK_CENTRE_WINDOW_S]
        if len(opening) < 3:
            opening = self._samples[:3]
        centre = np.median(np.array([sample for _when, sample in opening], dtype=float),
                           axis=0)
        distances = np.hypot(points[:, 0] - centre[0], points[:, 1] - centre[1])
        travel = float(np.percentile(distances, LOOK_RANGE_SHARE * 100.0))
        if self._fixed_range is not None:
            self.range_est = self._fixed_range
        else:
            self.range_est = min(LOOK_RANGE_MAX, max(LOOK_RANGE_MIN, travel))
        shake = 0.0
        if len(points) >= 3:
            steps = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
            shake = float(np.median(steps))
        if self._fixed_dead_zone is not None:
            self.dead_zone_eff = self._fixed_dead_zone
        else:
            # a hand that was moving while it watched is not a shaky hand: the
            # still circle may never eat more than half the range it just
            # measured, or a fast hand at startup leaves a view that never turns
            still_circle = max(LOOK_DEAD_MIN, 3.0 * shake)
            still_circle = min(still_circle, max(LOOK_DEAD_MIN, 0.5 * self.range_est))
            self.dead_zone_eff = max(still_circle, LOOK_DEAD_SHARE * self.range_est)
        self.neutral = centre
        self.learning = False
        self._samples = []
        self.last_palm = None if self.palm is None else self.palm.copy()
        self.last_step = now

    def _collect(self, now: float, p) -> None:
        self._samples.append((now, p.copy()))
        if len(self._samples) > 600:
            del self._samples[0]
        enough = len(self._samples) >= self.learn_samples
        watched = now - self._learn_from >= self.learn_s
        if enough and watched:
            self._learn(now)

    # -- the model's view of the hand --------------------------------------

    def set_palm(self, palm, now: float):
        """Feed the look hand's palm position (normalised 0..1), or None if gone."""
        with self._lock:
            if not self.enabled:
                return
            if palm is None:
                if self.lost_at is None:
                    self.lost_at = now
                return
            p = np.asarray(palm, dtype=float)
            if self.lost_at is not None:
                gone_for = now - self.lost_at
                self.lost_at = None
                if gone_for >= self.recenter_after:
                    # came back somewhere else: learn that spot instead of jumping
                    self.palm = p
                    self.palm_at = now
                    self._begin_learning(now)
                    return
                self.last_palm = p.copy()      # no delta across the gap
            self.palm = p
            self.palm_at = now
            if self.learning or self.neutral is None:
                self._collect(now, p)
                return
            if self.mode == self.MODE_DIRECT:
                if self.last_palm is not None:
                    move = p - self.last_palm
                    if max(abs(move[0]), abs(move[1])) > self.move_dead_zone:
                        self.pending += move * self.gain
                self.last_palm = p.copy()
                return
            self.last_palm = p.copy()
            if self._fixed_range is None:
                # he reached further than anything seen so far: that is his range now
                reach = float(np.hypot(p[0] - self.neutral[0], p[1] - self.neutral[1]))
                if reach > self.range_est and reach <= LOOK_RANGE_MAX:
                    self.range_est += (reach - self.range_est) * 0.25

    # -- the look thread ---------------------------------------------------

    def step(self, now: float):
        """The pixels to inject right now, or None. Called at LOOK_HZ."""
        with self._lock:
            if not self.enabled or self.learning or self.neutral is None:
                self.last_step = now
                return None
            if now < self.suspended_until:
                self.ema[:] = 0.0
                self.pending[:] = 0.0
                self.last_step = now
                return None
            dt = 0.0 if self.last_step is None else min(max(now - self.last_step, 0.0), 0.1)
            self.last_step = now
            if self.mode == self.MODE_DIRECT:
                if not self.pending.any():
                    return None
                step = self.pending * self.direct_share
                self.pending -= step
            else:
                if self.palm is None:
                    self.ema[:] = 0.0
                    return None
                if self.lost_at is not None and now - self.lost_at > self.hold_last_s:
                    # really gone, not a dropped frame: stop turning and forget the shake
                    self.ema[:] = 0.0
                    return None
                offset = self.palm - self.neutral
                distance = float(np.hypot(offset[0], offset[1]))
                if distance <= self.dead_zone_eff:
                    target = np.zeros(2)
                else:
                    unit = offset / distance
                    span = max(1e-6, self.range_est - self.dead_zone_eff)
                    push = min(1.0, (distance - self.dead_zone_eff) / span)
                    speed = (push ** self.curve) * self.max_speed
                    target = unit * speed * dt
                self.ema = self.ema * (1.0 - self.smoothing) + target * self.smoothing
                step = self.ema.copy()
            if self.invert_x:
                step[0] = -step[0]
            if self.invert_y:
                step[1] = -step[1]
            size = float(np.hypot(step[0], step[1]))
            if size > self.max_step and size > 0.0:
                step *= self.max_step / size
            dx, dy = int(round(step[0])), int(round(step[1]))
            if dx == 0 and dy == 0:
                return None
            self.moves_sent += 1
            return (dx, dy)

    def update(self, palm, now: float):
        """One model frame and one injection: the simple single-threaded path."""
        self.set_palm(palm, now)
        return self.step(now)


class LookPilot:
    """Injects the camera look on its own thread, at LOOK_HZ.

    The model says where the hand is, as fast as it can. This thread turns that
    into mouse motion 90 times a second, so the view follows his hand smoothly
    even when the model only manages 20 frames a second. It also owns the "he is
    using the real mouse" check, which is one cheap GetCursorPos per tick.
    """

    def __init__(self, look: CameraLook, mouse_backend, watcher=None,
                 hz: int = LOOK_HZ, on_error=None):
        self.look = look
        self.mouse = mouse_backend
        self.watcher = watcher
        self.interval = 1.0 / max(1.0, float(hz))
        self.on_error = on_error
        self.error = None
        self.ticks = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="look", daemon=True)

    def start(self):
        self._thread.start()

    def set_palm(self, palm, now: float):
        """Called from the inference thread with the model's newest palm."""
        self.look.set_palm(palm, now)

    def _run(self):
        next_tick = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                if self.look.enabled:
                    if self.watcher is not None and self.watcher.poll():
                        self.look.suspend(now)
                    delta = self.look.step(now)
                    if delta is not None:
                        self.mouse.move(delta[0], delta[1])
                        if self.watcher is not None:
                            self.watcher.note_injected(delta[0], delta[1])
                        self.ticks += 1
            except Exception as exc:
                self.error = str(exc)
                self.look.disable()
                if self.on_error is not None:
                    self.on_error(exc)
                return
            next_tick += self.interval
            slack = next_tick - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            else:
                next_tick = time.monotonic()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


class CursorWatcher:
    """Notices the real mouse without a hook: one GetCursorPos per tick.

    A WH_MOUSE_LL callback runs Python inside the system input path, and while
    another thread holds the GIL the pointer stops moving - which is what
    happened the first time this tool ran. Reading the cursor position costs
    one cheap call and cannot delay his input.

    Our own injected motion must never look like his. The tool remembers where
    its last injection should have put the pointer, clamped to the screen so an
    injection that runs into an edge is not mistaken for him, and only calls it
    his movement when the pointer is somewhere else than expected.
    """

    def __init__(self, tolerance: int = CURSOR_TOLERANCE):
        self.tolerance = int(tolerance)
        self.available = False
        self.error = None
        self._expected = None
        self._last = None
        self._screen = None
        self._lock = threading.Lock()
        self._user32 = None
        self._point_type = None
        if sys.platform == "win32":
            try:
                from ctypes import wintypes
                self._user32 = ctypes.WinDLL("user32", use_last_error=True)
                self._point_type = wintypes.POINT
                self.available = True
            except Exception as exc:
                self.error = str(exc)
        else:
            self.error = "not windows"

    def _read(self):
        if not self.available:
            return None
        point = self._point_type()
        try:
            if not self._user32.GetCursorPos(ctypes.byref(point)):
                return None
        except Exception:
            return None
        return (int(point.x), int(point.y))

    def _screen_size(self):
        if self._screen is None:
            try:
                self._screen = (int(self._user32.GetSystemMetrics(0)),
                                int(self._user32.GetSystemMetrics(1)))
            except Exception:
                self._screen = (0, 0)
        return self._screen

    def note_injected(self, dx: int, dy: int):
        """Record what the tool just sent, so its own moves are not counted."""
        with self._lock:
            here = self._expected if self._expected is not None else self._read()
            if here is None:
                return
            width, height = self._screen_size()
            x = here[0] + int(dx)
            y = here[1] + int(dy)
            if width > 0:
                x = min(max(x, 0), width - 1)
            if height > 0:
                y = min(max(y, 0), height - 1)
            self._expected = (x, y)

    def poll(self) -> bool:
        """True if the real mouse moved since the previous poll."""
        current = self._read()
        if current is None:
            return False
        with self._lock:
            previous = self._last
            self._last = current
            if previous is not None and current == previous:
                # The pointer did not move at all: the game pins or recentres it
                # every frame, or our injection ran into a screen edge. None of
                # that is him, and the expectation starts again from here.
                self._expected = current
                return False
            expected = self._expected
            self._expected = current
        if expected is None:
            return False
        return (abs(current[0] - expected[0]) > self.tolerance
                or abs(current[1] - expected[1]) > self.tolerance)

    def stop(self):
        with self._lock:
            self._expected = None
            self._last = None


class LandmarkerHolder:
    """Owns the hand model; rebuilds it when the number of hands changes.

    One hand costs about half what two hands cost, so the second hand is only
    loaded when camera look is switched on.
    """

    def __init__(self, model_path: str, num_hands: int):
        self.model_path = model_path
        self._lock = threading.Lock()
        self._num_hands = int(num_hands)
        self._pending = None
        self._landmarker = None
        self._closed = False

    @property
    def num_hands(self) -> int:
        return self._num_hands

    def create(self):
        with self._lock:
            self._closed = False
            self._landmarker = create_landmarker(self.model_path, self._num_hands)
            return self._landmarker

    def request(self, num_hands: int):
        """Ask for a different hand count; the inference thread does the swap."""
        with self._lock:
            if int(num_hands) != self._num_hands:
                self._pending = int(num_hands)

    def ensure(self):
        """Inference thread only: apply a pending change before the next frame.

        Returns None once the holder is closed, so the inference thread stops
        instead of calling into a model that has been freed.
        """
        with self._lock:
            if self._closed:
                return None
            pending = self._pending
            self._pending = None
        if pending is None:
            return self._landmarker
        old = self._landmarker
        self._landmarker = create_landmarker(self.model_path, pending)
        self._num_hands = pending
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        return self._landmarker

    def close(self):
        with self._lock:
            self._closed = True
            landmarker, self._landmarker = self._landmarker, None
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Camera + inference threads
# ---------------------------------------------------------------------------

class LatestFrame:
    """Single slot between capture and inference: newest frame only, no queue."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._t = 0.0
        self._closed = False

    def put(self, frame, t: float):
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._t = t
            self._cond.notify_all()

    def peek(self):
        with self._cond:
            return self._frame, self._seq, self._t

    def wait_newer_than(self, seq: int, timeout: float = 0.5):
        """Block until a frame newer than `seq` exists. No polling."""
        with self._cond:
            if self._seq == seq and not self._closed:
                self._cond.wait(timeout)
            return self._frame, self._seq, self._t

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def camera_backend_candidates(cv2_module, backend: str = CAMERA_BACKEND):
    """Backends to try, in order. DSHOW is lowest latency, MSMF is the fallback."""
    dshow = getattr(cv2_module, "CAP_DSHOW", None)
    msmf = getattr(cv2_module, "CAP_MSMF", None)
    if backend == "dshow":
        chain = [("dshow", dshow), ("msmf", msmf), ("default", None)]
    else:
        chain = [("default", None)]
    return [(name, api) for name, api in chain if api is not None or name == "default"]


def open_capture(cv2_module, index: int, backend: str = CAMERA_BACKEND):
    """Open a camera, trying each backend in turn. Returns (capture, backend name)."""
    last_error = None
    for name, api in camera_backend_candidates(cv2_module, backend):
        cap = None
        try:
            cap = cv2_module.VideoCapture(index, api) if api is not None \
                else cv2_module.VideoCapture(index)
            if cap.isOpened():
                return cap, name
        except Exception as exc:
            last_error = exc
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    raise RuntimeError(f"could not open camera {index}"
                       + (f" ({last_error})" if last_error else ""))


def open_camera(make, preferred=CAMERA_INDEX, alternates=(1, 2, 3)):
    """Open a camera: the usual one, then the next ones if it will not answer.

    He should not have to work out which number his webcam is. Returns
    (camera, index) and raises the first error only when nothing opens.
    """
    try:
        return make(preferred), preferred
    except Exception as exc:
        first = exc
    for index in alternates:
        if index == preferred:
            continue
        try:
            return make(index), index
        except Exception:
            continue
    raise first


class Camera:
    """Capture thread, capped at CAPTURE_FPS with a real sleep."""

    def __init__(self, index=CAMERA_INDEX, backend=CAMERA_BACKEND,
                 width=FRAME_WIDTH, height=FRAME_HEIGHT, fps=CAPTURE_FPS):
        import cv2
        self.cv2 = cv2
        self.cap, self.backend_used = open_capture(cv2, index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        try:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.latest = LatestFrame()
        self.error = None
        self.fps = 0.0
        self.fps_cap = float(max(1, fps))
        self.frame_interval = 1.0 / max(1, fps)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self):
        self._thread.start()

    def set_fps(self, fps: float):
        """Change the read cap while running (the loop decides, nothing to tune)."""
        fps = max(5.0, min(120.0, float(fps)))
        self.fps_cap = fps
        self.frame_interval = 1.0 / fps

    def _run(self):
        fails = 0
        count = 0
        window_start = time.monotonic()
        next_frame_at = time.monotonic()
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 120:
                    self.error = "camera stopped returning frames"
                    self.latest.close()
                    return
                time.sleep(0.005)
                continue
            fails = 0
            self.latest.put(frame, time.monotonic())
            count += 1
            now = time.monotonic()
            if now - window_start >= 1.0:
                self.fps = count / (now - window_start)
                count = 0
                window_start = now
            # real sleep to hold the cap - no busy spin
            next_frame_at += self.frame_interval
            slack = next_frame_at - time.monotonic()
            if slack > 0:
                time.sleep(slack)
            else:
                next_frame_at = time.monotonic()

    def stop(self):
        self._stop.set()
        self.latest.close()
        try:
            self.cap.release()
        except Exception:
            pass


def close_model_when_idle(holder, thread, timeout: float = 2.0) -> bool:
    """Free the hand model only once nothing can still be using it.

    Closing a landmarker while a detect is in flight aborts the whole process
    (mediapipe hits a null model and calls abort), so a thread that will not
    stop means the model is left for the OS to reclaim at exit.
    """
    try:
        if thread is not None:
            thread.join(timeout=timeout)
    except Exception:
        pass
    if thread is not None and thread.is_alive():
        return False
    holder.close()
    return True


def ensure_model(path: str = MODEL_FILENAME) -> str:
    """Return the model path, downloading it once if the bundled copy is missing."""
    if os.path.exists(path):
        return path
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    print(f"[webswing] downloading hand model to {path} ...")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


def create_landmarker(model_path: str = MODEL_FILENAME, num_hands: int = MAX_NUM_HANDS,
                      delegate: str = MODEL_DELEGATE):
    """MediaPipe's hand model (float16 task bundle), CPU unless asked otherwise.

    num_hands is what costs: two hands cost about twice one hand even when only
    one hand is in view, which is why the second hand is only loaded while the
    camera look is on. The frame size barely matters - the model resizes what it
    is given to its own square input.
    """
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    def build(choice):
        base = mp_python.BaseOptions(model_asset_path=model_path, delegate=choice)
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max(1, int(num_hands)),
            min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        return vision.HandLandmarker.create_from_options(options)

    wanted = str(delegate or "cpu").strip().upper()
    if wanted not in ("", "CPU"):
        try:
            return build(getattr(mp_python.BaseOptions.Delegate, wanted))
        except Exception as exc:
            print(f"[webswing] the {wanted} delegate is not usable here ({exc}). "
                  "Running on the CPU instead.", file=sys.stderr)
    return build(mp_python.BaseOptions.Delegate.CPU)


class Flags:
    """Cross-thread switches set by the hotkeys."""

    def __init__(self, preview_visible=SHOW_PREVIEW_ON_START,
                 look_enabled=CAMERA_LOOK_ON_START):
        self._lock = threading.Lock()
        self._preview_visible = preview_visible
        self._look = look_enabled
        self._paused = False
        self._quit = False
        self.quit_event = threading.Event()

    @property
    def preview_visible(self):
        with self._lock:
            return self._preview_visible

    def toggle_preview(self) -> bool:
        with self._lock:
            self._preview_visible = not self._preview_visible
            return self._preview_visible

    def set_preview(self, visible: bool):
        with self._lock:
            self._preview_visible = bool(visible)

    @property
    def look_enabled(self):
        with self._lock:
            return self._look

    def toggle_look(self) -> bool:
        with self._lock:
            self._look = not self._look
            return self._look

    def set_look(self, on: bool):
        with self._lock:
            self._look = bool(on)

    @property
    def paused(self):
        with self._lock:
            return self._paused

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def request_quit(self):
        with self._lock:
            self._quit = True
        self.quit_event.set()

    @property
    def quit_requested(self):
        with self._lock:
            return self._quit


def infer_size_for(frame_w: int, frame_h: int,
                   box=(INFER_WIDTH, INFER_HEIGHT)) -> tuple[int, int]:
    """Downscale target that fits the box and keeps the frame's aspect ratio.

    Squashing a 16:9 camera into a 4:3 box would stretch the hand and move the
    finger geometry, so the small frame always keeps the shape of the big one.
    """
    if frame_w <= 0 or frame_h <= 0:
        return box
    scale = min(box[0] / float(frame_w), box[1] / float(frame_h))
    scale = min(scale, 1.0)
    return max(1, int(round(frame_w * scale))), max(1, int(round(frame_h * scale)))


def read_hands(result, infer_w: int, infer_h: int, palm_baseline: PalmBaseline,
               flat_test=None):
    """One model result -> the hands, each with the shape it is making.

    An open hand wears three meanings: held level it is the wall crawl, pushed
    at the camera it is the walk, and anywhere else it is just a hand, free to
    turn the view.
    """
    if flat_test is None:
        flat_test = lambda pts3: palm_is_flat(palm_normal(pts3))
    hands = []
    sizes, forwards = [], []
    for index, landmarks in enumerate(result.hand_landmarks):
        label = ""
        try:
            label = result.handedness[index][0].category_name or ""
        except (IndexError, AttributeError, TypeError):
            label = ""
        pts3 = landmarks_to_points3(landmarks, infer_w, infer_h)
        pts = pts3[:, :2]
        verdict = classify(pts, frame_width=infer_w)
        centre = palm_centre(pts, infer_w, infer_h)
        shape = verdict.shape
        forward = False
        if shape == SHAPE_OPEN:
            if flat_test(pts3):
                shape = SHAPE_CRAWL
            elif near_edge(centre):
                # on its way out of the frame, which makes it read bigger, not
                # further forward: never the walk
                shape = SHAPE_OTHER
            else:
                forward = palm_baseline.is_forward(verdict.palm_px)
                shape = SHAPE_WALK if forward else SHAPE_OTHER
        # only an open hand says how big an open hand looks. A fist reads
        # smaller, and letting that into the history would make the hand opening
        # out of it look pushed forward - which is the walk key.
        sizes.append(verdict.palm_px if verdict.shape == SHAPE_OPEN else 0.0)
        forwards.append(forward)
        hands.append(Hand(pts, label, verdict, centre, shape))
    palm_baseline.update(sizes, forwards)
    return hands


class FrameGestures:
    """One frame's worth of reading, turned into what to press and what to let go.

    This is the whole per-frame wiring in one place, so it can be driven from
    recorded landmarks in a test without a camera or a model: what each hand is
    shaped for, which hand owns the keys, and the two things that are moments
    rather than shapes - letting the web go and the dive.
    """

    def __init__(self):
        self.fist_latch = Latch(FIST_FRAMES)
        self.walk_latch = Latch(WALK_FRAMES)
        # the stillness check is already four frames of evidence, so the latch on
        # top of it only has to cover a single misread
        self.crawl_latch = Latch(CRAWL_CONFIRM_FRAMES)
        self.palm_baseline = PalmBaseline()
        self.fist_release = FistReleaseGuard()
        self.swipe = SwipeDown()
        self.swing_hand = SwingHand()
        self.still = PalmStill()
        self.walk_block_until = 0.0
        self.dive_block_until = 0.0
        self.was_held = False
        self.hands = []

    def reset(self) -> None:
        self.fist_latch.reset()
        self.walk_latch.reset()
        self.crawl_latch.reset()
        self.swipe.reset()
        self.swing_hand.clear()
        self.still.reset()

    def decide(self, hands, machine, swap: bool, look_wanted: bool, now: float) -> dict:
        self.hands = hands
        # a palm that is moving is turning the camera, not crawling: the crawl
        # only takes the keys once the hand has held its position
        for hand in hands:
            key = hand.label or "?"
            if hand.shape == SHAPE_CRAWL:
                if not self.still.update(key, hand.palm):
                    hand.shape = SHAPE_OTHER
            else:
                self.still.reset(key)
        # the swing ended on the last frame's routing: nothing may walk for a
        # moment after it. This has to be read before the walk latches below, or
        # the frame that opens the hand would walk him on the same frame
        if self.was_held and not machine.held:
            self.walk_block_until = max(self.walk_block_until,
                                        now + SWING_WALK_LOCKOUT_S)
        gesture, look_hand = assign_roles(hands, swap, look_wanted)
        verdict = gesture.verdict if gesture is not None else HandVerdict()
        pose = gesture is not None and gesture.shape == SHAPE_POSE
        if pose:
            # remember which hand is holding the swing while it is still a pose
            self.swing_hand.hold(gesture)
        fist = self.fist_latch.update(gesture is not None and gesture.shape == SHAPE_FIST)

        # a fast drop of an open hand is the dive. Any open hand counts: a hand
        # that is not making a gesture is the one turning the view, and it still
        # has to be able to dive.
        open_palm = None
        for hand in hands:
            if hand.verdict.is_open:
                open_palm = hand.palm
                break
        dive = self.swipe.update(open_palm, now)
        if dive:
            self.walk_block_until = now + DIVE_WALK_QUIET_S

        # the walk is off while the hand is still falling out of a dive: a hand
        # leaving the frame reads bigger, and that is not him walking forward
        walk_allowed = self.fist_release.update(fist, now) and now >= self.walk_block_until
        walk = self.walk_latch.update(gesture is not None and gesture.shape == SHAPE_WALK
                                      and walk_allowed)
        crawl = self.crawl_latch.update(gesture is not None and gesture.shape == SHAPE_CRAWL
                                        and walk_allowed)

        # spreading the fingers while swinging drops the web on this frame. It is
        # read from the hand that is holding the swing, not from the gesture
        # hand: the moment he opens it, it stops being the gesture hand at all.
        release = machine.held and self.swing_hand.is_open_now(hands)
        if release:
            # the hand that let the web go is about to fall: that fall is not a dive
            self.dive_block_until = now + DIVE_AFTER_SWING_S

        if self.was_held and not machine.held:
            # the swing is over: forget that hand, and let the hand fall without
            # that fall being read as a dive
            self.swing_hand.clear()
            self.swipe.reset()
            self.dive_block_until = now + DIVE_AFTER_SWING_S
        self.was_held = machine.held
        if now < self.dive_block_until:
            dive = False

        return dict(gesture=gesture, look_hand=look_hand, verdict=verdict, pose=pose,
                    fist=fist, walk=walk, crawl=crawl, release=release, dive=dive)


class SharedState:
    """What the preview draws; written by the inference thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.hands = []
        self.frame_size = (FRAME_WIDTH, FRAME_HEIGHT)
        self.verdict = HandVerdict()
        self.machine_state = GestureStateMachine.ARMED
        self.cooldown_left = 0.0
        self.cooldown_s = COOLDOWN_MS / 1000.0
        self.swing_held = False
        self.walking = False
        self.crawling = False
        self.jumping = False
        self.gesture_shape = ""
        self.swing_hold_s = 0.0
        self.palm_px = 0.0
        self.palm_base = 0.0
        self.swing_phase = "idle"
        self.hand_count = 0
        self.last_fire_at = -1e9
        self.combo = 0
        self.best_combo = 0
        self.session_swings = 0
        self.focused = True
        self.infer_ms = 0.0
        self.infer_fps = 0.0
        self.look_on = CAMERA_LOOK_ON_START
        self.look_suspended = False
        self.look_hand = False
        self.look_calibrating = False
        self.error = None
        self.perf = {"wait": [], "prep": [], "model": [], "frame": []}
        self.slow_frames = 0


def note_frame_time(shared: SharedState, wait_ms: float, prep_ms: float,
                    model_ms: float, frame_ms: float, debug: bool = False) -> None:
    """Keep a rolling record of where the frame time went, and say so when it spikes."""
    loud = False
    with shared.lock:
        perf = shared.perf
        for key, value in (("wait", wait_ms), ("prep", prep_ms),
                           ("model", model_ms), ("frame", frame_ms)):
            series = perf[key]
            series.append(float(value))
            if len(series) > 240:
                del series[0]
        if frame_ms >= SLOW_FRAME_MS:
            shared.slow_frames += 1
            loud = shared.slow_frames <= 5 or debug
    if loud:
        print(f"[webswing] slow frame {frame_ms:.0f} ms "
              f"(wait {wait_ms:.0f} + prep {prep_ms:.0f} + model {model_ms:.0f})",
              flush=True)


def percentile(values, fraction: float) -> float:
    """A percentile without pulling in a library: good enough for a timing line."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return float(ordered[index])


def perf_lines(perf, slow_frames: int = 0) -> list:
    """Where the frame time actually went, as two short lines."""
    frames = perf.get("frame") or []
    if not frames:
        return ["[webswing] no frame timing recorded."]
    model = perf.get("model") or []
    wait = perf.get("wait") or []
    prep = perf.get("prep") or []
    p50 = percentile(frames, 0.5)
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    return [
        f"[webswing] frames {len(frames)}  ~{fps:.0f} fps  p50 {p50:.0f} ms  "
        f"p95 {percentile(frames, 0.95):.0f} ms  slow frames {slow_frames}",
        f"[webswing] where it goes (p50/p95): model {percentile(model, 0.5):.0f}/"
        f"{percentile(model, 0.95):.0f} ms   waiting for a frame "
        f"{percentile(wait, 0.5):.0f}/{percentile(wait, 0.95):.0f} ms   prep "
        f"{percentile(prep, 0.5):.0f}/{percentile(prep, 0.95):.0f} ms",
    ]


def route_gestures(machine: GestureStateMachine, router: KeyRouter, *,
                   pose: bool, fist: bool, walk: bool, crawl: bool = False,
                   release: bool = False, dive: bool = False,
                   focused: bool = True, now: float) -> bool:
    """One frame's worth of decision. Returns True on the frame a swing starts.

    Every gesture is told apart by shape, and the order here is the whole point
    of it: a closed fist is never a swing, the walk key is off while the swing is
    held or a fist is closed, opening the hand out of the pose lets the swing go
    on that frame instead of three frames later, a fast drop of the hand dives
    only when no swing or fist is using the hand, and a hand that is not in front
    of the game lets go of everything instead of leaving a key down elsewhere.
    """
    if not focused:
        if machine.held or machine.confirm_count:
            machine.reset(now)
        router.request()
        return False

    pose = pose and not fist          # a fist is never read as a swing
    if release and machine.held:
        machine.release(now)          # he opened his hand: the web lets go now
    fired = machine.update(pose, now)
    busy = fist or machine.held
    router.request(walk=(walk or crawl) and not busy and not dive,
                   fist=fist, swing=machine.held, fire=fired,
                   dive=dive and not busy, release=release)
    return fired


def inference_loop(camera: Camera, holder: LandmarkerHolder, machine: GestureStateMachine,
                   router: KeyRouter, look: CameraLook, shared: SharedState,
                   flags: Flags, stop: threading.Event, require_focus=True,
                   keywords=GAME_WINDOW_KEYWORDS, debug=False,
                   infer_size=(INFER_WIDTH, INFER_HEIGHT), fun=None,
                   swap_handedness=SWAP_HANDEDNESS):
    """One inference per captured frame, on the downscaled frame. Never a queue.

    Every frame reads all the hands once: the one making a gesture works the
    keys, the other turns the camera, and a single hand does whichever it is
    shaped for. This thread never injects mouse motion and never waits on a key
    press - it says what he is doing and moves on, so a slow model can never
    make the camera stutter.
    """
    import cv2
    import mediapipe as mp

    last_seq = -1
    last_frame_at = time.monotonic()
    last_ts_ms = 0
    count = 0
    window_start = time.monotonic()
    infer_fps = 0.0
    was_paused = False
    look_was_on = False
    warned_admin = False
    focus_interval = max(0.0, FOCUS_CHECK_INTERVAL_MS / 1000.0)
    last_focus_check = -1e9
    focused = True
    last_frame_at_seen = None
    last_tune = time.monotonic()
    fast_checks = 0
    slow_checks = 0
    frame_gestures = FrameGestures()

    while not stop.is_set():
        landmarker = holder.ensure()
        if landmarker is None:
            break            # shutting down: the model is gone, do not touch it
        t_loop = time.monotonic()
        frame, seq, t_capture = camera.latest.wait_newer_than(last_seq, timeout=0.2)
        wait_ms = (time.monotonic() - t_loop) * 1000.0
        if frame is None or seq == last_seq:
            # no new picture: the camera stalled or was unplugged. Never leave a
            # key down on the strength of a frame we can no longer see.
            stalled = time.monotonic()
            if stalled - last_frame_at > STALE_FRAME_RELEASE_S:
                # nothing on screen to trust: no key stays down on a picture we
                # can no longer see
                machine.reset(stalled)
                router.request()
                frame_gestures.reset()
                look.set_palm(None, stalled)
            continue
        last_seq = seq
        last_frame_at = time.monotonic()
        now = time.monotonic()
        if last_frame_at_seen is not None:
            # the pose hysteresis is a number of frames, not a number of milliseconds
            machine.adapt_to_frame_interval(now - last_frame_at_seen)
        last_frame_at_seen = now

        if flags.paused:
            if not was_paused:
                # paused mid-pose: on resume the pose has to be shown again, it must
                # not fire the instant he presses F9 a second time
                machine.reset(now)
                router.request()
                frame_gestures.reset()
                look.disable()
                look_was_on = False
                was_paused = True
            with shared.lock:
                shared.machine_state = machine.state
                shared.cooldown_left = 0.0
                shared.hands = []
            continue
        was_paused = False

        look_on = flags.look_enabled
        if look_on and not look_was_on:
            look.enable(now)
            look_was_on = True
        elif not look_on and look_was_on:
            look.disable()
            look_was_on = False

        if require_focus:
            # re-read the window every frame while we are away, cache it while we are in
            if not focused or now - last_focus_check >= focus_interval:
                focused = game_is_focused(keywords)
                last_focus_check = now
        else:
            focused = True

        if not focused and not flags.preview_visible:
            # nothing can fire and nothing is drawn: skip the model entirely
            machine.reset(now)
            router.request()
            frame_gestures.reset()
            look.set_palm(None, now)     # a stale hand must not keep turning the view
            with shared.lock:
                shared.machine_state = machine.state
                shared.cooldown_left = 0.0
                shared.hands = []
                shared.focused = False
            continue

        t_prep = time.monotonic()
        frame_h, frame_w = frame.shape[:2]
        infer_w, infer_h = infer_size_for(frame_w, frame_h, infer_size)
        small = cv2.resize(frame, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        ts_ms = int(now * 1000)
        if ts_ms <= last_ts_ms:
            ts_ms = last_ts_ms + 1
        last_ts_ms = ts_ms

        t0 = time.monotonic()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb))
        try:
            result = landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            shared.error = f"inference failed: {exc}"
            stop.set()
            return
        infer_ms = (time.monotonic() - t0) * 1000.0
        prep_ms = (t0 - t_prep) * 1000.0

        hands = read_hands(result, infer_w, infer_h, frame_gestures.palm_baseline)
        decision = frame_gestures.decide(hands, machine, swap_handedness, look_on, now)
        gesture = decision["gesture"]
        look_hand = decision["look_hand"]
        verdict = decision["verdict"]
        pose = decision["pose"]
        fist = decision["fist"]
        walk = decision["walk"]
        crawl = decision["crawl"]
        release = decision["release"]
        dive = decision["dive"]

        if require_focus and pose and now - last_focus_check >= FOCUS_FRESH_MS / 1000.0:
            # about to act on it: spend the one call that matters on a fresh check,
            # but not one per frame - reading the foreground window is not free
            focused = game_is_focused(keywords)
            last_focus_check = now

        fired = route_gestures(machine, router, pose=pose, fist=fist, walk=walk,
                               crawl=crawl, release=release, dive=dive,
                               focused=focused, now=now)

        if fired:
            if fun is not None:
                fun.on_fire(now)     # sound first: it must land with the swing
            if not warned_admin:
                warned_admin = True
                print("[webswing] first swing sent. If nothing happened in the game, it "
                      "is probably running as administrator - close both and start "
                      "run.bat as administrator too.", flush=True)
            if debug:
                print(f"[webswing] FIRE  capture->fire {((now - t_capture) * 1000):.0f} ms  "
                      f"infer {infer_ms:.1f} ms  {verdict.detail}")

        # the look thread turns this into mouse motion at LOOK_HZ, not here
        if look_on and focused and look_hand is not None:
            look.set_palm(look_hand.palm, now)
        else:
            look.set_palm(None, now)

        draw_hands = []
        for hand in hands:
            if hand is gesture:
                role = Role.SWING if hand.shape == SHAPE_POSE else Role.GESTURE
            elif hand is look_hand:
                role = Role.LOOK
            else:
                role = Role.IDLE
            draw_hands.append((hand.points, hand.label, role, hand.verdict.is_web_shooter))

        count += 1
        now2 = time.monotonic()
        note_frame_time(shared, wait_ms, prep_ms, infer_ms,
                        (now2 - t_loop) * 1000.0, debug)
        if now2 - window_start >= 1.0:
            infer_fps = count / (now2 - window_start)
            count = 0
            window_start = now2

        if fun is not None:
            fun.tick(now2)

        # the camera cap follows what the model can actually do. If the model is
        # quick, the frames are the limit and reading faster is free speed; if it
        # is slow, stop paying for frames nobody looks at. Two checks in a row
        # before changing anything, so it cannot flap.
        if now2 - last_tune >= TUNE_EVERY_S:
            last_tune = now2
            with shared.lock:
                model_series = list(shared.perf["model"])
            model_ms = percentile(model_series, 0.5)
            cap = getattr(camera, "fps_cap", None)
            if cap and model_ms > 0.0:
                interval = 1000.0 / float(cap)
                if model_ms < interval * 0.7 and cap < 60.0:
                    fast_checks, slow_checks = fast_checks + 1, 0
                elif model_ms > interval and cap > 30.0:
                    slow_checks, fast_checks = slow_checks + 1, 0
                else:
                    fast_checks = slow_checks = 0
                if fast_checks >= 2:
                    camera.set_fps(60.0)
                    fast_checks = 0
                elif slow_checks >= 2:
                    camera.set_fps(30.0)
                    slow_checks = 0

        with shared.lock:
            shared.hands = draw_hands
            shared.frame_size = (infer_w, infer_h)
            shared.verdict = verdict
            shared.machine_state = machine.state
            shared.cooldown_left = machine.cooldown_left(now2)
            shared.cooldown_s = machine.cooldown_s
            shared.swing_held = machine.held
            shared.walking = walk or crawl
            shared.crawling = crawl
            shared.jumping = fist
            shared.gesture_shape = gesture.shape if gesture is not None else ""
            shared.swing_hold_s = machine.hold_for(now2)
            shared.palm_px = verdict.palm_px
            shared.palm_base = frame_gestures.palm_baseline.baseline
            shared.swing_phase = router.swing_phase
            shared.hand_count = len(hands)
            shared.look_calibrating = look.learning
            shared.last_fire_at = machine.last_fire_at
            if fun is not None:
                shared.combo = fun.combo
                shared.best_combo = fun.best_combo
                shared.session_swings = fun.session_swings
            else:
                shared.session_swings = machine.fire_count
            shared.focused = focused
            shared.infer_ms = infer_ms
            shared.infer_fps = infer_fps
            shared.look_on = look_on
            shared.look_suspended = look.suspended
            shared.look_hand = look_hand is not None




# ---------------------------------------------------------------------------
# Preview window (only ever touched while it is visible)
# ---------------------------------------------------------------------------

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def make_window_topmost(title: str):
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        hwnd = user32.FindWindowW(None, title)
        if hwnd:
            HWND_TOPMOST = -1
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE)
    except Exception:
        pass


def state_label(verdict, machine_state, cooldown_left, last_fire_at, focused, paused,
                hold_s=0.0, walking=False, jumping=False, crawling=False):
    """The single line of state text shown at the top of the preview."""
    if paused:
        return "PAUSED - F9 TO RESUME", (0, 165, 255)
    if not focused:
        return "PAUSED - GAME NOT IN FRONT", (0, 165, 255)
    if (time.monotonic() - last_fire_at) * 1000.0 < FIRE_FLASH_MS:
        return "FIRE", (0, 0, 255)
    if machine_state == GestureStateMachine.HELD:
        return "SWING HELD - LET GO TO LAND", (0, 255, 0)
    if cooldown_left > 0.0:
        return "COOLDOWN", (255, 160, 0)
    if jumping:
        return "JUMPING - OPEN YOUR HAND TO LAND", (0, 200, 255)
    if walking:
        return ("CRAWLING" if crawling else "WALKING"), (0, 255, 120)
    if verdict.is_web_shooter:
        return "WEB SHOOTER - SWINGING", (0, 255, 0)
    if verdict.hand_present:
        return "HAND OK - SHOW WEB SHOOTER", (0, 220, 255)
    return "READY - NO HAND", (200, 200, 200)


SHAPE_WORDS = {
    SHAPE_POSE: "SEES: SWING POSE",
    SHAPE_FIST: "SEES: CLOSED FIST",
    SHAPE_CRAWL: "SEES: FLAT PALM",
    SHAPE_WALK: "SEES: HAND PUSHED FORWARD",
    SHAPE_OPEN: "SEES: OPEN HAND",
    SHAPE_OTHER: "SEES: HAND, NO GESTURE",
}


def sees_label(shape) -> tuple:
    """What the tool thinks it is looking at - for when nothing fires.

    Not a setting and not a number: one line saying which gesture it has read,
    so a missed jump has a reason on screen instead of a guess.
    """
    if not shape:
        return "SEES: NO HAND", (150, 150, 150)
    return SHAPE_WORDS.get(shape, "SEES: HAND, NO GESTURE"), (0, 220, 255)


ROLE_WORDS = {
    Role.SWING: "PLAYS",
    Role.GESTURE: "PLAYS",
    Role.LOOK: "TURNS THE VIEW",
    Role.IDLE: "-",
}


def hand_name(label) -> str:
    return (resolved_label(label, SWAP_HANDEDNESS) or label or "?").upper()


def roles_label(hands) -> tuple:
    """One line saying which hand plays and which one only turns the view.

    He asked whether it is one hand or two. It is whichever he shows it: one
    hand does the gestures and the camera, two hands split the jobs and the
    second one never presses anything.
    """
    if not hands:
        return "HANDS: ONE HAND PLAYS, THE OTHER TURNS THE VIEW", (150, 150, 150)
    playing = [h for h in hands if h[2] in (Role.SWING, Role.GESTURE)]
    looking = [h for h in hands if h[2] == Role.LOOK]
    if playing and looking:
        return (f"HANDS: {hand_name(playing[0][1])} PLAYS - "
                f"{hand_name(looking[0][1])} TURNS THE VIEW", (0, 255, 0))
    if playing:
        return f"HANDS: {hand_name(playing[0][1])} PLAYS AND TURNS THE VIEW", (0, 220, 255)
    if looking:
        return f"HANDS: {hand_name(looking[0][1])} TURNS THE VIEW", (255, 160, 0)
    return "HANDS: ONE HAND PLAYS, THE OTHER TURNS THE VIEW", (150, 150, 150)


def diag_label(palm_px, palm_base, shape, phase, hold_s, cooldown_left) -> str:
    """The numbers behind what it read. For working out why something missed.

    Palm size in pixels, the baseline it is compared with, the shape it read and
    where the swing timer is. Nothing here is a setting: he does not tune it, it
    is there so a missed gesture has a reason on screen instead of a guess.
    """
    ratio = (palm_px / palm_base) if palm_base > 0 else 0.0
    if phase == KeyRouter.SWING_HELD:
        timer = f"held {hold_s:.1f}s"
    elif phase == KeyRouter.SWING_PENDING:
        timer = "arming"
    elif cooldown_left > 0.0:
        timer = f"cooldown {cooldown_left:.1f}s"
    else:
        timer = "idle"
    return (f"DIAG palm {palm_px:.0f}px base {palm_base:.0f} x{ratio:.2f} | "
            f"{shape or 'no shape'} | swing {timer}")


def look_label(look_on, suspended, hand_present, learning=False):
    """One short line describing the camera look state. No numbers to change."""
    if not look_on:
        return "LOOK OFF (F7 TO LEARN)", (150, 150, 150)
    if learning:
        return "LOOK - LEARNING YOUR HAND", (0, 220, 255)
    if suspended:
        return "LOOK - YOUR MOUSE HAS IT", (0, 165, 255)
    if not hand_present:
        return "LOOK ON - NO OTHER HAND", (150, 150, 150)
    return "LOOK ON", (0, 255, 0)


# ---------------------------------------------------------------------------
# The fun layer: sound, combo, cooldown ring, the amber "not in front" warning
# ---------------------------------------------------------------------------

def make_thwip(volume: float = SOUND_VOLUME, ms: int = SOUND_MS,
               sr: int = SOUND_SAMPLE_RATE, start_hz: float = SOUND_START_HZ,
               end_hz: float = SOUND_END_HZ) -> bytes:
    """A short web-shooter "thwip" as WAV bytes, built once at startup.

    A noise burst whose top end sweeps shut, over a tone that falls fast: that is
    the whole trick. Deterministic, so it sounds the same every run.
    """
    n = max(1, int(sr * max(1, ms) / 1000.0))
    t = np.arange(n, dtype=np.float64) / float(sr)
    frac = t / max(t[-1], 1e-9)
    # the pitch falls fast then settles, like a web line leaving the shooter
    hz = start_hz * (end_hz / start_hz) ** (frac ** 0.55)
    phase = 2.0 * np.pi * np.cumsum(hz) / float(sr)

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, n)
    wide = np.convolve(noise, np.ones(3) / 3.0, mode="same")      # bright air
    tight = np.convolve(noise, np.ones(24) / 24.0, mode="same")   # dull air
    bright = 1.0 - frac ** 0.7
    air = wide * bright + tight * (1.0 - bright) * 1.6

    envelope = np.exp(-t * (5.0 / max(1e-6, ms / 1000.0)))
    attack = np.clip(t / 0.004, 0.0, 1.0)        # 4 ms so it never clicks
    body = np.sin(phase) * 0.55 + air * 0.9
    samples = body * envelope * attack
    peak = float(np.max(np.abs(samples))) or 1.0
    samples = samples / peak * max(0.0, min(1.0, float(volume)))
    pcm = (samples * 32767.0).astype("<i2").tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sr))
        wav.writeframes(pcm)
    return buffer.getvalue()


class SoundPlayer:
    """Plays the cached thwip without ever blocking the fire path.

    CPython's winsound refuses SND_MEMORY together with SND_ASYNC - it raises
    "Cannot play asynchronously from memory" before the call ever reaches the
    API - so a memory image can only be played by blocking. The blocking play
    therefore runs on a small daemon thread with a one-slot queue: the fire path
    drops the request and returns, the worker plays the sound. ctypes releases
    the GIL for the duration, so nothing else in Python stalls either.
    """

    def __init__(self, enabled: bool = SOUND_ON, volume: float = SOUND_VOLUME,
                 winsound_module=None):
        self.enabled = bool(enabled)
        self.error = None
        self.data = None
        self.plays = 0
        self.failures = 0
        self._winsound = winsound_module
        self._pending = threading.Event()
        self._stop = threading.Event()
        self._worker = None
        self._lock = threading.Lock()
        try:
            self.data = make_thwip(volume)
        except Exception as exc:          # a broken sound must never stop a swing
            self.error = str(exc)
        if self._winsound is None:
            try:
                import winsound
                self._winsound = winsound
            except Exception as exc:
                self.error = self.error or str(exc)
                self._winsound = None

    @property
    def available(self) -> bool:
        return self._winsound is not None and self.data is not None

    def _ensure_worker(self):
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="sound",
                                                daemon=True)
                self._worker.start()

    def _run(self):
        while not self._stop.is_set():
            if not self._pending.wait(0.2):
                continue
            self._pending.clear()
            self._play_once()

    def _play_once(self):
        winsound_module = self._winsound
        if winsound_module is None or self.data is None:
            return
        try:
            # blocking, and the only combination winsound actually supports
            winsound_module.PlaySound(self.data, winsound_module.SND_MEMORY)
            self.plays += 1
        except Exception as exc:
            self.failures += 1
            self.error = str(exc)
            if self.failures == 1:
                # say it once, then keep trying: one bad play must not mute the tool
                print(f"[webswing] sound failed ({exc}), will keep trying",
                      file=sys.stderr)

    def play(self) -> bool:
        """Ask for one thwip. Returns at once and never raises."""
        if not self.enabled or self.data is None or self._winsound is None:
            return False
        self._ensure_worker()
        self._pending.set()          # one slot: a newer swing replaces a queued one
        return True

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def stop(self):
        self._stop.set()
        self._pending.clear()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=0.5)


def build_fun_layer(sound_on: bool = SOUND_ON, fun_on: bool = FUN):
    """The sound player and combo state as main() builds them.

    The player is built whenever the fun layer is on, even with sound muted: F6
    has to have something to turn on. SOUND_ON only sets the starting state.
    """
    if not fun_on:
        return None, None
    sound = SoundPlayer(enabled=sound_on)
    return sound, FunState(sound)


def sound_status_line(sound) -> str:
    """What the console says about the sound at startup."""
    if sound is None:
        return "sound: not built (FUN is off)"
    if not sound.available:
        return f"sound off ({sound.error})"
    if sound.enabled:
        return f"sound on: {SOUND_MS} ms thwip, F6 mutes it"
    return f"sound off: F6 turns the {SOUND_MS} ms thwip on"


def combo_after(previous: int, last_fire_at: float, now: float,
                window: float = COMBO_WINDOW_S) -> int:
    """How many swings in a row this swing makes."""
    if previous <= 0 or last_fire_at <= -1e9:
        return 1
    if (now - last_fire_at) <= max(0.0, float(window)):
        return int(previous) + 1
    return 1


def cooldown_progress(cooldown_left: float, cooldown_total: float) -> float:
    """0.0 the moment a swing fires, 1.0 when the cooldown is over."""
    if cooldown_total <= 0.0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - (float(cooldown_left) / float(cooldown_total))))


def combo_alpha(now: float, last_fire_at: float, show_ms: float = COMBO_SHOW_MS,
                fade_ms: float = COMBO_FADE_MS) -> float:
    """1.0 while the combo is fresh, fading to 0.0 as it drops back to the counter."""
    age_ms = (now - last_fire_at) * 1000.0
    if age_ms < 0.0 or age_ms >= show_ms:
        return 0.0
    if fade_ms <= 0.0:
        return 1.0
    return max(0.0, min(1.0, (show_ms - age_ms) / fade_ms))


def arabic_duration(seconds: float) -> str:
    """Rough playing time in Egyptian Arabic, because it is read, not parsed."""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    if minutes <= 0:
        return f"{secs} ثانية"
    if minutes == 1:
        return f"دقيقة و{secs} ثانية"
    if minutes == 2:
        return f"دقيقتين و{secs} ثانية"
    return f"{minutes} دقايق و{secs} ثانية"


def safe_print(text: str, stream=None) -> None:
    """print() that cannot crash on a console that cannot encode the text.

    The Arabic summary is fine on a Windows console, but a redirected console or
    an odd code page can raise UnicodeEncodeError, and that must never take the
    shutdown path down with it.
    """
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"), file=stream)


def summary_lines(swings: int, best_combo: int, seconds: float) -> list[str]:
    """The two lines printed when the tool stops. Arabic first, English as a fallback."""
    played = arabic_duration(seconds)
    minutes, secs = divmod(max(0, int(round(seconds))), 60)
    return [
        f"قفلت بعد {int(swings)} سوينج، أحسن كومبو {int(best_combo)}، ولعبت {played}.",
        f"session: {int(swings)} swing(s), best combo {int(best_combo)}, {minutes}m {secs}s",
    ]


class FunState:
    """Sound, combo and session bookkeeping: one call per fire, one per frame."""

    def __init__(self, sound=None, combo_on: bool = COMBO_ON,
                 window: float = COMBO_WINDOW_S):
        self.sound = sound
        self.combo_on = bool(combo_on)
        self.window = float(window)
        self.combo = 0
        self.best_combo = 0
        self.session_swings = 0
        self.last_fire_at = -1e9

    def on_fire(self, now: float) -> int:
        """A swing just happened: sound, session count, combo."""
        if self.sound is not None:
            self.sound.play()
        self.session_swings += 1
        if self.combo_on:
            self.combo = combo_after(self.combo, self.last_fire_at, now, self.window)
            self.best_combo = max(self.best_combo, self.combo)
        self.last_fire_at = now
        return self.combo

    def tick(self, now: float) -> None:
        """Once per frame: drop the combo when the gap gets too long."""
        if self.combo_on and self.combo and (now - self.last_fire_at) > self.window:
            self.combo = 0


_OVERLAY_CACHE = {}


def load_overlay(name: str, folder: str | None = None, imread=None):
    """Load a shipped RGBA overlay once. Missing file = no overlay, never an error."""
    folder = ASSET_DIR if folder is None else folder
    path = os.path.join(folder, f"{name}.png")
    if path in _OVERLAY_CACHE:
        return _OVERLAY_CACHE[path]
    data = None
    try:
        if imread is None:
            import cv2
            imread = cv2.imread
        loaded = imread(path, -1)
        if loaded is not None and loaded.ndim == 3 and loaded.shape[2] == 4:
            data = loaded
    except Exception:
        data = None
    _OVERLAY_CACHE[path] = data
    return data


def blit_rgba(frame, overlay, x: int, y: int, alpha: float = 1.0):
    """Paste an RGBA image onto a BGR frame, honouring its alpha and a fade."""
    if overlay is None or frame is None:
        return frame
    fade = max(0.0, min(1.0, float(alpha)))
    if fade <= 0.0:
        return frame
    fh, fw = frame.shape[:2]
    oh, ow = overlay.shape[:2]
    x, y = int(x), int(y)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + ow), min(fh, y + oh)
    if x1 <= x0 or y1 <= y0:
        return frame
    patch = overlay[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (patch[:, :, 3].astype(np.float32) / 255.0 * fade)[:, :, None]
    region = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (patch[:, :, :3].astype(np.float32) * a
                           + region * (1.0 - a)).astype(frame.dtype)
    return frame


def draw_cooldown_ring(cv2, frame, centre, radius: int, progress: float,
                       colour=(0, 170, 255)):
    """A thin arc that fills as the cooldown drains: the rhythm, made visible."""
    radius = max(10, int(radius))
    cv2.ellipse(frame, centre, (radius, radius), 0, 0, 360, (80, 80, 80), 1)
    sweep = int(round(360.0 * max(0.0, min(1.0, progress))))
    if sweep > 0:
        cv2.ellipse(frame, centre, (radius, radius), 0, -90, -90 + sweep, colour, 3)


def draw_score(cv2, frame, width: int, session: int, combo: int, alpha: float,
               combo_label=None):
    """Small session count in the corner, big combo number while it is fresh."""
    text = f"{int(session):03d}"
    (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.0, 1)
    org = (width - tw - 12, 20)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 0, 0), 3)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_PLAIN, 1.0, (205, 205, 205), 1)
    if alpha <= 0.0 or combo < 2:
        return
    big = f"x{int(combo)}"
    scale = 2.0
    (bw, bh), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_DUPLEX, scale, 3)
    x = width - bw - 16
    y = 44 + bh
    colour = (int(60 * (0.4 + 0.6 * alpha)), int(235 * (0.4 + 0.6 * alpha)),
              int(255 * (0.4 + 0.6 * alpha)))
    # a dark edge under the number so it reads over the picture, not just over black
    cv2.putText(frame, big, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 6)
    cv2.putText(frame, big, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, colour, 3)
    if combo_label is not None:
        blit_rgba(frame, combo_label, x - combo_label.shape[1] - 8,
                  y - combo_label.shape[0] - 2, alpha)


def draw_overlay(cv2, frame, shared: SharedState, camera_fps: float, paused: bool):
    with shared.lock:
        hands = list(shared.hands)
        infer_size = shared.frame_size
        verdict = shared.verdict
        machine_state = shared.machine_state
        cooldown_left = shared.cooldown_left
        last_fire_at = shared.last_fire_at
        focused = shared.focused
        infer_ms = shared.infer_ms
        infer_fps = shared.infer_fps
        look_on = shared.look_on
        look_suspended = shared.look_suspended
        look_hand = shared.look_hand
        look_calibrating = shared.look_calibrating
        cooldown_s = shared.cooldown_s
        swing_hold_s = shared.swing_hold_s
        walking = shared.walking
        crawling = shared.crawling
        jumping = shared.jumping
        gesture_shape = shared.gesture_shape
        palm_px = shared.palm_px
        palm_base = shared.palm_base
        swing_phase = shared.swing_phase
        combo = shared.combo
        session_swings = shared.session_swings
        error = shared.error

    if MIRROR_PREVIEW:
        frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    sx, sy = w / float(infer_size[0]), h / float(infer_size[1])

    swing_scaled = None
    if DRAW_LANDMARKS:
        for points, label, role, is_web in hands:
            if role == Role.SWING:
                colour = (0, 255, 0) if is_web else (0, 200, 255)
            elif role == Role.LOOK:
                colour = (255, 160, 0) if look_on else (120, 120, 120)
            else:
                colour = (120, 120, 120)
            scaled = []
            for x, y in points:
                px, py = x * sx, y * sy
                if MIRROR_PREVIEW:
                    px = w - px
                scaled.append((int(px), int(py)))
            for a, b in HAND_EDGES:
                cv2.line(frame, scaled[a], scaled[b], colour, 2)
            if role == Role.SWING:
                swing_scaled = scaled
            for p in scaled:
                cv2.circle(frame, p, 3, (255, 255, 255), -1)
            name = f"{label or '?'} {role}"
            cv2.putText(frame, name, (scaled[WRIST][0] - 20, scaled[WRIST][1] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)

    label, colour = state_label(verdict, machine_state, cooldown_left, last_fire_at,
                                focused, paused, swing_hold_s, walking, jumping,
                                crawling)
    cv2.rectangle(frame, (0, 0), (w, 46), (0, 0, 0), -1)
    cv2.putText(frame, label, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2)

    look_text, look_colour = look_label(look_on, look_suspended, look_hand,
                                        look_calibrating)
    cv2.putText(frame, look_text, (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, look_colour, 1)

    sees_text, sees_colour = sees_label(gesture_shape)
    cv2.putText(frame, sees_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sees_colour, 1)

    roles_text, roles_colour = roles_label(hands)
    cv2.putText(frame, roles_text, (10, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                roles_colour, 1)

    diag_text = diag_label(palm_px, palm_base, gesture_shape, swing_phase,
                           swing_hold_s, cooldown_left)
    cv2.putText(frame, diag_text, (10, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (150, 150, 150), 1)

    if verdict.fingers:
        txt = "  ".join(f"{n[0].upper()}:{verdict.fingers[n][0][:3]}"
                        for n in FINGER_ORDER)
        cv2.putText(frame, txt, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1)

    if FUN:
        now = time.monotonic()
        if COOLDOWN_RING and swing_scaled is not None and verdict.is_web_shooter \
                and (machine_state == GestureStateMachine.HELD or cooldown_left > 0.0):
            centre = (int(sum(swing_scaled[i][0] for i in PALM_INDICES) / len(PALM_INDICES)),
                      int(sum(swing_scaled[i][1] for i in PALM_INDICES) / len(PALM_INDICES)))
            wrist = swing_scaled[WRIST]
            span = max(math.hypot(swing_scaled[i][0] - wrist[0], swing_scaled[i][1] - wrist[1])
                       for i in PALM_INDICES[1:])
            if machine_state == GestureStateMachine.HELD:
                draw_cooldown_ring(cv2, frame, centre, int(span * 0.8), 1.0,
                                   (0, 220, 0))
            else:
                draw_cooldown_ring(cv2, frame, centre, int(span * 0.8),
                                   cooldown_progress(cooldown_left, cooldown_s))

        if NOT_FOCUSED_WARNING and verdict.is_web_shooter and not focused and not paused:
            # the pose is right, the game is not in front: say why nothing happened
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 165, 255), 3)
            warning = load_overlay("not_in_front")
            if warning is not None:
                blit_rgba(frame, warning, (w - warning.shape[1]) // 2, h - 56, 1.0)

        if COMBO_ON or session_swings:
            draw_score(cv2, frame, w, session_swings, combo,
                       combo_alpha(now, last_fire_at), load_overlay("combo"))

    stats = f"cam {camera_fps:.0f}fps  ai {infer_fps:.0f}fps  {infer_ms:.1f}ms"
    cv2.putText(frame, stats, (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    if error:
        cv2.putText(frame, error[:60], (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1)
    return frame




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def list_cameras(max_index: int = 6) -> list[int]:
    import cv2
    found = []
    for i in range(max_index):
        try:
            cap, _name = open_capture(cv2, i)
        except RuntimeError:
            continue
        try:
            ok, _ = cap.read()
            if ok:
                found.append(i)
        finally:
            cap.release()
    return found


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Web-shooter gesture -> Space + Shift")
    p.add_argument("--camera", type=int, default=CAMERA_INDEX, help="camera index")
    p.add_argument("--no-focus-check", action="store_true",
                   help="fire even when the game window is not in front")
    p.add_argument("--no-preview", action="store_true", help="start with the preview hidden")
    p.add_argument("--preview", action="store_true", help="force the preview on at start")
    p.add_argument("--window-keyword", default=None,
                   help="override the window title keyword")
    p.add_argument("--list-cameras", action="store_true", help="list working camera indexes")
    p.add_argument("--debug", action="store_true", help="print timing for every swing")
    p.add_argument("--safe", action="store_true",
                   help="swing only: no camera look, no pointer watching, no hooks")
    p.add_argument("--fps", type=int, default=CAPTURE_FPS,
                   help=f"cap on camera reads per second (default {CAPTURE_FPS}; "
                        "60 is worth a try when --bench shows the model is quick)")
    p.add_argument("--bench", action="store_true",
                   help="run a few seconds, print where the frame time goes, quit")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.list_cameras:
        found = list_cameras()
        print("working camera indexes:", found if found else "none found")
        return 0 if found else 1

    if sys.platform != "win32":
        print("[webswing] this tool sends keys on Windows only.", file=sys.stderr)
        return 2

    import cv2

    keywords = (args.window_keyword,) if args.window_keyword else GAME_WINDOW_KEYWORDS
    require_focus = REQUIRE_GAME_FOCUS and not args.no_focus_check
    flags = Flags(preview_visible=SHOW_PREVIEW_ON_START and not args.no_preview)
    if args.preview:
        flags.set_preview(True)
    stop = threading.Event()

    started_at = time.monotonic()

    # the fun layer: one switch, built once, never in the input path
    sound, fun = build_fun_layer()
    if FUN:
        line = sound_status_line(sound)
        if sound is not None and not sound.available:
            print(f"[webswing] {line}", file=sys.stderr)
        else:
            print(f"[webswing] {line}")

    look_start = CAMERA_LOOK_ON_START and not args.safe
    try:
        model_path = ensure_model()
        holder = LandmarkerHolder(model_path, 2 if look_start else 1)
        holder.create()
        backend = WindowsInputBackend()
    except Exception as exc:
        print(f"[webswing] could not start: {exc}", file=sys.stderr)
        return 1

    router = KeyRouter(backend)
    router.start()
    machine = GestureStateMachine()
    look = CameraLook()
    shared = SharedState()
    shared.look_on = look_start

    try:
        camera, camera_index = open_camera(
            lambda i: Camera(index=i, fps=max(5, min(120, args.fps))), args.camera)
    except Exception as exc:
        print(f"[webswing] {exc}", file=sys.stderr)
        return 1
    if camera_index != args.camera:
        print(f"[webswing] camera {args.camera} did not open - using camera "
              f"{camera_index} instead.")
    camera.start()

    # no hook: the pointer is read once per frame, and only while hand look is on
    watcher = None
    if not args.safe:
        watcher = CursorWatcher()
        if not watcher.available:
            print(f"[webswing] could not read the pointer ({watcher.error}). Hand look "
                  "will not stand down while you use the mouse.", file=sys.stderr)

    def look_failed(exc):
        flags.set_look(False)
        print(f"[webswing] mouse move failed ({exc}) - camera look switched off",
              file=sys.stderr)

    pilot = LookPilot(look, backend, watcher, on_error=look_failed)
    pilot.start()

    if args.bench:
        def bench_stop():
            time.sleep(BENCH_SECONDS)
            flags.request_quit()
        threading.Thread(target=bench_stop, daemon=True).start()
        print(f"[webswing] bench: running for {BENCH_SECONDS} s, then the timings.")

    infer = threading.Thread(
        target=inference_loop,
        args=(camera, holder, machine, router, look, shared, flags, stop),
        kwargs={"require_focus": require_focus, "keywords": keywords,
                "debug": args.debug, "fun": fun},
        name="inference", daemon=True)
    infer.start()

    window = "Web Swing"
    visible_now = False
    ui_frame = None

    def show_window():
        nonlocal visible_now
        if visible_now:
            return
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, int(FRAME_WIDTH * PREVIEW_SCALE),
                         int(FRAME_HEIGHT * PREVIEW_SCALE))
        make_window_topmost(window)
        visible_now = True

    def hide_window():
        nonlocal visible_now
        if not visible_now:
            return
        cv2.destroyWindow(window)
        visible_now = False

    # hotkeys
    try:
        def toggle_look():
            # hotkey thread: "that felt wrong, learn me again" - nothing to tune
            if args.safe:
                print("[webswing] safe mode: camera look stays off.", flush=True)
                return
            if not flags.look_enabled:
                flags.set_look(True)
                holder.request(2)
            look.relearn(time.monotonic())
            print("[webswing] learning your hand again - hold it where you want "
                  "the middle of the view", flush=True)

        def toggle_sound():
            # hotkey thread: flip one bool, nothing else
            if sound is None:
                print("[webswing] FUN is off: no sound to toggle", flush=True)
                return
            on = sound.toggle()
            print(f"[webswing] sound {'on' if on else 'muted'}", flush=True)

        hotkeys = HotkeyListener(WindowsHotkeyBackend(),
                                 on_toggle_preview=flags.toggle_preview,
                                 on_toggle_pause=flags.toggle_pause,
                                 on_quit=flags.request_quit,
                                 on_toggle_look=toggle_look,
                                 on_toggle_sound=toggle_sound)
    except Exception as exc:
        print(f"[webswing] hotkeys unavailable ({exc}). F7/F8/F9/F10 will not work.",
              file=sys.stderr)
        hotkeys = HotkeyListener(None, lambda: None, lambda: None, lambda: None,
                                 lambda: None)
    if not hotkeys.start():
        print(f"[webswing] hotkeys unavailable ({hotkeys.error}). "
              "F7/F8/F9/F10 will not work.", file=sys.stderr)
        if flags.preview_visible:
            # without F8 he could not hide a window that stutters his game
            flags.set_preview(False)
            print("[webswing] starting with the preview hidden because F8 is not "
                  "available. Use --preview to show it anyway.", file=sys.stderr)

    for key, why in sorted(hotkeys.failed.items()):
        print(f"[webswing] could not take {key.upper()} ({why}) - that key still "
              "works, the tool just will not see it.", file=sys.stderr)
    if args.safe:
        print("[webswing] safe mode: swing only. No hand camera look, no pointer "
              "watching, no hooks of any kind.")
    print(f"[webswing] Web Swing {VERSION}")
    print(f"[webswing] running from {BASE_DIR}")
    print(f"[webswing] camera {camera_index} open via {camera.backend_used}")
    keys_help = ("F7 learn my hand again   F8 preview on/off   F9 pause/resume   "
                 "F10 quit")
    if sound is not None:      # muted or not, F6 is the key that changes it
        keys_help = "F6 sound on/off   " + keys_help
    print(f"[webswing] running.  {keys_help}")
    print(f"[webswing] open hand forward or flat palm = {KEY_WALK!r}   closed fist = "
          f"{KEY_JUMP!r}   index+pinky = {KEY_JUMP!r} then {KEY_SWING!r} held   "
          f"fast hand drop = {KEY_DIVE!r}")
    print(f"[webswing] hand camera look: {'on' if look_start else 'off'}"
          + (" - watching how you move for a moment" if look_start else ""))
    if not require_focus:
        print("[webswing] focus guard OFF - the gesture will fire in any window.")

    ui_interval = 1.0 / max(1, UI_REFRESH_HZ)
    next_ui = time.monotonic()
    next_debug = time.monotonic() + 2.0
    printed_look = flags.look_enabled

    try:
        while not stop.is_set() and not flags.quit_requested:
            if flags.look_enabled != printed_look:
                printed_look = flags.look_enabled
                print(f"[webswing] hand camera look {'ON' if printed_look else 'OFF'}",
                      flush=True)
            if flags.preview_visible:
                if not visible_now:
                    show_window()
                now = time.monotonic()
                if now < next_ui:
                    # wait for the next redraw, or wake the instant he hits F10
                    flags.quit_event.wait(min(next_ui - now, 0.05))
                else:
                    next_ui = now + ui_interval
                    frame, _seq, _t = camera.latest.peek()
                    try:
                        if frame is not None:
                            if ui_frame is None or ui_frame.shape != frame.shape:
                                ui_frame = np.empty_like(frame)
                            np.copyto(ui_frame, frame)   # no fresh 900 KB every draw
                            cv2.imshow(window, draw_overlay(cv2, ui_frame, shared,
                                                            camera.fps, flags.paused))
                        cv2.waitKey(1)
                    except cv2.error:
                        # window closed from the title bar - carry on headless
                        hide_window()
                        flags.set_preview(False)
            else:
                # hidden: no window calls, no drawing, and no CPU while it waits
                if visible_now:
                    hide_window()
                flags.quit_event.wait(0.05)
            if args.debug and time.monotonic() >= next_debug:
                next_debug = time.monotonic() + 2.0
                print(f"[webswing] window in front: {foreground_window_title()!r}  "
                      f"focused={game_is_focused(keywords)}")
            if shared.error:
                print(f"[webswing] {shared.error}", file=sys.stderr)
                break
            if camera.error:
                print(f"[webswing] {camera.error}", file=sys.stderr)
                break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        hotkeys.stop()
        pilot.stop()
        if watcher is not None:
            watcher.stop()
        router.stop()
        if sound is not None:
            sound.stop()
        camera.stop()
        # let the inference thread finish the frame it is on before the model is
        # freed: closing a landmarker mid-detect aborts the whole process
        # only free the model once the inference thread is really gone
        close_model_when_idle(holder, infer, timeout=2.0)
        try:
            if visible_now:
                cv2.destroyWindow(window)
            cv2.destroyAllWindows()
        except Exception:
            pass
        print(f"[webswing] stopped after {machine.fire_count} swing(s).")
        for line in perf_lines(shared.perf, shared.slow_frames):
            print(line)
        if FUN and SESSION_SUMMARY and fun is not None:
            for line in summary_lines(fun.session_swings or machine.fire_count,
                                      fun.best_combo, time.monotonic() - started_at):
                safe_print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
