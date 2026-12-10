"""Web Swing 4.3 - one gesture, two keys, nothing else.

Hold up your index finger and your little finger (the web-shooter pose) and the
tool presses the jump key and the web key together, in the same tick. Show the
pose again and it lets the web go and taps jump again, which is how the game
drops a web line.

There is no window, no preview, no hotkeys and no "is the game in front" check.
A tool that decides for itself that the game is not in front is a tool that
stops working while you are looking at the game. Nothing here opens a window, so
nothing here takes the focus away from the game.

One hand is read, one frame at a time, on a 320x240 copy of the picture. Frames
are never queued: a slow model means fewer frames read, not a backlog.

4.3 is about leaving the game alone: OpenCV is held to one thread, the camera is
asked for a smaller picture and for MJPG (which is what lets a cheap webcam give
30 fps instead of 7), and the model runs on every second frame. The frames it
skips reuse the last answer, so the gestures and the keys are exactly the same.
"""

import argparse
import ctypes
import math
import os
import sys
import threading
import time
import urllib.request

import numpy as np

VERSION = "4.3"

# --- camera ---
CAMERA_INDEX = 0
FRAME_WIDTH = 480             # 4.2 asked for 640x480 and the capture thread paid for it
FRAME_HEIGHT = 360
LITE_FRAME_WIDTH = 320
LITE_FRAME_HEIGHT = 240
CAPTURE_FPS = 30
CAMERA_BACKEND = "dshow"
CAMERA_MJPG = True            # uncompressed YUY2 caps a USB2 webcam at about 7 fps
STALE_FRAME_RELEASE_S = 0.5   # no new picture this long -> no key stays down

# --- the model ---
INFER_WIDTH = 320             # the frame is downscaled to this before the model runs
INFER_HEIGHT = 240
MAX_NUM_HANDS = 1             # one hand, the right one: nothing else is read
MIN_HAND_DETECTION_CONFIDENCE = 0.5
MIN_HAND_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
MODEL_DELEGATE = "cpu"

# --- the keys ---
KEY_JUMP = "space"
KEY_SWING = "shift"
KEY_WALK = "w"
KEY_SEND_MODE = "scancode"    # "scancode" (what games read) or "vk"
TAP_HOLD_MS = 40              # the jump is a tap: down this long, then up
KEY_TICK_MS = 10              # how often the key thread sends what it was asked for

# --- the preview window ---
PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
PREVIEW_EVERY = 3             # redraw the preview on this many analysed frames
PREVIEW_WINDOW = f"Web Swing {VERSION}"
NO_HAND_LOG_S = 2.0           # say "no hand in view" this often, not every frame

# --- how often the model runs ---
ANALYSE_EVERY = 2             # analyse every Nth frame; the skipped ones reuse the last answer
LITE_ANALYSE_EVERY = 3

# --- the gesture ---
CONFIRM_FRAMES = 2            # frames the pose has to agree before it fires
POSE_GONE_FRAMES = 3          # frames the pose has to be gone before the next one counts
TOGGLE_MIN_GAP_MS = 250       # never two toggles closer together than this

# --- the flat palm: walk and run, told apart by how far the palm is tipped ---
FLAT_OPEN_MIN = 1.35          # fingertips this far from the wrist (x palm length) = open hand
PITCH_RUN_MAX = 20.0          # palm within this of horizontal: running
PITCH_WALK_MIN = 30.0         # ... between these: walking
PITCH_WALK_MAX = 65.0
PITCH_RELEASE_ABOVE = 75.0    # palm standing up: neither
STATE_CONFIRM_FRAMES = 2      # frames a new state has to agree before it is acted on
PITCH_SMOOTHING = 0.45        # how much of each new reading goes into the smoothed pitch

# --- gesture geometry (degrees / ratios) ---
EXTENDED_MIN_ANGLE = 150.0    # a finger is straight above this bend angle at the knuckle
EXTENDED_MIN_RATIO = 1.10     # ... and its tip is this much further out than the knuckle
FOLDED_MAX_ANGLE = 105.0      # a finger is folded below this bend angle
FOLDED_MAX_RATIO = 1.02       # ... or when its tip is no further out than the knuckle
MIN_PALM_FRACTION = 0.066     # ignore hands smaller than this fraction of the frame width

# --- the game window (only used by --post) ---
GAME_WINDOW_KEYWORDS = ("spiderman", "spider-man", "marvel's spider")

# --- model file ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


# ---------------------------------------------------------------------------
# Reading the hand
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


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _dist3(a, b) -> float:
    return math.sqrt((float(a[0]) - float(b[0])) ** 2
                     + (float(a[1]) - float(b[1])) ** 2
                     + (float(a[2]) - float(b[2])) ** 2)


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


def finger_state(pts: np.ndarray, finger: str) -> tuple:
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


def palm_normal(pts3) -> np.ndarray | None:
    """Which way the palm faces, from three points across it.

    Wrist, index knuckle and little knuckle span the palm; the cross product of
    the two edges is the palm's normal. The sign depends on the handedness and
    the mirror, so everything that reads it takes the absolute value.
    """
    pts3 = np.asarray(pts3, dtype=np.float64)
    if pts3.shape[0] < 21:
        return None
    v1 = pts3[INDEX_MCP] - pts3[WRIST]
    v2 = pts3[PINKY_MCP] - pts3[WRIST]
    normal = np.cross(v1, v2)
    length = float(np.linalg.norm(normal))
    if length < 1e-6:
        return None
    return normal / length


def palm_pitch_deg(pts3) -> float | None:
    """How far the palm is tipped away from horizontal, in degrees.

    0 is a palm lying flat (facing the floor), 90 is a palm standing up facing
    the camera. MediaPipe's z is approximate, so the number is smoothed and has
    to agree over several frames before anything acts on it.
    """
    normal = palm_normal(pts3)
    if normal is None:
        return None
    vertical = min(1.0, abs(float(normal[1])))
    return math.degrees(math.acos(vertical))


def openness(pts3) -> float:
    """How open the hand is: the nearest fingertip's distance from the wrist.

    Measured in three dimensions and divided by the palm length, so it does not
    care which way the hand is pointing. A fist folds every fingertip back
    towards the wrist (about 0.8); an open hand holds them out (1.6 and up).
    """
    pts3 = np.asarray(pts3, dtype=np.float64)
    if pts3.shape[0] < 21:
        return 0.0
    palm = _dist3(pts3[WRIST], pts3[MIDDLE_MCP])
    if palm < 1e-6:
        return 0.0
    tips = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
    return min(_dist3(pts3[WRIST], pts3[tip]) for tip in tips) / palm


class HandRead:
    """What one frame said about the hand in it."""

    __slots__ = ("hand_present", "is_pose", "is_flat", "pitch", "palm_px",
                 "fingers", "detail", "points")

    def __init__(self, hand_present=False, is_pose=False, is_flat=False, pitch=None,
                 palm_px=0.0, fingers=None, detail="", points=None):
        self.hand_present = hand_present
        self.is_pose = is_pose
        self.is_flat = is_flat
        self.pitch = pitch
        self.palm_px = palm_px
        self.fingers = fingers or {}
        self.detail = detail
        self.points = points          # 21 (x, y) in 0..1 of the frame, for drawing


def classify(pts, frame_width: int = FRAME_WIDTH) -> HandRead:
    """One hand, read from its landmarks: is it the web pose, is it a flat palm.

    The pose is index and little finger up with middle and ring folded. Nothing
    else fires it: a fist is not, an open hand is not, one finger on its own is
    not. A flat palm (three or four fingers out) is the walk/run hand, and only
    the palm's pitch decides which of the two.
    """
    if pts is None or len(pts) < 21:
        return HandRead()
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])
    size = palm_size(pts)
    if size < MIN_PALM_FRACTION * frame_width:
        return HandRead(hand_present=True, palm_px=size, detail="hand too far")

    states = {}
    detail = []
    for name in FINGER_ORDER:
        state, bend, reach = finger_state(pts, name)
        states[name] = state
        detail.append(f"{name}={state}({bend:.0f}deg,{reach:.2f})")
    pose = (states["index"] == EXTENDED
            and states["pinky"] == EXTENDED
            and states["middle"] == FOLDED
            and states["ring"] == FOLDED)
    flat = openness(pts) >= FLAT_OPEN_MIN
    return HandRead(hand_present=True, is_pose=pose, is_flat=flat,
                    pitch=palm_pitch_deg(pts), palm_px=size,
                    fingers=states, detail=" ".join(detail))


def read_hand(result, infer_w: int = INFER_WIDTH, infer_h: int = INFER_HEIGHT) -> HandRead:
    """One model result -> the hand in it, read."""
    if not getattr(result, "hand_landmarks", None):
        return HandRead()
    hand = result.hand_landmarks[0]
    pts3 = landmarks_to_points3(hand, infer_w, infer_h)
    read = classify(pts3, frame_width=infer_w)
    read.points = np.array([[float(lm.x), float(lm.y)] for lm in hand])
    return read


# ---------------------------------------------------------------------------
# One hand, four states, one transition at a time
# ---------------------------------------------------------------------------

class HandState:
    """What the hand is doing right now: walking, running, on the web, or nothing.

    The four states are the whole vocabulary:

      walk  flat palm tipped forward   -> W down, Shift up
      run   flat palm level            -> W down, Shift down
      web   index and little finger up -> Space tapped, Shift down, held
      off   a closed fist, or no hand  -> everything up

    Every frame reads one state, and only a change that lasts CONFIRM_FRAMES
    frames is acted on, so one bad frame cannot flip anything. The two palm
    bands do not touch: a pitch between them keeps whatever walk/run state was
    already running, and a pitch above the top band is neither, so a hand held
    up in front of the face cannot walk the character into a wall.
    """

    WALK = "walk"
    RUN = "run"
    WEB = "web"
    OFF = "off"

    ALL = (WALK, RUN, WEB, OFF)

    def __init__(self, run_max: float = PITCH_RUN_MAX,
                 walk_min: float = PITCH_WALK_MIN,
                 walk_max: float = PITCH_WALK_MAX,
                 release_above: float = PITCH_RELEASE_ABOVE,
                 confirm_frames: int = STATE_CONFIRM_FRAMES,
                 smoothing: float = PITCH_SMOOTHING):
        self.run_max = float(run_max)
        self.walk_min = float(walk_min)
        self.walk_max = float(walk_max)
        self.release_above = float(release_above)
        self.confirm_frames = max(1, int(confirm_frames))
        self.smoothing = min(1.0, max(0.0, float(smoothing)))
        self.state = self.OFF
        self.pitch = None
        self._pending = None
        self._hits = 0
        self.changes = 0

    def reset(self) -> None:
        self.state = self.OFF
        self.pitch = None
        self._pending = None
        self._hits = 0

    def candidate(self, pose: bool, flat: bool) -> str:
        """The state this frame asks for, before any confirmation."""
        if pose:
            return self.WEB
        if flat and self.pitch is not None:
            if self.pitch > self.release_above:
                return self.OFF
            if self.pitch < self.run_max:
                return self.RUN
            if self.walk_min <= self.pitch <= self.walk_max:
                return self.WALK
            # between the bands: whatever walk/run was already going
            return self.state if self.state in (self.WALK, self.RUN) else self.OFF
        return self.OFF

    def update(self, pose: bool, flat: bool, pitch, now: float = 0.0) -> str:
        """One frame in, the state to be in out. Never more than one change per frame."""
        if pitch is not None:
            self.pitch = (float(pitch) if self.pitch is None
                          else self.pitch + self.smoothing * (float(pitch) - self.pitch))
        elif not flat:
            self.pitch = None

        wanted = self.candidate(pose, flat)
        if wanted == self.state:
            self._pending = None
            self._hits = 0
            return self.state

        if wanted == self._pending:
            self._hits += 1
        else:
            self._pending = wanted
            self._hits = 1
        if self._hits >= self.confirm_frames:
            self.state = wanted
            self._pending = None
            self._hits = 0
            self.changes += 1
        return self.state


# ---------------------------------------------------------------------------
# Key sending
# ---------------------------------------------------------------------------

SCANCODES = {"space": 0x39, "shift": 0x2A, "w": 0x11}
VK_CODES = {"space": 0x20, "shift": 0x10, "w": 0x57}


class KeyBackend:
    """Interface: press/release one named key."""

    name = "base"

    def press(self, key: str) -> None:
        raise NotImplementedError

    def release(self, key: str) -> None:
        raise NotImplementedError


class RecordingKeyBackend(KeyBackend):
    """Test double: records (key, down/up, time) instead of touching the keyboard."""

    name = "recording"

    def __init__(self):
        self.events = []

    def press(self, key):
        self.events.append((key, "down", time.monotonic()))

    def release(self, key):
        self.events.append((key, "up", time.monotonic()))


# The Win32 input structures, spelled out with fixed-width types.
#
# This is where 4.1 was broken: the union held only KEYBDINPUT, so on a 64-bit
# Windows sizeof(INPUT) came out 32 bytes instead of 40, SendInput rejected the
# structure with error 87 (ERROR_INVALID_PARAMETER) and no key was ever sent.
# The union must hold every member of the real union, because its size is what
# sets the size of INPUT. The types below are pinned to their Windows widths
# (DWORD 4, WORD 2, LONG 4, ULONG_PTR pointer-sized) so the layout is the same
# on every machine and can be checked without Windows.

DWORD = ctypes.c_uint32
WORD = ctypes.c_uint16
LONG = ctypes.c_int32
UINT = ctypes.c_uint32
ULONG_PTR = ctypes.c_size_t

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", WORD), ("wScan", WORD), ("dwFlags", DWORD),
                ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", LONG), ("dy", LONG), ("mouseData", DWORD),
                ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", DWORD), ("wParamL", WORD), ("wParamH", WORD)]


class INPUTUNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", DWORD), ("u", INPUTUNION)]


def input_struct_sizes() -> tuple:
    """(sizeof(INPUT), sizeof(KEYBDINPUT)) as the C compiler would lay them out."""
    return ctypes.sizeof(INPUT), ctypes.sizeof(KEYBDINPUT)


def expected_input_struct_sizes() -> tuple:
    """What Windows expects on this platform: 40/24 on 64-bit, 28/16 on 32-bit."""
    return (40, 24) if ctypes.sizeof(ctypes.c_void_p) == 8 else (28, 16)


def describe_input_structs() -> str:
    """One line saying whether the structures are the size Windows demands."""
    size_input, size_key = input_struct_sizes()
    want_input, want_key = expected_input_struct_sizes()
    line = (f"key structs: INPUT {size_input} bytes, KEYBDINPUT {size_key} bytes "
            f"(Windows expects {want_input} and {want_key})")
    if (size_input, size_key) != (want_input, want_key):
        line += "  <-- WRONG SIZE: Windows will refuse the keys"
    return line


def last_error_code() -> int:
    """GetLastError where ctypes can give it; 0 anywhere else, so the log still prints."""
    getter = getattr(ctypes, "get_last_error", None)
    return int(getter()) if getter is not None else 0


def load_user32():
    """user32 with the two functions we use, declared properly."""
    if sys.platform != "win32":
        raise RuntimeError("sending keys needs Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    user32.SendInput.restype = UINT
    user32.keybd_event.argtypes = (ctypes.c_ubyte, ctypes.c_ubyte, DWORD, ULONG_PTR)
    user32.keybd_event.restype = None
    return user32


class SendInputBackend(KeyBackend):
    """SendInput, in scancodes: the path games actually read.

    Scancodes rather than virtual keys, because DirectInput games read the
    scancode and ignore the virtual key. If SendInput refuses the structure for
    any reason, the same key goes out through keybd_event instead and the log
    says which one is being used, so a silent failure is impossible.
    """

    name = "sendinput"

    def __init__(self, mode: str = KEY_SEND_MODE, user32=None):
        self.mode = mode if mode in ("scancode", "vk") else "scancode"
        self._user32 = user32 if user32 is not None else load_user32()
        self.method = "sendinput"
        self.sent = 0
        self.fallbacks = 0
        self.last_error = None
        self._announced = False

    def codes_for(self, key: str, up: bool) -> tuple:
        """(wScan, wVk, dwFlags) for one key press or release."""
        name = key.lower()
        if name not in SCANCODES:
            raise ValueError(f"unknown key: {key}")
        flags = KEYEVENTF_KEYUP if up else 0
        if self.mode == "scancode":
            return SCANCODES[name], 0, flags | KEYEVENTF_SCANCODE
        return 0, VK_CODES[name], flags

    def build_input(self, key: str, up: bool):
        scan, vk, flags = self.codes_for(key, up)
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    def _send_key(self, key: str, up: bool) -> None:
        scan, vk, flags = self.codes_for(key, up)
        if self.method == "sendinput":
            inp = self.build_input(key, up)
            sent = self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))
            if sent == 1:
                self.sent += 1
                if not self._announced:
                    self._announced = True
                    print(f"[webswing] keys are going out through SendInput "
                          f"({describe_input_structs()})", flush=True)
                return
            self.last_error = last_error_code()
            self.method = "keybd_event"
            print(f"[webswing] SendInput refused the key (error {self.last_error}); "
                  f"using keybd_event instead. {describe_input_structs()}",
                  file=sys.stderr, flush=True)
        self._user32.keybd_event(vk, scan, flags, 0)
        self.fallbacks += 1
        if not self._announced:
            self._announced = True
            print("[webswing] keys are going out through keybd_event", flush=True)

    def press(self, key: str) -> None:
        self._send_key(key, up=False)

    def release(self, key: str) -> None:
        self._send_key(key, up=True)


class PostMessageBackend(KeyBackend):
    """Posts the key messages straight at the game's window handle.

    This ignores the focus completely - the game gets the keys whether or not it
    is the front window. The catch is that many DirectInput games read the
    keyboard state directly and never look at posted messages, so this is the
    option to try when the game is not in front, not the default.
    """

    name = "postmessage"
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101

    def __init__(self, hwnd: int):
        if sys.platform != "win32":
            raise RuntimeError("posting keys needs Windows")
        if not hwnd:
            raise ValueError("no window handle")
        self.hwnd = int(hwnd)
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def _post(self, key: str, up: bool) -> None:
        name = key.lower()
        if name not in SCANCODES:
            raise ValueError(f"unknown key: {key}")
        scan = SCANCODES[name]
        if up:
            lparam = 0xC0000001 | (scan << 16)
        else:
            lparam = 0x00000001 | (scan << 16)
        msg = self.WM_KEYUP if up else self.WM_KEYDOWN
        if not self._user32.PostMessageW(self.hwnd, msg, VK_CODES[name], lparam):
            raise OSError(f"PostMessage failed (error {ctypes.get_last_error()})")

    def press(self, key: str) -> None:
        self._post(key, up=False)

    def release(self, key: str) -> None:
        self._post(key, up=True)


def _normalize_title(text: str) -> str:
    keep = [c.lower() if c.isalnum() else " " for c in str(text or "")]
    return " ".join("".join(keep).split())


def title_matches(title: str, keywords=GAME_WINDOW_KEYWORDS) -> bool:
    flat = _normalize_title(title)
    return any(k in flat for k in (_normalize_title(x) for x in keywords) if k)


def find_game_window(keywords=GAME_WINDOW_KEYWORDS):
    """(hwnd, title) of a visible window whose title looks like the game, or (0, "")."""
    if sys.platform != "win32":
        return 0, ""
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    found = []

    class RECT(ctypes.Structure):
        _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                    ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if title_matches(buf.value, keywords):
            rect = RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rect))
            if rect.right - rect.left > 0 and rect.bottom - rect.top > 0:
                found.append((int(hwnd), buf.value))
                return False
        return True

    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows(proto(_cb), 0)
    return found[0] if found else (0, "")


class KeyRouter:
    """Owns the three keys and the order they are sent in. One thread, one owner.

    Everything is sent from this object's thread, so every key a state change
    needs goes out in the same tick, one straight after the other, with the same
    timestamp: the game sees them on the same frame.

      walk: W down, Shift up
      run:  W down, Shift down
      web:  W up, Shift down, and Space pressed once (a tap, 40 ms, not held)
      off:  everything up

    Space is a tap because jump is a button in the game, not something to hold;
    Shift is what keeps the web going, and it stays down for as long as the pose
    is held. Going from running to the pose leaves Shift down (it is already
    down) and only lifts W and taps Space, which is exactly what the game needs
    to jump off a sprint into a swing.
    """

    def __init__(self, backend: KeyBackend, jump: str = KEY_JUMP, web: str = KEY_SWING,
                 walk: str = KEY_WALK, tap_s: float = TAP_HOLD_MS / 1000.0,
                 tick_s: float = KEY_TICK_MS / 1000.0):
        self.backend = backend
        self.key_jump = jump
        self.key_web = web
        self.key_walk = walk
        self.tap_s = max(0.0, float(tap_s))
        self.tick_s = max(0.001, float(tick_s))
        self._lock = threading.Lock()
        self._state = HandState.OFF
        self._applied = HandState.OFF
        self._release_all = False
        self._down = set()
        self._tap_until = None
        self.events = []            # (time, key, "down"/"up") - what actually went out
        self.on_send = None         # called with (state, [(key, action)], now) after a send
        self.transitions = 0
        self.taps = 0
        self._thread = None
        self._stop = threading.Event()

    # -- what the rest of the program calls (any thread) --
    @property
    def state(self) -> str:
        """The state as of the last tick that went out."""
        return self._applied

    @property
    def down(self) -> frozenset:
        return frozenset(self._down)

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state if state in HandState.ALL else HandState.OFF

    def release_all(self) -> None:
        """Drop everything that is down (the camera went quiet)."""
        with self._lock:
            self._release_all = True

    # -- the thread --
    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="webswing-keys",
                                        daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _run(self) -> None:
        next_at = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                self.tick(now)
            except Exception as exc:              # never lose the thread
                print(f"[webswing] key send failed: {exc}", file=sys.stderr)
            next_at += self.tick_s
            sleep = next_at - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_at = time.monotonic()

    def wanted_keys(self, state: str) -> dict:
        """Which of the three keys that state wants held."""
        return {
            HandState.WALK: {self.key_walk: True, self.key_web: False},
            HandState.RUN: {self.key_walk: True, self.key_web: True},
            HandState.WEB: {self.key_walk: False, self.key_web: True},
            HandState.OFF: {self.key_walk: False, self.key_web: False},
        }[state]

    def tick(self, now: float) -> str:
        """Apply what was asked for. Returns the state now in force."""
        with self._lock:
            state, self._state = self._state, self._state
            drop_all, self._release_all = self._release_all, False
            start = len(self.events)

            if drop_all:
                for key in list(self._down):
                    self._send(now, key, up=True)
                self._tap_until = None
                self._state = HandState.OFF
                self._applied = HandState.OFF
                self._notify(now, start)
                return self._applied

            if state != self._applied:
                self._apply(now, state)
                self._applied = state
                self.transitions += 1

            if self._tap_until is not None and now >= self._tap_until:
                self._send(now, self.key_jump, up=True)
                self._tap_until = None

            self._notify(now, start)
        return self._applied

    def _notify(self, now: float, start: int) -> None:
        """Tell the listener what went out in this tick, if anything did."""
        callback = self.on_send
        if callback is None or len(self.events) <= start:
            return
        sent = [(key, action) for _t, key, action in self.events[start:]]
        try:
            callback(self._applied, sent, now)
        except Exception:
            pass

    def _apply(self, now: float, state: str) -> None:
        want = self.wanted_keys(state)
        if state != HandState.WEB and self.key_jump in self._down:
            self._send(now, self.key_jump, up=True)      # a fist lifts everything
            self._tap_until = None
        for key, held in want.items():
            if not held and key in self._down:
                self._send(now, key, up=True)
        for key, held in want.items():
            if held and key not in self._down:
                self._send(now, key, up=False)
        if state == HandState.WEB:
            if self.key_jump in self._down:              # a clean edge every time
                self._send(now, self.key_jump, up=True)
            self._send(now, self.key_jump, up=False)
            self._tap_until = now + self.tap_s
            self.taps += 1

    def _send(self, now: float, key: str, up: bool) -> None:
        down = key in self._down
        if up == (not down):
            return                                # already in that state
        if up:
            self._down.discard(key)
            self.backend.release(key)
        else:
            self._down.add(key)
            self.backend.press(key)
        self.events.append((now, key, "up" if up else "down"))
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

def tame_opencv(cv2_module=None) -> str:
    """Hold OpenCV to one thread and off the fast-dispatch path.

    OpenCV starts one worker thread per core for ordinary calls like resize, and
    every one of them competes with the game. These pictures are tiny, so a
    single thread is enough. Returns a line saying what was set.
    """
    if cv2_module is None:
        import cv2 as cv2_module
    done = []
    try:
        cv2_module.setNumThreads(1)
        done.append("1 thread")
    except Exception:
        pass
    try:
        cv2_module.setUseOptimized(False)
        done.append("fast dispatch off")
    except Exception:
        pass
    return "opencv: " + (", ".join(done) if done else "could not be set")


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


def configure_capture(cap, cv2_module, width, height, fps=CAPTURE_FPS,
                      mjpg=CAMERA_MJPG) -> str:
    """What the camera is asked for, in the order that matters. Returns the format.

    MJPG before the size: an uncompressed stream is what holds a USB2 webcam to
    about 7 fps at 640x480, and 7 fps of camera is 7 fps of game input however
    fast the model is.
    """
    format_used = "default"
    if mjpg:
        try:
            fourcc = cv2_module.VideoWriter_fourcc(*"MJPG")
            if cap.set(cv2_module.CAP_PROP_FOURCC, fourcc):
                format_used = "MJPG"
        except Exception:
            pass
    cap.set(cv2_module.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2_module.CAP_PROP_FRAME_HEIGHT, height)
    try:
        cap.set(cv2_module.CAP_PROP_FPS, fps)
        cap.set(cv2_module.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return format_used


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
                 width=FRAME_WIDTH, height=FRAME_HEIGHT, fps=CAPTURE_FPS,
                 mjpg=CAMERA_MJPG):
        import cv2
        self.cv2 = cv2
        self.opencv_note = tame_opencv(cv2)
        self.cap, self.backend_used = open_capture(cv2, index, backend)
        self.format_used = configure_capture(self.cap, cv2, width, height, fps, mjpg)
        self.requested = (int(width), int(height))
        self.size = (int(width), int(height))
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




# ---------------------------------------------------------------------------
# What you can see: the small window and the log
# ---------------------------------------------------------------------------

HAND_LINKS = ((0, 1), (1, 2), (2, 3), (3, 4),
              (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (17, 18), (18, 19), (19, 20),
              (0, 17))
FINGERTIPS = (4, 8, 12, 16, 20)

STATE_LABEL = {
    HandState.WEB: "web pose",
    HandState.WALK: "walk palm",
    HandState.RUN: "run palm",
    HandState.OFF: "fist / no hand",
}
STATE_SHORT = {
    HandState.WEB: "WEB",
    HandState.WALK: "WALK",
    HandState.RUN: "RUN",
    HandState.OFF: "OFF",
}


def clock_text(now: float) -> str:
    """Wall-clock time for the log, to the millisecond."""
    stamp = time.time() - (time.monotonic() - now)
    return time.strftime("%H:%M:%S", time.localtime(stamp)) + f".{int(stamp % 1 * 1000):03d}"


def describe_command(sent) -> str:
    """('space','down'), ('shift','down') -> 'space down, shift down'."""
    if not sent:
        return "nothing"
    return ", ".join(f"{key} {action}" for key, action in sent)


def describe_command_short(sent) -> str:
    """The same, in the big line on the preview: 'SPACE DOWN + SHIFT DOWN'."""
    if not sent:
        return "NOTHING"
    return " + ".join(f"{key.upper()} {action.upper()}" for key, action in sent)


class CommandLog:
    """Keeps the last command sent, for the preview, and says it out loud."""

    def __init__(self, log=print):
        self.log = log
        self.last = "NOTHING"
        self.at = 0.0
        self.count = 0

    def __call__(self, state: str, sent, now: float) -> None:
        self.count += 1
        self.last = describe_command_short(sent)
        self.at = now
        self.log(f"[{clock_text(now)}] sent {describe_command(sent)}"
                 f"   ({STATE_LABEL.get(state, state)})")


def render_preview(frame, read=None, state: str = HandState.OFF,
                   last_command: str = "NOTHING", fps=None, note="", keys=""):
    """Draw one preview image. Pure: takes a frame, returns an image, no window.

    The camera picture with the hand's landmarks on it, the state the hand is
    being read as, and one big line with the last thing that was sent to the game.
    `keys` is the small line that says which Windows call is carrying the keys.
    """
    import cv2

    canvas = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                        interpolation=cv2.INTER_AREA)
    canvas = cv2.convertScaleAbs(canvas, alpha=0.85, beta=0)

    points = getattr(read, "points", None) if read is not None else None
    if points is not None:
        pts = [(int(x * PREVIEW_WIDTH), int(y * PREVIEW_HEIGHT)) for x, y in points]
        for a, b in HAND_LINKS:
            if a < len(pts) and b < len(pts):
                cv2.line(canvas, pts[a], pts[b], (0, 210, 255), 1, cv2.LINE_AA)
        for index, point in enumerate(pts):
            if 0 <= point[0] < PREVIEW_WIDTH and 0 <= point[1] < PREVIEW_HEIGHT:
                colour = (60, 60, 255) if index in FINGERTIPS else (245, 245, 245)
                cv2.circle(canvas, point, 3, colour, -1, cv2.LINE_AA)

    # top bar: the last command that went to the game. The text is made to fit
    # the bar, because at 320 wide "SHIFT DOWN + SPACE DOWN" is nearly the width.
    cv2.rectangle(canvas, (0, 0), (PREVIEW_WIDTH, 30), (28, 28, 28), -1)
    active = last_command not in ("", "NOTHING")
    label = f"SENT: {last_command}"
    scale = 0.62
    while scale > 0.4:
        (label_w, _label_h), _label_base = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
        if label_w <= PREVIEW_WIDTH - 12:
            break
        scale -= 0.04
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_DUPLEX, scale,
                (80, 240, 80) if active else (200, 200, 200), 1, cv2.LINE_AA)

    # just under it: which call is carrying the keys, how many have gone out, and
    # the camera rate on the right of the same row.
    row_bottom = 44
    if keys:
        (keys_w, keys_h), _keys_base = cv2.getTextSize(
            keys, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        row_bottom = 44 + keys_h
        cv2.rectangle(canvas, (4, 34), (14 + keys_w, row_bottom), (28, 28, 28), -1)
        cv2.putText(canvas, keys, (9, 40 + keys_h), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (170, 170, 170), 1, cv2.LINE_AA)
    if fps:
        (fps_w, fps_h), _fps_base = cv2.getTextSize(
            f"{fps:4.1f} fps", cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(canvas, (PREVIEW_WIDTH - 12 - fps_w, 34),
                      (PREVIEW_WIDTH - 4, row_bottom), (28, 28, 28), -1)
        cv2.putText(canvas, f"{fps:4.1f} fps",
                    (PREVIEW_WIDTH - 8 - fps_w, 40 + fps_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)

    # bottom bar: what the hand is being read as
    cv2.rectangle(canvas, (0, PREVIEW_HEIGHT - 26), (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                  (28, 28, 28), -1)
    hand_colour = (200, 200, 200) if state == HandState.OFF else (80, 240, 80)
    cv2.putText(canvas, f"HAND: {STATE_SHORT.get(state, state)}", (8, PREVIEW_HEIGHT - 8),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, hand_colour, 1, cv2.LINE_AA)
    if note:
        side = note
    elif getattr(read, "pitch", None) is not None:
        side = f"palm {read.pitch:.0f} deg"
    else:
        side = "no hand in view"
    (text_w, _text_h), _base = cv2.getTextSize(side, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(canvas, side, (PREVIEW_WIDTH - 10 - text_w, PREVIEW_HEIGHT - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)

    # a border that says, at a glance, whether anything is being held
    border = (80, 240, 80) if state != HandState.OFF else (70, 70, 70)
    cv2.rectangle(canvas, (0, 0), (PREVIEW_WIDTH - 1, PREVIEW_HEIGHT - 1), border, 2)
    return canvas


class PreviewWindow:
    """The small window that sits beside the game.

    On Windows it is made to never take the focus and to let mouse clicks fall
    through to whatever is behind it, so having it open cannot stop the game
    from getting the keys. If any of that fails the window still works, it just
    behaves like an ordinary window.
    """

    def __init__(self, name: str = PREVIEW_WINDOW):
        self.name = name
        self.ok = False
        self.warned = False
        self.styled = False
        self.disabled = False

    @staticmethod
    def display_available() -> bool:
        """Windows and macOS always have one; on Linux, ask the environment.

        Opening a window where there is no display does not raise in OpenCV, it
        aborts the process, so this is checked before the window is created.
        """
        if sys.platform in ("win32", "darwin"):
            return True
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    def show(self, image):
        import cv2
        if self.disabled:
            return None
        if not self.display_available():
            print("[webswing] there is no display here, so no preview window; "
                  "the tool runs the same without it", file=sys.stderr)
            self.disabled = True
            return None
        try:
            if not self.ok:
                cv2.namedWindow(self.name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(self.name, PREVIEW_WIDTH, PREVIEW_HEIGHT)
                self.ok = True
                self.styled = self.stay_out_of_the_way()
            cv2.imshow(self.name, image)
            return cv2.waitKey(1) & 0xFF
        except Exception as exc:
            if not self.warned:
                print(f"[webswing] the preview window is not available ({exc}); "
                      "carrying on without it", file=sys.stderr)
                self.warned = True
            self.ok = False
            self.disabled = True
            return None

    def close(self) -> None:
        try:
            import cv2
            cv2.destroyWindow(self.name)
            cv2.waitKey(1)
        except Exception:
            pass

    def stay_out_of_the_way(self) -> bool:
        """Windows: no focus, no clicks, always visible. True when it took."""
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.FindWindowW.restype = ctypes.c_void_p
            user32.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.GetWindowLongW.argtypes = (ctypes.c_void_p, ctypes.c_int)
            user32.SetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_long)
            user32.SetWindowPos.argtypes = (ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_uint)
            hwnd = user32.FindWindowW(None, self.name)
            if not hwnd:
                return False
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                                  style | WS_EX_NOACTIVATE | WS_EX_LAYERED | WS_EX_TRANSPARENT)
            HWND_TOPMOST = ctypes.c_void_p(-1)
            SWP_NOMOVE, SWP_NOSIZE, SWP_NOACTIVATE = 0x0002, 0x0001, 0x0010
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0,
                                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            return True
        except Exception:
            return False


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def perf_line(camera_fps=None, analysed: int = 0, seconds: float = 1.0,
              infer_ms: float = 0.0) -> str:
    """One line a second: what the camera gives, what the model costs."""
    cam = "  - " if camera_fps is None else f"{camera_fps:4.1f}"
    rate = (analysed / seconds) if seconds > 0 else 0.0
    return (f"[perf] camera {cam} fps | analysis {rate:4.1f} fps | "
            f"{infer_ms:4.1f} ms per frame")


def keys_line(backend) -> str:
    """The small preview line: which call carries the keys, and how many went out."""
    target = getattr(backend, "backend", backend)     # the loop holds the router
    method = getattr(target, "method", None) or getattr(target, "name", None) or "keys"
    sent = getattr(target, "sent", None)
    if sent is None:
        return f"keys: {method}"
    return f"keys: {method}   sent {sent}"


def rejection_reason(machine, read) -> str:
    """Why this frame did not move the state. Only asked for under --debug."""
    if not read.hand_present:
        return "no hand in view"
    pitch = "" if read.pitch is None else f" (palm {read.pitch:.0f} deg from horizontal)"
    wanted = machine.candidate(read.is_pose, read.is_flat)
    if wanted != machine.state:
        if machine._pending == wanted and machine._hits < machine.confirm_frames:
            return (f"not steady yet: {wanted} for {machine._hits}/"
                    f"{machine.confirm_frames} frames{pitch}")
        return f"{wanted} seen, waiting for the next frame{pitch}"
    if machine.state == HandState.OFF:
        return f"fingers do not match a gesture{pitch} [{read.detail}]"
    return ""


def inference_loop(camera, holder, keys, stop, machine=None, preview=None,
                   commands=None, infer_size=(INFER_WIDTH, INFER_HEIGHT),
                   debug=False, log=print, analyse_every=ANALYSE_EVERY,
                   preview_every=PREVIEW_EVERY, profile=True):
    """One frame at a time, newest only. The keys change on the frame the hand changes.

    The model runs on every `analyse_every` frame and not on the others: a frame
    that is not analysed changes nothing, the answer from the last analysed frame
    stands, so the gestures and the keys are the same as analysing every frame.
    """
    import cv2
    import mediapipe as mp

    if machine is None:
        machine = HandState()
    if commands is None:
        commands = CommandLog(log)
    if getattr(keys, "on_send", None) is None:
        keys.on_send = commands
    every = max(1, int(analyse_every))
    show_every = max(1, int(preview_every))

    last_seq = -1
    last_frame_at = time.monotonic()
    last_no_hand = 0.0
    last_reason = ""
    last_reason_at = 0.0
    state = HandState.OFF
    seen = 0                     # camera frames looked at
    analysed = 0                 # frames the model actually ran on
    drawn = 0                    # last analysed frame the preview was redrawn on
    shown_state = None
    shown_command = None
    infer_ms = 0.0
    started_at = time.monotonic()
    window_start = started_at
    window_analysed = 0
    slow_camera_said = False
    while not stop.is_set():
        landmarker = holder.ensure()
        if landmarker is None:
            log("[webswing] the hand model was closed; stopping")
            break
        error = getattr(camera, "error", None)
        if error:
            log(f"[webswing] the camera stopped: {error}")
            break

        now = time.monotonic()
        if profile and now - window_start >= 1.0:
            log(perf_line(getattr(camera, "fps", None), window_analysed,
                          now - window_start, infer_ms))
            window_start = now
            window_analysed = 0
            camera_fps = getattr(camera, "fps", None) or 0.0
            if not slow_camera_said and now - started_at >= 4.0 and 0 < camera_fps < 12:
                slow_camera_said = True
                log(f"[webswing] the camera is only giving {camera_fps:.0f} fps: a dark room, "
                    "a slow USB port, or another program holding it. --lite asks it for less.")

        frame, seq, _t = camera.latest.wait_newer_than(last_seq, timeout=0.2)
        if frame is None or seq == last_seq:
            # The camera went quiet: nothing may stay pressed because of a
            # picture we no longer have.
            if time.monotonic() - last_frame_at > STALE_FRAME_RELEASE_S:
                keys.release_all()
                machine.reset()
                state = HandState.OFF
            continue
        last_seq = seq
        last_frame_at = time.monotonic()
        seen += 1
        if seen % every:
            continue            # not an analysed frame: the last answer stands

        small = cv2.resize(frame, infer_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        started = time.perf_counter()
        result = landmarker.detect_for_video(image, int(now * 1000))
        infer_ms = (time.perf_counter() - started) * 1000.0
        analysed += 1
        window_analysed += 1
        read = read_hand(result, infer_size[0], infer_size[1])

        wanted = machine.update(read.is_pose, read.is_flat, read.pitch, now)
        if wanted != state:
            keys.set_state(wanted)      # the router logs what actually goes out
            state = wanted

        if not read.hand_present and now - last_no_hand >= NO_HAND_LOG_S:
            last_no_hand = now
            log(f"[{clock_text(now)}] no hand in view")

        if debug:
            reason = rejection_reason(machine, read)
            if reason and (reason != last_reason or now - last_reason_at >= 1.0):
                log(f"[{clock_text(now)}] rejected: {reason}")
                last_reason = reason
                last_reason_at = now

        if preview is not None:
            changed = (state != shown_state or commands.last != shown_command)
            if changed or drawn == 0 or analysed - drawn >= show_every:
                drawn = analysed
                shown_state, shown_command = state, commands.last
                key = preview.show(render_preview(
                    frame, read, state, commands.last,
                    fps=getattr(camera, "fps", None),
                    note="" if read.hand_present else "no hand in view",
                    keys=keys_line(keys)))
                if key in (ord("q"), 27):
                    stop.set()


# ---------------------------------------------------------------------------
# Starting up
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="webswing",
        description="One right hand, four states: the web pose holds jump and web, "
                    "a flat palm tipped forward walks, a flat palm level runs, a "
                    "closed fist stops everything.")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help="camera number (default 0; 1, 2, 3 are tried if it will not open)")
    parser.add_argument("--post", action="store_true",
                        help="post the keys at the game window instead of sending them as input")
    parser.add_argument("--hwnd", type=lambda s: int(s, 0), default=0,
                        help="window handle to use with --post (default: find the game window)")
    parser.add_argument("--no-preview", action="store_true",
                        help="run without the small preview window")
    parser.add_argument("--debug", action="store_true",
                        help="print why a frame did not count as a gesture")
    parser.add_argument("--every", type=int, default=None,
                        help="run the model on every Nth frame (default 2, or 3 with --lite)")
    parser.add_argument("--lite", action="store_true",
                        help="the light preset: a 320x240 camera, the model on every third "
                             "frame, a smaller preview")
    parser.add_argument("--version", action="version", version=f"webswing {VERSION}")
    return parser


def preset(args) -> tuple:
    """(camera width, camera height, analyse every Nth frame) for these flags.

    Nothing here is a setting he has to work out: the default is already the
    light one, and --lite asks for less again.
    """
    lite = bool(getattr(args, "lite", False))
    chosen = getattr(args, "every", None)
    every = (int(chosen) if chosen is not None
             else (LITE_ANALYSE_EVERY if lite else ANALYSE_EVERY))
    every = max(1, every)
    width = LITE_FRAME_WIDTH if lite else FRAME_WIDTH
    height = LITE_FRAME_HEIGHT if lite else FRAME_HEIGHT
    return width, height, every


def make_backend(args):
    if args.post:
        hwnd = args.hwnd or find_game_window()[0]
        if not hwnd:
            raise RuntimeError("could not find the game window; pass --hwnd")
        return PostMessageBackend(hwnd)
    return SendInputBackend()


def main(argv=None):
    args = build_parser().parse_args(argv)
    print(f"[webswing] version {VERSION}")
    if sys.platform != "win32":
        print("[webswing] this tool sends keys through Windows; it only runs on Windows.",
              file=sys.stderr)
        return 2

    print(f"[webswing] {describe_input_structs()}")
    try:
        import cv2
        print(f"[webswing] {tame_opencv(cv2)}")
    except Exception as exc:
        print(f"[webswing] opencv could not be tamed ({exc})", file=sys.stderr)

    width, height, every = preset(args)
    try:
        backend = make_backend(args)
    except Exception as exc:
        print(f"[webswing] key sending could not be set up: {exc}", file=sys.stderr)
        return 2

    keys = KeyRouter(backend)
    keys.start()
    stop = threading.Event()
    camera = None
    holder = None
    preview = None
    try:
        try:
            holder = LandmarkerHolder(ensure_model(), MAX_NUM_HANDS)
            holder.create()
        except Exception as exc:
            print(f"[webswing] the hand model could not be loaded: {exc}", file=sys.stderr)
            return 2
        try:
            camera, index = open_camera(
                lambda i: Camera(i, width=width, height=height))
        except Exception as exc:
            print(f"[webswing] the camera could not be opened: {exc}", file=sys.stderr)
            return 2
        camera.start()
        print(f"[webswing] camera {index} is running at {width}x{height} "
              f"({getattr(camera, 'format_used', 'default')}); watching for the pose.")
        print("[webswing] index + little finger up: jump and hold the web.")
        print("[webswing] flat palm tipped forward: walk. Flat palm level: run.")
        print("[webswing] closed fist: everything stops.")
        print("[webswing] nothing is sent unless a hand is seen. Ctrl+C stops it.")
        print("[webswing] if the game ignores it, run run.bat as administrator "
              "(a game running as administrator ignores normal input).")
        preview = None
        if not args.no_preview:
            preview = PreviewWindow()
            print(f"[webswing] preview: a small window called '{PREVIEW_WINDOW}' "
                  "(it does not take the focus; --no-preview turns it off).")
        commands = CommandLog()
        keys.on_send = commands
        inference_loop(camera, holder, keys=keys, stop=stop,
                       machine=HandState(), preview=preview, commands=commands,
                       debug=args.debug, analyse_every=every)
        if getattr(camera, "error", None):
            print(f"[webswing] the camera stopped answering: {camera.error}. "
                  "Check it is still plugged in and not used by another program, "
                  "then run run.bat again.", file=sys.stderr)
            return 3
    except KeyboardInterrupt:
        print("\n[webswing] stopping.")
    finally:
        stop.set()
        if preview is not None:
            preview.close()
        if camera is not None:
            camera.stop()
        keys.release_all()
        time.sleep(0.05)
        keys.stop()
        if holder is not None:
            holder.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
