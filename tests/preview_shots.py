"""Write the preview window's picture to PNG files, without a screen.

Run:  python tests\\preview_shots.py [output folder]

Draws exactly what the preview window draws, from landmarks captured from real
photographs, so the picture can be checked on a machine with no display. The
state shown is the one the tool's own state machine reads from those landmarks,
not a label typed in by hand.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import webswing as ws
import real_hand_fixtures as fx

INFER_W, INFER_H = 320, 240


def scene(width=640, height=480):
    """Something that looks enough like a camera picture to draw the hand on."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        frame[y, :] = (40 + y // 8, 45 + y // 10, 60 + y // 12)
    frame[height // 3:height // 2, width // 6:width // 2] = (90, 80, 70)
    frame[2 * height // 3:, width // 2:] = (70, 85, 95)
    return frame


def hand3d(name, tilt_deg=0.0):
    """The photographed hand, rotated about the horizontal axis by tilt_deg.

    tilt 0 is a palm standing up facing the camera (90 degrees from horizontal),
    tilt 90 is a palm lying flat (0 degrees from horizontal).
    """
    rec = fx.__dict__[name]
    pts = np.array([[x * INFER_W, y * INFER_H, 0.0] for x, y in rec["landmarks"]])
    th = math.radians(tilt_deg)
    y, z = pts[:, 1].copy(), pts[:, 2].copy()
    pts[:, 1] = y * math.cos(th) - z * math.sin(th)
    pts[:, 2] = y * math.sin(th) + z * math.cos(th)
    return pts


def read_of(pts3):
    read = ws.classify(pts3, frame_width=INFER_W)
    read.points = pts3[:, :2] / np.array([float(INFER_W), float(INFER_H)])
    return read


def state_of(read):
    """Run the real state machine over a few identical frames and take its word."""
    machine = ws.HandState()
    for _ in range(5):
        machine.update(read.is_pose, read.is_flat, read.pitch, 0.0)
    return machine.state


def command_for(state):
    return {
        ws.HandState.WEB: "SHIFT DOWN + SPACE DOWN",
        ws.HandState.WALK: "W DOWN",
        ws.HandState.RUN: "W DOWN + SHIFT DOWN",
        ws.HandState.OFF: "NOTHING",
    }[state]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[0] if argv else os.path.join(os.getcwd(), "preview-shots")
    os.makedirs(out, exist_ok=True)
    import cv2

    cases = [
        ("1-web-pose.png", read_of(hand3d("HORNS_PHOTO")), ""),
        ("2-walk-palm.png", read_of(hand3d("OPEN_PALM", 45)), ""),
        ("3-run-palm.png", read_of(hand3d("OPEN_PALM", 72)), ""),
        ("4-fist.png", read_of(hand3d("FIST_PHOTO")), ""),
        ("5-no-hand.png", None, "no hand in view"),
    ]
    for name, read, note in cases:
        state = state_of(read) if read is not None else ws.HandState.OFF
        image = ws.render_preview(scene(), read, state, command_for(state),
                                  fps=29.7, note=note,
                                  keys="keys: sendinput   sent 3")
        path = os.path.join(out, name)
        cv2.imwrite(path, image)
        pitch = "" if read is None or read.pitch is None else f"{read.pitch:.0f} deg"
        print(f"wrote {path}  state={state}  pitch={pitch or '-'}  "
              f"command={command_for(state)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
