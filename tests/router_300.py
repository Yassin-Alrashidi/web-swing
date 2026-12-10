"""The 300-cycle router test, printed as evidence.

Run:  python tests\\router_300.py

Drives the real KeyRouter on its real thread through 300 turns of the four
states, and checks three things for every single transition:

  1. the keys it sends are exactly the ones that state needs, nothing else;
  2. both keys go out at one timestamp, i.e. in the same frame;
  3. a closed fist leaves nothing held down.
"""

import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import webswing as ws

WALK, RUN, WEB, OFF = ws.HandState.WALK, ws.HandState.RUN, ws.HandState.WEB, ws.HandState.OFF
ORDER = (WALK, RUN, WEB, OFF)
CYCLES = 300

# what each state holds, not counting the jump, which is only ever a tap
STATE_KEYS = {WALK: {"w"}, RUN: {"w", "shift"}, WEB: {"shift"}, OFF: set()}
STATE_ARABIC = {WALK: "walk  (كف مايل)", RUN: "run   (كف أفقي)",
                WEB: "web   (وضع الشبكة)", OFF: "fist  (قبضة)"}


class ClockedBackend(ws.KeyBackend):
    """Records each send with the real monotonic clock, to measure the gap."""

    name = "clocked"

    def __init__(self):
        self.events = []

    def press(self, key):
        self.events.append((time.monotonic(), key, "down"))

    def release(self, key):
        self.events.append((time.monotonic(), key, "up"))


def expected(before, after):
    was, now = STATE_KEYS[before], STATE_KEYS[after]
    events = [(key, "up") for key in sorted(was - now)]
    events += [(key, "down") for key in sorted(now - was)]
    if after == WEB:
        events.append(("space", "down"))
    return events


def group_indices(events):
    """Group the router's own event log by the timestamp of the tick it went out in."""
    out = []
    for index, (stamp, _key, _state) in enumerate(events):
        if out and out[-1]["stamp"] == stamp:
            out[-1]["indices"].append(index)
        else:
            out.append({"stamp": stamp, "indices": [index]})
    return out


def run():
    backend = ClockedBackend()
    keys = ws.KeyRouter(backend, tap_s=0.006, tick_s=0.002)
    keys.start()
    shown = []
    failures = []
    try:
        expected_transitions = 0
        for cycle in range(CYCLES):
            for state in ORDER:
                expected_transitions += 1
                keys.set_state(state)
                deadline = time.monotonic() + 2.0
                while keys.transitions < expected_transitions and time.monotonic() < deadline:
                    time.sleep(0.001)
                if keys.transitions != expected_transitions:
                    failures.append(f"cycle {cycle + 1} {state}: the key thread stalled")
                deadline = time.monotonic() + 2.0
                while "space" in keys.down and time.monotonic() < deadline:
                    time.sleep(0.001)
                if state == OFF and keys.down:
                    failures.append(f"cycle {cycle + 1}: the fist left {sorted(keys.down)} down")
                if (cycle == 0 or cycle == CYCLES - 1) and state in (WEB, OFF):
                    shown.append((cycle + 1, state, sorted(keys.down), len(keys.events)))
    finally:
        keys.stop()

    print(f"webswing {ws.VERSION} - key router, {CYCLES} cycles x 4 states "
          f"= {CYCLES * 4} transitions")
    print(f"real router thread, tick {keys.tick_s * 1000:.0f} ms, "
          f"jump tap {keys.tap_s * 1000:.0f} ms")
    print()

    groups = group_indices(keys.events)
    changes = [g for g in groups
               if [(keys.events[i][1], keys.events[i][2]) for i in g["indices"]]
               != [("space", "up")]]
    taps = [g for g in groups
            if [(keys.events[i][1], keys.events[i][2]) for i in g["indices"]]
            == [("space", "up")]]

    print("the last transitions of cycle 1 and of cycle 300, as they went out:")
    for cycle, state, down, upto in shown:
        index = [g for g in changes if max(g["indices"]) < upto][-1]
        sent = [(keys.events[i][1], keys.events[i][2]) for i in index["indices"]]
        print(f"  cycle {cycle:3d}  {STATE_ARABIC[state]:18s} held after: "
              f"{', '.join(sorted(down)) if down else 'nothing':16s} "
              f"sent: {', '.join(f'{k} {v}' for k, v in sent)}")
    print()

    print(f"transitions recorded: {len(changes)} (expected {CYCLES * 4})")
    print(f"jump taps: {len(taps)} (expected {CYCLES}, one per time the pose is made)")
    print()

    wrong = 0
    gaps = []
    for index, group in enumerate(changes):
        before = OFF if index == 0 else ORDER[(index - 1) % len(ORDER)]
        after = ORDER[index % len(ORDER)]
        sent = [(keys.events[i][1], keys.events[i][2]) for i in group["indices"]]
        want = sorted(expected(before, after))
        if sorted(sent) != want:
            wrong += 1
            if wrong <= 5:
                print(f"  WRONG  transition {index} {before}->{after}: "
                      f"sent {sorted(sent)}, wanted {want}")
        if len(group["indices"]) > 1:
            first, last = group["indices"][0], group["indices"][-1]
            gaps.append(backend.events[last][0] - backend.events[first][0])
        same_stamp = len({keys.events[i][0] for i in group["indices"]})
        if same_stamp != 1:
            wrong += 1
            print(f"  WRONG  transition {index}: keys went out on {same_stamp} timestamps")

    print(f"transitions with the wrong keys: {wrong}")
    print(f"transitions that sent two keys: {len(gaps)}")
    if gaps:
        print(f"  every one of them on one timestamp; real gap between the two sends: "
              f"{min(gaps) * 1e6:.0f}-{max(gaps) * 1e6:.0f} microseconds")
    print(f"fists that left a key held down: {len([f for f in failures if 'fist' in f])}")
    print()
    ok = not failures and not wrong and len(changes) == CYCLES * 4
    print("RESULT:", "PASS" if ok else "FAIL")
    for failure in failures[:10]:
        print("  ", failure)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
