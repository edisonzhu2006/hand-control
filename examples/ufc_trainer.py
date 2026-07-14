#!/usr/bin/env python3
"""
UFC Trainer: live strike and stance detection from your webcam (or a video).

Shadowbox at the camera and the HUD calls your strikes as they land — JAB,
CROSS, HOOK, UPPERCUT, FRONT KICK, ROUNDHOUSE — with peak hand/foot speed in
m/s, the target height (head/body/legs), running per-strike counts, a rolling
strikes-per-minute pace, and named combos (ONE-TWO, ONE-TWO-THREE, ...).
Stance (orthodox/southpaw) and guard (high/half/down) show live, and the
corner nags you to get your HANDS UP when the guard drops.

Also runs on footage: --video path/to/clip.mp4, optionally headless with
--out annotated.mp4 (no window, full speed). MediaPipe Pose tracks one
person, so on fight footage it follows the most prominent fighter in frame.

Controls:
    throw strikes   - they get detected
    r               - reset the session stats
    q / ESC         - quit (prints a session summary)
"""

import argparse
import collections
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, '/Users/edison.zhu/hand-control')
from src.combat import StrikeDetector, StanceTracker
from src.pose_detection.detector import PoseDetector

FRAME_W, FRAME_H = 960, 540
FLASH_SECS = 0.9            # how long a strike call stays on screen
COMBO_WINDOW = 2.5          # s from first to last strike of a combo
COMBO_MAX_GAP = 1.2         # s between consecutive strikes of a combo
GUARD_NAG_SECS = 2.0        # guard down this long -> HANDS UP!
PACE_WINDOW = 60.0          # s window for strikes-per-minute

# Longest patterns first so ONE-TWO doesn't shadow ONE-TWO-THREE.
COMBOS = [
    (('jab', 'cross', 'hook'), 'ONE-TWO-THREE!'),
    (('jab', 'jab', 'cross'), 'DOUBLE JAB CROSS!'),
    (('jab', 'cross', 'roundhouse'), 'TWO PIECE AND A KICK!'),
    (('cross', 'hook', 'cross'), 'TWO-THREE-TWO!'),
    (('hook', 'uppercut'), 'HOOK TO UPPERCUT!'),
    (('jab', 'cross'), 'ONE-TWO!'),
]

STRIKE_LABELS = {
    'jab': 'JAB', 'cross': 'CROSS', 'hook': 'HOOK', 'uppercut': 'UPPERCUT',
    'front_kick': 'FRONT KICK', 'roundhouse': 'ROUNDHOUSE',
}
STRIKE_COLORS = {
    'jab': (80, 230, 120), 'cross': (60, 140, 255), 'hook': (60, 200, 255),
    'uppercut': (200, 120, 255), 'front_kick': (255, 200, 80),
    'roundhouse': (80, 80, 255),
}
GUARD_COLORS = {'high': (80, 230, 120), 'half': (60, 200, 255),
                'down': (60, 60, 255)}


def _outlined(frame, text, org, scale, color, thickness):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def _centered(frame, text, y, scale, color, thickness):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    _outlined(frame, text, ((frame.shape[1] - tw) // 2, y), scale, color, thickness)


class Session:
    """Strike log, per-type counts, combo matching, and pace."""

    def __init__(self, now):
        self.reset(now)

    def reset(self, now):
        self.t0 = now
        self.events = []            # full session log
        self.counts = collections.Counter()
        self.best_speed = {}        # type -> fastest peak
        self.flashes = []           # (event, t_shown)
        self.combo_flash = None     # (name, t_shown)
        self._combo_used = 0        # events already consumed by a combo

    def add(self, event, now):
        self.events.append(event)
        self.counts[event.type] += 1
        if event.speed > self.best_speed.get(event.type, 0.0):
            self.best_speed[event.type] = event.speed
        self.flashes.append((event, now))
        combo = self._match_combo()
        if combo:
            self.combo_flash = (combo, now)

    def _match_combo(self):
        tail = self.events[self._combo_used:]
        for pattern, name in COMBOS:
            if len(tail) < len(pattern):
                continue
            recent = tail[-len(pattern):]
            if tuple(e.type for e in recent) != pattern:
                continue
            if recent[-1].t - recent[0].t > COMBO_WINDOW:
                continue
            if any(b.t - a.t > COMBO_MAX_GAP
                   for a, b in zip(recent, recent[1:])):
                continue
            self._combo_used = len(self.events)
            return name
        return None

    def total(self):
        return sum(self.counts.values())

    def pace(self, now):
        """Strikes per minute over the recent PACE_WINDOW."""
        window = min(PACE_WINDOW, max(now - self.t0, 1.0))
        recent = sum(1 for e in self.events if now - e.t <= window)
        return recent * 60.0 / window

    def summary(self):
        lines = [f'Total strikes: {self.total()}']
        for kind in STRIKE_LABELS:
            if self.counts[kind]:
                lines.append(f'  {STRIKE_LABELS[kind]:<11} x{self.counts[kind]:<4}'
                             f' best {self.best_speed[kind]:.1f} m/s')
        return '\n'.join(lines)


def render_hud(frame, session, posture, guard_down_since, now):
    h, w = frame.shape[:2]

    # stance + guard (top-left)
    _outlined(frame, f'STANCE  {posture["stance"].upper()}', (16, 34), 0.7,
              (255, 255, 255), 2)
    _outlined(frame, f'GUARD   {posture["guard"].upper()}', (16, 64), 0.7,
              GUARD_COLORS[posture['guard']], 2)
    if guard_down_since is not None and now - guard_down_since > GUARD_NAG_SECS:
        pulse = 0.5 + 0.5 * abs(np.sin(now * 4))
        _centered(frame, 'HANDS UP!', 120, 1.3,
                  (60, 60, int(150 + 105 * pulse)), 3)

    # per-type counts (top-right)
    y = 30
    for kind, label in STRIKE_LABELS.items():
        if session.counts[kind]:
            text = f'{label} x{session.counts[kind]}'
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            _outlined(frame, text, (w - tw - 16, y), 0.6, STRIKE_COLORS[kind], 2)
            y += 28

    # strike call flashes (center)
    session.flashes = [(e, t) for e, t in session.flashes if now - t < FLASH_SECS]
    for i, (event, t) in enumerate(session.flashes[-3:]):
        age = (now - t) / FLASH_SECS
        scale = 1.6 - 0.4 * age
        label = STRIKE_LABELS[event.type]
        _centered(frame, f'{label}  {event.speed:.1f} m/s',
                  h // 2 - 40 - i * 55, scale, STRIKE_COLORS[event.type], 4)
        _centered(frame, f'{event.side} / {event.target}',
                  h // 2 - 10 - i * 55, 0.6, (220, 220, 220), 2)

    if session.combo_flash and now - session.combo_flash[1] < 1.4:
        _centered(frame, session.combo_flash[0], h // 2 + 70, 1.4,
                  (0, 220, 255), 4)

    # totals + pace (bottom)
    _outlined(frame, f'STRIKES {session.total()}', (16, h - 20), 0.8,
              (255, 255, 255), 2)
    _outlined(frame, f'{session.pace(now):.0f}/min', (w - 130, h - 20), 0.8,
              (60, 200, 255), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--video', help='analyze a video file instead of the webcam')
    ap.add_argument('--camera', type=int, default=0, help='webcam index')
    ap.add_argument('--out', help='write the annotated video here and skip the '
                                  'display window (file mode only)')
    ap.add_argument('--start', type=float, default=0.0,
                    help='skip to this timestamp (seconds, file mode only)')
    ap.add_argument('--max-secs', type=float,
                    help='stop after this many seconds of footage')
    args = ap.parse_args()

    live = args.video is None
    cap = cv2.VideoCapture(args.camera if live else args.video)
    if not cap.isOpened():
        print(f'Error: could not open {"webcam" if live else args.video}')
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start and not live:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
    writer = None
    if args.out and not live:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (FRAME_W, FRAME_H))

    pose_det = PoseDetector(confidence=0.5, model_complexity=1)
    strikes = StrikeDetector()
    stance = StanceTracker()
    session = Session(0.0 if not live else time.time())
    guard_down_since = None
    frame_idx = 0

    print('UFC Trainer - throw strikes at the camera. (r=reset, q/ESC=quit)')
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            # File timestamps come from the frame clock so speeds in m/s stay
            # correct even when analysis runs slower than the footage.
            now = time.time() if live else args.start + frame_idx / fps
            frame_idx += 1
            if (args.max_secs is not None and not live
                    and now > args.start + args.max_secs):
                break

            # Detect on the raw frame: sides stay anatomical, which is what
            # jab-vs-cross needs. Only the display is mirrored.
            results = pose_det.detect(frame)
            body3d = pose_det.get_body3d(results)

            posture = stance.update(body3d)
            for event in strikes.update(body3d, now, lead=posture['lead']):
                session.add(event, now)
                print(f'[{int(now // 60):02d}:{now % 60:04.1f}] '
                      f'{STRIKE_LABELS[event.type]:>11} ({event.side}, '
                      f'{event.target})  {event.speed:.1f} m/s')

            if posture['guard'] == 'down' and body3d is not None:
                guard_down_since = guard_down_since or now
            else:
                guard_down_since = None

            frame = pose_det.draw(frame, results)
            if live:
                frame = cv2.flip(frame, 1)      # selfie view
            frame = render_hud(frame, session, posture, guard_down_since, now)
            if body3d is None and live:
                _centered(frame, 'Step back so the camera sees your whole body',
                          FRAME_H - 60, 0.7, (0, 220, 255), 2)

            if writer is not None:
                writer.write(frame)
            else:
                cv2.imshow('UFC Trainer', frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('r'):
                    session.reset(now)

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        pose_det.close()
        print('\n--- session ---')
        print(session.summary())


if __name__ == '__main__':
    main()
