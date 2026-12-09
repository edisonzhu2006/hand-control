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
--out annotated.mp4 (no window, full speed). On fight footage BOTH fighters
are detected (MediaPipe multi-person PoseLandmarker) and held onto as RED
and BLUE via hip-proximity tracking, each with their own strike counts,
stance/guard reads, and pace.

The last few seconds of your 3D pose are always being recorded, and 'p'
drops into a third-person INSTANT REPLAY: the same skeleton re-rendered in
slow motion from a virtual camera orbiting you — the view your webcam never
had — with your strike calls replayed on a scrubbable timeline.

Controls:
    throw strikes   - they get detected
    p               - third-person instant replay of the last few seconds
    r               - reset the session stats
    q / ESC         - quit (prints a session summary)

Replay controls:
    a / d           - orbit the camera (takes over from auto-orbit)
    w / s           - camera height, - / = zoom, o resume auto-orbit
    space           - pause;  , / . skip 1s;  1 / 2 / 3 speed (0.25/0.5/1x)
    p / q / ESC     - back to live
"""

import argparse
import collections
import time

import cv2
import numpy as np

from handcontrol.combat import StrikeDetector, StanceTracker
from handcontrol.pose_detection.multi_pose import MultiPoseDetector, FighterTracks
from handcontrol.render.replay import ReplayBuffer, ReplayView

FRAME_W, FRAME_H = 960, 540
FLASH_SECS = 0.9            # how long a strike call stays on screen
COMBO_WINDOW = 2.5          # s from first to last strike of a combo
COMBO_MAX_GAP = 1.2         # s between consecutive strikes of a combo
GUARD_NAG_SECS = 2.0        # guard down this long -> HANDS UP!
PACE_WINDOW = 60.0          # s window for strikes-per-minute
REPLAY_SECS = 12.0          # rolling footage window behind the 'p' key
REPLAY_SPEEDS = (0.25, 0.5, 1.0)
ORBIT_DEG_PER_SEC = 14.0    # auto-orbit rate in replay
REPLAY_BG = (28, 22, 18)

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
CORNERS = [('RED', (60, 60, 235)), ('BLUE', (235, 160, 70)),
           ('GREEN', (90, 220, 90)), ('GOLD', (60, 200, 230))]

SKELETON_EDGES = [
    ('l_shoulder', 'r_shoulder'), ('l_hip', 'r_hip'),
    ('l_shoulder', 'l_hip'), ('r_shoulder', 'r_hip'),
    ('l_shoulder', 'l_elbow'), ('l_elbow', 'l_wrist'),
    ('r_shoulder', 'r_elbow'), ('r_elbow', 'r_wrist'),
    ('l_hip', 'l_knee'), ('l_knee', 'l_ankle'),
    ('r_hip', 'r_knee'), ('r_knee', 'r_ankle'),
]


def _outlined(frame, text, org, scale, color, thickness):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def _text_w(text, scale, thickness):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return tw


def _centered(frame, text, y, scale, color, thickness, x_center=None):
    x_center = frame.shape[1] // 2 if x_center is None else x_center
    _outlined(frame, text, (x_center - _text_w(text, scale, thickness) // 2, y),
              scale, color, thickness)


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


class Fighter:
    """One tracked person: their detectors, posture, and running stats."""

    def __init__(self, name, color, now):
        self.name = name
        self.color = color
        self.strikes = StrikeDetector()
        self.stance = StanceTracker()
        self.session = Session(now)
        self.posture = {'stance': 'squared', 'lead': None, 'guard': 'down'}
        self.guard_down_since = None
        self.visible = False

    def update(self, person, now):
        """Feed this frame's tracked person (or None). Returns new events."""
        if person is not None and person.get('jumped'):
            # camera cut / identity swap: start the motion trackers clean
            self.strikes.reset()
            self.stance.reset()
        body3d = person['body3d'] if person is not None else None
        self.visible = body3d is not None
        self.posture = self.stance.update(body3d)
        events = self.strikes.update(body3d, now, lead=self.posture['lead'])
        for event in events:
            self.session.add(event, now)
        if self.visible and self.posture['guard'] == 'down':
            self.guard_down_since = self.guard_down_since or now
        else:
            self.guard_down_since = None
        return events


def draw_skeleton(frame, px, color, name=None):
    """Skeleton in the fighter's corner color, optional name tag at the head."""
    for a, b in SKELETON_EDGES:
        cv2.line(frame, px[a], px[b], color, 2, cv2.LINE_AA)
    for p in px.values():
        cv2.circle(frame, p, 3, color, -1, cv2.LINE_AA)
    cv2.circle(frame, px['nose'], 9, color, 2, cv2.LINE_AA)
    if name:
        x, y = px['nose']
        _outlined(frame, name, (x - _text_w(name, 0.5, 2) // 2, y - 18),
                  0.5, color, 2)


def render_hud(frame, fighters, now, live):
    """Per-fighter columns: RED left, BLUE right (solo keeps the old layout)."""
    h, w = frame.shape[:2]
    solo = len(fighters) == 1

    for i, f in enumerate(fighters[:2]):
        right = i == 1
        s = f.session

        def put(text, y, scale, color, thickness=2):
            x = w - 16 - _text_w(text, scale, thickness) if right else 16
            _outlined(frame, text, (x, y), scale, color, thickness)

        if not solo:
            put(f.name, 30, 0.8, f.color, 2)
        y = 34 if solo else 62
        dim = (140, 140, 140)
        put(f'STANCE  {f.posture["stance"].upper()}', y, 0.6,
            (255, 255, 255) if f.visible else dim)
        put(f'GUARD   {f.posture["guard"].upper()}', y + 26, 0.6,
            GUARD_COLORS[f.posture['guard']] if f.visible else dim)
        y += 58
        for kind, label in STRIKE_LABELS.items():
            if s.counts[kind]:
                put(f'{label} x{s.counts[kind]}', y, 0.55, STRIKE_COLORS[kind])
                y += 24

        # strike call flashes in this fighter's half (center when solo)
        x_center = w // 2 if solo else int(w * (0.27 + 0.46 * i))
        s.flashes = [(e, t) for e, t in s.flashes if now - t < FLASH_SECS]
        for k, (event, t) in enumerate(s.flashes[-3:]):
            age = (now - t) / FLASH_SECS
            scale = (1.6 if solo else 1.1) - 0.3 * age
            _centered(frame, f'{STRIKE_LABELS[event.type]}  {event.speed:.1f} m/s',
                      h // 2 - 40 - k * 50, scale, STRIKE_COLORS[event.type],
                      3, x_center)
            _centered(frame, f'{event.side} / {event.target}',
                      h // 2 - 12 - k * 50, 0.55, (220, 220, 220), 2, x_center)

        if s.combo_flash and now - s.combo_flash[1] < 1.4:
            _centered(frame, s.combo_flash[0], h // 2 + 70,
                      1.4 if solo else 1.0, (0, 220, 255), 3, x_center)

        put(f'{s.total()} strikes  {s.pace(now):.0f}/min', h - 20, 0.65,
            (255, 255, 255) if solo else f.color)

    if solo and live:
        f = fighters[0]
        if (f.guard_down_since is not None
                and now - f.guard_down_since > GUARD_NAG_SECS):
            pulse = 0.5 + 0.5 * abs(np.sin(now * 4))
            _centered(frame, 'HANDS UP!', 120, 1.3,
                      (60, 60, int(150 + 105 * pulse)), 3)
    return frame


def run_replay(buffer):
    """Loop the buffered footage from an orbiting third-person camera.

    Blocks until the player exits back to live. Returns False if the buffer
    held too little footage to replay.
    """
    clip = buffer.make_clip()
    if clip is None:
        return False

    view = ReplayView(FRAME_W, FRAME_H, ground_y=clip.ground_y)
    speed_i = 1                 # start in 0.5x slow motion
    auto_orbit = True
    paused = False
    rt = clip.t0
    last = time.time()

    while True:
        now = time.time()
        dt, last = now - last, now
        speed = REPLAY_SPEEDS[speed_i]
        if not paused:
            rt += dt * speed
            if rt > clip.t1 + 0.6:      # hold the final pose, then loop
                rt = clip.t0
            if auto_orbit:
                view.orbit(d_az=ORBIT_DEG_PER_SEC * dt)

        canvas = np.full((FRAME_H, FRAME_W, 3), REPLAY_BG, np.uint8)
        pix = view.draw(canvas, clip.sample(rt))

        # Strike calls fire at their recorded times, pinned to the limb.
        for ev in clip.events:
            age = rt - ev.t
            if not 0.0 <= age < FLASH_SECS:
                continue
            limb = '_ankle' if ev.type in ('front_kick', 'roundhouse') \
                else '_wrist'
            x, y = np.round(pix[('l' if ev.side == 'left' else 'r')
                                + limb]).astype(int)
            _outlined(canvas, f'{STRIKE_LABELS[ev.type]}  {ev.speed:.1f} m/s',
                      (x + 16, y - 14), 0.7, STRIKE_COLORS[ev.type], 2)

        _centered(canvas, 'INSTANT REPLAY', 42, 1.0, (0, 220, 255), 3)
        _centered(canvas, 'PAUSED' if paused else f'{speed:g}x', 74, 0.65,
                  (220, 220, 220), 2)

        # Timeline: playhead plus a tick per strike.
        x0, x1, ty = 60, FRAME_W - 60, FRAME_H - 46
        span = max(clip.duration, 1e-6)
        cv2.line(canvas, (x0, ty), (x1, ty), (90, 90, 90), 3, cv2.LINE_AA)
        for ev in clip.events:
            ex = int(x0 + (x1 - x0) * (ev.t - clip.t0) / span)
            cv2.line(canvas, (ex, ty - 7), (ex, ty + 7),
                     STRIKE_COLORS[ev.type], 2, cv2.LINE_AA)
        px_now = int(x0 + (x1 - x0) * (rt - clip.t0) / span)
        cv2.line(canvas, (x0, ty), (px_now, ty), (0, 220, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, (px_now, ty), 6, (0, 220, 255), -1, cv2.LINE_AA)
        _centered(canvas, 'a/d orbit   w/s height   -/= zoom   space pause   '
                          '1/2/3 speed   ,/. skip   o auto-orbit   p exit',
                  FRAME_H - 16, 0.45, (170, 170, 170), 1)

        cv2.imshow('UFC Trainer', canvas)
        key = cv2.waitKey(15) & 0xFF
        if key in (ord('p'), ord('q'), 27):
            return True
        if key == ord(' '):
            paused = not paused
        elif key == ord('a'):
            auto_orbit = False
            view.orbit(d_az=-9.0)
        elif key == ord('d'):
            auto_orbit = False
            view.orbit(d_az=9.0)
        elif key == ord('w'):
            view.orbit(d_el=5.0)
        elif key == ord('s'):
            view.orbit(d_el=-5.0)
        elif key == ord('-'):
            view.orbit(d_dist=0.25)
        elif key in (ord('='), ord('+')):
            view.orbit(d_dist=-0.25)
        elif key == ord('o'):
            auto_orbit = True
        elif key in (ord('1'), ord('2'), ord('3')):
            speed_i = key - ord('1')
        elif key == ord(','):
            rt = max(clip.t0, rt - 1.0)
        elif key == ord('.'):
            rt = min(clip.t1, rt + 1.0)


def main():
    ap = argparse.ArgumentParser(prog='python -m apps.ufc_trainer', description=__doc__.splitlines()[1])
    ap.add_argument('--video', help='analyze a video file instead of the webcam')
    ap.add_argument('--camera', type=int, default=0, help='webcam index')
    ap.add_argument('--out', help='write the annotated video here and skip the '
                                  'display window (file mode only)')
    ap.add_argument('--start', type=float, default=0.0,
                    help='skip to this timestamp (seconds, file mode only)')
    ap.add_argument('--max-secs', type=float,
                    help='stop after this many seconds of footage')
    ap.add_argument('--fighters', type=int, choices=range(1, 5),
                    help='people to track (default: 2 for video, 1 live)')
    ap.add_argument('--model', default='full', choices=('lite', 'full', 'heavy'),
                    help='PoseLandmarker variant (default: full)')
    ap.add_argument('--engine', choices=('topdown', 'mediapipe'),
                    help='topdown = YOLO person tracking + pose on each '
                         "fighter's crop (default for video); mediapipe = "
                         'one multi-person pose pass (default live)')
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

    n = args.fighters or (1 if live else 2)
    engine = args.engine or ('mediapipe' if live else 'topdown')
    if engine == 'topdown':
        from handcontrol.pose_detection.topdown import TopDownDetector
        pose_det = TopDownDetector(num_slots=n, model=args.model)
        get_slots = pose_det.track_fighters
    else:
        pose_det = MultiPoseDetector(num_poses=n, model=args.model)
        tracks = FighterTracks(n)

        def get_slots(frame, now):
            return tracks.assign(pose_det.detect(frame, now), now, FRAME_W)
    t0 = time.time() if live else args.start
    fighters = [Fighter(name, color, t0) for name, color in CORNERS[:n]]
    replay_buf = ReplayBuffer(REPLAY_SECS)   # records fighter slot 0
    notice = None               # (text, t_shown) transient hint
    frame_idx = 0

    print(f'UFC Trainer - tracking {n} fighter(s). (r=reset, q/ESC=quit)')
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
            slots = get_slots(frame, now)

            replay_buf.add(slots[0]['body3d'] if slots[0] else None, now)
            for f, person in zip(fighters, slots):
                for event in f.update(person, now):
                    if f is fighters[0]:
                        replay_buf.add_event(event)
                    tag = f'[{f.name}] ' if n > 1 else ''
                    print(f'[{int(now // 60):02d}:{now % 60:04.1f}] {tag}'
                          f'{STRIKE_LABELS[event.type]:>11} ({event.side}, '
                          f'{event.target})  {event.speed:.1f} m/s')
                if person is not None:
                    draw_skeleton(frame, person['px'], f.color,
                                  name=f.name if n > 1 else None)

            if live:
                frame = cv2.flip(frame, 1)      # selfie view
            frame = render_hud(frame, fighters, now, live)
            if live and not any(f.visible for f in fighters):
                _centered(frame, 'Step back so the camera sees your whole body',
                          FRAME_H - 60, 0.7, (0, 220, 255), 2)

            if writer is not None:
                writer.write(frame)
            else:
                _centered(frame, 'p = 3rd-person replay', FRAME_H - 44, 0.5,
                          (170, 170, 170), 1)
                if notice and now - notice[1] < 1.5:
                    _centered(frame, notice[0], FRAME_H - 84, 0.7,
                              (0, 220, 255), 2)
                cv2.imshow('UFC Trainer', frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('r'):
                    for f in fighters:
                        f.session.reset(now)
                if key == ord('p'):
                    if not run_replay(replay_buf):
                        notice = ('Keep moving - recording a replay clip...',
                                  now)

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        pose_det.close()
        for f in fighters:
            print(f'\n--- {f.name} ---' if n > 1 else '\n--- session ---')
            print(f.session.summary())


if __name__ == '__main__':
    main()
