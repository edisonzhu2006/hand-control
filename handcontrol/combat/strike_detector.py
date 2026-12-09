"""
UFC-style strike detection from 3D pose landmarks.

Consumes the per-frame body dict from PoseDetector.get_body3d() (MediaPipe
world landmarks: meters, origin at the hip midpoint, x right, y down, z
increasing away from the camera) and emits discrete StrikeEvents:

    Punches (wrist trackers)          Kicks (ankle trackers)
    - jab       lead-hand straight    - front_kick  forward-dominant
    - cross     rear-hand straight    - roundhouse  lateral-dominant
    - hook      lateral, bent elbow
    - uppercut  upward, bent elbow

A limb is "in flight" while its speed stays above a start threshold; when it
drops back below the end threshold the whole excursion is classified from its
displacement direction, the arm's max elbow angle over the flight, and its
peak speed. Directions are projected onto the fighter's own torso axes (see
stance.body_axes), so a jab reads as forward whether they face the camera or
stand side-on. Working in world meters keeps every threshold valid at any
camera distance, and gating on reach gained from the body center rejects the
retraction of each strike (which is just as fast as the way out).

MediaPipe Pose tracks a single person, so on fight footage this follows the
most prominent fighter in frame.
"""

from dataclasses import dataclass

import numpy as np

from ..utils.filters import OneEuroFilter
from .stance import body_axes

# Limb speed state machine (m/s). Punch thresholds are sized for the jab,
# the fastest-to-finish and smallest punch: it moves almost purely along the
# camera's depth axis (which MediaPipe's world z damps hardest) and is over
# in ~150 ms, so its post-filter speed reads far below a cross's.
PUNCH_START_SPEED = 1.2
PUNCH_END_SPEED = 0.75
KICK_START_SPEED = 1.8
KICK_END_SPEED = 1.0

# Gates a completed excursion must pass to count as a strike.
MIN_PUNCH_SPEED = 1.6      # m/s peak wrist speed (measured post-filter, which
                           # sits ~40% under true hand speed on fast impulses)
MIN_ARC_SPEED = 2.4        # m/s for hooks/uppercuts: the depth-damping excuse
                           # only covers straights — arcs move laterally or
                           # vertically where measurement is good, so a slow
                           # "arc" is a guard adjustment, not a punch
MIN_PUNCH_DISP = 0.12      # m total wrist travel
MIN_REACH_GAIN = 0.05      # m gained from the body center (rejects retractions)
MIN_KICK_SPEED = 2.5       # m/s peak ankle speed
MIN_KICK_LIFT = 0.30       # m the ankle must rise: kicks (even low kicks)
                           # clear this; explosive step-ins and the leg
                           # coming back down do not
MIN_KICK_START_DEPTH = 0.55  # m below the hip center at launch: a real kick
                             # leaves from a planted foot, while landmark
                             # breakdowns in scrambles start mid-air
KICK_MAX_SECS = 0.6        # a kick reaches its target faster than this

# A thrown strike is ballistic: the limb travels nearly straight (or one
# smooth arc) to the target, so displacement ~= path length. Landmark jitter
# and occlusion noise rack up path length while going nowhere — an N-step
# random walk scores ~1/sqrt(N). The worst legit case, a 120-degree hook
# arc, still scores ~0.83.
MIN_PATH_EFFICIENCY = 0.55   # |displacement| / path length
# Punches travel into the space in front of the fighter. Straights must be
# clearly forward in the torso frame; arcs (hook/uppercut) may hug the body
# but must not pull backward. Noise excursions point in random directions.
STRAIGHT_FORWARD_FRAC = 0.30  # forward component / |displacement|
MIN_ARC_FORWARD = -0.05       # m

STRAIGHT_ELBOW = 140.0     # deg: straighter than this = straight punch
MIN_UPPERCUT_RISE = 0.15   # m: an uppercut genuinely climbs; the vertical
                           # drift of a wrist crossing the torso doesn't
MAX_STRIKE_SECS = 1.0      # excursions longer than this are not strikes
COOLDOWN_SECS = 0.30       # per limb, after an emitted event
GLITCH_SPEED = 12.0        # m/s: faster than humanly possible = tracking jump
VIS_THRESHOLD = 0.5

FILTER_MIN_CUTOFF = 1.5    # One Euro tuned responsive: a strike is a
FILTER_BETA = 1.5          # 150-250 ms impulse that heavy smoothing erases

PUNCH_LIMBS = {'l_wrist': 'left', 'r_wrist': 'right'}
KICK_LIMBS = {'l_ankle': 'left', 'r_ankle': 'right'}


@dataclass
class StrikeEvent:
    """One detected strike."""

    type: str      # jab | cross | hook | uppercut | front_kick | roundhouse
    side: str      # 'left' | 'right' (anatomical)
    target: str    # 'head' | 'body' | 'legs' — height of the extension point
    speed: float   # peak limb speed (m/s)
    reach: float   # start -> extension displacement (m)
    t: float       # event time (s, caller's clock)


def elbow_angle(shoulder, elbow, wrist):
    """Interior angle at the elbow in degrees (180 = fully straight)."""
    a, b = shoulder - elbow, wrist - elbow
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / denom, -1.0, 1.0))))


class _LimbTracker:
    """Speed-gated excursion tracker for one wrist or ankle.

    Feeds on filtered positions; between the start and end speed thresholds it
    records peak speed and the sample maximizing a caller-supplied extension
    metric, then hands the whole excursion back for classification.
    """

    def __init__(self, start_speed, end_speed):
        self.start_speed = start_speed
        self.end_speed = end_speed
        self.reset()

    def reset(self):
        self.active = False
        self.prev = None           # (t, pos)
        self.speed = 0.0           # EMA-smoothed speed
        self.cooldown_until = 0.0

    def update(self, pos, t, extension, extras):
        """Advance one frame. Returns a finished excursion dict or None.

        Args:
            pos: Filtered 3D position (m).
            t: Timestamp (s).
            extension: Scalar the strike maximizes at contact (e.g. distance
                from the body center for punches).
            extras: Context to keep from the peak-extension sample.
        """
        if self.prev is None:
            self.prev = (t, pos.copy())
            return None

        dt = t - self.prev[0]
        if dt <= 0:
            return None
        step = float(np.linalg.norm(pos - self.prev[1]))
        inst = step / dt
        self.prev = (t, pos.copy())
        if inst > GLITCH_SPEED:                 # tracking jump, not motion
            self.reset()
            self.prev = (t, pos.copy())
            return None
        # Weighted toward the instantaneous reading: a jab peaks for only
        # 2-3 frames at 30 fps and a heavier EMA never sees it.
        self.speed = 0.75 * inst + 0.25 * self.speed

        if not self.active:
            if self.speed >= self.start_speed and t >= self.cooldown_until:
                self.active = True
                self.start_t = t
                self.start_pos = pos.copy()
                self.start_ext = extension
                self.peak_speed = self.speed
                self.path_len = 0.0
                self.best = (extension, pos.copy(), extras)
            return None

        self.peak_speed = max(self.peak_speed, self.speed)
        self.path_len += step
        if extension > self.best[0]:
            self.best = (extension, pos.copy(), extras)

        if self.speed < self.end_speed or t - self.start_t > MAX_STRIKE_SECS:
            self.active = False
            return {
                'start_pos': self.start_pos,
                'start_ext': self.start_ext,
                'duration': t - self.start_t,
                'peak_speed': self.peak_speed,
                'path_len': self.path_len,
                'ext': self.best[0],
                'ext_pos': self.best[1],
                'extras': self.best[2],
                't': t,
            }
        return None

    def arm_cooldown(self, t):
        """Block re-activation briefly; called only for emitted strikes, so a
        rejected retraction can't eat the next jab of a double-up."""
        self.cooldown_until = t + COOLDOWN_SECS


class StrikeDetector:
    """Turns a stream of body3d frames into discrete StrikeEvents."""

    JOINTS = ('l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
              'l_wrist', 'r_wrist', 'l_hip', 'r_hip',
              'l_ankle', 'r_ankle', 'nose')

    def __init__(self):
        self.filters = {name: OneEuroFilter(FILTER_MIN_CUTOFF, FILTER_BETA)
                        for name in self.JOINTS}
        self.trackers = {}
        for limb in PUNCH_LIMBS:
            self.trackers[limb] = _LimbTracker(PUNCH_START_SPEED, PUNCH_END_SPEED)
        for limb in KICK_LIMBS:
            self.trackers[limb] = _LimbTracker(KICK_START_SPEED, KICK_END_SPEED)
        self._max_elbow = {limb: None for limb in PUNCH_LIMBS}

    def reset(self):
        """Clear all state (e.g. after the person leaves the frame)."""
        for f in self.filters.values():
            f.reset()
        for tr in self.trackers.values():
            tr.reset()
        self._max_elbow = {limb: None for limb in PUNCH_LIMBS}

    def update(self, body3d, t, lead=None):
        """Feed one frame; returns the list of StrikeEvents it completed.

        Args:
            body3d: PoseDetector.get_body3d() output (or None if no pose).
            t: Timestamp in seconds (wall clock for live video, frame/fps
                for files).
            lead: 'left' or 'right' lead hand from the stance tracker, or
                None (falls back to orthodox: left = jab, right = cross).
        """
        if body3d is None:
            self.reset()
            return []

        pts = {}
        for name in self.JOINTS:
            if body3d[name + '_vis'] < VIS_THRESHOLD:
                self.filters[name].reset()
                pts[name] = None
            else:
                pts[name] = self.filters[name].apply(body3d[name], timestamp=t)

        events = []
        for limb, side in PUNCH_LIMBS.items():
            done = self._update_punch_limb(limb, side, pts, t)
            if done is not None:
                ev = self._classify_punch(done, side, lead)
                if ev is not None:
                    self.trackers[limb].arm_cooldown(done['t'])
                    events.append(ev)
        for limb, side in KICK_LIMBS.items():
            done = self._update_kick_limb(limb, side, pts, t)
            if done is not None:
                ev = self._classify_kick(done, side)
                if ev is not None:
                    self.trackers[limb].arm_cooldown(done['t'])
                    events.append(ev)
        return events

    # ------------------------------------------------------------- per-limb

    def _update_punch_limb(self, limb, side, pts, t):
        # Only the wrist is essential: an extended arm overlaps the torso in
        # the image, which is exactly when the elbow/shoulder flicker below
        # the visibility gate — a mid-jab dropout must not kill the excursion.
        wrist = pts[limb]
        shoulder = pts[('l_' if side == 'left' else 'r_') + 'shoulder']
        elbow = pts[('l_' if side == 'left' else 'r_') + 'elbow']
        if wrist is None:
            self.trackers[limb].reset()
            self._max_elbow[limb] = None
            return None
        extras = {
            'axes': self._axes(pts),
            'shoulder_y': shoulder[1] if shoulder is not None else -0.45,
            'hip_y': 0.0,     # world origin sits at the hip midpoint
        }
        tr = self.trackers[limb]
        was_active = tr.active
        # Extension = distance from the body center (the world origin), so
        # the way out gains reach and the retraction gains none.
        done = tr.update(wrist, t, float(np.linalg.norm(wrist)), extras)
        # The elbow is judged by its max angle over the flight, never by one
        # sample: at lockout the landmarks are at their noisiest and a single
        # glitched reading would bend a straight punch into an "arc".
        if tr.active or done is not None:
            if not was_active:
                self._max_elbow[limb] = None
            if shoulder is not None and elbow is not None:
                ang = elbow_angle(shoulder, elbow, wrist)
                if self._max_elbow[limb] is None or ang > self._max_elbow[limb]:
                    self._max_elbow[limb] = ang
        if done is not None:
            done['max_elbow'] = self._max_elbow[limb]
        return done

    def _update_kick_limb(self, limb, side, pts, t):
        ankle = pts[limb]
        shoulder = pts[('l_' if side == 'left' else 'r_') + 'shoulder']
        if ankle is None:
            self.trackers[limb].reset()
            return None
        extras = {
            'axes': self._axes(pts),
            'shoulder_y': shoulder[1] if shoulder is not None else -0.45,
            'hip_y': 0.0,
        }
        # A kick keeps a near-constant distance from the hip, so extension is
        # measured from where the excursion started instead.
        tr = self.trackers[limb]
        origin = tr.start_pos if tr.active else ankle
        return tr.update(ankle, t, float(np.linalg.norm(ankle - origin)), extras)

    @staticmethod
    def _axes(pts):
        """Torso axes from the filtered joints, camera axes if torso hidden."""
        needed = ('l_shoulder', 'r_shoulder', 'l_hip', 'r_hip')
        if any(pts[n] is None for n in needed):
            return (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]),
                    np.array([0.0, -1.0, 0.0]))
        return body_axes({n: pts[n] for n in needed})

    # -------------------------------------------------------- classification

    def _classify_punch(self, done, side, lead):
        disp = done['ext_pos'] - done['start_pos']
        disp_norm = float(np.linalg.norm(disp))
        if (done['peak_speed'] < MIN_PUNCH_SPEED
                or disp_norm < MIN_PUNCH_DISP
                or done['ext'] - done['start_ext'] < MIN_REACH_GAIN
                or disp_norm / max(done['path_len'], 1e-9) < MIN_PATH_EFFICIENCY):
            return None

        fwd_ax, _, up_ax = done['extras']['axes']
        forward = float(np.dot(disp, fwd_ax))
        up = float(np.dot(disp, up_ax))
        # The elbow separates punch families: straights lock the arm out at
        # some point in flight, arcing punches (hook/uppercut) never do. An
        # elbow that was never seen defaults to straight, the majority family
        # (the forward-fraction gate below still applies). Direction then
        # splits the arcs: rising = uppercut, otherwise hook.
        bent = (done['max_elbow'] is not None
                and done['max_elbow'] < STRAIGHT_ELBOW)
        if bent and up > max(forward, MIN_UPPERCUT_RISE):
            if done['peak_speed'] < MIN_ARC_SPEED:
                return None
            kind = 'uppercut'
        elif bent:
            if forward < MIN_ARC_FORWARD or done['peak_speed'] < MIN_ARC_SPEED:
                return None
            kind = 'hook'
        else:
            if forward < STRAIGHT_FORWARD_FRAC * disp_norm:
                return None
            lead = lead or 'left'
            kind = 'jab' if side == lead else 'cross'

        return StrikeEvent(
            type=kind, side=side,
            target=self._target_height(done['ext_pos'][1], done['extras']),
            speed=done['peak_speed'],
            reach=float(np.linalg.norm(disp)),
            t=done['t'],
        )

    def _classify_kick(self, done, side):
        disp = done['ext_pos'] - done['start_pos']
        lift = -disp[1]        # world y is down: lift stays gravity-aligned
        if (done['peak_speed'] < MIN_KICK_SPEED or lift < MIN_KICK_LIFT
                or done['start_pos'][1] < MIN_KICK_START_DEPTH
                or done['duration'] > KICK_MAX_SECS
                or float(np.linalg.norm(disp))
                / max(done['path_len'], 1e-9) < MIN_PATH_EFFICIENCY):
            return None

        fwd_ax, lat_ax, _ = done['extras']['axes']
        forward = float(np.dot(disp, fwd_ax))
        lateral = abs(float(np.dot(disp, lat_ax)))
        kind = 'roundhouse' if lateral > forward else 'front_kick'
        return StrikeEvent(
            type=kind, side=side,
            target=self._target_height(done['ext_pos'][1], done['extras']),
            speed=done['peak_speed'],
            reach=float(np.linalg.norm(disp)),
            t=done['t'],
        )

    @staticmethod
    def _target_height(y_ext, extras):
        """Head / body / legs from the extension height (y down, hips at 0)."""
        if y_ext <= extras['shoulder_y']:
            return 'head'
        if y_ext <= extras['hip_y'] + 0.15:
            return 'body'
        return 'legs'
