"""
Fighting stance and guard classification from 3D pose landmarks.

Works on PoseDetector.get_body3d() frames (world meters, hips at the origin,
x right, y down, z away from the camera). Directions are measured in the
fighter's own torso frame (body_axes), so the labels hold whether they face
the camera (shadowboxing) or stand side-on (fight footage).

- stance: 'orthodox' (left foot forward), 'southpaw' (right foot forward),
  or 'squared' (feet level)
- lead: which hand throws the jab ('left'/'right', None while squared)
- guard: 'high' (both hands up by the head), 'half' (one), 'down' (neither)

Raw per-frame calls are exposed for testing; StanceTracker adds a majority
vote over recent frames so the labels don't flicker mid-combination.
"""

import collections

import numpy as np

STANCE_STAGGER = 0.10   # m: ankle stagger along body-forward to call a lead
GUARD_MAX_NOSE_DIST = 0.45   # m: wrist within this of the nose = hand up
GUARD_Y_MARGIN = 0.08   # m: wrist may sit this far below the shoulder line
VOTE_FRAMES = 9
VIS_THRESHOLD = 0.5


def body_axes(body3d):
    """Torso-frame unit axes (forward, lateral, up) from shoulders and hips.

    forward points out of the fighter's chest, lateral runs along the
    shoulder line, up runs hips -> shoulders. Falls back to camera axes
    (forward = toward the camera) if the torso is degenerate.
    """
    lateral = body3d['r_shoulder'] - body3d['l_shoulder']
    up = ((body3d['l_shoulder'] + body3d['r_shoulder'])
          - (body3d['l_hip'] + body3d['r_hip'])) / 2
    forward = np.cross(up, lateral)
    n_f = np.linalg.norm(forward)
    if n_f < 1e-6:
        return (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]))
    return (forward / n_f, lateral / np.linalg.norm(lateral),
            up / np.linalg.norm(up))


def classify_stance(body3d):
    """Per-frame stance from ankle stagger along the body-forward axis."""
    if (body3d['l_ankle_vis'] < VIS_THRESHOLD
            or body3d['r_ankle_vis'] < VIS_THRESHOLD):
        return 'squared'
    forward = body_axes(body3d)[0]
    stagger = float(np.dot(body3d['l_ankle'] - body3d['r_ankle'], forward))
    if stagger > STANCE_STAGGER:
        return 'orthodox'      # left foot out in front
    if stagger < -STANCE_STAGGER:
        return 'southpaw'
    return 'squared'


def hand_up(body3d, side):
    """Is this hand held up in guard (near the head, at shoulder height)?"""
    p = 'l_' if side == 'left' else 'r_'
    if (body3d[p + 'wrist_vis'] < VIS_THRESHOLD
            or body3d['nose_vis'] < VIS_THRESHOLD):
        return False
    wrist, nose = body3d[p + 'wrist'], body3d['nose']
    shoulder_y = body3d[p + 'shoulder'][1]
    return bool(float(np.linalg.norm(wrist - nose)) < GUARD_MAX_NOSE_DIST
                and wrist[1] < shoulder_y + GUARD_Y_MARGIN)  # y down: up = smaller


def classify_guard(body3d):
    """Per-frame guard: 'high', 'half', or 'down'."""
    n = hand_up(body3d, 'left') + hand_up(body3d, 'right')
    return ('down', 'half', 'high')[n]


class StanceTracker:
    """Majority-voted stance / guard / lead over recent frames."""

    def __init__(self, votes=VOTE_FRAMES):
        self._stance = collections.deque(maxlen=votes)
        self._guard = collections.deque(maxlen=votes)

    def reset(self):
        self._stance.clear()
        self._guard.clear()

    def update(self, body3d):
        """Feed one frame; returns {'stance', 'lead', 'guard'}.

        Accepts None (no pose) — labels decay to unknown/down as the vote
        window drains.
        """
        if body3d is not None:
            self._stance.append(classify_stance(body3d))
            self._guard.append(classify_guard(body3d))
        elif self._stance:
            self._stance.popleft()
            self._guard.popleft()

        if not self._stance:
            return {'stance': 'squared', 'lead': None, 'guard': 'down'}

        stance = max(set(self._stance), key=list(self._stance).count)
        guard = max(set(self._guard), key=list(self._guard).count)
        lead = {'orthodox': 'left', 'southpaw': 'right'}.get(stance)
        return {'stance': stance, 'lead': lead, 'guard': guard}
