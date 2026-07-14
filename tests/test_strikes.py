"""
Tests for UFC strike / stance / guard detection.

Feeds StrikeDetector synthetic 3D world-landmark trajectories (30 fps, meters,
hip-centered, y down, z away from camera) shaped like real strikes and checks
the emitted events; stance/guard classifiers get static poses.
"""

import math
import sys

import numpy as np

sys.path.insert(0, '/Users/edison.zhu/hand-control')

from src.combat import (StrikeDetector, StanceTracker, body_axes,
                        classify_guard, classify_stance)

FPS = 30

# Orthodox fighter facing the camera, hands in guard.
BASE = {
    'nose': (0.0, -0.62, -0.05),
    'l_shoulder': (0.18, -0.45, 0.0), 'r_shoulder': (-0.18, -0.45, 0.0),
    'l_elbow': (0.26, -0.28, -0.10), 'r_elbow': (-0.26, -0.28, -0.10),
    'l_wrist': (0.15, -0.52, -0.18), 'r_wrist': (-0.15, -0.52, -0.18),
    'l_hip': (0.10, 0.0, 0.0), 'r_hip': (-0.10, 0.0, 0.0),
    'l_knee': (0.12, 0.45, -0.08), 'r_knee': (-0.12, 0.45, 0.05),
    'l_ankle': (0.12, 0.85, -0.15), 'r_ankle': (-0.14, 0.85, 0.12),
}


def make_body(positions):
    body = {}
    for name, pos in positions.items():
        body[name] = np.array(pos, dtype=float)
        body[name + '_vis'] = 1.0
    return body


def play(segments, rotate=None, mutate=None):
    """Run a motion through a fresh detector and return the emitted events.

    Args:
        segments: List of (duration_s, {joint: target_pos}) pieces. Each piece
            eases the named joints from their current position to the target
            (cosine ease, strike-like bell speed profile); other joints hold.
        rotate: Optional (x, y, z) -> (x, y, z) map applied to every point,
            to re-orient the whole fighter.
        mutate: Optional (body, t) hook run on each frame's body dict before
            the detector sees it (e.g. to drop a joint's visibility).

    Returns:
        (events, detector)
    """
    det = StrikeDetector()
    current = {k: np.array(v, float) for k, v in BASE.items()}
    events = []
    t = 0.0
    for duration, targets in segments:
        start = {j: current[j].copy() for j in targets}
        steps = max(1, round(duration * FPS))
        for i in range(1, steps + 1):
            u = i / steps
            s = (1 - math.cos(math.pi * u)) / 2
            for joint, target in targets.items():
                current[joint] = start[joint] + \
                    (np.array(target, float) - start[joint]) * s
            t += 1.0 / FPS
            pose = {k: v for k, v in current.items()}
            if rotate is not None:
                pose = {k: np.array(rotate(*v), float) for k, v in pose.items()}
            body = make_body(pose)
            if mutate is not None:
                mutate(body, t)
            events.extend(det.update(body, t, lead='left'))
    return events, det


def punch_motion(wrist, elbow, wrist_ext, elbow_ext):
    """Guard-settle, strike out, hold, retract, settle."""
    guard = {wrist: BASE[wrist], elbow: BASE[elbow]}
    return [
        (0.6, {}),
        (0.2, {wrist: wrist_ext, elbow: elbow_ext}),
        (0.2, {}),
        (0.25, guard),
        (0.6, {}),
    ]


def kick_motion(ankle, knee, ankle_ext, knee_ext):
    base = {ankle: BASE[ankle], knee: BASE[knee]}
    return [
        (0.6, {}),
        (0.25, {ankle: ankle_ext, knee: knee_ext}),
        (0.2, {}),
        (0.3, base),
        (0.6, {}),
    ]


def only_event(events, kind, side):
    assert len(events) == 1, \
        f'expected 1 event, got {[(e.type, e.side) for e in events]}'
    e = events[0]
    assert e.type == kind, f'expected {kind}, got {e.type}'
    assert e.side == side, f'expected {side}, got {e.side}'
    assert e.speed > 2.0, f'unrealistic speed {e.speed}'
    return e


JAB = punch_motion('l_wrist', 'l_elbow',
                   (0.05, -0.50, -0.75), (0.10, -0.48, -0.45))


def test_jab():
    events, _ = play(JAB)
    e = only_event(events, 'jab', 'left')
    assert e.target == 'head', f'jab target {e.target}'
    print('✓ Jab detected (single event, retraction ignored)')


def test_short_jab():
    """A snappy range-finder jab: ~150 ms, small travel, almost all of it
    along the depth axis (which MediaPipe damps) — must still register."""
    events, _ = play([
        (0.6, {}),
        (0.15, {'l_wrist': (0.08, -0.50, -0.52),
                'l_elbow': (0.11, -0.47, -0.30)}),
        (0.2, {}),
        (0.25, {'l_wrist': BASE['l_wrist'], 'l_elbow': BASE['l_elbow']}),
        (0.6, {}),
    ])
    assert [(e.type, e.side) for e in events] == [('jab', 'left')], \
        f'short jab produced {[(e.type, e.side) for e in events]}'
    print('✓ Short depth-axis jab detected')


def test_double_jab():
    """Two jabs at boxing cadence: the first jab's cooldown must not eat
    the second, and the retraction between them must not arm a new one."""
    ext = {'l_wrist': (0.05, -0.50, -0.70), 'l_elbow': (0.10, -0.48, -0.42)}
    guard = {'l_wrist': BASE['l_wrist'], 'l_elbow': BASE['l_elbow']}
    events, _ = play([
        (0.6, {}),
        (0.16, ext),
        (0.22, guard),
        (0.16, ext),
        (0.2, {}),
        (0.3, guard),
        (0.6, {}),
    ])
    assert [e.type for e in events] == ['jab', 'jab'], \
        f'double jab produced {[(e.type, e.side) for e in events]}'
    print('✓ Double jab yields two events')


def test_overlap_jab_not_uppercut():
    """At full extension toward the camera the arm crosses the torso in the
    image: the wrist's depth reading collapses (recorded rise exceeds the
    recorded forward travel) and the elbow samples around lockout glitch to
    a bent reading. The flight's max elbow angle must still call it a jab."""
    def glitch_elbow(body, t):
        if 0.72 < t <= 0.78:
            body['l_elbow'] = np.array([0.24, -0.58, -0.20])

    events, _ = play([
        (0.6, {}),
        (0.16, {'l_wrist': (0.08, -0.72, -0.34),     # up-drifted, depth-damped
                'l_elbow': (0.13, -0.60, -0.18)}),   # locks out approaching it
        (0.2, {}),
        (0.25, {'l_wrist': BASE['l_wrist'], 'l_elbow': BASE['l_elbow']}),
        (0.6, {}),
    ], mutate=glitch_elbow)
    assert [e.type for e in events] == ['jab'], \
        f'overlap jab produced {[(e.type, e.side) for e in events]}'
    print('✓ Overlap-glitched jab stays a jab (not uppercut)')


def test_jab_survives_elbow_dropout():
    """The elbow flickers below the visibility gate exactly while the arm
    overlaps the torso; the wrist excursion must survive it, not reset."""
    def hide_elbow(body, t):
        if 0.62 < t < 0.72:
            body['l_elbow_vis'] = 0.0
    events, _ = play(JAB, mutate=hide_elbow)
    only_event(events, 'jab', 'left')
    print('✓ Jab detected through an elbow visibility dropout')


def test_cross():
    events, _ = play(punch_motion(
        'r_wrist', 'r_elbow', (0.0, -0.50, -0.80), (-0.08, -0.48, -0.48)))
    only_event(events, 'cross', 'right')
    print('✓ Cross detected on the rear hand')


def test_hook():
    events, _ = play(punch_motion(
        'l_wrist', 'l_elbow', (-0.05, -0.50, -0.55), (0.20, -0.40, -0.28)))
    only_event(events, 'hook', 'left')
    print('✓ Hook detected (bent elbow arc)')


def test_uppercut():
    segments = [
        (0.6, {'l_wrist': (0.18, -0.25, -0.20), 'l_elbow': (0.24, -0.22, -0.08)}),
        (0.4, {}),
        (0.12, {'l_wrist': (0.12, -0.58, -0.30), 'l_elbow': (0.22, -0.30, -0.15)}),
        (0.2, {}),
        (0.3, {'l_wrist': BASE['l_wrist'], 'l_elbow': BASE['l_elbow']}),
        (0.6, {}),
    ]
    events, _ = play(segments)
    e = only_event(events, 'uppercut', 'left')
    assert e.target == 'head', f'uppercut target {e.target}'
    print('✓ Uppercut detected (rising, bent elbow)')


def test_front_kick():
    events, _ = play(kick_motion(
        'l_ankle', 'l_knee', (0.10, 0.0, -0.70), (0.11, -0.05, -0.40)))
    e = only_event(events, 'front_kick', 'left')
    assert e.target == 'body', f'front kick target {e.target}'
    print('✓ Front kick detected (single event, leg return ignored)')


def test_roundhouse():
    events, _ = play(kick_motion(
        'r_ankle', 'r_knee', (0.40, 0.35, -0.20), (0.22, 0.30, -0.12)))
    e = only_event(events, 'roundhouse', 'right')
    assert e.target == 'legs', f'roundhouse target {e.target}'
    print('✓ Roundhouse detected (lateral sweep, low kick)')


def test_sideways_fighter():
    """Torso axes: the same jab classifies even with the fighter side-on."""
    events, _ = play(JAB, rotate=lambda x, y, z: (z, y, -x))
    only_event(events, 'jab', 'left')
    print('✓ Jab still detected on a 90-degree side-on fighter')


def test_slow_reach_is_not_a_strike():
    """Reaching out slowly (e.g. touching gloves) must not count."""
    events, _ = play([
        (0.6, {}),
        (1.2, {'l_wrist': (0.05, -0.50, -0.75), 'l_elbow': (0.10, -0.48, -0.45)}),
        (1.2, {'l_wrist': BASE['l_wrist'], 'l_elbow': BASE['l_elbow']}),
    ])
    assert events == [], f'slow reach produced {[(e.type) for e in events]}'
    print('✓ Slow reach ignored')


def test_no_pose_is_safe():
    det = StrikeDetector()
    assert det.update(None, 0.5) == []
    assert det.update(make_body(BASE), 1.0) == []
    print('✓ Missing pose frames handled')


def test_stance_and_guard():
    body = make_body(BASE)
    assert classify_stance(body) == 'orthodox'
    assert classify_guard(body) == 'high'

    southpaw = dict(BASE)
    southpaw['l_ankle'] = (0.12, 0.85, 0.12)
    southpaw['r_ankle'] = (-0.14, 0.85, -0.15)
    assert classify_stance(make_body(southpaw)) == 'southpaw'

    down = dict(BASE)
    down['l_wrist'] = (0.20, -0.05, -0.05)
    down['r_wrist'] = (-0.20, -0.05, -0.05)
    assert classify_guard(make_body(down)) == 'down'
    print('✓ Stance and guard classification passed')


def test_stance_tracker_votes():
    tracker = StanceTracker()
    for _ in range(9):
        posture = tracker.update(make_body(BASE))
    assert posture == {'stance': 'orthodox', 'lead': 'left', 'guard': 'high'}
    for _ in range(20):
        posture = tracker.update(None)
    assert posture['lead'] is None
    print('✓ Stance tracker voting passed')


def test_body_axes():
    fwd, lat, up = body_axes(make_body(BASE))
    assert np.allclose(fwd, [0, 0, -1], atol=0.05), f'forward {fwd}'
    assert np.allclose(up, [0, -1, 0], atol=0.05), f'up {up}'
    assert abs(lat[0]) > 0.99, f'lateral {lat}'
    print('✓ Body axes passed')


if __name__ == '__main__':
    print('Running strike detection tests...\n')
    test_body_axes()
    test_stance_and_guard()
    test_stance_tracker_votes()
    test_no_pose_is_safe()
    test_slow_reach_is_not_a_strike()
    test_jab()
    test_short_jab()
    test_double_jab()
    test_overlap_jab_not_uppercut()
    test_jab_survives_elbow_dropout()
    test_cross()
    test_hook()
    test_uppercut()
    test_front_kick()
    test_roundhouse()
    test_sideways_fighter()
    print('\nAll strike detection tests passed!')
