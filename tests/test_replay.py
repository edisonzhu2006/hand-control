"""
Tests for the third-person replay pipeline.

Feeds ReplayBuffer synthetic body3d frames (world meters, hip-centered,
y down, z away from camera) and checks the rolling window, clip sampling,
ground estimation, and the virtual-camera projection math.
"""

import sys

import numpy as np

sys.path.insert(0, '/Users/edison.zhu/hand-control')

from src.combat import StrikeEvent
from src.render.replay import (JOINTS, MAX_INTERP_GAP, ReplayBuffer,
                               ReplayView)

FPS = 30

# Fighter standing at the origin, guard up (subset of the strike-test BASE).
BASE = {
    'nose': (0.0, -0.62, -0.05),
    'l_shoulder': (0.18, -0.45, 0.0), 'r_shoulder': (-0.18, -0.45, 0.0),
    'l_elbow': (0.26, -0.28, -0.10), 'r_elbow': (-0.26, -0.28, -0.10),
    'l_wrist': (0.15, -0.52, -0.18), 'r_wrist': (-0.15, -0.52, -0.18),
    'l_hip': (0.10, 0.0, 0.0), 'r_hip': (-0.10, 0.0, 0.0),
    'l_knee': (0.12, 0.45, -0.08), 'r_knee': (-0.12, 0.45, 0.05),
    'l_ankle': (0.12, 0.85, -0.15), 'r_ankle': (-0.14, 0.85, 0.12),
}


def make_body(overrides=None):
    body = {}
    for name, pos in BASE.items():
        body[name] = np.array((overrides or {}).get(name, pos), dtype=float)
        body[name + '_vis'] = 1.0
    return body


def fill(buffer, seconds, t0=0.0):
    for i in range(int(seconds * FPS)):
        buffer.add(make_body(), t0 + i / FPS)


def test_buffer_trims_by_recorded_span():
    buf = ReplayBuffer(seconds=5.0)
    buf.add_event(StrikeEvent('jab', 'left', 'head', 3.0, 0.4, t=1.0))
    fill(buf, 20.0)
    span = buf.frames[-1][0] - buf.frames[0][0]
    assert span <= 5.0 + 1.0 / FPS, f'window span {span}'
    assert not buf.events, 'event outside the window should be dropped'
    print('✓ Buffer keeps only the trailing window (events too)')


def test_clip_needs_footage():
    buf = ReplayBuffer()
    assert buf.make_clip() is None
    buf.add(make_body(), 0.0)
    buf.add(make_body(), 0.1)
    assert buf.make_clip() is None, 'sub-second recording should not replay'
    fill(buf, 2.0)
    assert buf.make_clip() is not None
    print('✓ Clip creation requires real footage')


def test_sample_interpolates():
    buf = ReplayBuffer()
    buf.add(make_body(), 0.0)
    buf.add(make_body({'l_wrist': (0.15, -0.52, -0.78)}), 1.0 / FPS)
    fill(buf, 1.0, t0=2.0 / FPS)
    clip = buf.make_clip()
    mid = clip.sample(0.5 / FPS)[JOINTS.index('l_wrist')]
    assert np.allclose(mid, (0.15, -0.52, -0.48), atol=1e-5), f'lerp {mid}'
    print('✓ Sampling lerps between neighbouring frames')


def test_sample_snaps_across_dropouts():
    buf = ReplayBuffer()
    fill(buf, 1.0)
    gap_t = 1.0 + MAX_INTERP_GAP + 0.4
    buf.add(make_body({'l_wrist': (0.5, -0.5, -0.5)}), gap_t)
    fill(buf, 1.0, t0=gap_t + 1.0 / FPS)
    clip = buf.make_clip()
    near_gap = clip.sample(gap_t - 0.1)[JOINTS.index('l_wrist')]
    assert np.allclose(near_gap, (0.5, -0.5, -0.5)), \
        f'expected snap to nearest frame, got {near_gap}'
    print('✓ Sampling never blends across a tracking dropout')


def test_ground_estimate_ignores_kicks():
    buf = ReplayBuffer()
    fill(buf, 2.0)
    # A head kick mid-clip: both feet leave the usual plane briefly.
    buf.add(make_body({'l_ankle': (0.1, -0.4, -0.6)}), 2.0 + 1.0 / FPS)
    fill(buf, 2.0, t0=2.0 + 2.0 / FPS)
    clip = buf.make_clip()
    assert abs(clip.ground_y - 0.85) < 0.02, f'ground {clip.ground_y}'
    print('✓ Ground plane sits at the feet despite kick frames')


def test_projection_center_and_orbit():
    view = ReplayView(960, 540)
    for az in (0.0, 47.0, 180.0, 265.0):
        view.azimuth = az
        (pt,), _ = view.project(view.target[None])
        assert np.allclose(pt, (480, 270), atol=1e-6), \
            f'target off-center at az {az}: {pt}'

    side = np.array([[0.3, view.target[1], 0.0]])   # fighter's left side
    view.azimuth = 0.0                              # webcam's own viewpoint
    front_x = view.project(side)[0][0][0]
    view.azimuth = 180.0                            # from behind
    back_x = view.project(side)[0][0][0]
    assert front_x > 480 > back_x, (front_x, back_x)
    assert abs((front_x - 480) + (back_x - 480)) < 1e-6, 'orbit not symmetric'
    print('✓ Virtual camera projects the target center and orbits correctly')


def test_perspective_scales_with_depth():
    view = ReplayView(960, 540)
    assert view._px_radius(0.05, 2.0) > view._px_radius(0.05, 4.0)
    view.orbit(d_dist=100.0)
    assert view.distance <= 5.5, 'zoom must clamp'
    view.orbit(d_el=500.0)
    assert view.elevation <= 70.0, 'elevation must clamp'
    print('✓ Perspective scaling and camera clamps hold')


def test_draw_renders_full_skeleton():
    buf = ReplayBuffer()
    fill(buf, 1.0)
    clip = buf.make_clip()
    view = ReplayView(960, 540, ground_y=clip.ground_y)
    canvas = np.zeros((540, 960, 3), np.uint8)
    pix = view.draw(canvas, clip.sample(0.5))
    assert canvas.any(), 'nothing was drawn'
    assert set(pix) == set(JOINTS)
    for name, p in pix.items():
        assert 0 <= p[0] < 960 and 0 <= p[1] < 540, f'{name} off-canvas {p}'
    print('✓ Skeleton renders on-canvas from the default third-person view')


if __name__ == '__main__':
    print('Running replay tests...\n')
    test_buffer_trims_by_recorded_span()
    test_clip_needs_footage()
    test_sample_interpolates()
    test_sample_snaps_across_dropouts()
    test_ground_estimate_ignores_kicks()
    test_projection_center_and_orbit()
    test_perspective_scales_with_depth()
    test_draw_renders_full_skeleton()
    print('\nAll replay tests passed!')
