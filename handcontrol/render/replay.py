"""
Third-person instant replay of recorded 3D pose frames.

MediaPipe's world landmarks are a genuine 3D skeleton (meters, origin at the
hip midpoint, x right, y down, z increasing away from the webcam), so a
recording of them can be re-rendered from viewpoints the physical camera
never had. ReplayBuffer keeps a rolling window of body3d frames plus the
strike events detected in them; ReplayClip freezes that window for playback
with time interpolation; ReplayView projects each sampled skeleton through a
virtual orbiting pinhole camera onto a canvas with a ground grid, a contact
shadow, and painter's-algorithm depth ordering.

Two deliberate consequences of the coordinate frame:
- The origin rides on the hips, so the replay shows body mechanics in place;
  footwork translation across the room is factored out.
- The view is not mirrored. Live selfie HUDs flip the image, but a replay is
  "what you look like from outside", the same as fight footage of yourself.
"""

import collections

import cv2
import numpy as np

JOINTS = ('nose', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow',
          'l_wrist', 'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee',
          'l_ankle', 'r_ankle')
_IDX = {name: i for i, name in enumerate(JOINTS)}

MAX_INTERP_GAP = 0.4    # s: never blend a pose across a tracking dropout
MIN_CLIP_SECS = 0.5     # shorter recordings aren't worth replaying

TORSO_COLOR = (225, 225, 225)
LEFT_COLOR = (110, 230, 130)    # matches the HUD's lead-hand green
RIGHT_COLOR = (80, 160, 255)
OUTLINE_COLOR = (25, 25, 25)
GRID_COLOR = (62, 54, 46)
GRID_AXIS_COLOR = (95, 84, 72)
SHADOW_COLOR = (14, 11, 9)

# (a, b, color) bone segments; drawn far-to-near for correct overlap.
BONES = (
    ('l_shoulder', 'r_shoulder', TORSO_COLOR),
    ('l_hip', 'r_hip', TORSO_COLOR),
    ('l_shoulder', 'l_hip', TORSO_COLOR),
    ('r_shoulder', 'r_hip', TORSO_COLOR),
    ('l_shoulder', 'l_elbow', LEFT_COLOR),
    ('l_elbow', 'l_wrist', LEFT_COLOR),
    ('r_shoulder', 'r_elbow', RIGHT_COLOR),
    ('r_elbow', 'r_wrist', RIGHT_COLOR),
    ('l_hip', 'l_knee', LEFT_COLOR),
    ('l_knee', 'l_ankle', LEFT_COLOR),
    ('r_hip', 'r_knee', RIGHT_COLOR),
    ('r_knee', 'r_ankle', RIGHT_COLOR),
)

BONE_RADIUS = 0.030     # m: world-space limb half-thickness
FIST_RADIUS = 0.055     # m
HEAD_RADIUS = 0.11      # m


class ReplayBuffer:
    """Rolling window of pose frames and strike events, by recorded span.

    Trimming uses the recorded timestamps' span (not the caller's wall
    clock), so pausing for a replay doesn't silently drain the footage.
    """

    def __init__(self, seconds=12.0):
        self.seconds = seconds
        self.frames = collections.deque()   # (t, (13, 3) float32 array)
        self.events = collections.deque()   # StrikeEvents, ascending .t

    def add(self, body3d, t):
        """Record one body3d frame (None frames are skipped)."""
        if body3d is None:
            return
        pose = np.stack([body3d[name] for name in JOINTS]).astype(np.float32)
        self.frames.append((t, pose))
        while self.frames[0][0] < t - self.seconds:
            self.frames.popleft()
        while self.events and self.events[0].t < self.frames[0][0]:
            self.events.popleft()

    def add_event(self, event):
        self.events.append(event)

    def clear(self):
        self.frames.clear()
        self.events.clear()

    def make_clip(self):
        """Freeze the current window; None if there's too little footage."""
        if (len(self.frames) < 2
                or self.frames[-1][0] - self.frames[0][0] < MIN_CLIP_SECS):
            return None
        return ReplayClip(list(self.frames), list(self.events))


class ReplayClip:
    """An immutable recording that can be sampled at any timestamp."""

    def __init__(self, frames, events):
        self.times = np.array([t for t, _ in frames])
        self.poses = np.stack([p for _, p in frames])
        self.events = list(events)
        self.t0 = float(self.times[0])
        self.t1 = float(self.times[-1])
        # Ground = the lowest ankle per frame, median over the clip so a
        # single kick or tracking glitch doesn't sink the floor.
        ankles = self.poses[:, [_IDX['l_ankle'], _IDX['r_ankle']], 1]
        self.ground_y = float(np.median(ankles.max(axis=1)))

    @property
    def duration(self):
        return self.t1 - self.t0

    def sample(self, t):
        """Joint positions (13, 3) at time t, lerped between frames."""
        t = min(max(t, self.t0), self.t1)
        i = int(np.searchsorted(self.times, t))
        if i <= 0:
            return self.poses[0]
        if i >= len(self.times):
            return self.poses[-1]
        ta, tb = float(self.times[i - 1]), float(self.times[i])
        if tb - ta > MAX_INTERP_GAP:        # dropout: snap to nearest frame
            return self.poses[i] if t - ta > tb - t else self.poses[i - 1]
        u = (t - ta) / (tb - ta)
        return self.poses[i - 1] * (1 - u) + self.poses[i] * u


class ReplayView:
    """Virtual third-person camera orbiting the fighter, plus the renderer."""

    def __init__(self, width, height, ground_y=0.85):
        self.w, self.h = width, height
        self.ground_y = ground_y
        self.azimuth = 40.0      # deg around the fighter; 0 = webcam's view
        self.elevation = 12.0    # deg above the horizontal
        self.distance = 3.2      # m from the target point
        self.target = np.array([0.0, -0.25, 0.0])   # mid-torso
        self.focal = 1.05 * height                   # pinhole focal, px

    def orbit(self, d_az=0.0, d_el=0.0, d_dist=0.0):
        self.azimuth = (self.azimuth + d_az) % 360.0
        self.elevation = float(np.clip(self.elevation + d_el, -8.0, 70.0))
        self.distance = float(np.clip(self.distance + d_dist, 2.0, 5.5))

    def _basis(self):
        """Camera origin and (right, down, forward) unit axes."""
        az, el = np.radians(self.azimuth), np.radians(self.elevation)
        offset = np.array([np.cos(el) * np.sin(az), -np.sin(el),
                           -np.cos(el) * np.cos(az)]) * self.distance
        cam = self.target + offset
        fwd = self.target - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross([0.0, 1.0, 0.0], fwd)       # world y (down) x view
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        return cam, right, down, fwd

    def project(self, pts):
        """Project (N, 3) world points -> ((N, 2) pixels, (N,) depths)."""
        cam, right, down, fwd = self._basis()
        rel = np.atleast_2d(pts) - cam
        z = np.maximum(rel @ fwd, 0.2)
        px = self.w / 2 + self.focal * (rel @ right) / z
        py = self.h / 2 + self.focal * (rel @ down) / z
        return np.stack([px, py], axis=1), z

    def _px_radius(self, meters, depth):
        return max(1, int(round(self.focal * meters / depth)))

    def _draw_ground(self, canvas):
        y, ext, step = self.ground_y, 1.2, 0.4
        marks = np.arange(-ext, ext + step / 2, step)
        segs = [((m, y, -ext), (m, y, ext)) for m in marks]
        segs += [((-ext, y, m), (ext, y, m)) for m in marks]
        for a, b in segs:
            (pa, pb), _ = self.project(np.array([a, b]))
            axis = abs(a[0]) < 1e-9 or abs(a[2]) < 1e-9
            cv2.line(canvas, tuple(np.round(pa).astype(int)),
                     tuple(np.round(pb).astype(int)),
                     GRID_AXIS_COLOR if axis else GRID_COLOR, 1, cv2.LINE_AA)

    def _draw_shadow(self, canvas, joints):
        """Contact shadow: the pose flattened onto the ground plane."""
        flat = joints.copy()
        flat[:, 1] = self.ground_y
        pts, _ = self.project(flat)
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillPoly(canvas, [hull], SHADOW_COLOR, cv2.LINE_AA)

    def draw(self, canvas, joints):
        """Render ground + skeleton; returns {joint: (x, y) pixel array}."""
        self._draw_ground(canvas)
        self._draw_shadow(canvas, joints)

        pts, depth = self.project(joints)
        pix = {name: pts[i] for i, name in enumerate(JOINTS)}

        def pt(name):
            return tuple(np.round(pix[name]).astype(int))

        neck = (joints[_IDX['l_shoulder']] + joints[_IDX['r_shoulder']]) / 2
        (neck_px,), (neck_z,) = self.project(neck[None])

        # Far-to-near so near limbs overlap far ones.
        order = sorted(BONES, key=lambda b: -(depth[_IDX[b[0]]]
                                              + depth[_IDX[b[1]]]))
        for a, b, color in order:
            t = self._px_radius(BONE_RADIUS, (depth[_IDX[a]]
                                              + depth[_IDX[b]]) / 2) * 2
            cv2.line(canvas, pt(a), pt(b), OUTLINE_COLOR, t + 4, cv2.LINE_AA)
            cv2.line(canvas, pt(a), pt(b), color, t, cv2.LINE_AA)

        # Neck + head at the nose, fists and feet on the extremities.
        head_r = self._px_radius(HEAD_RADIUS, depth[_IDX['nose']])
        cv2.line(canvas, tuple(np.round(neck_px).astype(int)), pt('nose'),
                 OUTLINE_COLOR, self._px_radius(BONE_RADIUS, neck_z) * 2 + 4,
                 cv2.LINE_AA)
        cv2.circle(canvas, pt('nose'), head_r, TORSO_COLOR, -1, cv2.LINE_AA)
        cv2.circle(canvas, pt('nose'), head_r, OUTLINE_COLOR, 3, cv2.LINE_AA)
        for name, color in (('l_wrist', LEFT_COLOR), ('r_wrist', RIGHT_COLOR),
                            ('l_ankle', LEFT_COLOR), ('r_ankle', RIGHT_COLOR)):
            r = self._px_radius(FIST_RADIUS, depth[_IDX[name]])
            cv2.circle(canvas, pt(name), r, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt(name), r, OUTLINE_COLOR, 2, cv2.LINE_AA)
        return pix
