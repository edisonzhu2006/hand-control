"""
Multi-person 3D pose detection via the MediaPipe Tasks PoseLandmarker.

The legacy mp.solutions.pose model tracks exactly one person, which on fight
footage means the skeleton hops between fighters. The Tasks PoseLandmarker
detects up to num_poses people per frame, each with the same 33 landmarks in
image pixels AND world meters (hip-centered), so the whole combat pipeline
(speeds in m/s, torso axes) works per person unchanged.

PoseLandmarker gives no stable identity across frames — detection indices
swap freely — so FighterTracks assigns each frame's detections to persistent
slots by hip proximity and flags camera cuts (a slot's hip teleporting) so
per-fighter detectors can be reset instead of seeing a giant fake strike.
"""

import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .detector import PoseDetector

MODEL_DIR = '/Users/edison.zhu/hand-control/data/models'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
             'pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task')

STALE_SECS = 1.0     # slot forgets its position after this long unseen
JUMP_FRAC = 0.22     # hip jump > this fraction of frame width = camera cut


def _model_path(variant):
    name = f'pose_landmarker_{variant}.task'
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f'Downloading {name}...')
        urllib.request.urlretrieve(MODEL_URL.format(v=variant), path)
    return path


class MultiPoseDetector:
    """Detect up to num_poses people; each gets a PoseDetector-style body."""

    def __init__(self, num_poses=2, model='full', confidence=0.5):
        """
        Args:
            num_poses: Max people to detect per frame.
            model: 'lite', 'full', or 'heavy' PoseLandmarker variant.
            confidence: Detection/presence/tracking threshold (0-1).
        """
        self.landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_path=_model_path(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=num_poses,
                min_pose_detection_confidence=confidence,
                min_pose_presence_confidence=confidence,
                min_tracking_confidence=confidence,
            ))
        self._last_ms = -1

    def detect(self, frame, t):
        """Detect every person in a BGR frame.

        Args:
            frame: BGR image.
            t: Timestamp in seconds, must increase between calls.

        Returns:
            A list of person dicts: 'body3d' (PoseDetector.get_body3d-style
            world meters + visibilities), 'px' (joint name -> (x, y) pixel),
            'center' (hip midpoint pixel array).
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t * 1000), self._last_ms + 1)   # VIDEO mode: strict order
        self._last_ms = ts
        res = self.landmarker.detect_for_video(mp_img, ts)

        persons = []
        for norm, world in zip(res.pose_landmarks, res.pose_world_landmarks):
            body3d, px = {}, {}
            for name, idx in PoseDetector.BODY.items():
                wlm, nlm = world[idx], norm[idx]
                body3d[name] = np.array([wlm.x, wlm.y, wlm.z], dtype=float)
                body3d[name + '_vis'] = float(max(nlm.visibility or 0.0,
                                                  nlm.presence or 0.0))
                px[name] = (int(nlm.x * w), int(nlm.y * h))
            if all(body3d[n + '_vis'] < 0.01 for n in PoseDetector.BODY):
                # model variant without populated scores — trust detection
                for name in PoseDetector.BODY:
                    body3d[name + '_vis'] = 1.0
            center = (np.array(px['l_hip'], float)
                      + np.array(px['r_hip'], float)) / 2
            persons.append({'body3d': body3d, 'px': px, 'center': center})
        return persons

    def close(self):
        self.landmarker.close()


class FighterTracks:
    """Greedy hip-proximity assignment of detections to n stable slots.

    Detection order from PoseLandmarker is arbitrary per frame; this keeps
    "fighter 0" and "fighter 1" pointing at the same humans over time.
    """

    def __init__(self, n=2, jump_frac=JUMP_FRAC):
        self.n = n
        self.jump_frac = jump_frac
        self.slots = [{'center': None, 'seen': -1e9} for _ in range(n)]

    def assign(self, persons, t, frame_w):
        """Map this frame's detections onto the slots.

        Returns:
            A list of n entries: None (slot empty this frame) or the person
            dict with 'jumped' set when the slot teleported (camera cut /
            identity swap) — the caller should reset that slot's detectors.
        """
        for slot in self.slots:
            if t - slot['seen'] > STALE_SECS:
                slot['center'] = None

        out = [None] * self.n
        pairs = []
        for i, slot in enumerate(self.slots):
            if slot['center'] is None:
                continue
            for j, person in enumerate(persons):
                dist = float(np.linalg.norm(person['center'] - slot['center']))
                pairs.append((dist, i, j))
        pairs.sort()

        used_slots, used_persons = set(), set()
        for dist, i, j in pairs:
            if i in used_slots or j in used_persons:
                continue
            used_slots.add(i)
            used_persons.add(j)
            person = dict(persons[j])
            person['jumped'] = dist > self.jump_frac * frame_w
            out[i] = person

        # leftover detections take the free (or longest-unseen) slots
        for j, person in enumerate(persons):
            if j in used_persons:
                continue
            free = [i for i in range(self.n) if i not in used_slots]
            if not free:
                break
            i = min(free, key=lambda k: self.slots[k]['seen'])
            used_slots.add(i)
            person = dict(person)
            person['jumped'] = True          # fresh acquisition: start clean
            out[i] = person

        for i, person in enumerate(out):
            if person is not None:
                self.slots[i] = {'center': person['center'], 'seen': t}
        return out
