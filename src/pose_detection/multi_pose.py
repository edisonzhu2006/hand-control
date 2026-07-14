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
APPEARANCE_W = 3.0   # trunk-color mismatch weight: high enough that color
                     # overrides position when fighters cross or a cut
                     # rearranges the frame; with similar trunks the terms
                     # cancel and position decides as before
HIST_EMA = 0.15      # how fast a slot's remembered colors adapt


def trunk_hist(frame, px):
    """Hue-saturation histogram of the shorts/trunks region, or None.

    MMA fighters are shirtless — torso pixels are skin and match the other
    fighter's skin — so the trunks (hip line down to mid-thigh) are the one
    reliably distinctive color patch. This is what keeps RED red and BLUE
    blue across camera cuts, where position alone says nothing.
    """
    h, w = frame.shape[:2]
    hips = [px['l_hip'], px['r_hip']]
    knees = [px['l_knee'], px['r_knee']]
    hip_y = min(p[1] for p in hips)
    knee_y = max(p[1] for p in knees)
    xs = [p[0] for p in hips + knees]
    pad_x = max(4, (max(xs) - min(xs)) // 4)
    x0, x1 = max(0, min(xs) - pad_x), min(w, max(xs) + pad_x)
    y0 = max(0, hip_y)
    y1 = min(h, hip_y + max(8, int((knee_y - hip_y) * 0.6)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([patch], [0, 1], None, [16, 8],
                        [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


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
            persons.append({'body3d': body3d, 'px': px, 'center': center,
                            'hist': trunk_hist(frame, px)})
        return persons

    def close(self):
        self.landmarker.close()


class FighterTracks:
    """Assignment of detections to n stable identity slots.

    Detection order from PoseLandmarker is arbitrary per frame; this keeps
    "fighter 0" and "fighter 1" pointing at the same humans over time. Cost
    combines hip distance with trunk-color mismatch, so identities survive
    camera cuts and fighters crossing each other, where position alone
    ties or lies.
    """

    def __init__(self, n=2, jump_frac=JUMP_FRAC):
        self.n = n
        self.jump_frac = jump_frac
        self.slots = [{'center': None, 'seen': -1e9, 'hist': None}
                      for _ in range(n)]

    def _cost(self, slot, person, frame_w):
        cost = float(np.linalg.norm(person['center'] - slot['center'])) \
            / (self.jump_frac * frame_w)
        if slot['hist'] is not None and person.get('hist') is not None:
            correl = cv2.compareHist(slot['hist'], person['hist'],
                                     cv2.HISTCMP_CORREL)
            cost += APPEARANCE_W * (1.0 - max(correl, -1.0))
        return cost

    def assign(self, persons, t, frame_w):
        """Map this frame's detections onto the slots.

        Returns:
            A list of n entries: None (slot empty this frame) or the person
            dict with 'jumped' set when the slot teleported (camera cut) —
            the caller should reset that slot's motion detectors.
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
                pairs.append((self._cost(slot, person, frame_w), i, j))
        pairs.sort(key=lambda p: p[0])

        used_slots, used_persons = set(), set()
        for _, i, j in pairs:
            if i in used_slots or j in used_persons:
                continue
            used_slots.add(i)
            used_persons.add(j)
            person = dict(persons[j])
            dist = float(np.linalg.norm(person['center']
                                        - self.slots[i]['center']))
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
            if person is None:
                continue
            old = self.slots[i]['hist']
            new = person.get('hist')
            if new is not None:
                # remembered colors adapt slowly so one occluded frame
                # can't repaint the slot
                hist = new if old is None \
                    else (1 - HIST_EMA) * old + HIST_EMA * new
            else:
                hist = old
            self.slots[i] = {'center': person['center'], 'seen': t,
                             'hist': hist}
        return out
