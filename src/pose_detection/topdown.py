"""
Top-down two-fighter pose tracking: YOLO person tracking + pose on crops.

Running a multi-person pose model on a full broadcast frame fails exactly
when it matters — fighters overlap, landmarks smear between bodies, and
identity is guesswork. The standard sports-analytics answer is top-down:

1. YOLO detects every person and ByteTrack carries per-person IDs through
   occlusion and crossovers (this is what it's built for).
2. Each fighter's box is cropped (a clean, centered, effectively
   higher-resolution single-person image) and MediaPipe PoseLandmarker runs
   per fighter, keeping the 3D world landmarks (meters, hip-centered) the
   whole combat pipeline is built on.

Slot identity (RED/BLUE) rides on the YOLO track ID; when an ID dies (hard
camera cut) the slot is re-adopted by trunk color + position, flagged
'jumped' so downstream motion detectors reset.
"""

import os
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .detector import PoseDetector
from .multi_pose import _model_path, trunk_hist, APPEARANCE_W, HIST_EMA

MODEL_DIR = '/Users/edison.zhu/hand-control/data/models'
YOLO_URL = ('https://github.com/ultralytics/assets/releases/latest/download/'
            'yolo11n.pt')

CROP_MARGIN = 0.18       # padding around the YOLO box before pose runs
MIN_BOX_PX = 40          # ignore person boxes smaller than this
MAX_CANDIDATES = 4       # consider at most this many people per frame
STALE_SECS = 1.5         # slot forgets its position after this long unseen
JUMP_FRAC = 0.22         # center jump > this fraction of frame width = cut
MIN_ADOPT_CORREL = 0.4   # a slot would rather sit empty than adopt a person
                         # whose trunk colors don't match its fighter: same
                         # fighter re-measures ~0.6+, and the other fighter
                         # must stay below this even when both trunks share
                         # accent colors (precision over recall — an empty
                         # slot is better than mis-attributed strikes)
MIN_REL_AREA = 0.12      # ignore people smaller than this fraction of the
                         # biggest person in frame (crowd, cageside staff)
MISMATCH_FRAMES = 12     # ~0.4 s of wrong colors = ByteTrack swapped IDs in
                         # an overlap; unbind and let adoption fix it


def _yolo_path():
    path = os.path.join(MODEL_DIR, 'yolo11n.pt')
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print('Downloading yolo11n.pt...')
        urllib.request.urlretrieve(YOLO_URL, path)
    return path


def _box_hist(frame, box):
    """Trunk-region color proxy from a bare person box (no keypoints yet):
    the hip-to-thigh band of a standing person sits at ~45-70%% box height."""
    x0, y0, x1, y1 = (int(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    px0 = max(0, x0 + bw // 5)
    px1 = min(frame.shape[1], x1 - bw // 5)
    py0 = max(0, y0 + int(bh * 0.45))
    py1 = min(frame.shape[0], y0 + int(bh * 0.70))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None
    patch = cv2.cvtColor(frame[py0:py1, px0:px1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([patch], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


class TopDownDetector:
    """YOLO person tracking + per-fighter MediaPipe pose on crops.

    track_fighters() returns one entry per identity slot (RED, BLUE, ...):
    the same person dict MultiPoseDetector produces ('body3d', 'px',
    'center', plus 'jumped'), or None when that fighter isn't visible.
    """

    def __init__(self, num_slots=2, model='full', confidence=0.5):
        from ultralytics import YOLO      # heavy import, keep it local
        import torch
        self.yolo = YOLO(_yolo_path())
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.n = num_slots
        self.landmarkers = []
        for _ in range(num_slots):
            self.landmarkers.append(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(
                        model_asset_path=_model_path(model)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=confidence,
                    min_pose_presence_confidence=confidence,
                    min_tracking_confidence=confidence,
                )))
        self._last_ms = [-1] * num_slots
        self.slots = [{'yolo_id': None, 'center': None, 'hist': None,
                       'seen': -1e9, 'mismatch': 0}
                      for _ in range(num_slots)]

    # ------------------------------------------------------------ tracking

    def _candidates(self, frame):
        """People in the frame: (yolo_id, box, center, hist), biggest first."""
        res = self.yolo.track(frame, persist=True, classes=[0], conf=0.35,
                              device=self.device, verbose=False)[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        for box, tid in zip(res.boxes.xyxy.cpu().numpy(),
                            res.boxes.id.cpu().numpy().astype(int)):
            x0, y0, x1, y1 = box
            if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
                continue
            center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            out.append({'id': int(tid), 'box': box, 'center': center,
                        'area': float((x1 - x0) * (y1 - y0)),
                        'hist': _box_hist(frame, box)})
        out.sort(key=lambda c: -c['area'])
        out = [c for c in out if c['area'] >= MIN_REL_AREA * out[0]['area']]
        return out[:MAX_CANDIDATES]

    def _adoption_cost(self, slot, cand, frame_w):
        cost = 0.0
        if slot['center'] is not None:
            cost += float(np.linalg.norm(cand['center'] - slot['center'])) \
                / (JUMP_FRAC * frame_w)
        if slot['hist'] is not None and cand['hist'] is not None:
            correl = cv2.compareHist(slot['hist'], cand['hist'],
                                     cv2.HISTCMP_CORREL)
            cost += APPEARANCE_W * (1.0 - max(correl, -1.0))
        return cost

    def _resolve_slots(self, cands, t, frame_w):
        """Map candidates onto identity slots. Returns per-slot
        (candidate or None, jumped) pairs."""
        for slot in self.slots:
            if t - slot['seen'] > STALE_SECS:
                slot['center'] = None
                slot['yolo_id'] = None

        by_id = {c['id']: c for c in cands}
        chosen = [None] * self.n
        jumped = [False] * self.n
        claimed = set()

        # continuity first: a slot keeps its living YOLO track
        for i, slot in enumerate(self.slots):
            cand = by_id.get(slot['yolo_id'])
            if cand is not None and cand['id'] not in claimed:
                chosen[i] = cand
                claimed.add(cand['id'])

        # dead tracks (usually a camera cut): re-adopt by color + position
        pairs = []
        for i, slot in enumerate(self.slots):
            if chosen[i] is not None:
                continue
            for cand in cands:
                if cand['id'] in claimed:
                    continue
                if (slot['hist'] is not None and cand['hist'] is not None
                        and cv2.compareHist(slot['hist'], cand['hist'],
                                            cv2.HISTCMP_CORREL)
                        < MIN_ADOPT_CORREL):
                    continue      # wrong fighter: leave the slot empty
                pairs.append((self._adoption_cost(slot, cand, frame_w),
                              i, cand['id']))
        pairs.sort(key=lambda p: p[0])
        for _, i, cid in pairs:
            if chosen[i] is not None or cid in claimed:
                continue
            chosen[i] = by_id[cid]
            claimed.add(cid)
            jumped[i] = True                # new acquisition: start clean

        return chosen, jumped

    # ----------------------------------------------------------------- pose

    def _pose_on_crop(self, frame, box, slot_i, t):
        """Run this slot's landmarker on the fighter's padded crop."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = box
        mx, my = (x1 - x0) * CROP_MARGIN, (y1 - y0) * CROP_MARGIN
        x0 = int(max(0, x0 - mx))
        y0 = int(max(0, y0 - my))
        x1 = int(min(w, x1 + mx))
        y1 = int(min(h, y1 + my))
        if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
            return None
        crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
        ts = max(int(t * 1000), self._last_ms[slot_i] + 1)
        self._last_ms[slot_i] = ts
        res = self.landmarkers[slot_i].detect_for_video(mp_img, ts)
        if not res.pose_landmarks:
            return None

        norm, world = res.pose_landmarks[0], res.pose_world_landmarks[0]
        cw, ch = x1 - x0, y1 - y0
        body3d, px = {}, {}
        for name, idx in PoseDetector.BODY.items():
            wlm, nlm = world[idx], norm[idx]
            body3d[name] = np.array([wlm.x, wlm.y, wlm.z], dtype=float)
            body3d[name + '_vis'] = float(max(nlm.visibility or 0.0,
                                              nlm.presence or 0.0))
            px[name] = (int(x0 + nlm.x * cw), int(y0 + nlm.y * ch))
        if all(body3d[n + '_vis'] < 0.01 for n in PoseDetector.BODY):
            for name in PoseDetector.BODY:
                body3d[name + '_vis'] = 1.0
        center = (np.array(px['l_hip'], float)
                  + np.array(px['r_hip'], float)) / 2
        return {'body3d': body3d, 'px': px, 'center': center}

    # ------------------------------------------------------------------ api

    def track_fighters(self, frame, t):
        """One entry per slot: person dict with 'jumped', or None."""
        cands = self._candidates(frame)
        chosen, jumped = self._resolve_slots(cands, t, frame.shape[1])

        out = [None] * self.n
        for i, cand in enumerate(chosen):
            if cand is None:
                continue
            person = self._pose_on_crop(frame, cand['box'], i, t)
            slot = self.slots[i]
            slot['yolo_id'] = cand['id']
            if person is None:
                continue
            person['jumped'] = jumped[i]
            out[i] = person

            hist = trunk_hist(frame, person['px'])
            if hist is None:
                hist = cand['hist']
            correl = None if slot['hist'] is None or hist is None else \
                cv2.compareHist(slot['hist'], hist, cv2.HISTCMP_CORREL)
            if correl is None or correl >= MIN_ADOPT_CORREL:
                # colors agree: safe to keep learning this fighter's look
                slot['mismatch'] = 0
                if hist is not None:
                    slot['hist'] = hist if slot['hist'] is None \
                        else (1 - HIST_EMA) * slot['hist'] + HIST_EMA * hist
            else:
                # wrong colors: ByteTrack likely swapped IDs in an overlap.
                # Never learn the thief's colors; unbind after a grace
                # window so the adoption pass can re-find our fighter.
                slot['mismatch'] += 1
                if slot['mismatch'] >= MISMATCH_FRAMES:
                    slot['yolo_id'] = None
                    slot['center'] = None
                    slot['mismatch'] = 0
                    out[i] = None
                    continue
            slot['center'] = person['center']
            slot['seen'] = t
        return out

    def close(self):
        for lm in self.landmarkers:
            lm.close()
