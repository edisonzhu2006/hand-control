# Hand Control

Turn a webcam into a controller. One tracking stack (MediaPipe hands, pose, and face), several things built on top of it: a gesture-driven mouse, pose-driven games, hand-puppeted robot arms, and a UFC trainer that calls your strikes live or analyzes real fight footage with both fighters tracked.

## Demos

Everything runnable lives in `examples/`:

| Demo | Script |
|---|---|
| UFC Trainer (webcam or fight footage) | `ufc_trainer.py` |
| Hole in the Wall (desktop) | `hole_in_wall_game.py` |
| Hole in the Wall (browser, WebGL) | `hole_in_wall_web/server.py` |
| Pick-and-place with a puppeted arm | `pick_place_game.py` |
| Arm puppet proof of concept | `arm_puppet_poc.py` |
| Virtual 2D arm, hand-servoed | `virtual_arm_poc.py` |
| Hand-as-mouse screen control | `screen_control.py` |
| Gesture recognition | `demo_gestures.py` |
| Raw hand detection and tracking | `detect_hand.py` |
| Hand-to-arm inverse kinematics | `demo_arm_control.py` |

**UFC Trainer**: shadowbox at the camera and the HUD calls JAB, CROSS, HOOK, UPPERCUT, FRONT KICK, and ROUNDHOUSE as they land, with peak limb speed in m/s, target height (head/body/legs), per-strike counts, strikes-per-minute pace, named combos (ONE-TWO, ONE-TWO-THREE), live stance (orthodox/southpaw) and guard reads, and a corner that nags you to get your HANDS UP. Press `p` for a third-person instant replay of your last few seconds. Run it on footage with `--video fight.mp4` (add `--out annotated.mp4` for headless full-speed rendering): both fighters are tracked as RED and BLUE, each with their own stats.

**Hole in the Wall**: your pose puppets a chunky stickman while a wall with a stickman-shaped hole rushes in. Strike the pose so he fits; miss and it flattens him. Hearts, streak multipliers, PERFECT bonuses, persistent high score. The web edition keeps Python for camera, tracking, and game state, and streams to a PixiJS/WebGL renderer in the browser (neon arena, bloom, WebAudio) at `http://localhost:8765`.

**Arm demos**: your own arm drives a simulated robot arm, either angle-for-angle (shoulder/elbow/wrist map onto joints, fingers aim the claw, pinch closes the gripper) or by palm position via resolved-rate Jacobian servoing. The pick-and-place game turns that into a scored task: grab blocks, carry them to the bin, drop them in.

## Quick start

```bash
pip install -r requirements.txt

# Optional, per demo:
pip install ultralytics   # UFC trainer's fight-footage engine (auto-downloads yolo11n.pt)
pip install aiohttp       # Hole in the Wall web edition

python examples/ufc_trainer.py
```

Note for Python 3.12: the pins in `requirements.txt` may fail to install. A verified working set is `mediapipe==0.10.18`, `opencv-python==4.10.0.84`, `numpy==1.26.4`. Do not go past mediapipe 0.10.18 casually; 0.10.35+ drops the legacy `mp.solutions` API that the hand detector uses.

## How it works

### Tracking stack (`src/hand_detection/`, `src/pose_detection/`)

- **`hand_detection/detector.py`**: 21-point hand landmarks for up to 2 hands, with velocity, acceleration, jitter, stability scoring, and a configurable trajectory history.
- **`pose_detection/detector.py`**: 33-landmark body pose. `get_body3d()` returns MediaPipe's world landmarks (meters, origin at the hip midpoint), a genuine 3D skeleton that the combat and replay systems are built on.
- **`pose_detection/holistic.py`** and **`tasks_detector.py`**: face blendshapes (real expression scores) and dedicated finger tracking, used to mirror blinks and all five fingers on the avatar.
- **`pose_detection/multi_pose.py`**: multi-person 3D pose via the Tasks PoseLandmarker, with RED/BLUE fighter identity held by hip proximity and trunk-color histograms.
- **`pose_detection/topdown.py`**: the fight-footage engine. Multi-person pose on a full broadcast frame fails exactly when fighters overlap, so this goes top-down: YOLO11 detects every person, ByteTrack carries IDs through occlusion and crossovers, and MediaPipe pose runs on each fighter's crop (a clean single-person problem) while keeping the 3D world landmarks. Identity is verified every frame against a trunk-color histogram; a slot unbinds after ~0.4 s of wrong colors, preferring to sit empty over mis-attributing strikes.
- **`utils/filters.py`**: One Euro filter for landmark smoothing (adaptive cutoff: kills jitter at rest, tracks tightly in motion).

### Strike and stance detection (`src/combat/`)

Runs on the 3D world landmarks, so punch speeds are physical m/s and thresholds hold at any camera distance:

- **Strikes**: jab, cross, hook, uppercut, front kick, roundhouse. Each event carries peak limb speed, reach, and target height.
- **Classification**: per-limb speed-gated excursions; elbow angle separates straights from arcing punches; directions project onto the fighter's own torso axes, so detection works facing the camera or side-on.
- **Stance and guard**: orthodox/southpaw/squared, lead hand, guard high/half/down, majority-voted over recent frames.
- **Retraction rejection**: a strike's return path gains no reach from the body center and is ignored, so nothing double-counts.

```python
detector = StrikeDetector()
posture = stance_tracker.update(body3d)
for event in detector.update(body3d, t, lead=posture['lead']):
    print(event.type, event.side, event.target, f'{event.speed:.1f} m/s')
```

### Third-person instant replay (`src/render/replay.py`)

Because the world landmarks are a true 3D skeleton, the trainer keeps a rolling recording of your pose and can re-render it from viewpoints the webcam never had: slow motion from a virtual camera orbiting you, strike calls on a scrubbable timeline, `a`/`d`/`w`/`s` to steer. The origin rides on your hips so the replay shows body mechanics in place, and the view is deliberately un-mirrored: it is what you look like from outside, not what your mirror shows.

### Stickman avatar (`src/render/stickman.py`)

A thick-limbed avatar driven 1:1 by your pose, living at a fixed position and scale in the game world. The camera is a controller, not the view. With the Tasks models it also mirrors eye blinks and individual fingers.

### Robotic arm (`src/arm/`)

- **`kinematics.py`**: Denavit-Hartenberg parameterization, forward and inverse kinematics (numerical solver), Jacobian, joint limits. 3-DOF and 6-DOF configs ship in `data/arm_configs/`.
- **`arm_controller.py`**: hand-to-workspace mapping, position and velocity control modes, smooth trajectory generation.
- **`visualizer.py`**: lightweight OpenCV render of a planar arm with a two-jaw gripper.
- **`pose_detection/arm_mapping.py`**: maps a tracked human arm onto planar robot joint angles for the puppet demos.

### Screen control and gestures (`src/control/`, `src/gestures/`)

Point to move the cursor, pinch to click, open palm to drag, swipes to navigate, two-finger pinch to scroll, all through a gesture state machine. The recognizer matches built-in static gestures (thumbs up/down, OK, peace, rock, fist, palm, pointing) plus custom gestures trained from recorded samples, with DTW for temporal sequences.

## Project structure

```
hand-control/
├── src/
│   ├── hand_detection/     # 21-point hand tracking
│   ├── pose_detection/     # body pose: single, holistic, tasks, multi-person, top-down
│   ├── combat/             # strike detection, stance/guard classification
│   ├── render/             # stickman avatar, 3D instant replay
│   ├── gestures/           # static + temporal gesture recognition
│   ├── control/            # hand-as-mouse screen control
│   ├── arm/                # kinematics, arm controller, visualizer
│   └── utils/              # One Euro filter
├── examples/               # all runnable demos (see table above)
├── tests/                  # kinematics, gestures, strikes, replay
├── data/                   # arm configs, gesture data, model cache, high scores
├── config/                 # control_config.json
└── docs/                   # DEVELOPMENT.md, pose reference
```

## Testing

```bash
python tests/test_kinematics.py   # FK/IK, Jacobian, joint limits
python tests/test_gestures.py     # matching, training, temporal
python tests/test_strikes.py      # strike classification, incl. torso-overlap regressions
python tests/test_replay.py       # replay buffer and virtual camera
```

## Configuration

System parameters live in `config/control_config.json` (camera, detection confidence, smoothing, workspace bounds). Strike thresholds are constants at the top of `src/combat/strike_detector.py`.

## Development

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for setup, architecture details, coordinate conventions, and troubleshooting.

## License

MIT
