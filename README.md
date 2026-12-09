# hand-control

![Python](https://img.shields.io/badge/python-3-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-5C3EE8)

Control a mouse cursor and a simulated robot arm with your hands, using only a
webcam. MediaPipe tracks your hand (and, for the arm demos, your whole arm);
the code turns that into cursor moves and clicks, named gestures, or joint
angles for a 2D robot arm with a gripper. It ends in a small pick-and-place
game where you puppet the arm with your own arm and drop blocks into a bin.

## Features

- **Hand tracking.** 21 MediaPipe landmarks per hand, up to two hands, with
  per-hand velocity, acceleration, jitter and a stability score kept over a
  short history.
- **Screen control.** Hand position moves the cursor with smoothing, and a
  thumb-index pinch clicks. The controller also has swipe detection and drag.
- **Gesture recognition.** Static gestures (thumbs up, thumbs down, OK, peace,
  fist, open palm) classified from which fingers are extended and where the
  thumb points. Custom gestures can be trained from recorded samples, and
  multi-frame gestures are matched with dynamic time warping.
- **Arm kinematics.** Denavit-Hartenberg arms loaded from JSON (a 3-DOF planar
  arm and a 6-DOF industrial arm are included), with forward kinematics, a
  numerical inverse-kinematics solver, the Jacobian and joint limits.
- **Arm puppeting.** MediaPipe Pose maps your shoulder, elbow and wrist onto
  the robot's joints, your finger direction aims the claw, and a pinch closes
  the gripper. A One Euro filter smooths the joints.

## Quick start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python examples/pick_place_game.py
```

All examples read webcam 0 and open an OpenCV window; press `q` to quit. On
macOS, allow camera access for your terminal (and accessibility access for
the screen control demo).

## Usage

### Examples

| command | what it does | keys |
|---|---|---|
| `python examples/detect_hand.py` | landmarks, handedness and pinch distance | `q` |
| `python examples/screen_control.py` | hand moves the mouse, pinch clicks | `q` |
| `python examples/demo_gestures.py` | live gesture names with confidence | `q` |
| `python examples/demo_arm_control.py` | hand position drives a 3-DOF arm's end effector | `e` toggle tracking, `r` reset, `q` |
| `python examples/virtual_arm_poc.py` | palm drives a 2D arm by Jacobian servoing, pinch closes the gripper | `r` home pose, `q` |
| `python examples/arm_puppet_poc.py` | your arm puppets the robot arm, fingers aim the claw | `q` |
| `python examples/pick_place_game.py` | puppet the arm to grab blocks and drop them in the bin | `n` extra block, `q` |

For the arm-puppet demos, stand back so the camera sees your shoulder, elbow,
wrist and hand.

### Tests

```bash
python tests/test_kinematics.py   # forward and inverse kinematics, Jacobian, joint limits, config loading
python tests/test_gestures.py     # gesture recognizer, training, temporal matching
```

### Library

```python
import numpy as np
from src.hand_detection.detector import HandDetector
from src.gestures.recognizer import GestureRecognizer
from src.arm.kinematics import Kinematics
from src.arm.arm_controller import ArmController, ControlMode

detector = HandDetector(max_hands=2, confidence=0.6, history_frames=30)
results, h, w, c = detector.detect(frame)
hands = detector.get_hand_landmarks(results, h, w)
pinch = detector.get_pinch_distance(hands[0])

recognizer = GestureRecognizer()
for match in recognizer.recognize(hands[0], top_k=3):
    print(match.gesture_name, match.confidence)

kin = Kinematics.from_config('data/arm_configs/3dof_arm.json')
pose = kin.forward_kinematics(np.array([0, 0.5, -0.5]))
target = np.eye(4)
target[:3, 3] = [300, 100, 0]
joints, ok = kin.inverse_kinematics(target)

arm = ArmController(kin, control_mode=ControlMode.POSITION)
arm.enable_hand_tracking(hand_origin=np.array([0, 0, 500]))
arm.set_hand_target_position(hands[0], w, h)
arm.step_simulation(dt=0.01)
```

Lengths in the arm configs are in millimetres and angles in radians. Hand
landmarks come in normalized (0 to 1) and pixel coordinates; landmark 0 is the
wrist, 4 the thumb tip and 8 the index tip.

## Layout

| path | what |
|---|---|
| [`src/hand_detection/`](src/hand_detection/) | `HandDetector`: MediaPipe Hands plus motion tracking |
| [`src/pose_detection/`](src/pose_detection/) | `PoseDetector` and the arm-to-joint-angle mapping |
| [`src/gestures/`](src/gestures/) | `GestureRecognizer`: static rules, trained templates, DTW |
| [`src/control/`](src/control/) | `ScreenController`: cursor, click, drag, swipe |
| [`src/arm/`](src/arm/) | DH kinematics, `ArmController`, 2D arm renderer |
| [`src/utils/`](src/utils/) | One Euro filter |
| [`data/arm_configs/`](data/arm_configs/) | 3-DOF planar and 6-DOF industrial arm definitions |
| [`config/`](config/) | reference settings for camera, tracking and control |
| [`examples/`](examples/) | the runnable demos above |
| [`tests/`](tests/) | kinematics and gesture tests |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | setup, coordinate systems and troubleshooting |
