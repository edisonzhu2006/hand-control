# hand-control

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.18-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8)

Your webcam as a controller. One tracking library follows your hands, body
and face; four projects are built on top of it.

| project | what you do | run |
|---|---|---|
| [UFC Trainer](#ufc-trainer) | shadowbox, and it calls your strikes, speed and stance live, or analyzes fight footage | `python -m apps.ufc_trainer` |
| [Hole in the Wall](#hole-in-the-wall) | strike the pose on the wall before it reaches you | `python -m apps.hole_in_the_wall` |
| [Robot Arm](#robot-arm) | puppet a simulated robot arm with your own arm and drop blocks in a bin | `python -m apps.robot_arm` |
| [Hand Mouse](#hand-mouse) | move the cursor with your hand, pinch to click | `python -m apps.hand_mouse` |

## Setup

```bash
pip install -r requirements.txt
python -m apps.ufc_trainer          # run any project from the repository root
```

Stay on mediapipe 0.10.18: later versions drop the `mp.solutions` API the
hand tracker uses. Analyzing fight footage also needs `pip install
ultralytics`. Model files download to `data/models/` on first use.

## UFC Trainer

Shadowbox at the camera and the screen calls each strike as it lands: jab,
cross, hook, uppercut, front kick and roundhouse. Each call shows how fast the
hand or foot was moving (m/s) and whether it went to the head, body or legs.
A side panel keeps counts, strikes per minute, combos (ONE-TWO, ONE-TWO-THREE),
your stance and your guard, and tells you to get your hands up when they drop.

Press `p` for an instant replay: your last few seconds re-rendered as a 3D
stick figure from a camera that orbits you, in slow motion.

```bash
python -m apps.ufc_trainer                                    # webcam
python -m apps.ufc_trainer --video fight.mp4                  # footage: tracks both fighters, RED and BLUE
python -m apps.ufc_trainer --video fight.mp4 --out marked.mp4 # no window, writes an annotated video
```

| key | live | replay |
|---|---|---|
| `p` | open replay | back to live |
| `r` | reset stats | |
| `a` `d` / `w` `s` | | orbit / camera height |
| `-` `=` / `1` `2` `3` | | zoom / speed 0.25x, 0.5x, 1x |
| `space` `,` `.` | | pause, skip 1 s back or forward |
| `q` / `ESC` | quit and print a summary | back to live |

How it works: MediaPipe gives a 3D skeleton in meters, so speeds are real and
thresholds hold at any distance from the camera. A strike is a fast reach
away from the body; the elbow angle separates straight punches from hooks and
uppercuts, and directions are measured relative to the fighter's own torso, so
it works facing the camera or side-on. On footage, YOLO finds each fighter,
ByteTrack keeps their identity through clinches, and pose runs on each
fighter's crop; a shorts-color check stops strikes being credited to the wrong
corner.

## Hole in the Wall

A wall with a stick-figure-shaped hole rushes at your avatar, and your body
controls the avatar. Match the pose before the wall arrives or get flattened.
Hearts, streak multipliers, PERFECT bonuses, a daily challenge and a saved
high score.

<p align="center"><img src="docs/pose_reference.png" alt="The twelve wall poses: T-pose, goalpost, arms up, hands on hips, airplane and others" width="60%"></p>

```bash
python -m apps.hole_in_the_wall           # browser version (3D), opens http://localhost:8765
python -m apps.hole_in_the_wall.desktop   # simpler OpenCV window version
```

The browser version keeps the camera, tracking and game logic in Python and
streams the game state to a Three.js / PixiJS page. Keys: `s` skip a wall,
`d` daily challenge, `t` two players, `l` leg poses, `m` mute, `h` change
outfit, `c` save a score card, `ESC` menu.

## Robot Arm

Your arm drives a simulated 3-joint robot arm: your upper arm and forearm
set the first two joints, the claw points where your fingers point, and
pinching closes it. In the main game you grab blocks and carry them to the bin.

```bash
python -m apps.robot_arm              # pick-and-place game (n adds a block)
python -m apps.robot_arm.puppet       # free play, same controls
python -m apps.robot_arm.palm_servo   # steer with your palm instead; the arm's tip chases it
```

The arm model (`handcontrol/arm/`) is a standard Denavit-Hartenberg chain with
forward and inverse kinematics; 3- and 6-joint configs are in
`data/arm_configs/`.

## Hand Mouse

Hold a hand up to the camera and the cursor follows your palm; pinch thumb
and index to click. `q` quits.

```bash
python -m apps.hand_mouse            # control the cursor
python -m apps.hand_mouse.gestures   # see which gesture is recognized: thumbs up/down, OK, peace, fist, open palm
```

On macOS, allow your terminal under Accessibility so it can move the cursor.

## How it fits together

```
webcam ──> handcontrol/            tracking: hands (21 points), body (33 points, 3D),
             hand_detection/       face and fingers, several people at once, YOLO + crop
             pose_detection/       for fight footage; One Euro smoothing
                │
                ├── combat/        strike, stance and guard detection        ──> UFC Trainer
                ├── render/        stick-figure avatar, 3D instant replay    ──> UFC Trainer, Hole in the Wall
                ├── arm/           robot arm kinematics and drawing          ──> Robot Arm
                └── gestures/      gesture recognizer, cursor control        ──> Hand Mouse
                    control/
```

| folder | what |
|---|---|
| [`apps/`](apps/) | the four projects, one folder each |
| [`handcontrol/`](handcontrol/) | the shared tracking and interpretation library |
| [`tests/`](tests/) | strike detection (including real misreads that were fixed), replay, kinematics, gestures |
| [`data/`](data/) | robot arm configs; downloaded models and high scores land here |
| [`docs/`](docs/) | the wall pose chart |

## Tests

```bash
pytest
```
