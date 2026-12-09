# hand-control

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.18-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8)
![YOLO](https://img.shields.io/badge/YOLO11-ByteTrack-111111)
![tests](https://img.shields.io/badge/tests-39%20passing-brightgreen)

Your webcam as a controller. One tracking library follows your hands, body
and face in real time; four projects are built on top of it.

<table>
<tr>
<td width="50%"><img src="docs/ufc_replay.png" alt="UFC Trainer instant replay: a 3D stick figure throwing a cross, labeled JAB 3.7 m/s and CROSS 3.9 m/s"></td>
<td width="50%"><img src="docs/hole_in_the_wall.png" alt="Hole in the Wall: a red stick figure in front of an approaching brick wall, right arm glowing green where it matches the pose"></td>
</tr>
<tr>
<td><b>UFC Trainer.</b> Calls your strikes and their speed live, then replays them in 3D from any angle.</td>
<td><b>Hole in the Wall.</b> Match the pose cut into the wall before it reaches you.</td>
</tr>
</table>

| project | what you do | run |
|---|---|---|
| [UFC Trainer](#ufc-trainer) | shadowbox and get your strikes, speed and stance called live, or analyze fight footage with both fighters tracked | `python -m apps.ufc_trainer` |
| [Hole in the Wall](#hole-in-the-wall) | strike the pose on the wall before it reaches you, solo or with a friend | `python -m apps.hole_in_the_wall` |
| [Robot Arm](#robot-arm) | puppet a simulated robot arm with your own arm and drop blocks in a bin | `python -m apps.robot_arm` |
| [Hand Mouse](#hand-mouse) | move the cursor with your hand, pinch to click | `python -m apps.hand_mouse` |

Contents: [Setup](#setup) · [UFC Trainer](#ufc-trainer) · [Hole in the Wall](#hole-in-the-wall) · [Robot Arm](#robot-arm) · [Hand Mouse](#hand-mouse) · [How it fits together](#how-it-fits-together) · [Design notes](#design-notes) · [Tests](#tests) · [Troubleshooting](#troubleshooting)

---

## Setup

```bash
git clone https://github.com/edisonzhu2006/hand-control.git
cd hand-control
pip install -r requirements.txt
python -m apps.ufc_trainer          # run any project from the repository root
```

- Python 3.10 or newer and a webcam.
- Stay on mediapipe 0.10.18: later versions drop the `mp.solutions` API the
  hand tracker uses.
- Model files (pose, face and finger landmarkers, YOLO11n) download to
  `data/models/` the first time something needs them.
- Analyzing fight footage also needs `pip install ultralytics`.

---

## UFC Trainer

Shadowbox at the camera and the screen calls each strike as it lands, with
how fast the hand or foot was moving and where it went. A side panel keeps
the session going: counts per strike, strikes per minute, named combos, your
stance and your guard. Drop your hands for too long and it tells you to get
them up.

**What it detects**

| strike | how it is told apart |
|---|---|
| jab | lead hand, moves mostly forward, elbow straightens past 140° |
| cross | rear hand, same as the jab |
| hook | travels sideways with the elbow bent |
| uppercut | climbs at least 15 cm with the elbow bent |
| front kick | ankle rises at least 30 cm and travels forward |
| roundhouse | ankle rises and travels sideways |

Each call carries the peak speed in m/s, the side (left or right) and the
target height (head, body or legs). Combos such as ONE-TWO and ONE-TWO-THREE
are named when the strikes come close enough together. Stance is orthodox,
southpaw or squared, and the guard reads high, half or down; both are voted
over the last 9 frames so they don't flicker.

**Instant replay.** Press `p` and your last 12 seconds play back as a 3D stick
figure, in slow motion, from a camera that orbits you. Strike calls appear at
the moment they happened, with a tick for each one on the timeline. The
replay is not mirrored: it shows what you look like from outside, like fight
footage of yourself.

**Fight footage.** Give it a video and it tracks two fighters as RED and
BLUE, each with their own stats, and prints a summary per fighter at the end.

```bash
python -m apps.ufc_trainer                                       # webcam
python -m apps.ufc_trainer --video fight.mp4                     # footage, in a window
python -m apps.ufc_trainer --video fight.mp4 --out marked.mp4    # no window, writes an annotated video
python -m apps.ufc_trainer --video fight.mp4 --start 95 --max-secs 30
```

| option | meaning |
|---|---|
| `--video PATH` | analyze a video file instead of the webcam |
| `--out PATH` | write the annotated video and skip the window (video only) |
| `--start S`, `--max-secs S` | start S seconds in, stop after S seconds |
| `--fighters N` | people to track, 1 to 4 (default 1 live, 2 on video) |
| `--model lite\|full\|heavy` | pose model size (default `full`) |
| `--engine topdown\|mediapipe` | YOLO + per-fighter pose (default on video) or one multi-person pose pass (default live) |
| `--camera N` | webcam index |

**Keys**

| key | live | replay |
|---|---|---|
| `p` | open replay | back to live |
| `r` | reset stats | |
| `a` `d` | | orbit the camera |
| `w` `s` | | camera height |
| `-` `=` | | zoom |
| `1` `2` `3` | | speed 0.25x, 0.5x, 1x |
| `space` | | pause |
| `,` `.` | | skip 1 s back or forward |
| `o` | | back to auto-orbit |
| `q` / `ESC` | quit and print a summary | back to live |

---

## Hole in the Wall

A wall with a stick-figure-shaped hole rushes at your avatar, and your body
is the controller. Get your arms into the pose before the wall arrives and
he flies through; miss and the wall flattens him in a burst of bricks.

```bash
python -m apps.hole_in_the_wall           # browser version (3D), opens http://localhost:8765
python -m apps.hole_in_the_wall.desktop   # simpler OpenCV window version
```

**How a pose is judged.** Each arm is two segments (upper arm and forearm).
A segment counts as matched within 30° of the target angle and glows green;
past that its score fades to zero over another 50°. The wall checks your best
match over its final half second, so a pose you hit just before impact still
counts.

| | |
|---|---|
| pass | 70% match |
| PERFECT | 90% match, +50 points |
| points per wall | 100 × streak multiplier (up to 5x) |
| hold bonus (browser) | up to +60 for holding the pose |
| lives | 3 hearts |
| time per wall | 6 s, 0.2 s less after every pass, down to 3.5 s |

**Poses.** The first walls come from an easier set of six; after that, all
twelve below. The browser version adds 15 more: leans, squats, lunges and
kicks (only offered once your legs are in view), and poses that need your
face or fingers: T-POSE + SMILE, ARMS UP + WOW, PEACE SIGNS, FISTS UP, HIGH
FIVES, POINT + SMILE.

<p align="center"><img src="docs/pose_reference.png" alt="The twelve base wall poses: T-pose, goalpost, arms up, left up right out, right up left out, arms down, left hand up, right hand up, hands up, muscle flex, hands on hips, airplane" width="70%"></p>

**Browser version.** Python keeps the camera, tracking and game logic, and
streams the game state over a websocket to a page drawn with Three.js and
PixiJS. On top of the desktop game it has:

- a 3D avatar that mirrors your blinks, smile, open mouth and fingers
- endless mode and a daily challenge (the same walls for everyone that day)
- two players taking turns, each with their own hearts and score
- tighter walls that need an 85% match, and holes that slide side to side
- music, a slow-motion beat on impact, outfits, and a score card you can save

| key | does |
|---|---|
| `s` | skip a wall |
| `d` | daily challenge |
| `t` | two players |
| `l` | leg poses on or off |
| `m` | mute |
| `h` | next outfit |
| `c` | save a score card (after a game) |
| `ESC` | menu |

The desktop version uses `s` to skip, `space` to play again and `q` to quit.

---

## Robot Arm

<p align="center"><img src="docs/robot_arm.png" alt="Simulated 3-joint robot arm with a closed claw above three colored blocks and a bin, score 4" width="45%"></p>

Your arm drives a simulated 3-joint robot arm. Your upper arm and forearm set
the first two joints, the claw points where your fingers point, and pinching
thumb and index closes it. In the main game you grab blocks and carry them
to the bin; each block in the bin is a point and a new one appears.

```bash
python -m apps.robot_arm              # pick-and-place game
python -m apps.robot_arm.puppet       # free play, same controls
python -m apps.robot_arm.palm_servo   # steer with your palm instead
```

| mode | how your body maps to the arm |
|---|---|
| pick-and-place, puppet | angle for angle: body pose gives upper-arm, forearm and finger directions; hand tracking gives the pinch |
| palm servo | your palm is a target; each frame the arm's Jacobian turns the gap into joint speeds, so the tip chases your hand |

Keys: `n` adds a block (pick-and-place), `r` resets the arm (palm servo), `q`
quits. The arm model in `handcontrol/arm/` is a Denavit-Hartenberg chain with
forward kinematics, a numerical inverse-kinematics solver, the Jacobian and
joint limits; 3- and 6-joint arms are defined in `data/arm_configs/`.

---

## Hand Mouse

Hold a hand up to the camera and the cursor follows your palm; pinch thumb and
index to click. `q` quits.

```bash
python -m apps.hand_mouse            # control the cursor
python -m apps.hand_mouse.gestures   # live gesture readout
```

The gesture readout recognizes thumbs up, thumbs down, OK, peace, fist and
open palm from finger geometry. The recognizer can also learn your own
gestures from recorded samples, matching moving ones like swipes with dynamic
time warping.

---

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

| tracker | file | gives | used by |
|---|---|---|---|
| hands | `hand_detection/detector.py` | 21 points per hand, up to 2 hands, pinch distance | Robot Arm, Hand Mouse |
| body | `pose_detection/detector.py` | 33 points on screen plus a 3D skeleton in meters | Hole in the Wall, Robot Arm |
| face and fingers | `pose_detection/tasks_detector.py` | expression scores (blink, smile, mouth open) and finger joints | Hole in the Wall (browser) |
| several people | `pose_detection/multi_pose.py` | up to 4 skeletons, identity kept by position and shorts color | UFC Trainer (live) |
| fight footage | `pose_detection/topdown.py` | YOLO11 boxes, ByteTrack IDs, pose run on each fighter's crop | UFC Trainer (video) |

| folder | what |
|---|---|
| [`apps/`](apps/) | the four projects, one folder each |
| [`handcontrol/`](handcontrol/) | the shared tracking and interpretation library |
| [`tests/`](tests/) | strike detection, replay, kinematics, gestures |
| [`data/`](data/) | robot arm configs; downloaded models and high scores land here |
| [`docs/`](docs/) | images for this README |

---

## Design notes

**Strikes are measured in meters, not pixels.** MediaPipe estimates a 3D
skeleton in meters with the hips at the origin. Working there means speeds
come out in real m/s whether you stand 1 m or 3 m from the camera, so one set
of thresholds works for everyone. Directions are measured against your own
torso, so a jab is "forward" whether you face the camera or stand side-on.

**Ignoring the way back.** Pulling a punch back is as fast as throwing it. A
strike only counts if the hand gains at least 5 cm of reach away from the
body, which rules out the return trip, and each limb rests 0.3 s after a call.
Jumps faster than 12 m/s are treated as tracking glitches.

**Smoothing tuned per app.** All four use the One Euro filter, which smooths
hard when you are still and barely at all when you move fast. The game tunes
it for a steady avatar; the trainer tunes it loose, because a jab lasts only
150 to 250 ms and heavy smoothing would erase it.

**Two fighters who overlap.** Running multi-person pose on a whole broadcast
frame fails exactly when fighters clinch. For footage the trainer goes
top-down instead: YOLO finds each person, ByteTrack keeps their IDs through
crossovers, and pose runs on each fighter's own crop. MMA fighters are
shirtless, so skin color can't tell them apart; their shorts can. Each
fighter's shorts color is checked every frame, and a slot that stops matching
for about 0.4 s is dropped rather than credit strikes to the wrong corner.

**Mirror or not.** Live views are mirrored so moving your right hand moves
the right side of the screen. The strike detector still uses your real left
and right (a jab is your lead hand whichever way the image is flipped), and
the replay is drawn unmirrored.

---

## Tests

```bash
pytest
```

39 tests. The strike tests feed scripted 3D motions (jab, cross, hook,
uppercut, both kicks, side-on versions, lost joints) through the real
detector, including regressions for real misreads: a jab thrown straight at
the camera crosses in front of the torso, the depth and elbow readings glitch,
and it used to come out as an uppercut. The others
cover the replay buffer and camera, arm kinematics and the gesture
recognizer.

## Troubleshooting

- **No camera on macOS:** allow your terminal in System Settings → Privacy & Security → Camera.
- **Hand Mouse can't move the cursor:** allow your terminal under Accessibility in the same place.
- **`module 'mediapipe' has no attribute 'solutions'`:** install mediapipe 0.10.18.
- **`No module named 'apps'`:** run from the repository root with `python -m`.
- **Wrong webcam:** pass `--camera 1` to the UFC Trainer.
