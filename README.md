# CubeAlong

CubeAlong aims to help a beginner solve an ordinary 3×3 cube with a phone or webcam. The goal is a free tool with a 3D view aligned to the player, a guided solve mode and a learning mode that gradually reduces hints.

This first experiment replays video offline. It includes a synthetic cube, four camera placements, a simple tracker for calibrated shots and a way to measure missed turns and false advances. Live capture, automatic cube location and lessons are still ahead.

## Run the experiment

Use Python 3.11+ and FFmpeg 8 with the FFV1 codec. Tested on Fedora 44 with Python 3.14 and FFmpeg 8.1. No Python packages, GPU, webcam or network connection are required. From the repository root, run

```bash
python3 -m cubealong demo
python3 -m unittest discover -s tests -v
```

Each demo creates a new directory under `local-data/`. It prints the path to a JSON manifest on stderr. Add `--json` for a report with individual events, missed labels and unmatched predictions. To keep a report, run

```bash
mkdir -p local-data
python3 -m cubealong demo --json > local-data/report.json
```

Use the printed manifest path in place of `local-data/demo-EXAMPLE/sessions.json` below.

```bash
python3 -m cubealong replay local-data/demo-EXAMPLE/sessions.json
python3 -m cubealong inspect local-data/demo-EXAMPLE/front.mkv
```

The optional `bash scripts/check-setup.sh` checks Git, Node.js and FFmpeg on the development machine and reports browser and camera availability. It never opens a camera. It skips the Node.js test if Node.js is unavailable.

## What the demo measures

Each six-second clip starts solved. The player turns the right face clockwise, then turns it back despite a second clockwise prompt. They rotate the whole cube and return it to the original grip. Finally they turn the back face while the camera is covered. The camera sits across from the player, so the player's back face points toward the camera.

| Synthetic camera position | Matched turns | Missed | Extra | Pauses | Recoveries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Directly across | 2/3 | 1 | 0 | 1 | 0 |
| Elevated 28° | 3/3 | 0 | 0 | 1 | 1 |
| Elevated, 30° left | 3/3 | 0 | 0 | 1 | 1 |
| Elevated, 30° right | 3/3 | 0 | 0 | 1 | 1 |

With only one uniform blue face visible, the hidden turn and no turn look identical. The tracker leaves the state uncertain. The elevated views expose the adjacent strip of stickers that changed. These results test the replay and uncertainty logic. The renderer and tracker share geometry and colors. Real hands, glare, camera perspective and motion blur could change the outcome substantially.

## Use local footage

For any trusted local video, `python3 -m cubealong inspect recordings/clip.mp4` decodes the first video stream and reports the frame count, last timestamp and largest gap in milliseconds. FFmpeg applies display rotation and scales the picture to fit a padded 320×240 RGB frame. Replay preserves presentation timing, with the first frame at zero. No audio is processed.

To evaluate a calibrated clip, put the video and a manifest like this in `recordings/`. Run `python3 -m cubealong replay recordings/sessions.json --json`.

```json
[
  {
    "video": "clip.mp4",
    "angle": "front",
    "calibration": {"yaw": 0, "elevation": 0, "pitch": 43, "x": 160, "y": 120, "mirrored": false},
    "turns": [
      {"ms": 1400, "move": "R", "prompt": "R"},
      {"ms": 2400, "move": "R'", "prompt": "R"}
    ]
  }
]
```

- Paths are relative to the manifest. Use one entry per recording. Reports group entries by angle.
- Start solved with white up, green facing the player and red on their right. Hold steady for at least 200 ms. The baseline assumes a fixed camera, cube center and scale. Yaw is in degrees from directly across, positive toward the player's right. Elevation is positive above the cube. Pitch is one sticker spacing in pixels before foreshortening. Center coordinates refer to the padded, unmirrored image. Set mirrored only if the stored pixels are flipped.
- Record the actual completion time and player-relative move for each observed outer turn. Use R, L, U, D, F or B with an optional prime or 2. A half turn counts as one event. Include idle time and use an empty list for verified no-turn clips. Keep regrips out of the turn list. A prompt is optional and never reaches the tracker.
- Each predicted turn can match one identical move in order, from completion through 500 ms later. Unmatched predictions and labels count as extra and missed. The JSON report includes precision, recall and median confirmation delay in video time. Undefined rates are null. Pauses and recoveries are tracker events, scored separately from turns.
- The baseline samples sticker centers against a fixed palette and compares stable observations with the current cube, 18 possible outer turns and three whole-cube rotations around the vertical axis. It assumes at most one transition between stable observations. More complex motion may lead to a missed or incorrect decision. A 200 ms stability interval explains the demo's 200 ms delay. This is not a wall-clock latency measurement.

Keep footage and labels in `recordings/` and reports in `local-data/`. Both are ignored by Git. Avoid including personal paths in shared reports. The next experiment is to compare matched recordings across angles before testing live capture.
