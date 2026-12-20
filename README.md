# CubeAlong

CubeAlong aims to help a beginner solve an ordinary 3×3 cube with a phone or webcam. The goal is a free tool with a 3D view aligned to the player, a guided solve mode and a learning mode that gradually reduces hints.

Two offline experiments are available. The video review finds colored regions in real phone footage. The synthetic replay checks turn recognition in controlled views. Live camera use and lessons are still ahead.

## Perspective grids and pose

An optional detector finds four corners per visible face. Each quadrilateral is rectified into nine cells. The color reader votes over the middle of each cell and leaves uncertain cells blank. Faces that share an edge can be fitted jointly to a perspective camera. The inferred distance is in sticker widths, using an approximate focal length of 0.8 times the longer image dimension. A single face can leave several physical grips plausible.

The following setup uses the existing sample download and a separately downloaded, unmodified [Cubed camera-tracker-v1 face-pose model](https://huggingface.co/cubed-core/camera-tracker-v1) (AGPL-3.0-only). The model is specific to the dataset author's setup. Its weights stay outside this repository. The sensor log is unnecessary for these checks.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-tracking.txt
bash scripts/fetch-samples.sh
bash scripts/fetch-corners.sh
PYTHONPATH=. .venv/bin/python tests/check_grids.py
```

On six previously annotated frames the fitted cells correctly labeled 26/30 sticker points and left four unreadable. Five of six hand points landed outside any readable cell. A cell's majority color can cover an occluding fingertip. This small regression check uses the same recording family as the detector and does not measure generalization.

## Watch the real-video experiment

The optional vision tools locate clusters of cube colors without a preset box. The review MP4 shows the original recording, a map of visible colors and an independent reconstruction from the smart cube's Bluetooth log. The right panel keeps white up and green toward the viewer. It does not estimate the player's grip or infer moves from pixels.

Use Python 3.14 and FFmpeg with libx264 for the following tested setup. The sample script downloads about 121 MB to `local-data/` and verifies the files against pinned checksums. It reuses existing matching files.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-vision.txt
bash scripts/fetch-samples.sh
clip=local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a
.venv/bin/python -m cubealong.review "$clip/video.mp4" local-data/review.mp4 \
    --cubed-reference "$clip/clip_ble_ground_truth.json"
haruna local-data/review.mp4
```

A new MP4 name is required for each export. A JSON file beside it stores frame numbers, bounding boxes and pixel counts. To process your own constant-frame-rate video without sensor labels, run `.venv/bin/python -m cubealong.review recordings/clip.mp4 local-data/my-review.mp4`. This exporter samples frames at regular intervals using the nominal rate and omits audio. The separate replay experiment below preserves variable timestamps.

### How to read the results

- Corner brackets mark a candidate region. Saturated colors anchor it. White is accepted only near that region. Dark gaps in the map are unclassified pixels. The percentages describe the area of classified pixels, not counts of stickers.
- The sample recording produced a candidate in **1,444 of 1,451** sampled frames. Detection frequency alone cannot tell us whether the region was correct.
- The reference uses the recorded scramble and 91 quarter turns. The log's frame estimates mark onset. The animation interpolates between states for readability. The exporter checks that the recording matches the log and that the sequence ends solved.
- On a separate recording, six manually marked frames gave **0.905 mean intersection over union** for the candidate boxes. Of 30 marked sticker pixels, 28 had the expected color. All six marked hand pixels were unclassified. A thin green patch was missed and orange was classified as red. These small checks involve one person and cube. Similar colors in the background, narrow faces and changing light can fool the detector.

Run the automated suite and the optional real-video spot check from the repository root.

```bash
.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=. .venv/bin/python tests/check_recording.py
```

The [Cubed Data V1 recordings and logs](https://huggingface.co/datasets/cubed-core/cubed-data-v1) are © 2026 [Manas](https://github.com/KingBobJoeIV). The resized, annotated sample review and manual sample annotations are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Raw footage and generated outputs stay out of Git.

## Run the synthetic experiment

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

Keep footage and labels in `recordings/` and reports in `local-data/`. Both are ignored by Git. Avoid including personal paths in shared reports. The next step is to fit sticker grids to the observed colors and test how they hold up through turns and regrips.
