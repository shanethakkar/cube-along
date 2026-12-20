# CubeAlong

CubeAlong aims to help a beginner solve an ordinary 3×3 cube with a phone or webcam. The goal is a free tool with a 3D view aligned to the player, a guided solve mode and a learning mode that gradually reduces hints.

Start with the camera-only reconstruction below. Separate tools let you inspect raw color detection against a sensor reference or replay synthetic turns from controlled angles. Live camera use and lessons are still ahead.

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

## Reconstruct a solve from a recording

Use the setup above, Python 3.14 and FFmpeg with libx264. The experiment needs the starting scramble and assumes a standard sticker color scheme. It estimates the cube's orientation relative to the **camera**. Player-view calibration and automatic starting scans are future work.

From the repository root, run the following with a fresh output directory. The first step can take several minutes on a CPU. The other steps reuse its measurements.

```bash
clip=local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a
run=$(mktemp -d local-data/replay.XXXXXXXX)
.venv/bin/python -m cubealong.batch grids "$clip/video.mp4" "$run/faces.jsonl"
.venv/bin/python -m cubealong.batch track "$run/faces.jsonl" "$run/result.json" --start-file "$clip/scramble.json"
.venv/bin/python -m cubealong.batch movie "$clip/video.mp4" "$run/faces.jsonl" "$run/result.json" "$run/camera.mp4"
.venv/bin/python -m cubealong.batch score "$run/result.json" "$clip/clip_ble_ground_truth.json"
haruna "$run/camera.mp4"
```

For an ordinary cube, supply your own constant-rate recording and replace the start file option with a known sequence such as `--scramble "R U R'"` or `--scramble ""` for a solved start. The default takes every fourth frame of 120 fps footage. Add `--stride 1` to the grids command for 30 fps. Use `--mirrored` only when the stored pixels are flipped. Skip scoring without an independent log.

### What the three panels show

1. The original recording with any requested mirror correction.
2. Perspective grids on detected faces. Filled dots represent measured colors. Hollow dots indicate cells without a clear majority.
3. The best reconstruction after processing the entire recording, rendered from the estimated camera orientation. The motion is approximate. Layer turns are shown at discrete transition times.

The grip tracker considers 24 proper rotations, weighs center colors and continuity, and checks compatibility with the previous state or one turn. A gap over 250 ms requires a unique registration. Missing or inconsistent geometry can temporarily stop pose updates. The JSON timeline distinguishes a lost pose, limited evidence and a consistent observation. Consistency only describes visible evidence. It cannot establish hidden sticker colors by itself.

A bounded search keeps up to 500 distinct configurations. It tries no change and the 18 outer turns for each hypothesis and scores them against visible cells. No sensor motion, target solution or solved endpoint enters the search. The starting scramble is known. The best history can change when additional stickers become visible. Timeline entries with `leader` preserve those provisional choices. The final replay uses the revised path, so this is an offline reconstruction experiment.

### Recorded checks

The frame-indexed recording has 5,804 frames. With stride four, the tracker reported 893 consistent readings, 537 with limited evidence and 21 lost poses. The final sequence matched all 91 sensor events in order with no extra events. The tracker revised its provisional history once. Each identical token was matched once within 67 ms before to 300 ms after the dataset's estimated onset. The median offset was 58 ms in video time. This does not measure display latency. For example, the first 1.5 seconds alone yielded no move, while the longer replay supplied enough evidence to reconstruct the first turn.

For two additional checks, run `bash scripts/fetch-samples.sh --extra`, then repeat the commands with a fresh directory for each capture. Use `cube_session.json` in the score command. These logs lack independently aligned frame indices, so the comparison uses token order and an approximate session-time cutoff at video duration.

| Capture directory | Predicted tokens | Reference tokens | Raw edits | Edits after combining same-face turns |
| --- | ---: | ---: | ---: | ---: |
| `079b18ce0cf14f89bb68fc725e6873db` | 120 | 120 | 4 | 0 |
| `140952b1abfa4932932b24ee4ad74c59` with `--cool-light` | 59 | 58 | 4 | 0 |

Raw edits count insertions, deletions and substitutions. Combining consecutive same-face turns modulo four treats two quarter turns as a half turn and can hide an unnecessary move followed by its inverse. The fast recording ends before the final five logged turns. For the third clip, add `--cool-light` to the grids command. It shifts the yellow/green cutoff and rejects blown-out highlights that can masquerade as white centers. Use this profile only for footage with a similar color cast. It can drop real white stickers.

The third clip initially needed 48 raw edits. It exposed a white-balance failure and informed subsequent changes to color and turn scoring. All three clips now count as development data and share one solver and one recording setup family. They do not establish reliability for new users, devices or backgrounds.

## Watch the sensor-reference experiment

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

Keep footage and labels in `recordings/` and reports in `local-data/`. Both are ignored by Git. Avoid including personal paths in shared reports. The next step is to test recordings from other people, angles and ordinary cubes.
