# Comparing camera trackers

The live tracker must decide using only the frames seen so far. A recorded solve also allows a second pass and, for a known completed solve, a check against a solved ending. We keep these outputs separate. The offline sequence selector never changes an earlier coaching decision.

## What changed

- **Live tracking** keeps CubeAlong's color voting, pose and move search. A clear view of at least ten stickers on multiple faces in the previous 500 ms now permits up to three seconds to resolve a pending move. Without that evidence the 1.5-second limit remains. Incompatible confirmed history still requires a new scan.
- **Offline retry** can run the Cubed v7 alignment classifier over the source frames. A second reconstruction skips samples below 0.5 alignment probability. Switch to it only if the number of consistent multi-face observations with ten or more visible stickers improves by at least ten percentage points of all samples. Skips count against the retry. This heuristic can still choose an incorrect path.
- **Full offline decode** can use the independently installed [Cubed Core](https://github.com/KingBobJoeIV/cubed-core) pipeline. When it returns a sequence, CubeAlong replays that sequence from the known start and requires a solved endpoint. For recordings known to end solved, `--moves-only` selects Core if CubeAlong failed to reach solved. It also selects Core if CubeAlong requested a rescan and the two grouped sequences disagree. Otherwise it keeps CubeAlong's estimate. Inspect the returned `solved` and `reduced_agreement` fields. A solved endpoint alone cannot prove the moves were right.

## Measurements

All results use the same original recordings and frame-zero scrambles. Cubed Core processes the full approximately 120 fps stream using its published shared calibration, v1.1.0 runtime models, read-trust model and `local_camera_v1` search with a solved target. CubeAlong samples every fourth frame, estimates lighting automatically, and assumes no final state. Only the scoring command opens the independent move log.

| Capture | Reference | CubeAlong | With optional retry | Cubed Core | Core elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bef12b32` | 91 | 0 | 0 | 0 | 180 s |
| `140952b1` | 58 | 0 | 0 | abstained | 101 s |
| `2a1a7ff7` | 66 | 0 | 0 | abstained | 124 s |
| `3ba5ddae` | 88 | 61 | 2 | 0 | 174 s |
| `28e5042e` | 78 | 4 | 4 | abstained | 217 s |
| `079b18ce` fast | 120 | 0 | 0 | abstained | 155 s |

Numbers in the three decoder columns are edit distances after combining adjacent same-face turns modulo four. Zero means the grouped sequences match. It can hide a turn followed by its inverse. For instance, Core returned 77 moves for the first clip's 91 logged quarter turns, with 24 raw edits. An abstention has no sequence to score. The fast clip ends before the logged solve finishes, so a solved target is a disadvantage. Only `bef12b32` has frame-indexed labels. The other comparisons use an approximate cutoff at video duration. The published workflow excludes the on-camera scramble `1d33e099`, which starts solved.

The offline selector chose Core for `3ba5ddae` and CubeAlong for the other five recordings. Five of six selected histories matched the grouped logs. On `28e5042e` the estimated moves reached solved with four grouped differences.

On the 5,804-frame first recording, GPU grid extraction followed by CPU tracking took **33 seconds** for CubeAlong. The full Core pipeline took **180 seconds**. These are single wall-clock measurements on the same RTX 3070 workstation, including startup and excluding downloads, scoring and rendering. Workloads and sampling rates differ and other CPU work overlapped some runs. These times do not measure webcam latency.

On the seven original clips, applying the alignment filter indiscriminately increased reduced edits from 0 to 62 on the fast clip and from 0 to 16 on the cool clip. The support rule selected only `3ba5ddae`. We used these clips to choose the rule. The live timeout change allowed the cool clip and `2a1a7ff7` to finish without a rescan. Simply doubling the timeout allowed incorrect confirmations on `28e5042e`.

After choosing the rules, we tested two additional recordings from the same dataset with `bash scripts/fetch-samples.sh --comparison`. Both the previous and revised live rules paused after covering 10 of 142 logged moves on `4477f867` and 15 of 86 on `49904e38`. The offline retry kept the original estimates with 8 and 49 grouped edits respectively. These two checks cover CubeAlong and the optional retry only. The earlier improvement in live recovery did not carry over to them.

## Reproduce the comparison

Start with the [tracking setup](README.md#perspective-grids-and-pose) and the `clip`, `run`, `faces.jsonl` and `result.json` from the [recording example](README.md#reconstruct-a-solve-from-a-recording). Run all commands from the repository root. The optional retry needs only the alignment model and the existing grids.

```bash
bash scripts/fetch-corners.sh --alignment
.venv/bin/python -m cubealong.batch track "$run/faces.jsonl" "$run/retry.json" \
    --start-file "$clip/scramble.json" --retry-alignment "$clip/video.mp4"
.venv/bin/python -m cubealong.batch score "$run/retry.json" "$clip/clip_ble_ground_truth.json"
```

Use `cube_session.json` for other recordings. Each retry writes a fresh offline result and omits live confirmations, even if the original reconstruction wins. Render it without `--confirmed`.

For the complete upstream pipeline, use Linux with an NVIDIA GPU, FFmpeg, Git and uv 0.11.16. The separate environment and upstream assets require several GB. Skip cloning if the pinned checkout already exists.

```bash
core=local-data/cubed-core
git clone https://github.com/KingBobJoeIV/cubed-core.git "$core"
git -C "$core" checkout --detach e6791a9716e8748077c518f1c1379fb3765f30c4
(
  cd "$core"
  uv sync --locked --python 3.12 --extra decode --extra tracker-gpu --extra research-gpu
  python3 scripts/download_release_assets.py --tag v1.1.0 --include runtime --include decode-support
)
bash scripts/run-cubed-core.sh "$core" "$clip" "$run/core"
.venv/bin/python -m cubealong.compare "$clip" "$run/result.json" "$run/core/result.json"
.venv/bin/python -m cubealong.compare "$clip" "$run/result.json" "$run/core/result.json" --moves-only
```

The wrapper runs the upstream reads, motion, alignment and search scripts in a separate process. Use a fresh output directory. Logs and intermediate data stay local, including scratch files created by upstream under `/tmp`. Only use trusted model files and checkouts. The external [runtime models](https://huggingface.co/cubed-core/camera-tracker-v1) and Core are distributed separately under AGPL-3.0-only. The [recordings](https://huggingface.co/datasets/cubed-core/cubed-data-v1) are © 2026 Manas, CC BY-SA 4.0.

## Color reader comparison

```bash
git clone https://github.com/kkoomen/qbr.git local-data/qbr
git -C local-data/qbr checkout --detach 28c7514115991ef680072bf794e453f1642219b0
PYTHONPATH=. .venv/bin/python tests/compare_qbr.py local-data/qbr
```

We compared [Qbr](https://github.com/kkoomen/qbr)'s color reader on the same perspective cells as CubeAlong, with six previously marked frames of `079b18ce`. For calibrated Qbr, each frame's palette uses only marked samples from the other five frames. This tests color selection given our grid proposals. Qbr's own webcam scan flow and contour detection are outside the comparison.

| Reader | Correct / 30 | Wrong | Unreadable | Hand points rejected / 6 |
| --- | ---: | ---: | ---: | ---: |
| CubeAlong | 26 | 0 | 4 | 5 |
| Qbr default | 21 | 5 | 4 | 1 |
| Qbr calibrated | 24 | 2 | 4 | 1 |

[Cube-Solver](https://github.com/amlelephant/Cube-Solver) was a reference only. Its [license](https://github.com/amlelephant/Cube-Solver/blob/main/LICENSE) requires written permission to use the move detector. We found no trained move checkpoint in checkout `c2f5920`. We did not run or integrate that detector.

## Slow webcam turns

A guided learner can pause between turns. That gives us time to check a held view against a known starting state. The webcam check uses a separate tracker from the recording pipeline.

### Prior work and choices

- [Herbert Kociemba's webcam work](https://kociemba.org/computervision.html) looks for locally uniform sticker colors. [Cerberus Cube Pro](https://github.com/CerberusMrXi/Cerberus-Cube-Pro) uses multiple observations and measured centers with a focused review step. Our scan follows a nearly front-facing grid, checks color consistency over time and across each sticker patch, and allows a single retake. When the pose model misses a face, we look for a regular 3×3 pattern of sticker edges. A fixed guide is also available.
- [Rubik's Cube Vision](https://github.com/E-rain159/rubiks-cube-vision) describes combining Lab and HSV and checking piece legality during a static scan. [Cube Solver Lab](https://github.com/neichen/cube-solver/blob/main/docs/DEVELOPMENT.md) describes measuring cell medians, calibrating from centers and checking legal pieces. We compare brightness-normalized Lab colors and saturation-weighted hue against six measured centers. Ambiguous stickers stay unknown. We require a legal scan and ask the user to review it.
- [ETH Zürich's cube robot](https://leggedrobotics.github.io/rubik-skills/) uses center colors to resolve the cube's orientation after geometric pose estimation. Their setup uses depth sensing and a large cube. Our webcam check fits perspective grids and compares rotations consistent with the visible centers. A whole-cube rotation can change this registration while preserving the sticker state.
- [Rubik's Cube Move Recognition](https://github.com/SohamJ2005/rubiks-cube-move-recognition) separates whole-cube rotations, quarter turns and inactivity in labeled clips. We have no tap marking the end of a live turn. We instead compare the last confirmed state and all 18 outer turns with the visible stickers. The requested action never enters that comparison.

These references informed the design. We did not run their pipelines or use their reported accuracy as a webcam benchmark.

### What counts as a turn

Use a verified start. At least ten visible stickers across multiple fitted faces must agree with the starting state. A partial view with a single center leaves four rotations. If only one center is readable, a sticker pattern can establish grip when it matches exactly and every other rotation has at least three conflicts. Retain a legal move if any remaining registration fits. Intersect candidate sets across compatible views over 500 ms. At least three observations spanning 100 ms must support the action. At least two of them, including the final view, must have two readable centers and ten visible stickers. Count distinct sticker positions observed at least twice in those registered views. The selected move must agree with the readings and differ on at least three of these positions from standing still and two from every other move.

A uniquely closest turn with one conflicting sticker can produce a hint if the next best alternative has at least three conflicts and staying still has at least four. A conflicting view supplies no votes. One wrong sticker can leave recent evidence intact if the same turn remains the unique closest match. The preview marks disagreements without relabeling the measured colors. Gaps over 250 ms discard pending evidence. An incompatible view for 1.5 seconds prompts the player to show another angle. Ambiguity leaves the last accepted state intact. A consistent misreading or multiple moves between observations can still fool this check.

### Reproduce the checks

Run the [recording example](README.md#reconstruct-a-solve-from-a-recording) first to get the frame-indexed sample's grids. The color check also uses the fast clip from the default sample download.

```bash
.venv/bin/python -m unittest discover -s tests
PYTHONPATH=. .venv/bin/python tests/check_palette.py
PYTHONPATH=. .venv/bin/python tests/check_settled.py "$run/faces.jsonl"
```

- **Controlled views.** The tests exercise 18 moves and their inverses in 24 grips, with whole-cube rotations between actions. They also test a wrong turn, missing centers, a single visible face, a transient glimpse, conflicting readings and recovery. These use projected grids with known geometry. Separate synthetic images test six-face calibration, dimming, glare and retaking a misoriented face.
- **Annotated colors.** On the same 30 points as the Qbr check, both the default and calibrated readers got 26 right, left four unknown and rejected five of six hand points. The calibration proxy uses annotated colors from the other five frames. During development, Lab alone got 24 right. These frames informed the change and cannot establish an improvement on a new device.
- **Individual turns in recorded footage.** Of 91 turns in `bef12b32`, 26 had enough time for the check. We require 20 frames before onset after allowing 18 frames for the previous move to finish, and 38 frames after onset before an eight-frame buffer for the next move. The other 65 were excluded. On the development GPU grids, **13 were correct, five were missed and eight lacked an initial grip**. No wrong or extra moves were reported in those 26 trials. Each trial starts independently from the true pre-turn state derived from the log. The tracker sees only that starting scan and the sampled camera grids. This tests single turns with known boundaries and the original color reader. It does not measure continuous solve accuracy or the new scan's accuracy.

## Angle and lighting checks

The camera-free stress suite compares the current code with commit `afb8ed8`. Both use the same generated trials. Two random seeds each cover 18 turns at six angles per condition, for 216 trials per row. The camera faces the player at zero yaw. Yaw and elevation in degrees are (0, 30), (−30, 30), (30, 30), (47, 12), (−18, 9) and (70, 20). Each trial starts from a known scramble with a clear starting view. A brief gap precedes the test view. Projected corners and labels stand in for the detector and sticker reader in these turn tests.

| Single turn | Earlier correct | Current correct | Current misses |
| --- | ---: | ---: | ---: |
| Clear stickers | 185 | 204 | 12 |
| Noisy corner positions | 202 | 204 | 12 |
| Three unreadable stickers per face | 171 | 201 | 15 |
| One incorrect sticker in two of three frames | 0 | 206 | 10 |

Neither version reported a wrong or extra move in these trials. Both withheld all turns in 648 additional trials covering whole-cube rotations, idle cubes with flickering labels and hidden changes with no visible evidence. The scenarios use different random observations. Noise can move a narrow grid across a detection threshold, so a noisy row can score higher than a clear row.

The tracker suggests showing an adjacent face whose sticker patterns distinguish the largest number of remaining pairs of explanations. For 48 of the 49 initial misses it proposed a view. A separate simulation rotated the cube to show the requested two faces without noise or occlusion. This resolved 46 of those 48. The table keeps the initial misses. Real users may have difficulty showing both centers.

**Color check.** This separate test projects synthetic sticker pixels through the actual calibrated reader with supplied corners. The camera calibration stays fixed. A narrow grid can now pass if its projected cell centers remain at least nine pixels apart along both grid axes. A bounded correction uses consistent local white samples to retry unclear pixels. Of 1,728 sticker samples per lighting condition, correct readings rose from 1,355 to 1,547 under the cool cast and from 1,550 to 1,652 under simulated reflections. Neutral, shaded and warm readings rose from 1,620 to 1,728 each. Remaining patches were unreadable. These controlled trials do not model real skin, camera auto-exposure or detector misses.

**Public recording.** We also ran the calibrated reader on `bef12b32` with the same 26 single-turn windows above. There was no guided scan, so we used the labeled sticker colors from the separate `079b18ce` recording as a proxy. With identical cached detector corners, correct estimates increased from 11 to 12. The current run missed four turns and failed to establish ten initial grips. No wrong moves were emitted. The original lighting profiles still scored 13 on these development windows. No result here establishes a gain on a different webcam.

### Reproduction

Use the [tracking setup](README.md#perspective-grids-and-pose) and both default recordings. The synthetic checks do not use a model or video. For the public recording, the first run saves detector corners locally. Use a fresh output path for each measurement. To accelerate the first extraction, substitute the GPU Python environment and append `--cuda`.

```bash
run=$(mktemp -d local-data/angles.XXXXXXXX)
mkdir "$run/previous"
git archive afb8ed8 cubealong | tar -x -C "$run/previous"
for code in "$run/previous" .; do
  for seed in 71 2026; do
    PYTHONPATH="$code" .venv/bin/python tests/check_angles.py --seed "$seed"
  done
done
PYTHONPATH=. .venv/bin/python tests/check_camera_replay.py "$run/corners.jsonl" "$run/current.jsonl"
PYTHONPATH="$run/previous" .venv/bin/python tests/check_camera_replay.py "$run/corners.jsonl" "$run/previous.jsonl"
```
