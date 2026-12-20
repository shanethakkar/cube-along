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
