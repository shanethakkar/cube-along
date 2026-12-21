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

The current probe starts from a known cube, either scanned or assumed solved. It requires three registered views spanning at least 100 ms with seven or more visible stickers each. With one readable center, a distinctive pattern can resolve the four possible orientations. A recent pose can also resolve a tie within 180 ms if the rotation remains close and a legal state fits exactly. A single uncertain sticker can be discounted during initial registration. Its measured color stays on screen.

The probe compares staying still with 18 outer-layer turns. At least three compatible observations spanning 100 ms must support a change within a 500 ms window. At least two of those views must contain two centers and ten readable stickers. A partial final view needs three such views in the last 200 ms and a unique match. Normally, positions seen at least twice must distinguish the turn from staying still by three stickers and from other turns by two. See [motion and turn history](#motion-and-turn-history) for corroboration and recovery.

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
- **Individual turns in recorded footage.** Of 91 turns in `bef12b32`, 26 had enough time for the check. We require 20 frames before onset after allowing 18 frames for the previous move to finish, and 38 frames after onset before an eight-frame buffer for the next move. The other 65 were excluded. At `445b6db` on the development GPU grids, **13 were correct, five were missed and eight lacked an initial grip**. No wrong or extra moves were reported in those 26 trials. Each trial starts independently from the true pre-turn state derived from the log. The tracker sees only that starting scan and the sampled camera grids. This tests single turns with known boundaries and the original color reader. It does not measure continuous solve accuracy or the new scan's accuracy.

## Angle and lighting checks

This historical comparison measures `445b6db` against `afb8ed8`. Both use the same generated trials. Two random seeds each cover 18 turns at six angles per condition, for 216 trials per row. The camera faces the player at zero yaw. Yaw and elevation in degrees are (0, 30), (−30, 30), (30, 30), (47, 12), (−18, 9) and (70, 20). Each trial starts from a known scramble with a clear starting view. A brief gap precedes the test view. Projected corners and labels stand in for the detector and sticker reader in these turn tests.

| Single turn | Earlier correct | Correct at `445b6db` | Misses at `445b6db` |
| --- | ---: | ---: | ---: |
| Clear stickers | 185 | 204 | 12 |
| Noisy corner positions | 202 | 204 | 12 |
| Three unreadable stickers per face | 171 | 201 | 15 |
| One incorrect sticker in two of three frames | 0 | 206 | 10 |

Neither version reported a wrong or extra move in these trials. Both withheld all turns in 648 additional trials covering whole-cube rotations, idle cubes with flickering labels and hidden changes with no visible evidence. The scenarios use different random observations. Noise can move a narrow grid across a detection threshold, so a noisy row can score higher than a clear row.

The tracker suggests showing an adjacent face whose sticker patterns distinguish the largest number of remaining pairs of explanations. For 48 of the 49 initial misses it proposed a view. A separate simulation rotated the cube to show the requested two faces without noise or occlusion. This resolved 46 of those 48. The table keeps the initial misses. Real users may have difficulty showing both centers.

**Color check.** This separate test projects synthetic sticker pixels through the actual calibrated reader with supplied corners. The camera calibration stays fixed. A narrow grid can now pass if its projected cell centers remain at least nine pixels apart along both grid axes. A bounded correction uses consistent local white samples to retry unclear pixels. Of 1,728 sticker samples per lighting condition, correct readings rose from 1,355 to 1,547 under the cool cast and from 1,550 to 1,652 under simulated reflections. Neutral, shaded and warm readings rose from 1,620 to 1,728 each. Remaining patches were unreadable. These controlled trials do not model real skin, camera auto-exposure or detector misses.

**Public recording.** We also ran the calibrated reader on `bef12b32` with the same 26 single-turn windows above. There was no guided scan, so we used the labeled sticker colors from the separate `079b18ce` recording as a proxy. With identical cached detector corners, correct estimates increased from 11 to 12. The run at `445b6db` missed four turns and failed to establish ten initial grips. No wrong moves were emitted. The original lighting profiles still scored 13 on these development windows. No result here establishes a gain on a different webcam.

## Motion and turn history

We checked the frames behind two misses on `bef12b32`. On turn 5 the second face slipped away just before confirmation. On turn 27 a narrow side grid sampled the next sticker. Both turns now register. A separate failure near the start of the recording came from a brief white reading on the yellow center under glare. The calibrated reader retains six vote fractions per cell. A center whose leading fraction beats the runner-up by less than 0.60 is excluded from pose fitting. A red cast relative to both the other channels and the scanned white cap can also disqualify a white reading. We saw this on fingertips in `4477f867`. The reader can still mistake a hand for a sticker.

The probe uses [OpenCV Lucas–Kanade optical flow](https://github.com/opencv/opencv/blob/5.x/doc/tutorials/others/optical_flow.markdown). It checks points forward and backward between two frames, then compares an outer strip with the rest of the grid in sticker coordinates. Camera movement and fingers can produce false signals. Even with a matching direction the tracker requires three recent views with two centers, two repeatedly observed changes that uniquely distinguish the turn, and four changed positions overall with a margin of three over alternatives. Motion alone never confirms a turn.

If the next turn begins before the previous one settles, a short search considers combinations of legal moves from the observed intermediate position. It requires at least two views of the first change and three of the second with a unique path and repeated differences from alternatives. A gap over 250 ms cancels the search. This branch recovered a synthetic rapid pair with an unexpected second turn. It did not account for the gains in the recorded pair trials.

### Recorded results

We used the same cached detector corners and the same calibration proxy as in the angle checks. These recordings informed the design. The comparison uses the previous version at `445b6db`. A paired trial spans two successive turns with the same buffers as the individual check around the outside of the pair. Windows can overlap. Each starts independently from the true state before the first turn. The step function receives the camera observations without the reference actions or their timing.

| Test | Previous exact | Updated exact | Updated unresolved |
| --- | ---: | ---: | --- |
| Single turns | 12/26 | 17/26 | 4 missing grips, 5 misses |
| Pairs | 9/22 | 11/22 | 4 missing grips, 2 misses, 4 partial, 1 grouped |

No incorrect or extra moves occurred in the single-turn trials. The paired result counts a reported `R2` for `R R` as an error even though the end position agrees. Turning off optical flow leaves singles unchanged and drops pairs to 10/22. For turns 84–85 the earlier version also got both right. Filtering warm whites removed evidence for the second turn and motion helped recover it. Across the two synthetic seeds, 202/216 occluded turns were correct, up from 201. Other single-turn and lighting totals were unchanged. All 648 negative trials were withheld. These synthetic trials supply grids and do not exercise video motion.

**Continuous replay uses a different tracker.** This check feeds calibrated grids into the existing sequence search, starting once from the scramble. It tests the shared color and orientation changes. It does not use the webcam probe's motion or two-turn rules. The calibrated baseline requested a rescan before confirming any moves on all three recordings.

| Clip | Updated continuous confirmations | Updated offline reconstruction |
| --- | --- | --- |
| `bef12b32` | 87 timed matches, 4 missed, 3 extra, no rescan | Exact 91-move sequence, two onsets outside the timing window |
| `4477f867` | 25 confirmed before rescan, consistent with a 25-move prefix | 59 sequence edits against 142 logged turns |
| `49904e38` | 17 confirmed before rescan, one inconsistent decision at frame 640 | 20 sequence edits against 86 logged turns |

The latter two logs use approximate cutoffs. Both still fail during a continuous solve. The preset lighting profiles already matched all 91 turns on the first recording. Keep that result separate from the calibration experiment. No webcam accuracy or latency claim follows from these tests.

### Small angled faces

The calibrated reader now checks projected sticker spacing before discarding a small side. A side covering 0.3–0.6% of the image can supplement a lone larger grid. Each row and column needs at least eight pixels between sticker centers, or nine on a particularly narrow side. The pose still has to fit both faces. A separate color check abstains on dim patches with a magenta cast relative to the white center.

Compared with `5eab7bb`, the same public replay commands below recovered turn 42 on `bef12b32`, bringing single turns to 18/26 with four misses, four missing grips and no incorrect estimates. Pairs stayed at 11/22, including the same grouped half turn among the errors. The counts of confirmed moves and offline sequence edits were unchanged on all three continuous replays. These are development results. The synthetic small-face test in `tests/test_webcam.py` isolates a turn whose only visible change is on the narrow side.

### Reproduce motion and history checks

Use the [tracking setup](README.md#perspective-grids-and-pose) with both default recordings. From the project root, create a fresh directory. Substitute the GPU Python environment and append `--cuda` to the first extraction for faster corner detection.

```bash
run=$(mktemp -d local-data/motion.XXXXXXXX)
clip=$(echo local-data/cubed-v1/captures/bef12b32*)
export PYTHONPATH=.
.venv/bin/python tests/check_camera_replay.py "$run/corners" "$run/current.jsonl"
.venv/bin/python tests/check_settled.py "$run/current.jsonl" --pairs
.venv/bin/python tests/check_settled.py "$run/current.jsonl" --pairs --no-motion
.venv/bin/python -m cubealong.batch track "$run/current.jsonl" "$run/current.json" --start-file "$clip/scramble.json"
.venv/bin/python -m cubealong.batch score "$run/current.json" "$clip/clip_ble_ground_truth.json"
```

Use the archived reader on the same corners for the baseline. The current scoring script accepts older observations without motion or vote fractions.

```bash
mkdir "$run/previous"
git archive 445b6db cubealong tests | tar -x -C "$run/previous"
PYTHONPATH="$run/previous" .venv/bin/python "$run/previous/tests/check_camera_replay.py" "$run/corners" "$run/previous.jsonl"
PYTHONPATH="$run/previous" .venv/bin/python tests/check_settled.py "$run/previous.jsonl" --pairs --no-motion
```

For the historical angle comparison, run the archived `tests/check_angles.py` from `445b6db` with seeds 71 and 2026 against each code directory. Use `git archive afb8ed8 cubealong` in another empty directory to obtain the earlier code. The archived camera script from `445b6db` also works with this earlier code on the same corners.

For the two additional continuous checks, keep the default samples for color calibration and fetch the comparison clips.

```bash
bash scripts/fetch-samples.sh --comparison
for id in 4477f867 49904e38; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$run/$id.corners" "$run/$id.jsonl" --clip "$clip"
  .venv/bin/python -m cubealong.batch track "$run/$id.jsonl" "$run/$id.json" --start-file "$clip/scramble.json"
  .venv/bin/python -m cubealong.batch score "$run/$id.json" "$clip/cube_session.json"
done
```

## Additional footage

### Uninterrupted speed solves

We froze the settings for an initial test on three more [Cubed Data V1](https://huggingface.co/datasets/cubed-core/cubed-data-v1) clips. These are new to this benchmark but share the same recording family. For each clip we ran both the slow webcam logic and the continuous recording search with a known initial scramble. The proxy calibration still comes from a different clip. The comparison uses automatic lighting profiles on exactly the same detected grids. The reference logs have approximate time cutoffs.

| Recording | Logged moves | Slow probe exact opening moves, proxy / automatic | Offline sequence edits, proxy / automatic |
| --- | ---: | ---: | ---: |
| `0565964f` | 85 | 1 / 1 | 61 / 13 |
| `4a465bd7` | 114 | 0 / 0 | 26 / 73 |
| `4c1330a4` | 83 | 0 / 7 | 47 / 17 |

The slow probe ran from frame zero until its first rescan or the end, without pausing the video or resetting around turns. On `0565964f` it reported `L' R'` while the log began `L' U U R'`. The bottom row was largely hidden. The first test exposed a loss of uncertainty when the tracker moved on to a visible turn. We added a regression test and retained alternate prior states that match an unchanged view for at least three observations spanning 100 ms. If the next turn still leaves an alternative indistinguishable, the probe asks for another view and withholds the move. Both profiles now emit only `L'` here. The opening counts above are unchanged. This clip is now development data. The probe never established a grip on `4a465bd7`. The automatic profiles did better on two of the three offline reconstructions. This comparison cannot tell us how a fresh scan on the user's own cube would perform.

Run the default sample setup first for the proxy colors. Use fresh output directories. The first measurement caches detector corners for the second.

```bash
bash scripts/fetch-samples.sh --motion
run=$(mktemp -d local-data/streams.XXXXXXXX)
export PYTHONPATH=.
for id in 0565964f 4a465bd7 4c1330a4; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  for mode in proxy preset; do
    opts=()
    if [[ "$mode" == preset ]]; then opts+=(--preset); fi
    out="$run/$id-$mode"
    .venv/bin/python tests/check_camera_replay.py "$run/$id.corners" "$out.jsonl" --clip "$clip" "${opts[@]}"
    .venv/bin/python tests/check_stream.py "$clip" "$out.jsonl"
    .venv/bin/python -m cubealong.batch track "$out.jsonl" "$out.json" --start-file "$clip/scramble.json"
    .venv/bin/python -m cubealong.batch score "$out.json" "$clip/cube_session.json"
  done
done
```

### Other players and camera angles

The following public videos have no verified starting scramble or synchronized move log for our tests. We sampled 40 frames evenly by index across the middle 80% of each video, including frames where the cube left the crop. Each frame was scored independently using the default sticker ranges. A fit means at least one face passed geometric checks. A direct view means two or more centers established a unique registration and at least ten stickers were readable. Either can still contain misread colors. These counts measure coverage. They cannot establish move accuracy.

| Source on Wikimedia Commons | Center crop fits | Direct views in crop | Full frame fits | Direct views in full frame |
| --- | ---: | ---: | ---: | ---: |
| [Speedcuber solving a 3x3](https://commons.wikimedia.org/wiki/File:Speedcuber_solving_a_3x3.webm) by Kutay, CC BY 4.0 | 37 | 12 | 9 | 0 |
| [One-handed solve](https://commons.wikimedia.org/wiki/File:Ernesto_Gonaz%C3%A1lez_solving_a_3x3_rubik_cube_with_one_hand.ogv) by Santamarcanda, CC BY-SA 4.0 | 35 | 5 | 21 | 0 |
| [Solving Rubik's Cube](https://commons.wikimedia.org/wiki/File:Solving_Rubik%27s_Cube.webm) by Ozonesn, CC BY-SA 4.0 | 0 | 0 | 0 | 0 |

The overhead footage was dark and the cube was small and frequently outside the central region. Fitting the full frame into the portrait input reduced detail. The sample does not isolate camera angle from lighting, scale or motion blur. Download the original videos from the source pages to a local directory and run the following with their local paths. No frames are saved by this check.

```bash
PYTHONPATH=. .venv/bin/python tests/check_views.py local-data/views/*.webm local-data/views/*.ogv
```

## Tracking across frames

The experimental webcam path starts from the same calibrated scan. It compares sticker votes under the 24 possible orientations of a fitted cube. The last directly observed orientation can disambiguate a partial view for up to 350 ms. If one side disappears, a small change of position, scale or roll of the primary face can carry the adjacent grid for at most 450 ms. Each frame supplies fresh pixels. The center must still agree. A projected grid cannot initialize the grip or independently confirm a move.

For each of the 18 legal outer turns, the tracker scores different onset times against an unchanged cube over the last 450 ms. It uses a weighted log score from color votes, with much lower weight for undecided patches. These scores are heuristic, not calibrated probabilities. A turn requires repeated changes at distinct stickers, a margin over rivals and supporting evidence from a directly registered view. The existing short two-turn search still requires an observed intermediate change. Possible hidden turns require repeated direct evidence to rule out. Lesson prompts never enter the scores.

While two detected grids remain visible, the experimental tracker can now retain partial readings for a first turn even if neither center is readable. Only a unique orientation within about 24 degrees of a direct observation from the last 350 ms is eligible. A later view with two direct centers must distinguish the ordered pair from every other pair, single turn and no change by at least two repeatedly visible stickers. The first turn also needs repeated evidence of a distinct intermediate layout. Projected grids are excluded from this recovery path.

### Development results

Same calibrated proxy and isolated windows on `bef12b32` as the [motion and history checks](#reproduce-motion-and-history-checks). Each window starts with a known state. Some windows overlap.

| Tracker | Exact singles | Exact pairs | Single confirmation median / max |
| --- | ---: | ---: | ---: |
| Default probe | 18/26 | 11/22 | 242 / 692 ms |
| Experimental | 21/26 | 13/22 | 217 / 558 ms |

Timing uses frame timestamps from labeled onset to confirmation in exact windows only. It excludes processing time. The new tracker lacked a starting grip in two singles and missed three. Neither tracker gave an incorrect single. Both combined one pair of quarter turns into a half turn. The experimental tracker also lacked three pair starts, missed two pairs and returned three partial pairs. Removing motion or disabling grid projection left the experimental counts unchanged here.

On the three [uninterrupted speed solves](#uninterrupted-speed-solves), both probes with proxy colors matched only the first move of `0565964f` and none on the other two. The experimental tracker asked to rescan at frame 1432 on the first, never locked on `4a465bd7` and acquired a grip without confirming moves on `4c1330a4`. Neither probe reliably follows a fast solve. Across synthetic seeds 71 and 2026 the experimental path recovered 203/216 occluded turns and withheld all 648 regrips, hidden changes and noisy idle trials. These tests supply synthetic observations.

A separate synthetic check at a fixed three-face angle starts from a solved cube and a scrambled cube. For each start it tries all 270 ordered turn pairs on different faces. At 25 frames per second the intermediate layout is visible for four frames with all centers blank, followed by eight clear frames. The earlier experimental tracker withheld all 540 pairs. With recovery enabled, 432 were exact and 108 were withheld. When the four intermediate frames contained no grids, both versions withheld all 540. The test supplies exact corners and sticker readings. The public single and pair counts above stayed unchanged.

### Reproduce the comparison

Run `PYTHONPATH=. .venv/bin/python tests/check_interrupted.py` for the synthetic pairs.

After the default [tracking setup](README.md#perspective-grids-and-pose), run from the project root. Use `--cuda` with the GPU environment for the first corner extraction if desired.

```bash
export PYTHONPATH=.
run=$(mktemp -d local-data/temporal.XXXXXXXX)
clip=$(echo local-data/cubed-v1/captures/bef12b32*)
py=.venv/bin/python
"$py" tests/check_camera_replay.py "$run/corners" "$run/base.jsonl"
"$py" tests/check_camera_replay.py "$run/corners" "$run/bridge.jsonl" --bridge
"$py" tests/check_settled.py "$run/base.jsonl" --pairs
"$py" tests/check_settled.py "$run/bridge.jsonl" --temporal --pairs
"$py" tests/check_settled.py "$run/base.jsonl" --temporal --no-motion
for seed in 71 2026; do "$py" tests/check_angles.py --temporal --seed "$seed"; done
"$py" tests/check_onset.py "$run/base.jsonl"
```

For each additional speed solve in the uninterrupted replay commands, use `--bridge` with the proxy pass and `--temporal` with `tests/check_stream.py`. Keep the original pass in a separate output file.

### Optional model experiments

We tested two [Torchvision RAFT](https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html) models on 192-pixel square crops around the previous grid. They supplied dense motion for the same sliding-row test. [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) estimated fingertips in a separate pass. Because a hand can be behind a cube, this trial only masked white readings at potential overlaps. Neither approach changed the experimental counts of 21 singles and 13 pairs on the public windows. Median added model stage times on a development machine were about 18 and 22 ms per frame for small and large RAFT on an RTX 3070 and 22 ms for the hand pass on CPU. These are single-run measurements. All three stay outside the live path.

Use a separate environment for these optional benchmarks. Model downloads and Python packages can take several GB. Torchvision fetches its weights on first use. The scripts process video locally.

```bash
python3 -m venv "$run/models"
models="$run/models/bin/python"
"$models" -m pip install mediapipe==0.10.35 opencv-contrib-python==5.1.0.95 pillow==13.0.0 torch==2.10.0 torchvision==0.25.0
export TORCH_HOME="$run/torch"
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -o "$run/hand.task"
echo "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  $run/hand.task" | sha256sum --check
cp -n "$run/hand.task" checkpoints/hand_landmarker.task
for model in fingers small large; do
  "$models" tests/measure_temporal.py "$clip/video.mp4" "$run/base.jsonl" "$run/$model.jsonl" --model "$model"
  "$py" tests/check_settled.py "$run/$model.jsonl" --temporal
  "$py" tests/check_settled.py "$run/$model.jsonl" --temporal --pairs
done
```

A separate logistic regression in `tests/check_onset.py` predicts whether the current frame lies in the first 16 source frames after a logged onset. Features use only current and preceding camera pixels. The first two thirds of the public recording supplied 952 training examples. The last third supplied 468 test examples with 135 positives, leaving a half-second buffer on either side of the split. Frames without detections were excluded. The synthetic examples use a rotating 3D sticker model, varying camera angle, color cast and noise.

| Training examples | Frame precision | Frame recall |
| --- | ---: | ---: |
| 400 synthetic | 42% | 81% |
| 952 recorded | 86% | 37% |
| Combined | 72% | 46% |

The classifier misses too much activity or produces too many false signals to gate live recognition. This measures proximity to a turn onset on part of one solve. It cannot identify a turn or establish performance on a new player. No model is saved.

## State estimation

The optional `--estimate` mode keeps the temporal move detector. A separate search ranks legal 54-sticker layouts from recent observations. A missing intermediate step can leave the order unknowable even when the final stickers are clear. For example, turning opposite faces in either order produces the same layout.

There are 262 distinct sticker permutations within two outer turns, counting the unchanged layout and half turns. With at least 14 repeatedly seen stickers, strong direct evidence and at least 300 ms since the last anchor, the search can consider 3,502 permutations within three turns. It also checks the layout preceding the last update for two seconds. Evidence comes from a compatible sequence of frames spanning at most 420 ms. Color votes rank candidates alongside the number of changes, elapsed time and detected motion. The ranking is heuristic.

A lone center can carry orientation through successive compatible grid outlines. After a gap longer than 250 ms without a usable orientation, another center is needed. A likely preview never votes on turns. To replace the stored layout, the search requires repeated direct readings of at least ten stickers including three changes, and a margin of two stickers over competing layouts of equal or shorter length. A known hidden alternative blocks this update. Longer paths and persistent color errors can still fool the search.

### Endpoint checks before continuous sequence tracking

These are overlapping windows from the same frame-indexed recording and proxy measurements used in [tracking across frames](#tracking-across-frames). Each starts with a known layout. The tracker must acquire the grip before the first labeled onset. Windows without a starting grip or ending in a rescan count against the totals. Ground truth comes from applying the recorded turns to the known start. A match requires all 54 stored stickers to agree. Preview-only matches are additional windows where only the tentative layout matched at the end.

| Window | Temporal layout | Estimated layout | Preview only | Exact move list in both modes |
| --- | ---: | ---: | ---: | ---: |
| One turn | 21/26 | 21/26 | 1 | 21/26 |
| Two turns | 14/22 | 14/22 | 1 | 13/22 |
| Three turns | 8/24 | 11/24 | 3 | 8/24 |

For the three-turn windows with a correct stored endpoint, median time from final labeled onset to a layout that stayed correct through the end was 209 ms rounded for temporal tracking and 233 ms for state estimation. The sets of successful windows differ. Timings include physical turning time and exclude processing. These are development results from a single recording. The three uninterrupted speed solves above still produced no layout recoveries and the same move prefixes.

In the fixed-angle synthetic pair test, all 540 final layouts were recovered when the intermediate layout was entirely hidden. No move was added in those trials. With only the centers blank in the intermediate view, 432 sequences were exact and 108 more had only the layout recovered. These tests supply clean three-face endpoints. The 648 synthetic regrips, hidden changes and noisy stationary trials produced no preview, layout recovery or move.

Use the `bridge.jsonl` produced by [the comparison commands](#reproduce-the-comparison) and the same environment. To compare continuous solves, pass `--estimate` to `tests/check_stream.py` with each clip and its projected-grid measurements.

```bash
export PYTHONPATH=.
.venv/bin/python tests/check_state.py "$run/bridge.jsonl"
.venv/bin/python tests/check_interrupted.py --estimate
.venv/bin/python tests/check_angles.py --estimate --seed 71
.venv/bin/python tests/check_angles.py --estimate --seed 2026
```

## Continuous sequence checks

The webcam estimator now runs a smaller version of the recording decoder alongside the existing turn and layout searches. It uses only frames already received. It keeps up to 80 competing paths and checks a suffix of up to six steps in the last three seconds against the currently stored cube. It excludes projected grids and checks the endpoint against two or more directly registered views. If the visible intermediate changes cannot establish the order, a sufficiently clear endpoint can still update the stickers with a history gap. The second search can also flag a single turn that appears to be the last step of a longer sequence. After it loses tracking, a sustained direct view matching the primary tracker's state can restart it.

### Nine public solves

We compared the estimator at `60b90c9` with the new search on identical camera measurements. Each run starts with the recording's known layout and stops at the first rescan request or the end. The tracker never gets the sensor moves, solve duration or target layout. We read every fourth frame at about 30 samples per second with the estimator's grid refinement, visibility checks and motion measurements. The videos lack webcam scans, so all use proxy calibration from a separate clip, `079b18ce`. The four new recordings were set aside during initial development. All nine come from one camera setup family and solver in [Cubed Data V1](https://huggingface.co/datasets/cubed-core/cubed-data-v1).

**Through turn** is the sensor move number reached by successive matching layout updates. The scorer applies the reference moves to the start, then matches each changed layout to its earliest later occurrence, comparing all 54 stickers. When the tracker names moves, the intervening reference must also agree after combining consecutive same-face turns. A recovery with a history gap earns credit for the layout alone. The scorer stops credit at the first mismatch. **Exact prefix** counts only identical move tokens from the start up to the first disagreement or gap. Session clocks have different origins. The comparison checks order and cannot establish frame timing or whether every intermediate turn was seen.

| Video | Set | Logged turns | Through turn before → after | Exact prefix before → after | New layout updates | Gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `4e8d1cc5` | New | 84 | 7 → 7 | 2 → 2 | 5 | 1 |
| `513b4b31` | New | 66 | 0 → 10 | 0 → 2 | 4 | 0 |
| `581da271` | New | 69 | 1 → 4 | 1 → 1 | 2 | 1 |
| `5dcaf051` | New | 75 | 1 → 1 | 1 → 1 | 1 | 0 |
| `0565964f` | Development | 85 | 1 → 1 | 1 → 1 | 1 | 0 |
| `4a465bd7` | Development | 114 | 0 → 7 | 0 → 4 | 2 | 1 |
| `4c1330a4` | Development | 83 | 0 → 0 | 0 → 0 | 0 | 0 |
| `4477f867` | Development | 142 | 0 → 25 | 0 → 3 | 17 | 3 |
| `49904e38` | Development | 86 | 1 → 12 | 1 → 1 | 9 | 1 |

All 41 new layout updates matched in order under this scoring rule. None of the nine solves was tracked to completion. One had no updates at all. Grouping makes a large difference on `513b4b31`, where seven reported moves matched the effect of ten sensor turns. A tracker can also remain on a stale layout without making a wrong update. The shared setup, small sample and lack of time alignment limit these results.

On the earlier frame-indexed windows with `bridge.jsonl`, exact one- and two-turn endpoints stayed at 21/26 and 14/22. Three-turn endpoints rose from 11/24 to 12/24 and exact three-move histories from 8/24 to 9/24. In the synthetic pair test, the new estimator recovered 504/540 exact pairs with missing intermediate centers and 36 additional layouts. When the intermediate grids were wholly hidden it recovered 540 layouts and reported no moves.

### Reproduce continuous sequence checks

Use the [tracking setup](README.md#perspective-grids-and-pose). We used the GPU environment with `--cuda` for corner extraction. The CPU command below uses the same model. Each cache and measurement file is created once. To compare versions, run the same scoring script with the same measured grids and a different version of the tracking package on `PYTHONPATH`.

```bash
bash scripts/fetch-samples.sh
for set in --stream --motion --comparison; do bash scripts/fetch-samples.sh "$set"; done
export PYTHONPATH=.
run=$(mktemp -d local-data/stream.XXXXXXXX)
for id in 4e8d 513b 581d 5dca 0565 4a46 4c13 4477 4990; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$run/$id.corners" "$run/$id.jsonl" --clip "$clip" --estimate
  .venv/bin/python tests/check_stream.py "$clip" "$run/$id.jsonl" --estimate
done
```

## Turn previews and camera coverage

### Motion during a twist

The experimental webcam view fits translation, scale and rotation to tracked sticker patches. It compares that fit with six alternatives, each allowing an outer layer to turn. A preview needs a distinct winner, color support on at least two moving stickers and a recent grip. It expires after 650 ms or a frame gap over 120 ms. The model can finish a matching confirmed turn from the measured angle. Neither the layout search nor move confirmation reads the preview.

We used the frame-indexed recording `bef12b32` at stride four, with the calibrated reader and `--estimate`. Each run of previews in the same direction on the same face counts once, allowing up to 100 ms between sightings. The scorer matches direction and face once in order, from 67 ms before to 300 ms after the labeled onset. The log gives no reference angle.

| Trial | Matching previews | Unmatched previews | Turns without a match |
| --- | ---: | ---: | ---: |
| Motion alone, independent of the initial layout | 11 | 0 | 80 |
| Display, uninterrupted from the scramble | 0 | 0 | 91 |
| Display, 26 single turns with independent known starts | 5 | 0 | 21 |

The uninterrupted replay never acquired the initial grip. With fresh starts, the estimator confirmed the correct move in 21 of 26 windows. The final layout matched in 14 of 22 pairs and 13 of 24 triples. Counts were unchanged from `aec02ec` on the same corners. These are development checks. A preview can still be wrong or flicker. Synthetic tests separately cover a reversal, rotation of the whole cube, three axes in both directions and a different confirmed turn after a tentative one.

### Color and coverage

In the synthetic cool-light checks, correct colors increased from 776 to 821 of 864 for seed 71 and from 771 to 812 for seed 2026. All other cool-light results were unknown. On the [nine continuous recordings](#reproduce-continuous-sequence-checks), the count of sticker labels across measured grids rose from 119,628 to 122,068. Individual sticker accuracy is unknown. Both versions issued 41 layout updates matching the reference in order. No solve finished. On `4c13` the first grip moved from frame 44 to 136 and neither version confirmed a turn.

The offline view check tries the portrait crop and a scaled full frame. If both lack a direct view it also tries a zoom around a compact group of saturated colors. It ranks results by direct view, geometric fit and detector response, in that order. The live webcam still sees the same portrait crop. Each row uses 40 samples with the [same sampling and fit rules](#other-players-and-camera-angles).

| Original on Wikimedia Commons | Center fits | Search fits | Center direct | Search direct |
| --- | ---: | ---: | ---: | ---: |
| [Erik Akkersdijk](https://commons.wikimedia.org/wiki/File:Erik_Akkersdijk_is_solving_a_3%C3%973%C3%973_Rubik%27s_Cube_in_10.50s.ogv) | 4 | 8 | 0 | 0 |
| [One-handed solve](https://commons.wikimedia.org/wiki/File:Ernesto_Gonaz%C3%A1lez_solving_a_3x3_rubik_cube_with_one_hand.ogv) | 35 | 39 | 5 | 7 |
| [Petrus method](https://commons.wikimedia.org/wiki/File:Przyk%C5%82adowe_u%C5%82o%C5%BCenie_kostki_Rubika_metod%C4%85_Petrusa.ogv) | 9 | 40 | 0 | 8 |
| [Ernesto González Alemán](https://commons.wikimedia.org/wiki/File:Rubik_3x3_cube_resolution_by_Ernesto_Gonz%C3%A1lez_Alem%C3%A1n.ogv) | 39 | 39 | 9 | 9 |
| [Overhead solve](https://commons.wikimedia.org/wiki/File:Solving_Rubik%27s_Cube.webm) | 0 | 3 | 0 | 0 |
| [Speedcuber solving a 3x3](https://commons.wikimedia.org/wiki/File:Speedcuber_solving_a_3x3.webm) | 37 | 38 | 12 | 14 |
| [Fridrich method](https://commons.wikimedia.org/wiki/File:Speedsolving_a_3%C3%973%C3%973_Rubik%27s_Cube_with_Fridrich_Method.ogv) | 25 | 33 | 1 | 1 |
| **Total of 280** | **149** | **200** | **27** | **39** |

Most of the gain came from one demonstration. The overhead sample still has no direct views. Extra crops cost up to two more detector passes and can include background objects. These videos have no synchronized reference here. A fit alone cannot tell us whether the cube state was correct.

Use the [replay commands](README.md#check-a-webcam-locally) with the seven original files under `local-data/views/`. For the reported GPU measurements use the CUDA environment and add `--cuda` to `check_camera_replay.py` and `check_views.py`. For a version comparison, reuse the same corner caches and write new measurement files for each version. Run `tests/check_angles.py --estimate --seed 71` and repeat with seed 2026 for lighting.

## Synthetic perception

### What the research suggests

- [Domain randomization](https://arxiv.org/abs/1703.06907) and [DOPE](https://arxiv.org/abs/1809.10790) show how changing lights, clutter, materials and viewpoint can help simulated training transfer to physical objects. DOPE also used photorealistic scenes. Our procedural renders are simpler, particularly around fingers.
- [PVNet](https://arxiv.org/abs/1812.11788) uses votes from visible pixels to locate keypoints under occlusion. We tested a smaller variant of that idea. Nearby locations predict four corner offsets. Their starting corner can differ, but the winding must agree.
- [CAPTRA](https://arxiv.org/abs/2104.03437) tracks individual rigid parts of articulated objects using point clouds. Our camera supplies RGB only. We keep a separate rigid grip and outer-layer motion estimate, and avoid assigning flat grids to broken planes during synthetic twists.
- [OpenAI's robot-hand study, section 7](https://arxiv.org/pdf/1910.07113#page=16) used three cameras and discusses how symmetry limits single-frame inference. The network here sees one frame. It predicts visible colors and corners. The existing temporal tracker still has to resolve the layout, intervening moves and grip.

### Experiment

The 447,152-parameter network has separate outputs for seven pixel classes (six colors and background), face centers and corner offsets. Each 160 × 160 training scene starts with legal turns or a solved cube. The renderer varies orientation, scale, crop, sticker insets, plastic colors, occlusion, blur, highlights, compression and illumination. Some scenes have no cube. The occluders approximate fingers, with no anatomical hand model. The generator masks hidden stickers. It supplies corner labels only for sufficiently visible, intact faces.

The first prototype drew faces on hands and clothing. We added textured distractors, grouped finger shapes and compression, and removed a texture difference that could leak the foreground mask. We corrected face visibility to stay fixed under image cropping. The final run used 7,000 batches of 32 scenes with seeds 71,000 through 294,999. The recordings were used to diagnose failures and compare designs. They are development data, and none supplied training pixels. The scripts and commands are in the [training guide](README.md#train-and-evaluate-the-experimental-reader).

### Transfer results

On 512 new simulated scenes (seeds 0–511), 662,448 of 714,412 visible sticker pixels received the correct color at the sampled resolution. Of the 733,787 pixels called a sticker, 90.3% had the right color. A 0.6 cutoff allows abstention. We matched 506 of 991 proposed grids against 861 targets. The scorer matches each target at most once and allows a root mean square corner error up to 10% of the square root of its area. Real backgrounds, skin and narrow faces can still attract false corners.

In a separate 20-turn animation, exact projected grids and learned grids both produced the full move history. The existing detector reached 19 turns. The test uses an independent projection, a black background, known colors, pauses, two grip changes, an undo and an unfinished twist that reverses. The exact-grid control supplies no corners during partial twists. No variant receives the move sequence. This is a controlled diagnostic with no hands.

On the [seven other camera views](#turn-previews-and-camera-coverage), with the same portrait crop, the existing detector produced 149 geometric fits and 27 direct views in 280 frames. Learned corners produced 165 fits and 24 direct views. Extra fits can include false grids. On the 30 marked sticker points from `079b18ce`, the existing detector and color reader scored 26 correct and four unknown. Changing the corners alone yielded 18 correct, one wrong and 11 unknown. Raw color predictions at the supplied coordinates yielded 28 correct, one wrong and one unknown. Supplying the point coordinates bypasses localization. It cannot establish that the network placed a sticker on the correct face.

Here are the final layout scores on `bef12b32` after independent known starts. The first two runs share the same calibrated color reader. The last run fills unknown noncenter stickers on directly observed grids only. It requires high average network confidence across a patch and rejects rival votes, poorly visible patches and inferred whites.

| Reader | Single turns | Pairs | Triples |
| --- | ---: | ---: | ---: |
| Existing detector | 21/26 | 14/22 | 13/24 |
| Learned corners | 11/26 | 8/22 | 8/24 |
| Existing detector plus supplementary colors | 21/26 | 14/22 | 14/24 |

The extra triple recovered the layout. Exact histories stayed at 21, 13 and 10. The uninterrupted replay failed to acquire the starting grip. The [nine continuous recordings](#reproduce-continuous-sequence-checks) showed the risk of additional votes. Initially one of 41 updates failed the reference check on `0565`. Withholding new white labels removed that error on the same development data. We replayed the cached measurements with those labels and votes restored to their original values. Both readers then matched 41 updates and reached the same last verified turn in each clip. The extra colors recovered more intervening moves on `4477`, reducing its gaps from three to two. No continuous solve finished. This is a reason to keep the experiment offline until we have independent validation.

To repeat the nine-clip comparison, keep the cached corners from the continuous tests. For each clip, rerun `tests/check_camera_replay.py` in the training environment with the same cache, a fresh output file, `--clip "$clip" --estimate --learned "$model" --cuda`, then run `tests/check_stream.py` on that output with `--estimate`. For the reported results we used GPU-extracted baseline corners for the video replays and the seven views. The 20-turn control uses CPU baseline inference.

## Real-world tracking checks

### Can the network read a sticker when it knows where to look?

We continued the [synthetic reader](#synthetic-perception) from commit `0594e4c` with 57,600 new renders including colored seams, side shadows, pale yellow plastic and more varied finger shapes. The final stage used 25,600 more renders and 12,800 augmented samples from 24 manually marked crops from two local recordings. The annotations mark individual sticker interiors and background points. The marks and weights remain local. See [fine-tuning on local crops](README.md#fine-tuning-on-local-crops) for the training procedure. A fresh run uses the updated renderer from the start.

Two other recordings supplied development and evaluation points. Each has 36 sticker and 12 hand points across 12 frames. These are small samples from a familiar setup, with earlier experiments on the same sessions. The evaluation recording was excluded from training and model selection.

| Reader | Development colors at known points | Evaluation colors at known points | Evaluation hand points rejected | Evaluation colors using proposed corners and the ordinary color reader |
| --- | ---: | ---: | ---: | ---: |
| Original synthetic | 30/36 | 28/36 | 11/12 | 19/36 |
| Extended synthetic | 32/36 | 33/36 | 11/12 | 27/36 |
| Mixed | 33/36 | 36/36 | 11/12 | 24/36 |

The existing detector and ordinary reader got 25/36 at evaluation, with ten unknowns and one wrong sticker. On seven other camera views the mixed model fitted a plane on 177/280 frames, with only 19 direct grips. The original detector had 149 fits and 27 direct grips. The mixed model's corners followed all 20 turns in the controlled render. Knowing a sticker's position eliminates much of the real camera problem.

### What survives a missing face?

We withheld one of two observed faces in 517 frames across two webcam recordings. We also disabled optical flow, kept the first detection and used a fixed palette because the webcam calibration expires. A match requires the same center and all four corners within 20% of the square root of the withheld face area, allowing cyclic corner order. The reference here is another detector reading. These trials measure agreement on artificially interrupted clear views.

| Recovery strategy | Match | Disagreement | No projected neighbor |
| --- | ---: | ---: | ---: |
| Existing grid transfer | 355 | 27 | 135 |
| Transfer first, then short 3D forecast | 368 | 33 | 116 |

A first attempt refitted depth from a single plane. It often replaced a good transfer with a worse estimate. The opt-in forecast preserves successful transfers and uses the size and roll of the remaining face to update the recent pose. It requires a second center and an outer edge in the current image. The ordinary webcam mode keeps the existing geometry.

### Continuous recordings

The [paired benchmark](README.md#compare-continuous-recordings) checks each changed layout against the next matching 54-sticker reference and checks any named turns against the intervening sequence, grouping turns of the same face. Scoring stops at the first unmatched update. “Through” sums the last verified reference indices. It includes skipped history. Neither that sum nor the fraction of verified updates measures move recall. The tracker receives the initial state and camera observations. Only the scorer reads the move log.

The development set combines the [nine continuous recordings](#reproduce-continuous-sequence-checks) with `bef12b32`. Filling missing labels with the mixed model added 8,083 readings but lost one verified update. Restricting the network to finding a missing neighbor added two frames with multiple detected grids in 12,457 frames. The existing detector remains the live reader. The candidate below uses the optional forecast, the learned neighbor check and the new path checks. We used GPU-extracted corners for both sides.

The first test on `64b5`, `650b` and `9d59` gave both versions 59 verified updates out of 60. On `64b5` the tracker issued F′ after missing U U. Several direct frames supported U2 F′ and contradicted the single turn. We added a check that delays the single when the same legal pair explains three recent contradictory views. That suppresses the false update without recovering the missing turns. The three recordings now count as development data. We reserved two further clips for a fresh comparison.

| Clips | Logged turns | Baseline verified / issued | Candidate verified / issued | Candidate through | Candidate history gaps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ten development clips | 895 | 41/41 | 41/41 | 67 | 7 |
| Three clips after the correction | 235 | 59/60 | 59/59 | 107 | 16 |
| Two fresh clips, `6eb1` and `7dfc` | 172 | 2/2 | 2/2 | 3 | 1 |

On the fresh clips, both systems stopped making progress early. In `7dfc` the reader found multiple direct grids in 1,087 of 1,381 frames, but only 125 frames had a unique grip from the centers and at least ten readable stickers. It issued zero updates. The paired report separates these counters as `two_direct` and `registered`. They cover the entire video, including frames past any rescan request.

On `bef12b32` with a fresh known start per window, the candidate matched 21/26 single-turn layouts, 14/22 pairs and 13/24 triples. Exact move histories were 21, 13 and 10 respectively. In controlled tests the path check distinguished L R from R L across dropouts when the intermediate views repeated. With the middle hidden it kept the ambiguity. It did not recover additional named paths on these continuous recordings. None of the 15 solves completed.

## Training with public solve logs

[Reproduction and attribution](README.md#train-with-public-smart-cube-recordings). We used 12 training recordings, three development recordings and four new test recordings from Cubed Data V1. These are different videos of one solver and one cube. The split isolates the new training stages. The earlier tracking experiments influenced our design, and we do not know the full training history of the external detector.

### Automatic labels

We replayed the sensor moves from each known start and checked that each full session ended solved. To align video and sensor clocks we compared visible sticker colors against the reconstructed layouts, minimizing disagreement across compatible rotations and searching offsets in 20 ms increments. The two halves of each training clip independently picked offsets within 20 ms of each other. The estimated offsets ranged from 60 ms to 6.18 s. On the development clip with independent frame numbers, the estimated offset differed by 40 ms. The other alignments are estimates. They use baseline visual measurements, which can bias the timing comparison.

The geometry stage accepted 992 crops, 2,262 face outlines and 13,141 visible sticker marks. The existing detector proposed corners. The known layout helped select a unique orientation and mask conflicting or covered stickers. These are automatically filtered training examples. They can inherit the original detector's errors. We kept 100 ms clear of each transition and spaced crops by at least 200 ms. No evaluation recording contributed training crops.

### Recent turn activity

The two classifiers saw 13,930 camera samples with 1,038 transitions inside the aligned training videos. We trained for 12 epochs each. Both use the latest 64 × 64 crop from a camera-only detector. The eight-frame network also sees seven consecutive image differences. No future frame enters the prediction. The target is whether a logged turn occurred within the preceding 133 ms. We counted positive frames at probability 0.5 or higher. Two quick turns can share one positive interval.

| Input | Development F1 | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Current frame | 0.383 | 43.1% | 34.6% | 0.384 |
| Eight frames | 0.716 | 69.2% | 66.7% | 0.679 |

The eight-frame model identified 1,082 of 1,621 positive test frames across 6,893 samples. It supplies timing evidence only. It cannot tell which face turned, in which direction, or how many times. The test clips have 413 events inside the aligned sample intervals. The existing continuous scorer uses a duration cutoff in sensor time and retains 414 events. We kept that scorer unchanged for comparison.

### Does the tracker recover more layouts?

The experimental replay tries a missing neighbor and allows a missing center on an already measured grid when two quiet consecutive readings agree. It excludes white, weak network scores, conflicting palette votes and projected grids. The same move estimator runs on both sides. No activity prediction enters the move list.

| Four test clips | Existing reader | Combined reader |
| --- | ---: | ---: |
| Frames with a unique grip and at least ten stickers | 1,310 | 1,333 |
| Correct single-turn endpoints | 27/108 | 29/108 |
| Correct two-turn endpoints | 22/99 | 23/99 |
| Correct three-turn endpoints | 15/103 | 15/103 |
| Verified updates from uninterrupted starts | 8/8 | 8/8 |
| Complete solves | 0/4 | 0/4 |

The short tests supply the starting layout and allow up to 600 ms before and after a sequence. They exclude crowded boundaries and overlap, so the counts describe these windows only. Both readers failed to establish a starting grip in 113 of 310 windows. The combined reader produced one more incomplete or incorrect triple endpoint. On uninterrupted video the last verified turn indices summed to 11 for both readers. A correct update can skip unknown history. On the two local webcam spot checks the new network read 29 and 35 of 36 colors at supplied points, down from 33 and 36. The learned components remain offline.

### Independent geometry spot check

We manually marked 60 visible stickers, 12 hand points and seven approximately intact face outlines on frames at one quarter, one half and three quarters of each test video before viewing point predictions. A match requires corner RMS error within 10% of the square root of face area. For the control, repeat the 1,600-step reader command from the same local checkpoint and replace the training manifest with the original 24 local crops. The combined run adds the 992 public crops, weighting public and local annotations about 3 to 1. Both runs use the same synthetic seeds, learning rate and number of steps. The marked positions are excluded from training.

| Reader | Correct colors at supplied points | Correct colors with its corners and ordinary color sampling | Matched outlines |
| --- | ---: | ---: | ---: |
| Existing detector | — | 36/60 | 6/7 |
| Previous learned model | 58/60 | 32/60 | 3/7 |
| Extra training with local and synthetic examples | 58/60 | 29/60 | 3/7 |
| Extra training with public, local and synthetic examples | 59/60 | 33/60 | 3/7 |

The combined network called one hand point a sticker. The control rejected all 12. The public crops helped a little on this small sample. The existing detector still located more of the marked faces.

## Continuous layout recovery

[Run the experiments](README.md#independent-corners-and-continuous-recovery). We kept the 12 training, three development and four test recordings from the previous experiment and added three evaluation recordings, `ae22`, `c228` and `c5cc`. All come from the same public collection. Recording-level separation tests transfer to another session with a familiar solver and camera setup. The results say little about a new player or webcam.

### Independent corner targets

We selected relatively quiet frames using the training logs, marked six or seven shared vertices by eye and inspected the fitted outlines. We kept 60 faces across 21 frames from all 12 training videos. We fit a rigid cube using several candidate focal lengths and required all marked faces to fit within 6.5 pixels RMS. Partly hidden corners are estimates. The fitted depth is in sticker widths and depends on the assumed camera intrinsics.

Starting from the same synthetic and local checkpoint, we ran 1,200 additional steps with the same seed. The control used synthetic images throughout. The other run replaced one third with augmented public geometry examples. Neither run used detector proposals as public corner targets.

| Check | Control | Independent corners |
| --- | ---: | ---: |
| Manually marked public outlines matched | 3/7 | 4/7 |
| Public stickers read using predicted corners | 29/60 | 31/60 |
| Stickers read on two local recordings | 40/72 | 41/72 |
| Synthetic faces matched | 489/866 | 477/866 |

The existing detector matched 6/7 public outlines. We kept its measurements for all the turn and layout tests below. The geometry experiment remains separate.

### Layer and direction

We trained on the most recent logged quarter turn within 133 ms of each positive sample. A ten-frame network receives the current 64 × 64 image and nine frame differences. It scores 12 quarter turns with additional losses for the face and direction. For the supplied-time diagnostic we score one sample after the first frame at or after each aligned event, clamped to the end. For camera timing we trigger after two positive activity samples, then wait for the activity to drop before rearming. We match triggers to logged events in order, once each, within 133.34 ms, independently of the predicted turn.

| Measurement | Four test videos | Three fresh videos |
| --- | ---: | ---: |
| Most common training turn, supplied timing | 95/413 | 53/311 |
| Correct layer, supplied timing | 220/413 | 158/311 |
| Correct direction, supplied timing | 364/413 | 278/311 |
| Exact turn, supplied timing | 203/413 | 149/311 |
| Camera triggers matched in time | 316/350 | 238/259 |
| Exact camera proposals among all logged turns in range | 166/413 | 117/311 |

Direction transfers more reliably than layer identity. A 180° turn may produce two rapid sensor events and a single camera trigger. The search still considers all six half turns.

### Uninterrupted replays

The experimental search keeps up to 512 distinct legal layouts. A burst of activity opens alternatives including no change. Repeated sticker conflicts can also trigger a search. A single face can rank candidates across plausible orientations. A provisional update needs at least three compatible direct readings with a unique grip, at least 13 repeated stickers and three repeated changes. Up to three expansions, the search checks rivals exhaustively from the last supported layout. Longer gaps require at least 17 repeated stickers and a cost margin within the retained set. This can still miss the true layout. Alternate candidates survive an update, so a later clear view can revise it. A controlled test demonstrates a revision at 30 fps. No revision of an already emitted update occurred on these videos.

We checked all 54 stickers at the first sample at least 200 ms after a turn when the next turn was at least 80 ms beyond that sample. This excludes crowded boundaries. The existing preview counts as unavailable after a rescan, affecting 102 of 247 test and 87 of 199 fresh checkpoints. The experimental search continues guessing even when uncertain. These are **internal estimates**. Displaying every guess would show many wrong layouts.

| Ranking evidence | Development | Test | Fresh |
| --- | ---: | ---: | ---: |
| Existing tracker preview | 1/149 | 8/247 | 9/199 |
| Activity and stickers | 93/149 | 57/247 | 118/199 |
| Also use predicted direction | 91/149 | 103/247 | 62/199 |
| Also use full turn scores in place of direction alone | 86/149 | 117/247 | 119/199 |

For the full turn scores, 46 times across the seven evaluation clips an incorrect checkpoint was followed by a correct one. The gain was uneven. On the fresh clips the same search scored 0/35, 94/120 and 25/44. In the first clip, the correct first turn was still among the candidates at 200 ms, but the leader caught up only after a clearer view around 480 ms. Several rapid turns followed.

We scored emitted changes separately. The existing tracker made 35 changes across seven evaluation videos, all matching at their aligned timestamps. The full-score search proposed 61 provisional changes. Of those, 60 matched at the timestamp and all 61 matched within ±80 ms, allowing for camera and sensor clock uncertainty. Two clips accounted for 55 of the 61 proposals. A correct layout says nothing about which intermediate moves were seen. The webcam continues to use the existing tracker while we investigate the low coverage and test transfer to different setups.

## Partial views and rapid turns

[Reproduce the comparison](README.md#partial-views-and-rapid-turns). Each replay starts once from a known layout. The same detector, camera crops, activity network and quarter-turn classifier feed all five variants. We used three development recordings for the initial changes, then checked the seven recordings from the previous batch. One fast sequence lost the correct candidate at a width of 512. We used the seven replays to choose a wider search and check the verification rules. The three new recordings (`ca3e`, `daa1`, `e0ee`) stayed out of those decisions. They come from the same public collection and solver.

**Partial views.** When centers are hidden, score the visible stickers of connected planes under all 24 cube orientations. A separate measured plane can contribute a capped score across possible rolls even when it fails the joint fit. Projected grids never contribute. An ambiguous earlier view can corroborate stickers seen directly in the current frame only when at least seven agree in one orientation and every other roll conflicts at least twice. This comparison uses the observed colors alone. An update still requires a current unambiguous grip, three compatible observations spanning at least 65 ms, at least 13 repeated stickers and at least three repeated changes. After a long gap, a view with only 14–16 repeated stickers requires a fourth compatible observation and a larger lead over the next candidate.

**Rapid turns.** Sustained activity can open another possible turn after 120 ms, with at least 90 ms since the last search expansion. A weak trigger favors staying put. Reducing the weight of overlapping classifier predictions helps preserve alternative layers. The search keeps half turns available. Estimating the layout after two turns does not establish the order of those turns.

### All 54 stickers correct at the checkpoint

These are internal estimates 200 ms after a logged turn, with the same boundary exclusions as the previous comparison. A rapid checkpoint follows another logged turn by less than 280 ms. The partial subset has some usable sticker evidence and no unique center registration at the checkpoint. The subsets overlap. A later correct checkpoint can follow an earlier loss of tracking.

| Variant | Previous seven | New three | Partial across ten | Rapid across ten |
| --- | ---: | ---: | ---: | ---: |
| Previous search, 512 layouts | 236/446 | 47/167 | 156/416 | 70/214 |
| Capacity alone, 1,024 layouts | 236/446 | 47/167 | 156/416 | 70/214 |
| Partial views, 1,024 layouts | 348/446 | 135/167 | 313/416 | 161/214 |
| Rapid turns, 1,024 layouts | 259/446 | 83/167 | 194/416 | 104/214 |
| Both, 1,024 layouts | 353/446 | 128/167 | 313/416 | 164/214 |

Partial views supplied most of the gain. The combination led on rapid checkpoints overall, while partial handling alone did better on the new recordings, including their rapid subset (69/81 versus 64/81). The combined approach improved every one of the seven earlier clips. On `ae22` it reached 20/35 from 0/35 and still lacked enough evidence for an update.

### Provisional changes

| Variant across ten videos | Proposed | Exact at aligned timestamp | Within ±80 ms |
| --- | ---: | ---: | ---: |
| Previous search | 80 | 79 | 80 |
| Capacity alone | 80 | 79 | 80 |
| Partial views | 146 | 142 | 145 |
| Rapid turns | 92 | 88 | 92 |
| Both | 130 | 125 | 129 |

The combined search emitted no changes on three recordings. On the seven earlier clips, 88 of 89 proposals matched at the timestamp and all 89 matched within the tolerance. On the three new clips those counts were 37 and 40 out of 41. We retained the mismatch in the score. At 21.958 s on `e0ee`, the proposed layout matched the state after move 64. The reference assigned moves 64 and 65 the same timestamp of 22.142 s. Visual inspection showed separate turns, with an intermediate pose visible between them. That makes the timing reference uncertain.

The partial-only search produced more supported changes and was slightly stronger overall (483/613 versus 481/613). The [optional webcam comparison](README.md#compare-two-trackers-live) uses the combination by default to test rapid turns. Use `--partial-only` to try the other variant. The original tracker still supplies all move labels. These recordings cannot establish live performance or transfer to another camera setup.

## Live preview

The [webcam comparison](README.md#compare-two-trackers-live) keeps the original tracker on the left and tests a faster preview on the right. We compared several ways to select the right cube's layout from the same search. The stricter check above still takes priority when it accepts a change. Between updates, the preview can show a tentative layout.

For the initial tentative preview rule, the same legal layout must lead for at least 65 ms with a score advantage of at least four. This threshold is specific to the search. The current reading must fit the leader. We check up to eight frames from the last 180 ms for two readings where a possible orientation fits the leader and every possible orientation conflicts with the displayed layout. Red versus orange alone cannot establish that conflict. With a unique grip, several weak color readings at an undecided sticker can supplement one clear reading. Projected grids contribute no color evidence. An ambiguous sequence can rule out the previous display while leaving multiple possible replacements.

The nearby layout check also tests the last supported layout and its one-turn and two-turn neighbors independently of the ranked search. It needs three compatible readings spanning at least 90 ms, at least 12 repeated stickers and three changed stickers beyond red/orange confusion. Partial readings must single out a unique roll and layout among the starting point and its single turns. In this check a two-turn proposal needs three direct views and at least 14 repeated stickers visible together in the latest direct view. Only the right preview can change this way.

The joint check compares zero, one and two turns across the four possible rolls when two measured planes have one usable center. A recent two-center grip favors nearby rolls for up to 550 ms. The advantage decays with time. A proposal needs three readings spanning at least 65 ms, ten repeatedly observed stickers and three changed stickers beyond red/orange confusion. The displayed layout must fail under every roll. A strong conflicting leader that fits the readings blocks this shortcut. The repeated-reading rule now also checks for multiple changed stickers before leaving a supported layout. Three clear views can restore the supported layout sooner after an undo.

The patch check samples 25 points per sticker. Shared edges can locate a thin neighboring strip even if the second outline is too distorted to improve the angle. The check compares legal layouts within two turns of the last supported layout. With a solved start and a short sequence, three previously seen stickers changing together can be enough for a tentative update. Weaker observations need repeated agreement. A single plane cannot justify replacing a turn with an unrelated one. For a scrambled start or a more complex supported layout, the main search must also favor the patch proposal and at least ten stickers must be readable.

[Replay these ten recordings](README.md#partial-views-and-rapid-turns) with `--preview --captures local-data/cubed-v1/captures`. The first two columns score the last selected layout, including when held, using the same 200 ms checkpoints as above. The last two score the new layout each time the selection changes. All four comparisons require all 54 stickers to match.

| Experimental display | All checkpoints | Rapid subset | Exact at change | Within ±80 ms of change |
| --- | ---: | ---: | ---: | ---: |
| Stricter updates only | 50/613 | 8/214 | 125/130 | 129/130 |
| Initial tentative previews | 163/613 | 65/214 | 356/366 | 362/366 |
| Also recheck nearby layouts | 174/613 | 67/214 | 374/384 | 380/384 |
| Also rank grip and layout together | 177/613 | 68/214 | 375/385 | 381/385 |
| Also sample exposed sticker patches | 186/613 | 68/214 | 385/396 | 392/396 |

The patch check gained nine checkpoints overall. The rapid subset stayed level and the preview still missed 427 checkpoints. Four changes missed the timing window in each preview variant. High agreement at the moment of an update can coexist with long periods showing an outdated layout. The internal leader changes much more freely than either display. A preview never writes a turn to history.

The input crop for the motion and turn networks follows the median of the last 15 measured face spans, scaled by 2.6 and limited to 160–384 pixels. On these videos it stayed at 384 pixels. All rows use cached grids and model inputs from the same ten previously reviewed clips. The last row additionally samples the source video at measured grid locations. It cannot recover an outline missing from the cache. The streaming comparison also rechecks green patches that calibration labeled yellow or left undecided. This uses the camera pixels, skips centers and leaves the original reader unchanged. The public benchmark does not test that green correction, the correctness of the 3D angle or the accuracy of mid-turn animation.
