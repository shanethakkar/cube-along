# CubeAlong

CubeAlong aims to help a beginner solve an ordinary 3×3 cube with a phone or webcam. The goal is a free tool with a 3D view aligned to the player, a guided solve mode and a learning mode that gradually reduces hints.

Start with the [turn-and-pause webcam check](#turn-and-pause). Separate tools let you inspect color detection against a sensor reference or replay synthetic turns from controlled angles. Lessons are still ahead. See the [tracker comparison](COMPARISON.md) for optional offline decoders and their limits.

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

## Turn and pause

Use this check for beginner tracking work. It runs one state tracker with one player-facing 3D view. The other webcam modes below are diagnostics. Public fast solves remain useful stress tests. Judge changes to beginner tracking on independently reviewed slow turns.

Install the tracking dependencies and face model above, Tk with ImageTk, and FFmpeg with libx264. A regular solved 3×3 with [standard center colors](#starting-from-a-six-face-scan) is enough. Add `--cuda` when using the GPU environment.

```bash
.venv/bin/python -m cubealong.practice --device 0
.venv/bin/python -m unittest discover -s tests -p 'test_practice.py'
.venv/bin/python -m unittest discover -s tests -p 'test_strips.py'
```

1. Put a light in front of you. Click **Start camera**. The app requests 1920 × 1080 MJPEG at 30 fps and shows the delivered size during framing. Only the central 432 × 768 pixels are used. Smaller sources are cropped and resized.
2. Roll the solved cube to show all six colors in any order. Confirm the swatches and click **Check framing**. Point a corner toward the camera, with fingers near the edges. Keep the whole cube inside the box.
3. Click **Record when ready**. You can cancel while waiting. After a two-second countdown the test starts once two adjacent centers fit together with ten readable stickers, sufficient size and light for 400 ms. The calibration and setup stay in memory.
4. Follow the timer even if the display falls behind. Hold still, turn red and undo, turn white halfway twice with a pause, regrip without twisting a layer, then deliberately turn green when the lesson asks for red and undo green. Directions are as seen looking straight at the named center. The tracker receives only images, measured grids and timestamps. The prompts never choose or veto moves.
5. The camera stops after about 46 seconds. **Stop camera** or **Stop recording** ends the test early and leaves a partial clip excluded from evaluation. Video may include a face or surroundings. Silent video, observations, prompts and reviews stay under the ignored `recordings/practice/` directory. Nothing is uploaded.

### Review and score

Click **Review video** after a completed run or reopen its directory below. The reviewer shows the raw crop without cues or predictions. Use the slider and frame buttons. Mark the first moving frame and the first settled frame, then click the actual center and direction. For no turn, select **Still** or **Regrip only**. Mark hidden, multiple or boundary-spanning actions **Unclear / multiple**. Each choice saves immediately in `labels.json`. Use **Previous** to correct it. A prompt alone never supplies a label.

```bash
.venv/bin/python -m cubealong.review_practice recordings/practice/development/CHECK_FOLDER
.venv/bin/python -m cubealong.baseline
.venv/bin/python -m cubealong.baseline --source state
.venv/bin/python -m cubealong.baseline --source settled
```

For a future test on new footage, aim for ten complete trials across several lighting conditions and grips. Existing recordings can also be scored using the replay check below. Every fifth completed run is reserved in `holdout`, assigned before capture. Review those clips the same way and leave them out of tuning. The default score reads only development sessions. Use `--split holdout` for a final evaluation after fixing the tracker and thresholds. These clips share a person and camera, so a separate setup is still needed to test generalization.

- **Exact turn rate** counts one confirmation matching the reviewed face and direction, from onset through the rest of that interval. Two quarters fail a half-turn check. Earlier, extra or different commits count as incorrect. No commit is a miss. Unclear and unreviewed intervals are reported separately.
- **Mistakes** include false moves on holds and regrips, plus how often a mismatch with the request was followed correctly or the requested move was reported. Center codes are fixed in the log even when the on-screen letters change with the grip.
- **Timing** reports confirmation frame time minus reviewed settle time on exact turns. Negative values mean the confirmation came before settling. This excludes exposure, processing and display delay. Frame rate, processing through the 3D update, gaps, fresh poses and stale poses over 300 ms describe the original run.
- **Jitter** estimates frame-to-frame rotation in degrees on successive fresh poses during reviewed holds. Grid jitter compares nearest sticker dots on matching measured centers after subtracting translation. Both can include hand movement. Check pair counts and stale frames alongside these values.
- **Replay** uses the original confirmed events by default. The state option reruns the current practice tracker and the settled option reruns the original slow-turn tracker. Both run continuously from the logged measurements and motion, starting solved. Live timing and jitter metrics still refer to the original recording. A changed detector needs a separate video replay or new capture.

### Replay reviewed recordings

To evaluate existing unscripted footage, mark disjoint intervals while viewing the original video without prompts or tracker output. Use a local JSON array of sessions like this one. Times are in milliseconds from the start of the recording. Paths are relative to the manifest. Keep the manifest, videos and logs under `local-data/`.

```json
[{
  "video": "trial/camera.mp4",
  "log": "trial/frames.jsonl",
  "split": "development",
  "windows": [
    {"start_ms": 500, "end_ms": 2500, "action": "hold"},
    {"start_ms": 2500, "end_ms": 4300, "action": "F'", "settled_ms": 3150},
    {"start_ms": 4300, "end_ms": 6500, "action": "regrip"},
    {"start_ms": 6500, "end_ms": 8000, "action": "unclear"}
  ]
}]
```

Use a solved start and one logged observation per line with `frame`, `ms`, `faces` and `flow`. Use `video_frame` to supply an aligned zero-based index if an old log has dropped video frames. A session can specify `"cool": true` when the scanned white indicated cool light. Practice replay optionally accepts `outlines` on each row, a list of measured detector scores paired with their four corner coordinates. Without these it uses the measured face boxes. Reserve sessions with `"split": "reserved"` before comparing results.

```bash
for source in settled temporal state matched practice; do
  PYTHONPATH=. .venv/bin/python tests/check_reviewed.py local-data/sessions.json --source "$source"
done
```

Recognition runs continuously through unlabeled time. Each scored turn window starts just before visible motion and ends before the next action. A match requires exactly one confirmation of the right center and direction. Holds and whole-cube regrips count false confirmations separately. Unclear intervals and gaps are excluded, and their confirmations are reported as unscored. `matched` reads the wider sticker patches on existing measured outlines. `practice` uses available detector outlines for faces the original reader skipped. It checks for repeated evidence of a single turn when the state tracker has yet to confirm a change. Add `--split reserved` after freezing changes.

The color check compares staying still and 18 legal moves across every grip consistent with the visible centers. It needs four supporting frames over at least 120 ms and three distinct changed stickers seen repeatedly. If a regrip explains the reading, the check clears its evidence. When one face remains, this check accepts only a uniform reading explained by the same turn under every roll.

Practice also follows sticker positions from a recent two-center grip. It matches the measured face corners between frames, even when the detector changes which corner comes first. Two measured planes can continue the tilt with one covered center. A single matched outline can continue roll. The 3D view marks these views as partial. The sticker reference expires after a gap of 300 ms or 3.5 seconds without a direct grip.

A row or column sliding relative to the rest of the grid can support a quarter turn. At least two positions on that strip must match the previous layout before the slide and show changed colors repeatedly afterward. Three readings spanning at least 80 ms must each distinguish that turn from staying still and every other single turn in the tracked grip. A moving finger or an outline alone cannot supply the colors. Practice video replay recomputes optical flow on the same grids used for recognition. A recorded practice trial already stores this motion for `cubealong.baseline --source state`.

On nine local recordings, six were used for development and three reserved for this comparison. The latter had been used in earlier work. The review covered about 792 of 1,164 seconds. Timing is approximate and the labels are visual estimates. Two early logs needed reconstructed measurements. One dim recording used detector outlines regenerated with a reconstructed white reference.

| Reader and tracker | Development exact / 112 | Reserved exact / 47 | Reserved exact by 500 ms | False moves in 25 reserved holds and regrips |
|---|---:|---:|---:|---:|
| Settled | 45 | 20 | 17 | 1 |
| Temporal | 54 | 23 | 20 | 2 |
| Original state | 53 | 28 | 22 | 3 |
| State with current reader on measured faces | 68 | 37 | 31 | 3 |
| Previous practice (commit `5d84d00`) | 82 | 37 | 31 | 3 |
| Practice with sticker tracking | 94 | 37 | 31 | 4 |

Across the same 159 labeled turn windows, exact matches increased from 119 to 131 and misses fell from 38 to 25. Incorrect windows rose from two to three. In one four-turn sequence the new tracker caught two quarters and then reported a half turn after missing the next quarter. Exact matches by 500 ms increased from 104 to 117. The 90th percentile delay among correct turns fell from 667 to 544 ms. These times compare confirmation frames with approximate visual settle times. They exclude camera and screen latency.

All twelve additional matches came from five development recordings. The reserved recordings still had ten misses. Across all nine recordings false confirmations during the 28 labeled holds fell from two to zero. Those in the 27 labeled regrips rose from four to five. The new version reported 91 moves outside scored intervals, up from 89.

A second visual review found three turns in two intervals labeled as regrips, including the additional confirmation above. The table retains the original labels. A separate comparison with corrected intervals gave 120 and 134 exact matches out of 162. Those corrections followed inspection of the results and are exploratory.

## Check a webcam locally

After installing tracking dependencies and downloading the face model, run the probe on a desktop with Tk and Pillow's ImageTk support. For the CUDA setup below, use `local-data/gpu/bin/python` in place of `.venv/bin/python` and add `--cuda`. The camera stays off until you click **Start camera**. The preview uses the center of the image without mirroring. Use an ordinary 3×3 with the [standard center colors](#starting-from-a-six-face-scan).

### Free rotation for a solved cube

```bash
.venv/bin/python -m cubealong.probe --device 0 --rotate --baseline --estimate
.venv/bin/python -m unittest discover -s tests -p 'test_webcam.py'
```

Start with a **solved** cube. Point one corner toward the camera so three sides are visible, then roll the whole cube to show the opposite corner. Keep the layers fixed. Any order works. A green outline means the face looks uniform. The scan needs a few clear frames of each color. If a swatch stays empty, tilt that side into view. The window names the remaining colors when three or fewer are missing.

You can continue as soon as the six swatches look right. Rotating a little farther lets the scan refine them. It compares repeated readings at different tilts, favors unobstructed stickers and keeps up to four alternate shades per color. For white it can use five matching outer stickers even when a logo obscures the center. Click a swatch to clear just that color and sample it again.

Confirm the cube is solved to begin the turn check. This freezes the palette so a tracking error cannot change the calibration. Free rotation assumes a solved layout. It cannot verify a solve or read a scramble. Use **Start over with guided scan** for a scrambled cube or if colors are hard to distinguish. Switching modes clears the current scan. Both modes keep calibration in memory and leave recording off.

### Guided scan for a solved or scrambled cube

```bash
.venv/bin/python -m cubealong.probe --device 0 --scan
```

1. Start with white toward the camera and blue on top. For each prompt, show the requested center with the indicated neighbor above it. Rotate the whole cube without twisting a layer. Keep the face upright and visible. The outline follows the face and captures it automatically after a short steady view. Amber dots point to unclear readings.
2. Repeat for all six sides. Compare the six small grids with your cube. Click a grid to retake just that face. The app requires a physically possible state. A legal scan can still be wrong.
3. Click **Check a turn**. Tilt the cube so two or three faces and their centers are visible. Wait for **Grip found**. Turn one face a quarter turn, wait for the estimate, then undo it. After returning to the starting state, cover the cube for one second and reveal it without turning a layer.
4. Compare the dots and turns with what you did. Hollow dots mean unreadable stickers. If the view disagrees, show another side and hold still. Restart the scan if the state stays unclear.

If the outline never appears, click **Use fixed guide**. Line up a sticker under each dot and press **C** to capture the face. Press **A** to restore automatic capture.

Omit both `--scan` and `--rotate` for a quicker check that assumes a solved cube and uses preset lighting profiles. The guided scan measures all six center colors for the current session. If two or more white stickers agree that the lighting has shifted, the calibrated reader can retry unclear pixels on that face. It samples four strips around each center to avoid logos, both during scanning and when checking turns. A large logo or glare across the rim may still interfere. See the [webcam experiments](COMPARISON.md#slow-webcam-turns) for results and limitations.

The middle panel shows the estimated 54-sticker layout after the tracker finds your grip. **Your view** assumes a front-facing camera opposite you, with a slightly raised viewpoint to reveal the top and right edges. **Camera view** shows the side facing the lens, in the same orientation as the preview. The three center labels below the model always refer to your grip. The model follows observed changes of grip and animates confirmed turns. With `--estimate`, it can also preview a moving layer.

**Following a partial view** means the display can follow the roll of a familiar face while holding its last tilt. The model smooths small changes in angle and waits for a second reading before accepting an abrupt jump. This display filter adds no evidence to the turn detector. **Holding last grip** freezes the last reliable orientation. Show two centers again to recover after a gap. A missed turn can leave the remembered layout wrong even when the grip is right.

The on-screen history uses the nearest grip at confirmation. For example, turning the orange center when it is on top displays `U`, even though the terminal and recording use the fixed orange code `L`. Past labels stay unchanged after a regrip. Two turns recognized together use the same grip. A question mark means the relative face was unclear. Read clockwise and counterclockwise looking directly at the turning face. **Check mismatch** means the estimated sequence differs from a quarter turn and its undo. The tracker can misread the face or miss a turn. It does not use the instructions as evidence.

Pause between outer-layer turns. The webcam check follows the cube's orientation through brief obstructions and compares observations with legal moves. It can sometimes recover two different turns if it saw the intermediate position. Several turns under cover can still produce misleading results. Repeated views with two adjacent centers and at least ten visible stickers are needed for confirmation. The last frame can show less if earlier measurements were strong.

Small movements of a row or column can support a turn already indicated by the stickers. A hand sliding across the cube can create similar motion. The probe keeps the previous grayscale frame in memory for this check. The calibrated reader also checks for glare on a center and a red cast on a patch that might be a fingertip. **One center visible** means the grid pattern or a recent grip is helping place a partially covered face. Show both centers again if the estimate stalls.

After a scan, a small angled side can supplement one larger face if its sticker centers are far enough apart in the image. The two grids must fit the same physical cube. A narrow strip of color may still be too thin to place the stickers. If the first fit fails to attach a second face, the probe retries with a longer focal length for the cropped image. Brief uncertain views can keep the last instruction on screen for 250 ms. Amber and the visibility label indicate the current uncertainty.

**Possible** is a hint. It never changes the cube or adds a move to the history. An amber ring marks a reading that conflicts with the closest legal state. The conflict could be a color error, hidden sticker or missed move. Tilt the cube to show more of the changing row. The check combines compatible views over half a second. When possible it names two adjacent centers to show together. Rotate the whole cube to reveal them, keeping the layers fixed.

**Stop camera** releases the device. Escape closes the window. The probe prints diagnostic counts and estimated moves to the terminal. The player-facing 3D coach is still ahead.

### Compare two trackers live

This opt-in check needs the face detector, Tk and both local checkpoints. Use the training environment and the `study` directory from [public activity training](#train-with-public-smart-cube-recordings) and [turn training](#independent-corners-and-continuous-recovery). The ordinary probe still runs without PyTorch.

```bash
"$py" -m unittest discover -s tests -p 'test_live.py'
"$py" -m unittest discover -s tests -p 'test_preview.py'
"$py" -m unittest discover -s tests -p 'test_rigid.py'
"$py" -m unittest discover -s tests -p 'test_surface.py'
"$py" -m unittest discover -s tests -p 'test_finder.py'
"$py" -m unittest discover -s tests -p 'test_layers.py'
"$py" -m cubealong.probe --compare "$study/turns.pt" "$study/h8.pt"
```

For GPU inference, use an environment containing CUDA-enabled PyTorch and the packages in `requirements-gpu.txt` in place of the CPU ONNX runtime. Add `--cuda`. The probe loads both models before opening the window. **Start camera** begins a free rotation scan of a solved cube. Add `--scan` for a guided scan of a scrambled cube.

Both trackers receive the same starting layout, camera frames, timestamps and calibrated grids. Follow the four prompts and use **Next step** even if a turn was missed. Neither tracker receives the requested move. Pause after the last pair of turns and compare the stickers with the physical cube before clicking **Finish and stop camera**.

- The camera overlay shows measured faces only. Both sides use the same stabilized corners. The finder follows movement in the image before smoothing small detection errors. When the scanned white has a strong blue tint, it corrects the copy sent to the face detector. The camera preview, color samples and recordings use the original pixels.
- **Original** shows the existing state estimator. Only this tracker writes to the turn history.
- **Experimental** ranks legal layouts using recent camera motion and partial sticker patterns. **Tentative layout** means camera evidence favors a different layout while the stricter check is still pending. The tracker also checks layouts up to two turns from its last supported state. It can recover after a bad guess even if the correct layout dropped out of the main search. A held preview dims when it loses visual support. **Layout lost** turns the right cube gray when repeated readings disagree with it. Keep the layers still and tilt the cube to show another side. The change counter includes revisions and returns to earlier layouts. Add `--partial-only` to disable the extra searches during rapid turns.
- For short exercises starting solved, the right preview checks exposed patches across each sticker, including a narrow strip on an adjacent face. A clearly observed row change can update the layout immediately. Weaker readings need repetition. For a scrambled start, the patch estimate also needs support from the main search.
- **Layer in motion** shows an estimated outer turn on either cube. The right cube can also show **Slice in motion**. The two trackers estimate twists independently. A twist can reverse or disappear. The preview can also jump straight to a new layout if the motion was hidden. None of these estimates advances a lesson.
- Both cubes use the same angle. **Camera view** makes it easier to check visible stickers against the video. With a partial grip, the app can follow one continuously visible face. It uses recent angles to choose between possible tilts and damps changes when the outline stays still. A second center seen repeatedly can help recover the angle. A second outline can also guide the angle even when its stickers are unreadable. If two measured planes lose one center, the right preview can use a recent grip to compare the four possible rolls and short legal paths. Only sampled pixels supply sticker colors. An outline alone supplies geometry. When the grip is lost, both hold the last angle. Show two centers to resume.
- **Show guesses** reveals each tracker's current best estimate. The difference count compares all 54 stickers, including hidden ones. Matching layouts can both be wrong. **Visible colors fit** applies only to stickers the camera could read.

Recording stays off unless you click **Record** after calibration. The [silent local recording](#optional-local-recording) includes a `comparison` entry in the frame log with experimental status, grip alternatives, preview age and reason, motion estimate, supported updates and revisions. Once a grip is available, `comparison.display` records the view controls, shared rotation and both displayed layouts as center letters in `cubealong.pose.POINTS` order. The fields `original_layer` and `experimental_layer` inside `display` record the twist drawn on each cube or `null` for no twist. Its difference count compares the underlying layouts. The outer `comparison` entry includes `grip_source`, stabilized `outlines`, a `cool` flag for blue lighting and `processing_ms` from just after frame capture through the panel update. This excludes capture, recording and screen presentation. The separate `comparison.differences` always compares the original tracker with the stricter experimental layout, even when guesses are visible.

### Experimental tracking across frames

Try the same guided check with `--temporal`. The default remains available for comparison. This experiment uses the existing vision installation. It does not require a GPU, hand model or recording.

```bash
.venv/bin/python -m cubealong.probe --device 0 --scan --baseline --temporal
.venv/bin/python -m unittest discover -s tests -p 'test_temporal.py'
```

The tracker compares recent sticker readings against different legal turns and possible start times. An amber outline means it briefly followed a side from the last detected pair. It samples that side again in each new frame. A projected grid alone cannot confirm a turn. When uncertain, pause and tilt the whole cube to show another center. This experiment is intended for slow turns. It can miss changes and lose the state during a sequence. See the [replay results and optional model experiments](COMPARISON.md#tracking-across-frames).

If the centers briefly disappear between two quick turns, the experimental tracker can use the visible grids to check the first turn once both centers return. **Possible change** means a single face repeatedly disagrees with the remembered layout in all four orientations. Keep that face visible and tilt the whole cube to reveal another center before twisting a layer. The warning alone leaves the move history unchanged.

### Recover the layout after missed turns

Use the experimental `--estimate` mode with the [existing vision setup](#perspective-grids-and-pose). It includes temporal tracking. The default tracker and `--temporal` remain available.

```bash
.venv/bin/python -m cubealong.probe --device 0 --scan --baseline --estimate
.venv/bin/python -m unittest discover -s tests -p 'test_estimation.py'
.venv/bin/python -m unittest discover -s tests -p 'test_refine.py'
.venv/bin/python -m unittest discover -s tests -p 'test_continuity.py'
.venv/bin/python -m unittest discover -s tests -p 'test_model_view.py'
```

After the scan, let the camera see two centers. Try two quick turns, then pause. Keep your grip and tilt the whole cube to reveal a second side if asked. The preview reports grip and sticker layout separately.

When center readings are missing, the estimator can fit several detected outlines to a single 3D cube and sample stickers again where the grids should meet. With just one readable face it can also project a neighboring grid. It checks for an edge at the far side, an adjacent center color and enough visible stickers. If several projections fit, it leaves the extra side out. **Amber outlines** mark estimated grids. Their colors come from the current frame. An estimated grid alone cannot establish a grip or confirm a turn. Glare, similar background colors and fingers can still produce incorrect readings.

With a calibrated camera check, the estimator tracks the cube outline and sticker seams between detections. It can follow a recent two-center fit for up to 450 ms. It drops the fit sooner if the image motion disagrees or a frame gap exceeds 140 ms. A dashed amber edge shows a predicted boundary. A face with only a dashed outline supplies no sticker votes. The model holds its last angle if it cannot follow the grip.

Add `--predict` to the `--estimate` webcam command to try the experimental fallback. When seam tracking and ordinary grid transfer both fail, it projects the last two poses forward by at most one frame of motion. It checks a current face, a second center and a boundary before accepting the pose. Projected positions for the hidden stickers carry no color evidence. Optional recordings flag these poses with `pose_forecast`.

An amber cross means the reader has no usable color in a poorly visible patch. A thin amber ring marks a color with reduced weight. The reader checks for glare, shadows and warm patches that might be part of a hand. A clear red or orange sticker can look similar. When both grips fit, uncover the center and tilt to show another face. For green, blue and yellow stickers it can use two clear quarters of the sample if the rest gives no competing color. Center stickers still need a strong reading. Under cool light one uniform white patch can help read neighboring stickers. Fast turns and moving fingers can still interrupt tracking.

- **Tentative turn** means the camera sees part of a layer moving relative to the cube. The amber label names its center color. A partial twist can reverse, disappear or turn out to be a change of grip. Only confirmed changes enter the move history. **Grip held** means the layer is moving on the last known view.
- **Likely layout** shows an amber warning. The 3D model is previewing a possible configuration. The move log and stored layout stay unchanged. A better view may replace or withdraw the preview.
- **Layout recovered** updates the stored stickers from repeated views with two or more centers. The history starts with **…** when turn details are missing. Subsequent turns apply to the recovered cube.
- **Holding last grip** means the model's angle may be stale. Show two centers to recover. If colors continue to disagree, restart and scan again.

After a layout recovery the estimator checks up to 1.2 seconds of direct views for a unique two- or three-turn order. It needs two observations of each step that show changes from adjacent layouts. It leaves a gap when the order is unclear. The optional log flags these recovered paths with `path_recovered`. Repeated evidence for a two-turn layout can also delay a conflicting single turn.

The layout search considers up to three recent turns. A second search follows up to 80 possible histories as frames arrive. It can catch up by as many as six steps from the last three seconds when the endpoint has repeated direct support. It only names the sequence when intermediate changes are visible. When several turns arrive together, the 3D view animates the last two and the history keeps the full reported sequence. A short explanation can be wrong when more happened out of sight. A single visible side can suggest a layout while the camera follows its corners, but cannot independently establish a new grip. See the [state estimation checks](COMPARISON.md#state-estimation) and [nine continuous video tests](COMPARISON.md#continuous-sequence-checks). The experimental tracker still loses fast solves.

Run a continuous solve without a webcam after installing tracking dependencies and fetching the face model. The default sample supplies calibration colors. The second download adds four solves with independent move logs. All video, detector measurements and reports stay local.

```bash
bash scripts/fetch-samples.sh
bash scripts/fetch-samples.sh --stream
export PYTHONPATH=.
run=$(mktemp -d local-data/stream.XXXXXXXX)
clip=$(echo local-data/cubed-v1/captures/513b4b31*)
.venv/bin/python tests/check_camera_replay.py "$run/corners" "$run/grids.jsonl" --clip "$clip" --estimate
.venv/bin/python tests/check_stream.py "$clip" "$run/grids.jsonl" --estimate
.venv/bin/python -m unittest discover -s tests -p 'test_stream.py'
```

To compare tentative turns against a frame-indexed smart-cube log, use the default sample from the tracking setup. The last command checks other local videos with a center crop, full frame and optional zoom around a group of colors. The wider search is offline only. See [video results and limitations](COMPARISON.md#turn-previews-and-camera-coverage) for the source videos.

```bash
export PYTHONPATH=.
run=$(mktemp -d local-data/layers.XXXXXXXX)
.venv/bin/python tests/check_camera_replay.py "$run/corners" "$run/grids.jsonl" --estimate
.venv/bin/python tests/check_layers.py "$run/grids.jsonl"
.venv/bin/python tests/check_state.py "$run/grids.jsonl"
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/check_views.py local-data/views/*.webm local-data/views/*.ogv
```

### Optional local recording

Recording starts off each time. With FFmpeg and libx264 installed, click **Record** during the turn check to save a silent copy of the 432 × 768 center crop without overlays. In guided mode the button becomes available after **Check a turn**. Look for the red **RECORDING** banner. **Stop recording** saves the clip and leaves the camera running. **Stop camera** or Escape also finishes the recording.

Each recording gets a new private folder under `recordings/` in the project. The terminal prints its location. The folder contains `camera.mp4` and `frames.jsonl` with elapsed milliseconds, test step, visibility, decision and estimated move history for each frame. A clip may include faces or surroundings. The probe has no audio input or network upload, and recordings are ignored by Git. The six-face calibration stays in memory. Remove a clip's folder to delete both files.

With `--temporal` or `--estimate`, clicking **Record** also saves grid corners, sticker labels, color votes, projection flags and motion estimates in the same local log. To replay those measurements, start recording while the cube is solved and before the first move. Replace the example folder with the recording directory printed by the probe.

```bash
PYTHONPATH=. .venv/bin/python tests/check_webcam_log.py recordings/check-EXAMPLE
PYTHONPATH=. .venv/bin/python tests/check_tracking.py recordings/check-EXAMPLE
```

The first command prints fixed-center estimates and times from a fresh tracker. Add `--estimate` to run state estimation and include likely and recovered layouts in U, R, F, D, L, B face order. The state estimator also logs grip, layout status and gaps in the move history during recording. A visible tentative turn gets a separate `layer_preview` entry with its fixed-center move code and approximate angle in degrees. It ignores lesson prompts and previously logged estimates. The replay starts without any tracking history from before recording began. Older videos lack these measurements.

The second command reports how often the estimator found a grip, updated the display or jumped more than 90 degrees between updates. Real regrips can also cause large jumps. It reuses logged measurements, including any sticker visibility estimates. Add `--rescreen` to check older measurements against video pixels for obstruction. This replay skips detection and 3D seam fitting. It cannot score move accuracy without independent labels.

New recordings match each log row to a video frame by index. Use the log for camera timing because encoder startup can shift video timestamps. With older clips the checker uses the nearest video time within 100 ms, so missing frames can make an obstruction check approximate.

For a four-step baseline, run the following command. After scanning, click **Next step** or press **Space** to advance through a natural grip, whole-cube rotation, individual turns and a pair of turns. Advance manually even if a turn is missed or the tracker loses the cube. The prompts do not influence recognition. On step four, click **Finish and stop camera**. Recording remains optional.

```bash
.venv/bin/python -m cubealong.probe --device 0 --scan --baseline
.venv/bin/python -m unittest discover -s tests -p 'test_recording.py'
```

Run the camera-free checks after the setup above. See the [recording benchmarks](COMPARISON.md#motion-and-turn-history) for the single-turn, paired-turn and continuous replay commands, results and limitations.

```bash
.venv/bin/python -m unittest discover -s tests
PYTHONPATH=. .venv/bin/python tests/check_angles.py --seed 71
PYTHONPATH=. .venv/bin/python tests/check_angles.py --seed 2026
PYTHONPATH=. .venv/bin/python tests/check_interrupted.py
```

## Train and evaluate the experimental reader

The [synthetic perception comparison](COMPARISON.md#synthetic-perception) tests two ideas separately. A small network can propose face corners, or it can fill missing color labels inside directly measured grids. Both options are offline experiments. The webcam probe keeps the original reader. By default training generates scenes in memory. An optional annotation file adds local crops. The trainer writes only model checkpoints and never opens a camera.

For local training use a separate Python 3.14 environment. These commands assume a compatible NVIDIA GPU. The reference run used PyTorch 2.10.0 with CUDA 12.8. Install the [tracking setup](#perspective-grids-and-pose) first for the replay files, face detector and baseline CPU environment.

```bash
python3 -m venv local-data/training
py=local-data/training/bin/python
"$py" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install -r requirements-training.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=1
run=$(mktemp -d local-data/synthetic.XXXXXXXX)
"$py" -m cubealong.train "$run/weights"
model="$run/weights/7000.pt"
"$py" -m unittest discover -s tests
"$py" tests/check_perception.py "$model" --cuda
"$py" tests/check_sequence.py "$model" --cuda
```

For a CPU smoke test, install the requirements with the CPU build of PyTorch and run `"$py" -m cubealong.train "$run/smoke" --device cpu --steps 2 --batch 2 --workers 0`. The tiny run checks the training pipeline only. Checkpoints include the training seed range. The default evaluation refuses to score overlapping seeds. CUDA runs can vary.

To sample 40 frames per local video, pass video paths directly after the checkpoint in `check_perception.py`. Optional `--marks path.json` supplies a list of `[video_path, frame_index, [[x,y,label], ...]]` entries for those sampled frames. Use zero-based indices and coordinates in the 432 × 768 portrait crop. Labels are fixed-center letters, with an empty string for a hand. Keep the videos and annotations under ignored paths. The tool prints aggregate counts.

Compare all three variants against the same frame-indexed recording. In these commands the existing detector runs once on CPU. To reuse GPU-extracted corners, run the first replay with the existing CUDA tracking environment and `--cuda`. On subsequent passes with that cache, `--cuda` enables PyTorch inference.

```bash
.venv/bin/python tests/check_camera_replay.py "$run/corners" "$run/base.jsonl" --estimate
"$py" tests/check_camera_replay.py "$run/corners" "$run/color.jsonl" --estimate --learned "$model" --cuda
"$py" tests/check_camera_replay.py "$run/corners" "$run/pose.jsonl" --estimate --learned "$model" --replace-grids --cuda
for variant in base color pose; do
  .venv/bin/python tests/check_state.py "$run/$variant.jsonl"
  .venv/bin/python tests/check_stream.py local-data/cubed-v1/captures/bef12b32* "$run/$variant.jsonl" --estimate
done
```

For a private recording with logged measurements, run `"$py" tests/check_tracking.py "$recording" --rescreen` and repeat with `--learned "$model" --cuda`. Both commands use the recorded corners and match video frames to the log. Compare the timings and moves. These recordings have no independent move labels.

### Fine-tuning on local crops

Keep entire recordings separate for training, development and evaluation. Put your own crops and a JSON list like the following in `local-data/labels/`. Each entry gives an image relative to the JSON file, one to three face outlines in clockwise pixel order starting at the top left of each grid, and nine labels per face in row order. Use the fixed-center letters from the scan and `?` for unreadable cells. Optional background points mark hands or other non-sticker regions. Only small patches around explicit labels contribute to the color loss. Mark every usable face for the corner detector.

```json
[{"image":"crop.png","faces":[{"quad":[[20,20],[110,20],[110,110],[20,110]],"labels":"UUU?U?UUU"}],"background":[[140,88]]}]
```

Continue from the training environment and checkpoint above. The second stage mixes an augmented local crop into every third sample. The validation command checks the seed ranges from the entire checkpoint lineage. Use a fresh output directory for each run.

```bash
"$py" -m cubealong.train "$run/extra" --initial "$model" --seed 350000 --steps 1800 --lr .00045
"$py" -m cubealong.train "$run/mixed" --initial "$run/extra/1800.pt" --seed 420000 --steps 1200 --lr .00024 --annotations local-data/labels/train.json
model="$run/mixed/1200.pt"
"$py" tests/check_perception.py "$model" --cuda
```

### Compare continuous recordings

These commands compare the original estimator against the new move checks and optional 3D forecast on five recordings. They work with the tracking setup alone. To also evaluate the network, use the training Python for the second replay with `--learned "$model" --neighbor --cuda`. Dropping `--neighbor` tests supplementary colors instead. Calibration uses a separate sample from the default download. Video hashes, frame counts, sampling intervals and frame rates must agree across each pair. Measurements go into fresh directories.

```bash
bash scripts/fetch-samples.sh
bash scripts/fetch-samples.sh --validation
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=1
bench=$(mktemp -d local-data/replays.XXXXXXXX)
mkdir "$bench/base" "$bench/candidate"
for id in 64b5 650b 9d59 6eb1 7dfc; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$bench/$id.cache" "$bench/base/$id.jsonl" --clip "$clip" --estimate
  .venv/bin/python tests/check_camera_replay.py "$bench/$id.cache" "$bench/candidate/$id.jsonl" --clip "$clip" --estimate --predict
done
.venv/bin/python tests/benchmark.py "$bench/base" "$bench/candidate" --output "$bench/report.json"
```

Pass `--strict` to the benchmark to fail if any candidate update cannot be matched in order. It always reports how far tracking got. A tracker can stop early with zero incorrect guesses. For a local recording with logged face measurements, `.venv/bin/python tests/check_forecast.py "$recording"` hides a second detection and disables optical flow. It checks agreement with the withheld detector, which can itself be wrong. See the [recorded results](COMPARISON.md#real-world-tracking-checks).

### Train with public smart-cube recordings

The [public training comparison](COMPARISON.md#training-with-public-solve-logs) measures timing, geometry and final layouts separately. Use the tracking and training environments above. Set `py` to the training Python and `model` to a trusted synthetic checkpoint, or to the checkpoint from the local fine-tuning step. Checkpoints with private training inputs should stay local. These scripts run offline after downloading the recordings and models. Allow several GB of disk space.

The split is fixed in `cubealong/teacher.py`. The sample download groups predate the split. In particular, some recordings from the earlier validation experiment now contribute to training. The four new test clips have their own download group. The first pass caches detector outputs. For our run we used the existing CUDA tracking environment with `--cuda` for this pass. The CPU command below uses the same detector.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=1
bash scripts/fetch-samples.sh
for group in --stream --motion --comparison --validation --transfer; do
  bash scripts/fetch-samples.sh "$group"
done
study=$(mktemp -d local-data/public.XXXXXXXX)
mkdir "$study"/{cache,grids,baseline,candidate}
train="0565 4477 4990 4a46 4c13 4e8d 513b 581d 5dca 64b5 650b 9d59"
dev="bef 6eb1 7dfc"
test_ids="813f 872d 8a74 9a74"
for id in $train $dev $test_ids; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$study/cache/$id" "$study/grids/$id.jsonl" --clip "$clip" --estimate
done
.venv/bin/python -m cubealong.teacher "$study/grids" "$study/data" $train $dev $test_ids
.venv/bin/python -m cubealong.teacher "$study/grids" "$study/data" manifest
```

For mixed training, append `--private local-data/labels/train.json` to the manifest command. This adds one local example per three public examples. Omit it for the reproducible public and synthetic variant. The geometry trainer draws an annotated example every third sample and renders the rest. Only the public recordings train the activity classifiers.

```bash
"$py" -m cubealong.train "$study/weights" --initial "$model" --annotations "$study/data/train.json" --steps 1600 --lr .00026 --seed 510000 --workers 5
reader="$study/weights/1600.pt"
for h in 1 8; do
  "$py" -m cubealong.activity "$study/data" "$study/h$h.pt" --history "$h"
  "$py" -m cubealong.activity "$study/data" "$study/h$h.pt" --score dev
done
"$py" -m unittest discover -s tests
```

Freeze the checkpoints before evaluating the four test clips. The camera replay reads the video and detector cache. The teacher data supplies reference labels to the scorers and the known starting layout to each short window. The eight-frame model only gates extra center readings. Its score cannot confirm a move.

```bash
for h in 1 8; do
  "$py" -m cubealong.activity "$study/data" "$study/h$h.pt" --score test
done
"$py" tests/check_public.py "$model" "$reader" --cuda
for id in $test_ids; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  cp "$study/grids/$id.jsonl" "$study/baseline/$id.jsonl"
  "$py" tests/check_camera_replay.py "$study/cache/$id" "$study/candidate/$id.jsonl" --clip "$clip" --estimate --learned "$reader" --neighbor --activity "$study/h8.pt" --cuda
done
.venv/bin/python tests/benchmark.py "$study/baseline" "$study/candidate" --same-tracker --output "$study/report.json"
for variant in baseline candidate; do
  .venv/bin/python tests/check_public_windows.py "$study/data" "$study/$variant"
done
```

To compare sticker colors independently of turn recognition, run the following after preparing the public sequences. The check uses the original grip and grid locations on frames at least 160 ms from a sensor event. The sensor layout supplies expected colors after the image has been read. An alignment or pose error can also create disagreements.

```bash
PYTHONPATH=. .venv/bin/python tests/check_sticker_reads.py "$study/data" "$study/grids" --split dev
PYTHONPATH=. .venv/bin/python tests/check_sticker_reads.py "$study/data" "$study/grids" --split test
PYTHONPATH=. .venv/bin/python tests/check_sticker_reads.py "$study/data" "$study/grids" --split test --turns
```

Across the four public test solves, the practice reader matched 10,016 of 15,795 sampled cells, left 5,280 blank and disagreed on 499. The original matched 9,425, left 5,974 blank and disagreed on 396. Wider sampling recovered colors at the cost of extra errors. Its use for turn confirmation is limited to the solved-start practice check. The standard probe and public solve decoder retain their original readers.

The `--turns` check selects sensor events at least 400 ms from neighboring events and video boundaries. It starts both trackers with the pre-turn layout and the same sticker readings, then replays 350 ms before and after the event. A match requires exactly one confirmation that produces the sensor's ending layout. This short test isolates turn recognition. It resets between trials and supplies the same optical flow to both trackers starting on the second frame.

Across four public test solves, 93 turns qualified. All three versions established a grip in 53 trials. The state tracker matched 22, the previous practice tracker matched 24 and the current practice tracker matched 26 with 67 misses. None confirmed a wrong turn. For the previous practice result, use the current checker with the tracker from commit `5d84d00` so all versions receive the same motion cues.

The training commands use [Cubed Data V1](https://huggingface.co/datasets/cubed-core/cubed-data-v1), © 2026 [Manas](https://github.com/KingBobJoeIV). The resized public crops, derived annotations and aligned sequences are adaptations under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the attribution, source, license and a description of changes with shared adaptations. The training scripts and reports do not publish any recordings or weights.

### Independent corners and continuous recovery

These [offline experiments](COMPARISON.md#continuous-layout-recovery) use the training setup, shell variables and original grids from the previous section. They leave the webcam app unchanged. Set `model` to the same starting checkpoint for both geometry runs. The reported comparison started from the mixed local checkpoint. A synthetic checkpoint works for a public-only run. Use a fresh `study` directory for a repeat experiment.

```bash
bash scripts/fetch-samples.sh --recovery
fresh="ae22 c228 c5cc"
for id in $fresh; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$study/cache/$id" "$study/grids/$id.jsonl" --clip "$clip" --estimate
done
.venv/bin/python -m cubealong.teacher "$study/grids" "$study/data" $fresh
.venv/bin/python -m cubealong.corner_marks "$study/marks"
common=(--initial "$model" --steps 1200 --lr .0005 --seed 600001 --workers 5)
"$py" -m cubealong.train "$study/control" "${common[@]}"
"$py" -m cubealong.train "$study/rigid" "${common[@]}" --annotations "$study/marks/train.json"
"$py" tests/check_public.py "$study/control/1200.pt" "$study/rigid/1200.pt" --cuda
for variant in control rigid; do
  "$py" tests/check_perception.py "$study/$variant/1200.pt" --cuda
done
"$py" -m cubealong.turns "$study/data" "$study/turns.pt"
for split in dev test fresh; do
  "$py" -m cubealong.turns "$study/data" "$study/turns.pt" --score "$split" --activity "$study/h8.pt"
  "$py" tests/check_continuous.py "$study/data" "$study/grids" "$study/turns.pt" "$study/h8.pt" --split "$split"
done
# Optional silent review with FFmpeg and libx264
"$py" tests/review_continuous.py "$study/data" "$study/grids" "$study/turns.pt" "$study/h8.pt" c5cc "$study/c5cc.mp4"
"$py" -m unittest discover -s tests
```

The corner builder fits shared vertices to one rigid cube and exports approximate 3D pose and face outlines. All sticker colors in this manifest are unknown. The turn classifier uses ten consecutive camera crops. The score command reports the training-frequency baseline, predictions with supplied timing and proposals with camera timing. The continuous replay gives each tracker the initial layout once. It compares the existing preview with three ways to rank possible turns. The scorer and optional side-by-side video use subsequent reference layouts after prediction. The review shows two fixed viewpoints so you can compare all 54 stickers independently of grip. None of these experiments changes the lesson or names a move for the user.

### Partial views and rapid turns

Use the checkpoints and variables from the two public training sections above. The [paired comparison](COMPARISON.md#partial-views-and-rapid-turns) keeps the networks and detector fixed. The three additional evaluation videos require about 310 MB of downloads. These experiments run offline.

```bash
bash scripts/fetch-samples.sh --bursts
extra="ca3e daa1 e0ee"
for id in $extra; do
  clip=$(echo local-data/cubed-v1/captures/"$id"*)
  .venv/bin/python tests/check_camera_replay.py "$study/cache/$id" "$study/grids/$id.jsonl" --clip "$clip" --estimate
done
.venv/bin/python -m cubealong.teacher "$study/grids" "$study/data" $extra
for split in dev test fresh bursts; do
  "$py" tests/check_continuous.py "$study/data" "$study/grids" "$study/turns.pt" "$study/h8.pt" --batch --split "$split"
done
"$py" tests/review_continuous.py "$study/data" "$study/grids" "$study/turns.pt" "$study/h8.pt" ae22 "$study/ae22-combined.mp4" --combined
"$py" -m unittest discover -s tests
```

The four split names select the development cases, the earlier four and three evaluation recordings, and the three newest recordings respectively. The five output rows compare the previous search (`identity`), increased capacity alone (`wide`), each individual change and the combination. The video shows the current guess even while the grip is lost. The sensor comparison and previous tracker difference count are added after prediction.

To compare [supported and previewed layouts](COMPARISON.md#live-preview) on the ten public evaluation videos, use the same prepared data. The replay checks the video hashes and the adaptive crop size, then samples patches at the saved grid locations. Omit `--captures` to use cached grids alone.

```bash
for split in test fresh bursts; do
  "$py" tests/check_continuous.py "$study/data" "$study/grids" "$study/turns.pt" "$study/h8.pt" --preview --captures local-data/cubed-v1/captures --split "$split"
done
```

For a local recording that starts solved and includes measured faces in `frames.jsonl`, set `recording` to its folder. The first command uses the older fixed crop. The second runs the streaming comparison with the adaptive crop. It counts frames with no grip update in the last 300 ms, including the initial wait, and frames with a disputed layout. A roll update counts as an angle reading even when tilt remains uncertain. Both use saved images and grids and ignore prompts, saved decisions and move history. The streaming replay uses the saved outlines and lighting flag when available. It cannot reproduce a new detector pass from the exact calibration because the palette stays in memory. They align older videos by timestamp and newer synchronized files by index. Compression and missing pre-recording history can change predictions. Without a separate reference these counts cannot measure accuracy.

```bash
"$py" tests/check_webcam_recovery.py "$recording" "$study/turns.pt" "$study/h8.pt"
"$py" tests/check_webcam_recovery.py "$recording" "$study/turns.pt" "$study/h8.pt" --live
```

### Measure response to a turn

For a comparison recording, mark the first visible motion and an exclusive end time before the next turn. Use the log timestamps in milliseconds. Set `marks` to the path of a local JSON file like this one. The example starts solved, shows one physical turn and its undo, then a no-turn control. Use the center letters in the cube's color frame, independent of how the player holds it. The layout lists a path from solved to the expected endpoint. Leave out `move` when checking a hold.

```json
[
  {"start_ms": 1200, "end_ms": 2000, "move": "U", "layout": ["U"]},
  {"start_ms": 2200, "end_ms": 3000, "move": "U'", "layout": []},
  {"start_ms": 3200, "end_ms": 4000, "layout": []}
]
```

```bash
"$py" tests/check_latency.py "$recording/frames.jsonl" "$marks"
"$py" tests/check_webcam_recovery.py "$recording" "$study/turns.pt" "$study/h8.pt" --live --marks "$marks"
```

The first command scores both recorded displays. The second replays the current experimental tracker from solved. For older recordings add `--redetect` to recover missing outlines with the face detector. The marks are read after inference. A response is the first matching twist direction or complete target layout. The layout time requires all 54 stickers and no twist. Gray, missing and guess views get no credit. Dim held layouts can still match. A missing time is reported as `null`. The first frame is numbered one. Other-layout frames may include the physical transition itself. These measurements depend on the manual marks and cannot establish time from camera exposure to screen.

## Reconstruct a solve from a recording

Use the setup above, Python 3.14 and FFmpeg with libx264. Provide a starting scramble or six oriented face grids using the standard sticker color scheme. It estimates the cube's orientation relative to the **camera**. Player-view calibration is future work. The live scan stays in memory for that camera session.

From the repository root, run the following with a fresh output directory. The first step can take several minutes on a CPU. The other steps reuse its measurements.

```bash
clip=local-data/cubed-v1/captures/bef12b32179b4409bbb45a032f2fec7a
run=$(mktemp -d local-data/replay.XXXXXXXX)
.venv/bin/python -m cubealong.batch grids "$clip/video.mp4" "$run/faces.jsonl"
.venv/bin/python -m cubealong.batch track "$run/faces.jsonl" "$run/result.json" --start-file "$clip/scramble.json"
.venv/bin/python -m cubealong.batch movie "$clip/video.mp4" "$run/faces.jsonl" "$run/result.json" "$run/camera.mp4" --confirmed
.venv/bin/python -m cubealong.batch score "$run/result.json" "$clip/clip_ble_ground_truth.json"
haruna "$run/camera.mp4"
```

For an ordinary cube, supply your own constant-rate recording and replace the start file option with a known sequence such as `--scramble "R U R'"` or `--scramble ""` for a solved start. The default takes every fourth frame of 120 fps footage. Add `--stride 1` to the grids command for 30 fps. Use `--mirrored` only when the stored pixels are flipped. Skip scoring without an independent log.

### Starting from a six-face scan

Use `--scan "$run/scan.json"` in place of `--start-file` for an ordinary cube. This input is for already oriented sticker grids. The local webcam check uses the same orientation and validation rules. Keep the layers fixed while rotating the whole cube. Look straight at each face and read its nine stickers left to right, top to bottom. Use the center color to name the face.

| Face | U | R | F | D | L | B |
| --- | --- | --- | --- | --- | --- | --- |
| Color | white | red | green | yellow | orange | blue |
| Neighbor above this face | B | U | U | F | U | U |

For example, this file describes a solved cube after one clockwise right turn.

```json
{"U":"UUFUUFUUF","R":"RRRRRRRRR","F":"FFDFFDFFD","D":"DDBDDBDDB","L":"LLLLLLLLL","B":"UBBUBBUBB"}
```

The validator checks all 54 stickers, fixed centers, color counts, unique pieces, corner handedness, edge flips, corner twists and permutation parity. It rejects unknown stickers and identifies the affected face or piece where possible. A legal input can still describe the wrong physical cube. For Cubed recordings, `--start-file` honors an explicit recording start even if the scramble is performed on camera.

### Reading the replay

1. The original recording with any requested mirror correction.
2. Perspective grids on detected faces. Filled dots represent measured colors. Hollow dots mark unreadable cells.
3. With `--confirmed`, the last confirmed cube state follows the estimated camera orientation. The panel marks possible turns separately and pauses on lost or ambiguous evidence. Omit the flag for the revised offline reconstruction.

The tracker considers 24 grips and up to 500 distinct cube states. At each observation it tries no change and the 18 outer turns for each hypothesis. It never receives a lesson prompt, sensor motion or a desired ending. The default `--profile auto` uses the last 24 samples of sticker hues to choose standard or cool lighting. A cool cast can shift yellow toward green and give white a cyan tint. These are two preset profiles. They can still fail under glare or unfamiliar lighting. Override with `--profile standard` or `--profile cool`.

The JSON separates visible agreement (`status`), provisional histories (`leader`), the final offline reconstruction (`turns`) and decisions made at the time (`confirmed`). Each confirmation includes the estimated onset frame and the frame when enough evidence arrived (`confirmed_at`). The tracker requires repeated consistent multi-face readings, at least ten visible stickers, a stable proposal for at least 65 ms and agreement among close alternatives. It combines same-face turns accepted together into their net effect. Previously confirmed turns remain in the record. After 1.5 seconds an unresolved turn needs a recent consistent multi-face view to keep waiting. It expires at three seconds even if the view stays clear.

| Decision | Meaning |
| --- | --- |
| `ready` | Current evidence agrees with the confirmed history. Hidden stickers can still be wrong. |
| `provisional` | A possible turn is awaiting evidence. |
| `uncertain` | Pause for a clearer view or a more stable grip. |
| `rescan` | A confirmed sequence was contradicted or an unresolved turn went stale. Restart tracking with a verified state. |

### Speed check and optional GPU

Use a separate virtual environment for the CUDA runtime. These commands assume the model, sample and `clip` variable from above.

```bash
.venv/bin/python -m cubealong.benchmark "$clip/video.mp4" "$clip/scramble.json"
python3 -m venv local-data/gpu
local-data/gpu/bin/python -m pip install -r requirements-gpu.txt
local-data/gpu/bin/python -m cubealong.benchmark "$clip/video.mp4" "$clip/scramble.json" --cuda
local-data/gpu/bin/python -m cubealong.batch grids "$clip/video.mp4" "$run/gpu.jsonl" --cuda
```

On the development PC, 120 samples after ten warmups averaged **46.9 samples/s on an RTX 3070** and **6.3 samples/s on CPU**. This includes decoding four source frames per sample, resizing, detecting faces, reading grids, fitting pose and tracking turns. It excludes startup, display, camera capture and export. CUDA mode checks provider initialization and disables runtime fallback. CPU remains the default.

### Recorded checks

Run `bash scripts/fetch-samples.sh --extra` for the cool-light clip and `bash scripts/fetch-samples.sh --holdout` for four further checks. Repeat the replay steps with a fresh directory and the matching capture. Use `cube_session.json` for scoring all except the frame-indexed first clip. The table uses CUDA, automatic lighting and stride four. Capture prefixes identify directories under `local-data/cubed-v1/captures/`.

| Capture | Reference turns | Offline edits, raw / reduced | Confirmed moves | Reference turns covered | First rescan frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bef12b32` frame-indexed | 91 | 0 / 0 | 91 | 91 | none |
| `079b18ce` fast | 120 | 4 / 0 | 112 | 120 | none |
| `140952b1` cool | 58 | 4 / 0 | 54 | 58 | none |
| `1d33e099` filmed scramble | 138 | 57 / 37 | 16 | 17 | 1600 |
| `28e5042e` | 78 | 14 / 4 | 0 | 0 | 596 |
| `2a1a7ff7` | 66 | 4 / 0 | 63 | 66 | none |
| `3ba5ddae` | 88 | 69 / 61 | 3 | 3 | 652 |

Raw edits count insertions, deletions and substitutions. Reduced edits combine consecutive same-face turns modulo four. Coverage checks the cumulative history after each decision against progressively longer reference prefixes under the same reduction. This allows two quarter turns to match one half turn and can hide a turn and its inverse. The score also lists unmatched decision frames. All emitted groups passed that check on these runs. **Three of seven clips required a rescan.** Two others recovered when the timeout began taking recent clear observations into account. Only the first clip has frame labels. All other scores use order and an approximate session cutoff at video duration.

On the frame-indexed clip, 91/91 confirmed moves matched once each, with zero extras. Estimated onsets had to land within 67 ms before to 300 ms after their corresponding labels. The median onset offset was 58 ms. Confirmation arrived a median **208 ms** after labeled onset, with a 900 ms 95th percentile and 1,275 ms maximum. These are video times. Real camera and display latency remains unmeasured.

Run `PYTHONPATH=. .venv/bin/python tests/check_recovery.py "$run/gpu.jsonl"` for nine independent 333 ms covers at five-second intervals in that clip. The first ready state within two seconds of uncovering matched all 54 stickers in 9/9 trials. The check marks decisions near a turn as inconclusive. These trials reuse recorded grid measurements and simulate missing tracking input.

The first three clips informed development. Initial runs on `1d33` and `28e5` exposed a wrong confirmation before a history conflict and a long backlog of moves. They informed the rescan limits and white detection. The last two clips both paused early on first evaluation. They subsequently informed the [recovery comparison](COMPARISON.md). All recordings share one solver and recording setup family. Reliability on other people, cameras and ordinary cubes remains open.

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
