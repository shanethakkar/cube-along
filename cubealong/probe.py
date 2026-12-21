"""A local, opt-in webcam check with a solved cube or a guided scan. Recording is optional and silent."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .bridge import GridMemory
from .calibration import GUIDE, NAMES, ORDER, GuidedScan, RotationScan
from .continuity import CubeMemory
from .estimation import StateTracker, sticker_map
from .faces import CENTERS, GridReader, project_grid
from .finder import Stabilizer, detector_table
from .geometry import COLORS, SOLVED, moved
from .layers import LayerMotion
from .model_view import CubeView, ModelPanel, change_hint, layout_hint
from .motion import Motion
from .recording import Recording
from .refine import cube_grids
from .settled import SettledTracker
from .temporal import TemporalTracker
from .scan import TOP, read_scan

BG = "#0B101B"
TEXT = "#F3F6FA"
MINT = "#64E4C5"
AMBER = "#FFC174"
MUTED = "#A8B6CA"


STEPS = (
    ("Natural grip", "Hold comfortably for five seconds. Choose Next step when ready."),
    ("Rotate the cube", "Rotate the whole cube and return to your grip. Keep layers fixed."),
    ("Single turns", "Turn the top ¼ turn, pause, then undo. Repeat on the right. Continue even if a turn is missed."),
    ("Two turns", "Turn the top, then the right, a quarter turn each. Pause, then finish."),
)


def turn_label(move):
    """The letter names a center color even when the player changes grip."""
    direction = {"": "clockwise", "'": "counterclockwise", "2": "half turn"}[move[1:]]
    return f"{NAMES[move[0]].capitalize()} center · {direction}"


def center_view(frame):
    """Match the detector's portrait input without stretching or mirroring."""
    h, w = frame.shape[:2]
    scale = max(432/w, 768/h)
    width, height = round(432/scale), round(768/scale)
    x, y = (w-width)//2, (h-height)//2
    return cv2.resize(frame[y:y+height, x:x+width], (432, 768), interpolation=cv2.INTER_AREA)


def preview(image, faces, suspect=(), guides=()):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    for grid in guides:
        # Short dashes mark the predicted silhouette even when there
        # isn't enough current color to place a sticker dot.
        for a, b in zip(grid, [*grid[1:], grid[0]]):
            for j in range(0, 16, 2):
                draw.line([tuple(a + (b-a)*k/16) for k in (j, j+1)], fill=AMBER, width=2)
    for face in faces:
        corners = [tuple(p) for p in face.corners]
        draw.line(corners + corners[:1], fill=AMBER if face.projected else TEXT, width=2)
        for i, (x, y) in enumerate(face.project(CENTERS)):
            color = face.stickers[i]
            if face.visibility is not None and face.visibility[i] < .4:
                if color == "?":
                    draw.line((x-5, y-5, x+5, y+5), fill=AMBER, width=3)
                    draw.line((x-5, y+5, x+5, y-5), fill=AMBER, width=3)
                    continue
                draw.ellipse((x-9, y-9, x+9, y+9), outline=AMBER, width=2)
            draw.ellipse((x-7, y-7, x+7, y+7), fill=COLORS.get(color),
                         outline=BG if color in COLORS else TEXT, width=2)
    for x, y in suspect:
        draw.ellipse((x-12, y-12, x+12, y+12), outline=AMBER, width=3)
    return Image.fromarray(cv2.resize(np.asarray(picture), (342, 608), interpolation=cv2.INTER_LINEAR))


def visibility(sample, grids):
    """Report the first missing observation, independently of any requested move."""
    if not grids:
        return "No readable grid"
    if not sample["faces"]:
        return "Grid geometry unclear"
    if sample.get("ambiguous_grip"):
        return "Check red or orange center"
    if sample.get("weak_start"):
        return "Weak sticker reading"
    if sample["faces"] == 1:
        return "Only one face fits"
    if sample["status"] == "lost":
        return "Grip unclear"
    if sample.get("ambiguous"):
        return "Show another side"
    if sample["conflicts"]:
        return "Colors disagree"
    if sample.get("projected"):
        return "Following a side briefly"
    if sample.get("pattern_grip"):
        return "One center visible"
    if sample["visible"] < 10:
        return "Too few stickers"
    return "Clear view"


def guidance(sample):
    """Describe visible uncertainty without turning a guess into an event."""
    if sample.get("ambiguous_grip"):
        return "Uncover the center and tilt the cube to show another side."
    options = sample.get("possible", [])
    if sample.get("reveal"):
        anchor, face = sample["reveal"]
        tilt = f"Show {NAMES[face]} beside {NAMES[anchor]} without twisting a layer."
        if len(options) == 1:
            return f"Possible {turn_label(options[0]).lower()}. {tilt}"
        return tilt
    if len(options) == 1:
        return f"Possible {turn_label(options[0]).lower()}. Tilt to show another center and hold still."
    if options:
        return f"{len(options)} turns still fit. Show a different side without twisting a layer."
    if sample.get("closest"):
        turn = turn_label(sample["closest"]).lower()
        return f"Possible {turn}. One sticker disagrees. Check the amber ring."
    if sample.get("suspect"):
        return "Check the amber rings. Uncover those stickers or tilt away from glare."
    return {
        "Only one face fits": "Point a corner toward the camera so two centers are visible.",
        "Grip unclear": "Uncover the center stickers and hold two or three faces in view.",
        "Show another side": "Show another side without twisting a layer.",
        "Colors disagree": "Try a small tilt to reduce glare. Check the colors on the dots.",
        "Too few stickers": "Move your fingers off the stickers and hold still.",
        "No readable grid": "Center the cube. Keep all its edges inside the preview.",
    }.get(sample["view"], "Show two or three faces and hold still.")


class Probe:
    """Timestamp observations in milliseconds so dropped frames count as gaps."""

    def __init__(self, scan=None, *, temporal=False, estimate=False, practice=False):
        tracker = TemporalTracker if temporal else SettledTracker
        self.tracker = StateTracker(scan, practice=practice) if estimate else tracker(scan)
        self.motion = Motion()
        self.layer_motion = LayerMotion() if estimate else None
        self.was_clear = False
        self.flow = None
        self.start = read_scan(scan) if scan is not None else SOLVED
        self.model = CubeView(self.start)
        self.counts = Counter()
        self.views = Counter()
        self.grids = Counter()
        self.first_pause = None
        self.locked = False
        self.covered = False
        self.state = self.start
        self.moves = []
        self.lost_since = None
        self.last_ready = None
        self.last_instruction = None

    def step(self, ms, faces, image=None):
        self.flow = self.motion.step(ms, image, faces) if image is not None else None
        sample = self.tracker.step(ms, faces, self.flow)
        sample["view"] = visibility(sample, len(faces))
        self.views[sample["view"]] += 1
        self.grids[len(faces)] += 1
        decision = sample["decision"]
        if decision == "rescan" and self.locked and self.first_pause is None:
            self.first_pause = ms
        self.counts[decision] += 1
        self.locked = self.tracker.locked
        layer = None
        if self.layer_motion is not None:
            reset = (not self.locked or decision == "rescan" or sample.get("recovered_layout")
                     or len(self.tracker.moves) != len(self.moves))
            layer = self.layer_motion.step(ms, image, *self.tracker.observation, reset=reset)
        if not self.locked or decision == "rescan":
            self.model.layer = None
        if decision == "rescan":
            self.model.preview = None
            return sample, "State unclear", "Show another angle. If the view still disagrees, restart the check."
        if not self.locked:
            return sample, "Finding starting grip", guidance(sample)
        for move in self.tracker.moves[len(self.moves):]:
            self.moves.append(move)
            self.state = moved(self.state, move)
            self.covered = False
            self.last_ready = None
        # Keep display smoothing and relative notation out of recognition.
        continued = tracks = None
        if isinstance(self.tracker, StateTracker):
            if sample.get("recovered_layout"):
                self.state = self.model.state = sticker_map(self.tracker.state)
                self.model.animation.clear()
                self.last_ready = None
            tracks = self.tracker.tracks
            if sample["grip"] == "continued":
                continued = self.tracker.orientation.rotation
            self.model.preview = (sticker_map(self.tracker.estimate)
                                  if sample["layout"] == "likely" else None)
        self.model.follow(ms, *self.tracker.observation, self.moves, continued=continued, tracks=tracks)
        # A clear, unchanged sticker layout vetoes motion from a regrip.
        recent = self.model.seen is not None and ms-self.model.seen <= 300
        # A single uncertain direct reading between clear frames is often
        # a finger sliding over the grid during a change of grip.
        flicker = self.was_clear and sample.get("grip") == "direct" and decision == "uncertain"
        self.was_clear = decision == "ready"
        show = recent and self.model.preview is None and not (self.was_clear or flicker)
        self.model.layer = layer if show else None
        if self.model.layer is not None:
            move, progress = self.model.layer
            sample["layer_preview"] = dict(move=move, degrees=round(90*progress))
        if self.model.preview is not None:
            self.last_ready = None
            return sample, "Likely layout", layout_hint(sample)
        # Keep the instruction legible through brief dropouts. The live
        # visibility label and amber indicator still reflect each frame.
        if sample["status"] == "lost":
            self.last_ready = None
            if self.lost_since is None:
                self.lost_since = ms
            if ms - self.lost_since >= 300 and len(self.moves) >= 2 and self.state == self.start:
                self.covered = True
            return sample, "View lost", guidance(sample)
        self.lost_since = None
        if decision == "uncertain":
            if sample.get("changed_face"):
                self.last_ready = None
                return sample, "Possible change", change_hint(sample["changed_face"])
            if (self.last_ready is not None and ms-self.last_ready < 250
                    and not sample.get("possible") and not sample["conflicts"]):
                return sample, *self.last_instruction
            return sample, "Uncertain", guidance(sample)
        if decision == "provisional":
            self.last_ready = None
            return sample, "Checking a turn", guidance(sample)
        self.last_ready = ms
        self.last_instruction = self.instruction()
        return sample, *self.last_instruction

    def instruction(self):
        if isinstance(self.tracker, StateTracker) and self.tracker.gap_index is not None:
            return "Tracking layout", "The dots in the history mark missed turns. Check the 3D cube."
        if not self.moves:
            return "Grip found", "Turn any one face a quarter turn. Pause so we can check it."
        if self.moves[0].endswith("2") or len(self.moves) > 2 or (
                len(self.moves) == 2 and self.state != self.start):
            return "Check mismatch", "I didn’t see one turn and its undo. Check the center color and restart the check."
        if len(self.moves) == 1:
            return "Turn detected", "Check the center color below. Turn the same face back, then hold still."
        if not self.covered:
            return ("Back to solved" if self.start == SOLVED else "Back to start"), "Cover the cube for one second. Uncover it without turning a layer."
        return "View recovered", "Check the dots and moves against your cube. Stop when finished."


class Window:
    practice = False

    def __init__(self, root, reader, device, *, guided=False, rotate=False, baseline=False,
                 temporal=False, estimate=False, predict=False, models=None, rapid=True):
        import tkinter as tk
        self.models, self.rapid = models, rapid
        self.comparison = None
        if models is not None:
            estimate = baseline = True
            rotate = rotate or not guided
        self.root, self.reader, self.device = root, reader, device
        self.capture = self.timer = None
        self.guided = guided or rotate
        self.rotate = rotate
        self.baseline = baseline
        self.estimate = estimate
        self.predict = predict
        self.temporal = temporal or estimate
        self.phase = 0
        self.recording = None
        self.automatic = True
        self.scan = self.palette = None
        mode = "State estimation" if estimate else "Experimental tracking" if temporal else "Webcam check"
        if models is not None:
            mode = "Stabilized comparison"
        root.title(f"CubeAlong  /  {mode}")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.video = tk.Canvas(root, width=342, height=608, bg="#161F30", highlightthickness=0)
        self.video.grid(row=0, column=0, padx=16, pady=16)
        self.item = self.video.create_image(0, 0, anchor="nw")
        if models is not None:
            from .comparison_panel import ComparisonPanel
            self.panel = ComparisonPanel(root)
        else:
            self.panel = ModelPanel(root)
        side = tk.Frame(root, width=408, height=608, bg=BG)
        side.grid(row=0, column=2, padx=(6, 20))
        side.pack_propagate(False)

        def label(text, size, color=TEXT, bold=False):
            widget = tk.Label(side, text=text, bg=BG, fg=color, anchor="w",
                              font=("DejaVu Sans", size, "bold" if bold else "normal"),
                              justify="left", wraplength=395)
            widget.pack(fill="x", pady=(6, 8))
            return widget

        label("CUBEALONG    /    "+("STABILIZED COMPARISON" if models is not None else "CAMERA CHECK"),
              12, MINT, True)
        self.status = label("Camera off", 23, TEXT, True)
        if rotate:
            intro = "Start solved. Show three sides together, then roll the cube to show the opposite corner."
        elif guided:
            intro = "Start with a solved or scrambled cube. Scan six faces without turning a layer."
        else:
            intro = "Start with a solved cube. The preview uses the center of the image."
        self.hint = label(intro, 15)
        self.stats = label("", 12, MUTED)
        self.turn_caption = "ORIGINAL TRACKER    /    YOUR GRIP" if models is not None else "TURNS IN YOUR GRIP"
        self.caption = label(self.turn_caption if models is not None else "ESTIMATED TURNS", 11, MUTED, True)
        self.history = label("—", 18, MINT, True)
        self.latest = label("", 12, MUTED)
        self.action = tk.Button(side, command=self.accept, bg=MINT, fg=BG,
                                font=("DejaVu Sans", 13, "bold"), pady=6)
        self.switch = tk.Button(side, command=self.switch_scan, bg=TEXT, fg=BG,
                                font=("DejaVu Sans", 12), pady=4)
        controls = tk.Frame(side, bg=BG)
        controls.pack(side="bottom", fill="x", pady=(12, 0))
        style = dict(font=("DejaVu Sans", 12, "bold"), fg=BG, pady=9)
        self.button = tk.Button(controls, command=self.toggle, text="Start camera", bg=MINT, **style)
        self.button.pack(side="left", expand=True, fill="x")
        self.record = tk.Button(controls, command=self.toggle_recording, text="Record",
                                state="disabled", bg=TEXT, **style)
        self.record.pack(side="left", expand=True, fill="x", padx=(8, 0))
        self.privacy = tk.Label(side, text="RECORDING OFF  ·  Local only", bg="#26354B",
                                fg=TEXT, font=("DejaVu Sans", 11, "bold"), pady=5)
        self.privacy.pack(side="bottom", fill="x")
        if self.baseline:
            for widget in (root, self.button, self.record, self.action):
                widget.bind("<space>", self.advance)
        root.bind("<Escape>", self.close)
        root.bind("c", self.accept)
        root.bind("a", self.auto_mode)
        self.video.bind("<Button-1>", self.retake)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def advance(self, event=None):
        if self.capture is not None and self.scan is None and self.phase+1 < len(STEPS):
            self.phase += 1
            self.show_step()
            print("Step", self.phase+1, flush=True)
        return "break"

    def show_step(self):
        label, hint = STEPS[self.phase]
        self.status.configure(text=f"{self.phase+1}/{len(STEPS)}  {label}", fg=TEXT)
        self.hint.configure(text=hint)
        last = self.phase+1 == len(STEPS)
        self.action.configure(text="Finish and stop camera" if last else "Next step  ·  Space",
                              command=self.stop if last else self.advance, state="normal")
        self.action.pack(side="bottom", fill="x", pady=(4, 6))

    def toggle_recording(self):
        if self.recording is not None:
            self.finish_recording()
        elif self.capture is not None and self.scan is None:
            try:
                self.recording = Recording()
            except OSError:
                self.privacy.configure(text="Recording unavailable. Check FFmpeg and disk.", fg=AMBER)
                return
            self.record.configure(text="Stop recording", bg=AMBER)
            self.privacy.configure(text="● RECORDING  ·  Local only  ·  Silent", bg="#792F40", fg=TEXT)
            print("Recording started", flush=True)

    def finish_recording(self, failed=False):
        if self.recording is None:
            return
        recording, self.recording = self.recording, None
        self.record.configure(text="Record", bg=TEXT)
        try:
            path = recording.close()
        except OSError:
            failed = True
        if failed:
            self.privacy.configure(text="Recording failed. Check disk and FFmpeg.", bg=BG, fg=AMBER)
            print("Recording incomplete", flush=True)
        else:
            self.privacy.configure(text="Saved locally  ·  Recording off", bg="#173934", fg=MINT)
            print("Silent recording saved", path, recording.frames, "frames", flush=True)
            return path

    def retake(self, event):
        if self.scan is None or not 526 <= event.y < 590:
            return
        index = (event.x - 9)//54
        if 0 <= index < 6 and ORDER[index] in self.scan.readings:
            if isinstance(self.scan, RotationScan):
                self.scan.retake(ORDER[index])
            else:
                self.scan.select(ORDER[index])
            self.stats.configure(text="")
            self.show_scan()

    def auto_mode(self, event=None):
        if isinstance(self.scan, GuidedScan) and self.scan.face is not None:
            self.automatic = True
            self.scan.select(self.scan.face)
            self.show_scan()

    def switch_scan(self):
        self.rotate = not self.rotate
        self.begin_scan()

    def begin_scan(self):
        self.automatic = True
        self.stats.configure(text="")
        self.video.delete("outline")
        if self.rotate:
            self.scan = RotationScan()
            self.switch.configure(text="Start over with guided scan")
        else:
            self.scan = GuidedScan()
            self.scan.select("U")
            self.switch.configure(text="Solved cube? Start over with free rotation")
        self.switch.pack(side="bottom", fill="x", pady=2)
        self.action.configure(command=self.accept)
        self.action.pack(side="bottom", fill="x", pady=(4, 6))
        self.show_scan()

    def accept(self, event=None):
        if self.scan is None:
            return
        if isinstance(self.scan, RotationScan) or self.scan.face is None:
            if self.scan.palette is None:
                return
            start = None if isinstance(self.scan, RotationScan) else self.scan.scan
            self.probe = Probe(start, temporal=self.temporal, estimate=self.estimate,
                               practice=self.practice)
            self.table = detector_table(self.scan.palette.white)
            if self.models is not None:
                from .live import LiveRecovery
                self.comparison = LiveRecovery(self.models, start, rapid=self.rapid)
                self.comparison.cool = self.table is not None
            self.panel.reset(waiting=True)
            self.record.configure(state="normal")
            self.privacy.configure(text="RECORDING OFF  ·  Click Record to save", fg=AMBER)
            print("Turn check ready", flush=True)
            self.palette = self.scan.palette
            self.scan = None
            self.start = monotonic()
            self.action.pack_forget()
            self.switch.pack_forget()
            self.caption.configure(text=self.turn_caption)
            self.history.configure(text="—")
            self.latest.configure(text="")
            self.video.delete("scan")
            self.video.delete("outline")
            if self.baseline:
                self.show_step()
            return
        if self.automatic:
            self.automatic = False
            self.scan.select(self.scan.face)
            self.show_scan()
            return
        try:
            self.scan.capture(self.elapsed())
        except ValueError as error:
            self.stats.configure(text=str(error), fg=AMBER)
            return
        self.stats.configure(text="")
        self.show_scan()

    def elapsed(self):
        return round(1000*(monotonic()-self.start))

    def show_scan(self):
        canvas, scan = self.video, self.scan
        canvas.delete("scan")
        self.caption.configure(text="")
        self.history.configure(text="")
        self.latest.configure(text="Click a face below the preview to retake it.")
        if isinstance(scan, RotationScan):
            self.show_rotation()
            return
        if scan.face is not None:
            face = scan.face
            self.status.configure(text=f"{NAMES[face].capitalize()} center", fg=TEXT)
            instructions = ("Rotate the whole cube. Pause for automatic capture."
                            if self.automatic else "Align the dots and press C. Press A for auto mode.")
            self.hint.configure(text=f"Show {NAMES[face]} to the camera with {NAMES[TOP[face]]} on top. "
                                + instructions)
            self.action.configure(text="Use fixed guide" if self.automatic else "Capture face  ·  C",
                                  state="normal")
            canvas.create_rectangle(0, 0, 342, 46, fill=BG, outline="", tags="scan")
            canvas.create_text(171, 23, text=f"{NAMES[TOP[face]].upper()} ON TOP",
                               fill=TEXT, font=("DejaVu Sans", 12, "bold"), tags="scan")
        else:
            ok = scan.palette is not None
            self.status.configure(text="Review colors" if ok else "Recheck faces", fg=MINT if ok else AMBER)
            self.hint.configure(text="The scan is physically possible. Compare all six grids with your cube."
                                if ok else scan.error)
            self.action.configure(text="Check a turn  ·  C" if ok else "Choose a face to retake",
                                  state="normal" if ok else "disabled")
        canvas.create_rectangle(0, 490, 342, 608, fill=BG, outline="", tags="scan")
        canvas.create_text(171, 508, text=f"{len(scan.readings)} of 6 faces captured",
                           fill=TEXT, font=("DejaVu Sans", 11), tags="scan")
        for i, face in enumerate(ORDER):
            x = 9 + 54*i
            canvas.create_text(x+24, 585, text=face, fill=MINT if face == scan.face else TEXT,
                               font=("DejaVu Sans", 11, "bold"), tags="scan")
            for k in range(9):
                a, b = x + 16*(k%3), 526 + 16*(k//3)
                rgb = (42, 52, 64)
                if scan.scan:
                    rgb = COLORS.get(scan.scan[face][k], (95, 95, 95))
                elif face in scan.readings:
                    rgb = scan.readings[face][k][::-1]
                canvas.create_rectangle(a, b, a+14, b+14, outline="", tags="scan",
                                        fill="#%02x%02x%02x" % tuple(map(int, rgb)))

    def show_rotation(self):
        scan, canvas = self.scan, self.video
        ready = scan.palette is not None
        self.status.configure(text="Review colors" if ready else "Rotate freely", fg=MINT if ready else TEXT)
        self.hint.configure(text=scan.error or (
            "Check the swatches below. Keep rotating to refine them, or continue if the cube is still solved."
            if ready else "Show a corner, then roll toward the opposite corner. Keep the layers fixed."))
        self.action.configure(text="Cube is solved · Check a turn  ·  C" if ready else "Waiting for six colors",
                              state="normal" if ready else "disabled")
        self.latest.configure(text="Click a swatch to reset just that color.")
        canvas.create_rectangle(0, 490, 342, 608, fill=BG, outline="", tags="scan")
        canvas.create_text(171, 508, text=f"{len(scan.readings)} of 6 colors captured",
                           fill=TEXT, font=("DejaVu Sans", 11), tags="scan")
        for i, face in enumerate(ORDER):
            x = 9 + 54*i
            color = scan.readings.get(face)
            fill = "#2A3440" if color is None else "#%02x%02x%02x" % tuple(map(int, color[::-1]))
            canvas.create_rectangle(x+4, 527, x+44, 567, fill=fill, outline="", tags="scan")
            canvas.create_text(x+24, 581, text=NAMES[face], fill=MUTED if color is None else TEXT,
                               font=("DejaVu Sans", 9), tags="scan")

    def scan_frame(self, image, ms):
        scan = self.scan
        self.video.delete("outline")
        if isinstance(scan, RotationScan):
            before = scan.revision
            outlines = scan.observe(ms, image, self.reader.detect(image))
            for corners in outlines:
                self.video.create_polygon(*(corners*(342/432)).ravel().tolist(), outline=MINT,
                                          fill="", width=2, tags="outline")
            self.video.tag_raise("scan")
            if scan.revision != before:
                self.show_scan()
            missing = [NAMES[f] for f in ORDER if f not in scan.readings]
            if scan.palette is not None:
                message = "All six colors ready"
            elif not missing:
                message = "Tilt the cube to separate similar colors."
            elif len(missing) <= 3:
                message = "Still looking for " + ", ".join(missing)
            elif scan.last_visible is None or ms-scan.last_visible > 700:
                message = "Keep the cube in view and fingers near the edges."
            else:
                message = "Learning colors from different angles"
            self.stats.configure(text=message, fg=MUTED)
            return
        if scan.face is None:
            return
        corners = GUIDE
        if self.automatic:
            face = scan.face
            corners, message = scan.auto(ms, image, self.reader.detect(image))
            self.stats.configure(text=message, fg=AMBER if scan.blocked else MUTED)
            if face != scan.face:
                self.show_scan()
                return
        else:
            scan.observe(ms, image)
        if corners is not None:
            scale = 342/432
            self.video.create_polygon(*(corners*scale).ravel().tolist(), outline=MINT,
                                      fill="", width=2, tags="outline")
            for k, (x, y) in enumerate(project_grid(corners, CENTERS)*scale):
                color = AMBER if k in scan.blocked else TEXT
                self.video.create_oval(x-5, y-5, x+5, y+5, outline=BG, fill=color, tags="outline")
            self.video.tag_raise("scan")

    def toggle(self):
        if self.capture is not None:
            self.stop()
            return
        self.phase = 0
        self.privacy.configure(text="RECORDING OFF  ·  Local only", bg="#26354B", fg=TEXT)
        self.reader.reset_lighting()
        self.finder, self.table = Stabilizer(), None
        self.probe = Probe(temporal=self.temporal, estimate=self.estimate)
        self.memory = (CubeMemory(predict=self.predict) if self.estimate else
                       GridMemory() if self.temporal else None)
        self.start = monotonic()
        self.capture = cv2.VideoCapture(self.device)
        if not self.capture.isOpened():
            self.stop("Camera unavailable. Check permissions and close other camera apps.")
            return
        self.configure_camera()
        self.button.configure(text="Stop camera", bg=AMBER)
        if not self.guided:
            self.record.configure(state="normal")
            self.panel.reset(waiting=True)
            self.caption.configure(text=self.turn_caption)
        self.history.configure(text="—")
        self.latest.configure(text="")
        if self.guided:
            self.begin_scan()
        elif self.baseline:
            self.show_step()
        self.tick()

    def configure_camera(self):
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def tick(self):
        from PIL import ImageTk
        self.timer = None
        try:
            ok, frame = self.capture.read()
            if not ok:
                self.stop("Camera disconnected. Check the device and try again.")
                return
            started = monotonic()
            ms = self.elapsed()
            image = center_view(frame)
            if self.scan is not None:
                self.scan_frame(image, ms)
                self.photo = ImageTk.PhotoImage(preview(image, []))
                self.video.itemconfigure(self.item, image=self.photo)
                self.timer = self.root.after(15, self.tick)
                return
            detections = ()
            if self.estimate and self.palette is not None:
                # Normalize only the model input. Read every color and
                # measure motion in the original calibrated image.
                model_image = cv2.LUT(image, self.table) if self.table is not None else image
                detections = self.finder.step(ms, image, self.reader.detect(model_image))
                faces = cube_grids(ms, image, detections, self.palette, self.memory)
            else:
                faces = self.reader(image, palette=self.palette) if self.palette else self.reader(image)
                if self.memory is not None:
                    faces = self.memory.step(ms, image, faces, self.palette)
            sample, title, hint = self.probe.step(ms, faces, image)
            if self.predict:
                sample["pose_forecast"] = self.memory.recovered_side is not None
            if self.comparison is None:
                self.panel.update(self.probe.model, ms, sample)
            else:
                # Same frame, time and measured grids. Neither search gets the step prompt.
                info = self.comparison.step(ms, image, faces, detections=detections)
                original = self.probe.tracker
                info["differences"] = int((original.state != self.comparison.search.anchor).sum())
                sample["comparison"] = info
                self.panel.update(original, self.comparison, ms, sample,
                                  original_layer=self.probe.model.layer, recording=self.recording is not None)
                if self.recording is not None:
                    info["processing_ms"] = round(1000*(monotonic()-started), 2)
                    info["cool"] = self.comparison.cool
                    info["outlines"] = [(box.confidence, box.corners.tolist()) for box in self.comparison.boxes]
            phase = self.phase+1 if self.baseline else None
            if self.recording is not None:
                try:
                    self.recording.write(image, ms, sample, self.probe.moves, phase,
                                         faces=faces if self.temporal else None, flow=self.probe.flow)
                except OSError:
                    self.finish_recording(failed=True)
            guides = self.memory.guides if self.estimate else ()
            if self.comparison is not None:
                # A predicted neighbor can jump between tilt solutions.
                # Keep the camera overlay tied to measured faces only.
                faces = [f for f in faces if not f.projected]
                guides = ()
            self.photo = ImageTk.PhotoImage(preview(image, faces, sample.get("suspect", ()), guides))
            self.video.itemconfigure(self.item, image=self.photo)
            clear = self.probe.locked and sample["decision"] == "ready"
            if not self.baseline:
                self.status.configure(text=title, fg=MINT if clear else AMBER)
                self.hint.configure(text=hint)
            fps = self.probe.counts.total()/max(.001, monotonic()-self.start)
            faces_seen, visible = sample["faces"], sample.get("visible", 0)
            noun = "face" if faces_seen == 1 else "faces"
            view = sample["view"]
            if self.baseline and not clear:
                status = {"rescan": "State unclear", "provisional": "Checking turn"}.get(
                    sample["decision"], "Uncertain")
                view = f"{status} · {view}"
            stats = f"{view}\n{faces_seen} {noun}   /   {visible} stickers   /   {fps:.1f} fps"
            if self.comparison is not None:
                stats = f"Camera   /   {faces_seen} {noun}   /   {visible} stickers   /   {fps:.1f} fps"
                stats += f"\nOriginal   /   {view}"
            elif self.estimate:
                stats += f"\nGrip {sample['grip']}   ·   Layout {sample['layout']}"
            self.stats.configure(fg=AMBER if self.baseline and not clear else MUTED, text=stats)
            history = self.probe.model.history
            tokens = [token for token, _ in history[-8:]]
            latest = history[-1][1] if history else ""
            if sample.get("history_gap"):
                gap = self.probe.tracker.gap_index
                tokens = ["…"] + [token for token, _ in history[max(gap, len(history)-7):]]
                if gap == len(history):
                    latest = "Layout recovered · moves unclear"
            self.history.configure(text="  ".join(tokens) or "—")
            self.latest.configure(text=latest)
            self.timer = self.root.after(1, self.tick)
        except Exception:
            self.stop("Preview stopped because tracking failed. Check the terminal.")
            raise

    def stop(self, message=None):
        if message is None:
            message = "Camera off. Restart to scan again." if self.guided else "Camera off. Return to solved before restarting."
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            if self.guided:
                completed = len(self.scan.readings) if self.scan is not None else 6
                print("Faces captured", completed, "Started turn check", self.scan is None, flush=True)
            print("Camera off.", dict(self.probe.counts), "Estimated", self.probe.moves, flush=True)
            print("Readable grids per frame", dict(self.probe.grids), "Views", dict(self.probe.views),
                  "Grip found", self.probe.locked, "First pause (ms)", self.probe.first_pause, flush=True)
        if self.comparison is not None:
            print("Experimental display changes", self.comparison.preview.changes,
                  "Supported updates", self.comparison.changes,
                  "Revisions", self.comparison.revisions, flush=True)
            self.comparison = None
        self.finish_recording()
        self.record.configure(state="disabled")
        self.palette = self.scan = self.probe = None
        self.memory = self.finder = self.table = None
        self.panel.reset()
        self.action.pack_forget()
        self.switch.pack_forget()
        self.video.delete("scan")
        self.video.delete("outline")
        self.caption.configure(text=self.turn_caption)
        if self.privacy["text"].startswith("RECORDING OFF"):
            self.privacy.configure(text="No recording saved", fg=MUTED)
        if self.guided:
            self.latest.configure(text="")
        self.video.itemconfigure(self.item, image="")
        self.photo = None
        self.status.configure(text="Camera off", fg=TEXT)
        self.stats.configure(text="")
        self.hint.configure(text=message)
        self.button.configure(text="Start camera", bg=MINT)

    def close(self, event=None):
        self.stop()
        self.root.destroy()


def main():
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--scan", action="store_true", help="Calibrate and read a solved or scrambled cube")
    parser.add_argument("--rotate", action="store_true", help="Calibrate a solved cube in any order")
    parser.add_argument("--baseline", action="store_true", help="Guide four manual test steps with Next step or Space")
    parser.add_argument("--temporal", action="store_true", help="Try the experimental tracker with a guided scan")
    parser.add_argument("--estimate", action="store_true", help="Recover layouts independently of turn history")
    parser.add_argument("--predict", action="store_true", help="Try short 3D forecasts after seam tracking fails")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("TURNS", "ACTIVITY"),
                        help="Compare the original tracker and experimental recovery using two local checkpoints")
    parser.add_argument("--partial-only", action="store_true", help="Disable extra rapid-turn searches in comparison")
    args = parser.parse_args()
    if args.partial_only and not args.compare:
        parser.error("--partial-only requires --compare")
    models = None
    if args.compare:
        from .live import LiveModels
        try:
            models = LiveModels(*args.compare, "cuda" if args.cuda else "cpu")
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            parser.error(f"Cannot load comparison. Use the training environment and both checkpoints. {error}")
    if args.predict and not (args.estimate or args.compare):
        parser.error("--predict requires --estimate")
    if (args.temporal or args.estimate) and not (args.scan or args.rotate or args.compare):
        parser.error("--temporal and --estimate need --scan or --rotate for calibrated color votes")
    reader = GridReader(cuda=args.cuda)
    window = Window(tk.Tk(), reader, args.device, guided=args.scan, rotate=args.rotate, baseline=args.baseline,
                    temporal=args.temporal, estimate=args.estimate, predict=args.predict,
                    models=models, rapid=not args.partial_only)
    try:
        window.root.mainloop()
    finally:
        if window.capture is not None:
            window.capture.release()
        window.finish_recording()


if __name__ == "__main__":
    main()
