"""A single-camera, solved-start test for slow turns and pauses."""

import argparse
from dataclasses import asdict, dataclass
import json

import cv2
import numpy as np

from .faces import CENTERS, GridReader, read_grids
from .probe import AMBER, MINT, TEXT, Window, center_view, preview
from .recording import DIRECTORY, Recording
from .refine import refine_grids
from .rigid import outlines
from .settled import observation
from .surface import practice_grids


@dataclass(frozen=True)
class Cue:
    title: str
    instruction: str
    requested: str | None = None
    seconds: int = 6


CUES = (
    Cue("Hold still", "Keep two centers in view. Wait for the next instruction.", seconds=4),
    Cue("Red clockwise", "Look at the red center. Turn that layer a quarter turn clockwise, then pause.", "R"),
    Cue("Undo red", "Turn red a quarter turn counterclockwise, then pause.", "R'"),
    Cue("White half turn", "Turn the white layer halfway around in either direction, then pause.", "U2"),
    Cue("Undo white", "Turn white halfway around again, then pause.", "U2"),
    Cue("Change grip", "Rotate the whole cube a little and back. Keep the layers fixed."),
    Cue("Wrong turn test", "The lesson asks for red. Turn GREEN clockwise a quarter turn instead. Pause.", "R"),
    Cue("Undo green", "Turn green counterclockwise a quarter turn. Hold still until the camera stops.", "F'"),
)
ROOT = DIRECTORY / "practice"


def next_split(root):
    # Count completed sessions only. An interrupted retake keeps the same split.
    completed = sum(1 for _ in root.glob("*/*/complete.json"))
    return "holdout" if completed % 5 == 4 else "development"


def crop(frame):
    h, w = frame.shape[:2]
    if h < 768 or w < 432:
        return center_view(frame)
    x, y = (w-432)//2, (h-768)//2
    return frame[y:y+768, x:x+432].copy()


def check_view(image, faces):
    """Only measured, jointly fitted neighbors can pass setup."""
    measured = [f for f in faces if not f.projected]
    if not measured:
        return "Center the cube in the box. Light it from the front."
    corners = np.vstack([f.corners for f in measured])
    low, high = corners.min(0), corners.max(0)
    if np.any(low < [12, 155]) or np.any(high > [420, 613]):
        return "Bring the whole cube inside the box."
    if max(high-low) < 125:
        return "Move the cube closer."
    points = np.vstack([f.project(CENTERS) for f in measured]).astype(int)
    if np.median(image[points[:, 1], points[:, 0]].max(axis=1)) < 85:
        return "Too dim. Light the cube from the front."
    sample, pose, fits = observation(measured)
    if pose is None or len(pose.faces) < 2 or len(fits) != 1:
        return "Tilt toward a corner. Show two adjacent centers."
    if sample["visible"] < 10:
        return "Uncover more stickers and hold still."
    return ""


class PracticeWindow(Window):
    practice = True

    def __init__(self, root, reader, device):
        super().__init__(root, reader, device, rotate=True, estimate=True)
        root.title("CubeAlong  /  Turn and pause")
        self.hint.configure(text="Start solved. Light the cube from the front. After the color scan, "
                                 "Record starts a 46-second test with automatic prompts.")
        self.last_view = self.ready_since = self.armed_at = None
        self.folder = None

    def configure_camera(self):
        cap = self.capture
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def begin_scan(self):
        super().begin_scan()
        self.switch.pack_forget()
        self.record.configure(text="Record", state="disabled")
        self.last_view = self.ready_since = self.armed_at = None
        self.folder = None

    def show_rotation(self):
        super().show_rotation()
        if self.scan.palette is not None:
            self.action.configure(text="Cube solved · Check framing  ·  C")

    def accept(self, event=None):
        if self.scan is None or self.scan.palette is None:
            return
        super().accept(event)
        self.record.configure(text="Record when ready")
        self.privacy.configure(text="RECORDING OFF  ·  Local only", fg=TEXT)
        self.status.configure(text="Frame the cube")
        self.hint.configure(text="Click Record when ready, then hold a corner toward the camera. "
                                 "Recording starts automatically once the view is clear.")
        self.video.create_rectangle(10, 123, 332, 485, dash=(7, 5), width=2, tags="target")

    def toggle_recording(self):
        if self.recording:
            self.stop("Stopped early. This partial test is excluded from scores.")
            return
        if self.scan is not None or self.capture is None:
            return
        if self.armed_at is None:
            self.armed_at = self.elapsed()
            self.record.configure(text="Cancel")
            self.privacy.configure(text="WAITING TO RECORD  ·  Silent", fg=AMBER)
        else:
            self.armed_at = None
            self.record.configure(text="Record when ready")
            self.privacy.configure(text="RECORDING OFF  ·  Local only", fg=TEXT)

    def setup_frame(self, ms, image, faces, shape):
        issue = check_view(image, faces)
        if issue or (self.last_view is not None and ms-self.last_view > 200):
            self.ready_since = None
        if not issue and self.ready_since is None:
            self.ready_since = ms
        self.last_view = ms
        ready = not issue and ms-self.ready_since >= 400
        self.video.itemconfigure("target", outline=MINT if ready else AMBER)
        title = "Good view" if ready else "Frame the cube"
        if self.armed_at is not None:
            remaining = 2000 - (ms-self.armed_at)
            if remaining > 0:
                title = f"Get ready · {(remaining+999)//1000}"
            elif ready:
                self.start_recording()
                return
        self.status.configure(text=title)
        self.stats.configure(text=f"{shape[1]} × {shape[0]}   ·   " + (issue or "Hold still"),
                             fg=MINT if ready else AMBER)

    def start_recording(self):
        self.armed_at = None
        try:
            self.recording = Recording(ROOT / next_split(ROOT))
            self.folder = self.recording.folder
            (self.folder/"cues.json").write_text(json.dumps([asdict(c) for c in CUES], indent=2))
        except OSError:
            self.stop("Recording failed. Check FFmpeg and disk space.")
            return
        self.record.configure(text="Stop recording", bg=AMBER)
        self.privacy.configure(text="● RECORDING  ·  Local only  ·  Silent", bg="#792F40", fg=TEXT)
        self.phase = 0
        self.phase_start = None
        self.caption.configure(text="TURNS IN YOUR GRIP")

    def finish_recording(self, failed=False):
        complete = self.recording is not None and self.phase == len(CUES)
        path = super().finish_recording(failed)
        if complete and path:
            (self.folder/"complete.json").write_text(json.dumps({"steps": len(CUES)}))

    def stop(self, message=None):
        super().stop(message)
        self.record.configure(text="Record")
        if self.armed_at is not None:
            self.privacy.configure(text="No recording saved")
            self.armed_at = None
        self.video.delete("target")
        if self.folder and (self.folder/"complete.json").exists():
            self.hint.configure(text="Test saved locally. Review what actually happened, including any "
                                     "unexpected turns. Leave anything you can't see as unclear.")
            self.history.configure(text="")
            self.caption.configure(text="")
            self.action.configure(text="Review video", command=self.review, state="normal")
            self.action.pack(side="bottom", fill="x", pady=6)

    def review(self):
        import tkinter as tk
        from .review_practice import Review
        window = tk.Toplevel(self.root)
        Review(window, self.folder)
        window.transient(self.root)
        window.grab_set()

    def tick(self):
        from PIL import ImageTk
        self.timer = None
        try:
            ok, frame = self.capture.read()
            if not ok:
                self.stop("Camera disconnected. Check the device and try again.")
                return
            ms = self.elapsed()
            image = crop(frame)
            if self.scan is not None:
                self.scan_frame(image, ms)
                faces = []
            else:
                source = cv2.LUT(image, self.table) if self.table is not None else image
                detections = self.finder.step(ms, image, self.reader.detect(source))
                raw = read_grids(image, detections, palette=self.palette)
                faces = refine_grids(image, detections, self.palette, raw)
                if self.recording is None:
                    self.setup_frame(ms, image, faces, frame.shape)
                    if self.capture is None:
                        return
                if self.recording is not None:
                    # Keep the setup gate on the calibrated measurements.
                    # Once started, also sample detected faces with weak interiors.
                    faces = practice_grids(image, outlines(detections), faces, cool=self.table is not None)
                    if not self.process(ms, image, faces, frame.shape[:2]):
                        return
            self.photo = ImageTk.PhotoImage(preview(image, faces))
            self.video.itemconfigure(self.item, image=self.photo)
            self.timer = self.root.after(1, self.tick)
        except Exception:
            self.stop("Camera stopped. Check the terminal.")
            raise

    def process(self, ms, image, faces, shape):
        if self.phase_start is None:
            self.phase_start = ms
        remaining = CUES[self.phase].seconds*1000 - (ms-self.phase_start)
        if remaining <= 0:
            self.phase += 1
            if self.phase == len(CUES):
                self.stop()
                return False
            self.phase_start = ms
            remaining = CUES[self.phase].seconds*1000
        sample, _, _ = self.probe.step(ms, faces, image)
        self.video.itemconfigure("target", outline=MINT if sample["grip"] == "direct" else AMBER)
        self.panel.update(self.probe.model, ms, sample)
        cue = CUES[self.phase]
        self.status.configure(text=cue.title, fg=TEXT)
        self.hint.configure(text=cue.instruction)
        feedback = sample["view"]
        if sample["status"] == "lost":
            feedback = "View lost · show two centers"
        elif sample["grip"] != "direct":
            feedback = "Tilt to show two centers"
        self.stats.configure(text=f"{self.phase+1} / {len(CUES)}    ·    {(remaining+999)//1000} s left"
                             f"\n{feedback}",
                             fg=MINT if sample["decision"] == "ready" else AMBER)
        gap = self.probe.tracker.gap_index
        history = self.probe.model.history[gap or 0:]
        tokens = [token for token, _ in history[-6:]]
        if gap is not None:
            tokens.insert(0, "…")
        self.history.configure(text="  ".join(tokens) or "—")
        self.latest.configure(text=history[-1][1] if history else "Moves unclear" if gap is not None else "")
        model = self.probe.model
        sample["practice"] = dict(size=list(shape[::-1]), processing_ms=self.elapsed()-ms,
                                  fresh=model.seen == ms,
                                  rotation=model.rotation.tolist() if model.rotation is not None else None)
        try:
            self.recording.write(image, ms, sample, self.probe.moves, self.phase,
                                 faces=faces, flow=self.probe.flow)
        except OSError:
            self.finish_recording(failed=True)
            self.stop("Recording failed. Check disk space.")
            return False
        return True


def main():
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    window = PracticeWindow(tk.Tk(), GridReader(cuda=args.cuda), args.device)
    try:
        window.root.mainloop()
    finally:
        if window.capture is not None:
            window.stop()


if __name__ == "__main__":
    main()
