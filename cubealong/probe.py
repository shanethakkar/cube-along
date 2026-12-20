"""A local, opt-in webcam check with a solved cube. No video or audio is saved."""

import argparse
from collections import Counter
from time import monotonic

import cv2
from PIL import Image, ImageDraw

from .faces import CENTERS, GridReader
from .geometry import COLORS, SOLVED, moved
from .tracking import Tracker

BG = "#0B101B"
TEXT = "#F3F6FA"
MINT = "#64E4C5"
AMBER = "#FFC174"
MUTED = "#A8B6CA"
CENTERS_BY_NAME = dict(U="white", R="red", F="green", D="yellow", L="orange", B="blue")


def turn_label(move):
    """The letter names a center color even when the player changes grip."""
    direction = {"": "clockwise", "'": "counterclockwise", "2": "half turn"}[move[1:]]
    return f"{CENTERS_BY_NAME[move[0]].capitalize()} center · {direction}"


def center_view(frame):
    """Match the detector's portrait input without stretching or mirroring."""
    h, w = frame.shape[:2]
    scale = max(432/w, 768/h)
    width, height = round(432/scale), round(768/scale)
    x, y = (w-width)//2, (h-height)//2
    return cv2.resize(frame[y:y+height, x:x+width], (432, 768), interpolation=cv2.INTER_AREA)


def preview(image, faces):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    for face in faces:
        corners = [tuple(p) for p in face.corners]
        draw.line(corners + corners[:1], fill=TEXT, width=2)
        for (x, y), color in zip(face.project(CENTERS), face.stickers):
            draw.ellipse((x-7, y-7, x+7, y+7), fill=COLORS.get(color),
                         outline=BG if color in COLORS else TEXT, width=2)
    return picture.resize((342, 608), Image.Resampling.BILINEAR)


def visibility(sample, grids):
    """Report the first missing observation, independently of any requested move."""
    if not grids:
        return "No readable grid"
    if not sample["faces"]:
        return "Grid geometry unclear"
    if sample["faces"] == 1:
        return "Only one face fits"
    if sample["status"] == "lost":
        return "Grip unclear"
    if sample["conflicts"]:
        return "Colors disagree"
    if sample["visible"] < 10:
        return "Too few stickers"
    return "Clear view"


class Probe:
    """Timestamp observations in milliseconds so dropped frames count as gaps."""

    def __init__(self):
        self.tracker = Tracker(1000, [], require_multiface=True)
        self.counts = Counter()
        self.views = Counter()
        self.grids = Counter()
        self.first_pause = None
        self.locked = False
        self.streak = 0
        self.covered = False
        self.state = SOLVED
        self.moves = []
        self.lost_since = None
        self.last_ready = None
        self.last_instruction = None

    def step(self, ms, faces):
        sample = self.tracker.step(ms, faces)
        sample["view"] = visibility(sample, len(faces))
        self.views[sample["view"]] += 1
        self.grids[len(faces)] += 1
        decision = sample["decision"]
        if decision == "rescan" and self.locked and self.first_pause is None:
            self.first_pause = ms
        self.counts[decision] += 1
        if not self.locked:
            if self.tracker.beam.paths[0] or decision == "rescan":
                # Ignore apparent turns while the user is still positioning
                # the solved cube. Never reset this way once tracking starts.
                self.tracker = Tracker(1000, [], require_multiface=True)
                self.streak = 0
            else:
                self.streak = self.streak + 1 if decision == "ready" else 0
            self.locked = self.streak >= 3
            if not self.locked:
                hint = "Hold a solved cube in the center. Tilt it so two or three faces are visible."
                return sample, "Finding starting grip", hint
        for event in self.tracker.confirmations.events[len(self.moves):]:
            self.moves.append(event["move"])
            self.state = moved(self.state, event["move"])
            self.covered = False
            self.last_ready = None
        if decision == "rescan":
            return sample, "Tracking paused", "Return the cube to solved and restart the check."
        # Keep the instruction legible through brief dropouts. The live
        # visibility label and amber indicator still reflect each frame.
        if sample["status"] == "lost":
            self.last_ready = None
            if self.lost_since is None:
                self.lost_since = ms
            if ms - self.lost_since >= 300 and len(self.moves) >= 2 and self.state == SOLVED:
                self.covered = True
            return sample, "View lost", "Show two or three faces again and hold still."
        self.lost_since = None
        if decision == "uncertain":
            if self.last_ready is not None and ms-self.last_ready < 250:
                return sample, *self.last_instruction
            return sample, "Uncertain", "Hold still. Show two faces with your fingers clear of the stickers."
        if decision == "provisional":
            self.last_ready = None
            return sample, "Checking a turn", "Hold the cube steady for a moment."
        self.last_ready = ms
        self.last_instruction = self.instruction()
        return sample, *self.last_instruction

    def instruction(self):
        if not self.moves:
            return "Grip found", "Turn any one face a quarter turn. Pause so we can check it."
        if self.moves[0].endswith("2") or len(self.moves) > 2 or (
                len(self.moves) == 2 and self.state != SOLVED):
            return "Check mismatch", "I didn’t see one turn and its undo. Check the center color and restart from solved."
        if len(self.moves) == 1:
            return "Turn detected", "Check the center color below. Turn the same face back, then hold still."
        if not self.covered:
            return "Back to solved", "Cover the cube for one second. Uncover it without turning a layer."
        return "View recovered", "Check the dots and moves against your cube. Stop when finished."


class Window:
    def __init__(self, root, reader, device):
        import tkinter as tk
        self.root, self.reader, self.device = root, reader, device
        self.capture = self.timer = None
        root.title("CubeAlong  /  Webcam check")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.video = tk.Canvas(root, width=342, height=608, bg="#161F30", highlightthickness=0)
        self.video.grid(row=0, column=0, padx=16, pady=16)
        self.item = self.video.create_image(0, 0, anchor="nw")
        side = tk.Frame(root, width=408, height=608, bg=BG)
        side.grid(row=0, column=1, padx=(6, 20))
        side.pack_propagate(False)

        def label(text, size, color=TEXT, bold=False):
            widget = tk.Label(side, text=text, bg=BG, fg=color, anchor="w",
                              font=("DejaVu Sans", size, "bold" if bold else "normal"),
                              justify="left", wraplength=395)
            widget.pack(fill="x", pady=(6, 8))
            return widget

        label("CUBEALONG    /    CAMERA CHECK", 12, MINT, True)
        self.status = label("Camera off", 23, TEXT, True)
        self.hint = label("Start with a solved cube. The preview shows the center of the camera image.", 15)
        self.stats = label("", 12, MUTED)
        label("ESTIMATED TURNS", 11, MUTED, True)
        self.history = label("—", 18, MINT, True)
        self.latest = label("", 12, MUTED)
        self.button = tk.Button(side, command=self.toggle, text="Start camera",
                                bg=MINT, fg=BG, font=("DejaVu Sans", 14, "bold"), pady=9)
        self.button.pack(side="bottom", fill="x", pady=(12, 0))
        tk.Label(side, text="Local only  •  No recording  •  Esc closes", bg=BG,
                 fg=MUTED, font=("DejaVu Sans", 12)).pack(side="bottom")
        root.bind("<Escape>", self.close)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def toggle(self):
        if self.capture is not None:
            self.stop()
            return
        self.reader.reset_lighting()
        self.probe = Probe()
        self.start = monotonic()
        self.capture = cv2.VideoCapture(self.device)
        if not self.capture.isOpened():
            self.stop("Camera unavailable. Check permissions and close other camera apps.")
            return
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.button.configure(text="Stop camera", bg=AMBER)
        self.history.configure(text="—")
        self.latest.configure(text="")
        self.tick()

    def tick(self):
        from PIL import ImageTk
        self.timer = None
        try:
            ok, frame = self.capture.read()
            if not ok:
                self.stop("Camera disconnected. Check the device and try again.")
                return
            ms = round(1000*(monotonic()-self.start))
            image = center_view(frame)
            faces = self.reader(image)
            sample, title, hint = self.probe.step(ms, faces)
            self.photo = ImageTk.PhotoImage(preview(image, faces))
            self.video.itemconfigure(self.item, image=self.photo)
            clear = self.probe.locked and sample["decision"] == "ready"
            self.status.configure(text=title, fg=MINT if clear else AMBER)
            self.hint.configure(text=hint)
            fps = self.probe.counts.total()/max(.001, monotonic()-self.start)
            faces_seen, visible = sample["faces"], sample.get("visible", 0)
            self.stats.configure(text=f"{sample['view']}\n{faces_seen} faces   /   {visible} stickers   /   {fps:.1f} fps")
            self.history.configure(text="  ".join(self.probe.moves[-8:]) or "—")
            if self.probe.moves:
                self.latest.configure(text=turn_label(self.probe.moves[-1]))
            self.timer = self.root.after(1, self.tick)
        except Exception:
            self.stop("Preview stopped because tracking failed. Check the terminal.")
            raise

    def stop(self, message="Camera off. Return to solved before restarting."):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            print("Camera off.", dict(self.probe.counts), "Confirmed", self.probe.moves, flush=True)
            print("Readable grids per frame", dict(self.probe.grids), "Views", dict(self.probe.views),
                  "Grip found", self.probe.locked, "First pause (ms)", self.probe.first_pause, flush=True)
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
    args = parser.parse_args()
    reader = GridReader(cuda=args.cuda)
    window = Window(tk.Tk(), reader, args.device)
    try:
        window.root.mainloop()
    finally:
        if window.capture is not None:
            window.capture.release()


if __name__ == "__main__":
    main()
