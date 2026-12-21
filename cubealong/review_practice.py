"""Label one actual action per interval from local video, blind to cues and estimates."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image

from .calibration import NAMES
from .geometry import NORMALS, TURNS


def intervals(folder):
    n = json.loads((folder/"complete.json").read_text())["steps"]
    groups = [[] for _ in range(n)]
    with (folder/"frames.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["phase"]].append((row["frame"], row["ms"]))
    if any(not group for group in groups):
        raise ValueError("Missing video interval")
    return groups


def frames(video, start, stop):
    # Decoding sequentially avoids inaccurate time-based seeks on variable-rate MP4s.
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(stop+1):
            if not cap.grab():
                raise ValueError("Video and frame log disagree")
            if i >= start:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Cannot decode clip")
                yield frame
    finally:
        cap.release()


def label(action, group, onset=None, settled=None):
    if action in ("hold", "regrip", "unclear"):
        return {"action": action}
    if action not in TURNS or onset is None or settled is None:
        raise ValueError("Mark both start and finish for a turn.")
    if not group[0][0] <= onset <= settled <= group[-1][0]:
        raise ValueError("Mark the first moving frame before the first settled frame.")
    return dict(action=action, onset=onset, settled=settled)


class Review:
    def __init__(self, root, folder):
        import tkinter as tk
        self.root = root
        root.title("CubeAlong  /  Review the video")
        self.video = folder/"camera.mp4"
        self.groups = intervals(folder)
        self.path = folder/"labels.json"
        self.labels = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.timer = None
        self.picture = tk.Label(root)
        self.picture.grid(row=0, column=0)
        side = tk.Frame(root, padx=16)
        side.grid(row=0, column=1)
        self.status = tk.Label(side, font=("DejaVu Sans", 16, "bold"))
        self.status.pack()
        self.time = tk.Label(side)
        self.time.pack()
        self.slider = tk.Scale(side, orient="horizontal", length=400, showvalue=False,
                               command=lambda v: self.show(int(v)))
        self.slider.pack()
        bar = tk.Frame(side)
        bar.pack()
        for text, command in (("◀ Frame", lambda: self.shift(-1)), ("Play / pause", self.play),
                              ("Frame ▶", lambda: self.shift(1))):
            tk.Button(bar, text=text, command=command).pack(side="left")
        tk.Label(side, text="One turn? Mark its first moving and first settled frames.\n"
                 "Then choose the center and direction as viewed head-on.").pack(pady=8)
        bar = tk.Frame(side)
        bar.pack()
        self.start = tk.Button(bar, command=lambda: self.mark("onset"))
        self.end = tk.Button(bar, command=lambda: self.mark("settled"))
        self.start.pack(side="left")
        self.end.pack(side="left")
        grid = tk.Frame(side)
        grid.pack(pady=6)
        for i, face in enumerate(NORMALS):
            tk.Label(grid, text=NAMES[face].capitalize()).grid(row=i, column=0)
            for j, (suffix, caption) in enumerate((("", "Clockwise"), ("'", "Counterclockwise"),
                                                    ("2", "Half turn")), 1):
                tk.Button(grid, text=caption, command=lambda a=face+suffix: self.save(a)).grid(row=i, column=j)
        bar = tk.Frame(side)
        bar.pack()
        for key, text in (("hold", "Still"), ("regrip", "Regrip only"), ("unclear", "Unclear / multiple")):
            tk.Button(bar, text=text, command=lambda a=key: self.save(a)).pack(side="left")
        self.note = tk.Label(side, wraplength=400)
        self.note.pack(pady=6)
        bar = tk.Frame(side)
        bar.pack()
        for text, delta in (("Previous", -1), ("Next", 1)):
            tk.Button(bar, text=text, command=lambda d=delta: self.load(self.index+d)).pack(side="left")
        tk.Button(bar, text="Close", command=self.close).pack(side="left")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load(next((i for i in range(len(self.groups)) if str(i) not in self.labels), 0))

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def close(self):
        self.pause()
        self.root.destroy()

    def load(self, index):
        if not 0 <= index < len(self.groups):
            return
        self.pause()
        self.index = index
        self.group = self.groups[index]
        self.status.configure(text=f"Clip {index+1} of {len(self.groups)}")
        self.clip = None
        self.clip = list(frames(self.video, self.group[0][0], self.group[-1][0]))
        self.slider.configure(to=len(self.clip)-1)
        saved = self.labels.get(str(index), {})
        self.marks = {k: saved.get(k) for k in ("onset", "settled")}
        self.buttons()
        self.note.configure(text=f"Saved · {saved['action']}" if saved else "No label yet")
        self.show(0)

    def mark(self, key):
        self.pause()
        self.marks[key] = self.group[self.slider.get()][0]
        self.buttons()

    def buttons(self):
        self.start.configure(text=f"Start · {self.marks['onset'] if self.marks['onset'] is not None else '—'}")
        self.end.configure(text=f"Settled · {self.marks['settled'] if self.marks['settled'] is not None else '—'}")

    def show(self, i):
        from PIL import ImageTk
        if self.slider.get() != i:
            self.slider.set(i)
        number, ms = self.group[i]
        self.time.configure(text=f"Frame {number}    ·    {ms/1000:.2f} s")
        rgb = cv2.cvtColor(self.clip[i], cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((342, 608)))
        self.picture.configure(image=self.photo)

    def shift(self, delta):
        self.pause()
        self.show(max(0, min(self.slider.get()+delta, len(self.clip)-1)))

    def play(self):
        if self.timer is not None:
            self.pause()
            return
        if self.slider.get() == len(self.clip)-1:
            self.show(0)
        self.advance()

    def advance(self):
        i = self.slider.get()
        self.timer = None
        if i+1 < len(self.clip):
            delay = max(1, self.group[i+1][1]-self.group[i][1])
            self.timer = self.root.after(delay, self.forward)

    def forward(self):
        self.timer = None
        self.shift(1)
        self.advance()

    def save(self, action):
        self.pause()
        try:
            value = label(action, self.group, **self.marks)
        except ValueError as error:
            self.note.configure(text=str(error))
            return
        self.labels[str(self.index)] = value
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.labels, indent=2))
        tmp.replace(self.path)
        self.note.configure(text=f"Saved · {action}    ·    {len(self.labels)}/{len(self.groups)} reviewed")
        self.load(self.index+1)


def main():
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = tk.Tk()
    Review(root, parser.parse_args().folder)
    root.mainloop()


if __name__ == "__main__":
    main()
