"""Export an offline color-detection review with an optional, separate BLE reference."""

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .demo import render
from .geometry import COLORS, SOLVED, TURNS, moved
from .vision import PALETTE, observe

WIDTH, HEIGHT = 1408, 960
PANEL = (19, 26, 39)
TEXT, MUTED, MINT = "#F3F6FA", "#A8B6CA", "#64E4C5"
CREDIT = ("Cubed Data V1 • Manas (github.com/KingBobJoeIV) • "
          "CC BY-SA 4.0 • resized and annotated • creativecommons.org/licenses/by-sa/4.0/")


@dataclass
class Reference:
    starts: list[int]
    moves: list[str]
    states: list[dict]

    @classmethod
    def load(cls, path, video):
        data = json.loads(path.read_text())
        with video.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != data["clip"]["sha256"]:
                raise ValueError("Reference belongs to a different recording")
        starts = [item["frame"] for item in data["moves"]]
        moves = [item["move"] for item in data["moves"]]
        scramble = data["solve"]["scramble"].split()
        if not starts or any(m not in TURNS for m in scramble + moves):
            raise ValueError("Expected a labeled outer-turn solve")
        if (starts != sorted(set(starts)) or starts[0] < 0
                or starts[-1] >= data["clip"]["frame_count"]):
            raise ValueError("Invalid reference frame order")
        state = SOLVED
        for move in scramble:
            state = moved(state, move)
        states = [state]
        for move in moves:
            states.append(moved(states[-1], move))
        if states[-1] != SOLVED:
            raise ValueError("Logged moves do not solve the supplied scramble")
        return cls(starts, moves, states)

    def snapshot(self, index):
        count = bisect_right(self.starts, index)
        # BLE timestamps estimate onset. Animate for illustration only.
        if count:
            i = count - 1
            length = min(16, self.starts[count] - self.starts[i]) if count < len(self.starts) else 16
            fraction = (index - self.starts[i]) / length
            if fraction < 1:
                return count, render(self.states[i], (145, 28), self.moves[i], fraction,
                                     scale=2, background=PANEL)
        return count, render(self.states[count], (145, 28), scale=2, background=PANEL)


def font(size, bold=False):
    for family in ("OpenSans", "DejaVuSans"):
        try:
            style = "-Bold" if bold else ("-Regular" if family == "OpenSans" else "")
            return ImageFont.truetype(family + style + ".ttf", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


class Dashboard:
    def __init__(self, reference, credit):
        self.reference = reference
        self.title = font(28, True)
        self.number = font(38, True)
        self.body, self.label = font(19), font(16, True)
        self.base = Image.new("RGB", (WIDTH, HEIGHT), "#0B101B")
        draw = ImageDraw.Draw(self.base)
        draw.text((24, 12), "CubeAlong", font=self.title, fill=TEXT)
        draw.text((213, 22), "VISION REVIEW", font=self.label, fill=MINT)
        for x, title in [(24, "01    Camera"), (476, "02    Visible colors"),
                         (928, "03    Sensor reference" if reference else "03    Detection")]:
            draw.text((x, 74), title, font=self.body, fill=TEXT)
        draw.rounded_rectangle((928, 112, 1384, 879), 16, fill=PANEL)
        if credit:
            draw.text((24, 924), CREDIT, font=font(15), fill=MUTED)
        if reference:
            draw.text((958, 141), "BLUETOOTH MOVE LOG", font=self.label, fill=MINT)
            draw.text((958, 508), "Fixed view   /   white up, green front", font=self.body, fill=TEXT)
            draw.text((958, 543), "Independent of camera detection", font=self.body, fill=MUTED)
            draw.line((958, 590, 1352, 590), fill="#38445A")
        draw.text((958, 731), "VISIBLE COLOR AREA", font=self.label, fill=MUTED)
        for i, face in enumerate("RLDFBU"):
            x = 958 + 66*i
            draw.rounded_rectangle((x, 777, x + 49, 788), 5, fill=COLORS[face])

    def paint(self, frame, obs, index, total, fps):
        canvas = self.base.copy()
        draw = ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (24, 112))
        canvas.paste(Image.fromarray(PALETTE[obs.labels]), (476, 112))
        if obs.box:
            x, y, w, h = obs.box
            for a, dx in [(24+x, 18), (23+x+w, -18)]:
                for b, dy in [(112+y, 18), (111+y+h, -18)]:
                    draw.line([(a+dx, b), (a, b), (a, b+dy)], fill=MINT, width=3)
        status = "Color cluster" if obs.box else "No clear cluster"
        draw.text((904, 74), status, font=self.label, fill=MINT if obs.box else "#FFC174", anchor="rt")
        draw.text((1384, 25), f"{index / fps:05.2f} s    /    {total / fps:05.2f} s",
                  font=self.body, fill=MUTED, anchor="rt")
        if self.reference:
            count, pixels = self.reference.snapshot(index)
            cube = Image.frombytes("RGB", (640, 480), pixels)
            cube = cube.crop((80, 0, 560, 480)).resize((320, 320), Image.Resampling.LANCZOS)
            canvas.paste(cube, (996, 181))
            draw.text((958, 615), f"TURN   {count:02d} / {len(self.reference.moves)}",
                      font=self.label, fill=MUTED)
            for j, move in enumerate(self.reference.moves[max(0, count-5):count]):
                active = j == min(count, 5)-1
                draw.text((958 + j*81, 646), move, font=self.number, fill=MINT if active else MUTED)
        else:
            draw.text((958, 166), status, font=self.title, fill=TEXT)
            draw.text((958, 224), "Color regions only", font=self.body, fill=MINT)
            draw.text((958, 266), "No puzzle state inferred", font=self.body, fill=MUTED)
        areas = obs.areas()
        for i, face in enumerate("RLDFBU"):
            fraction = areas[face] / max(sum(areas.values()), 1)
            draw.text((958 + 66*i, 807), f"{fraction:.0%}", font=self.body, fill=TEXT)
        draw.line((24, 902, 1384, 902), fill="#303A4E", width=4)
        draw.line((24, 902, 24 + round(1360*index/total), 902), fill=MINT, width=4)
        return canvas


def letterbox(bgr):
    h, w = bgr.shape[:2]
    ratio = min(432/w, 768/h)
    x, y = round(w*ratio), round(h*ratio)
    left, top = (432-x)//2, (768-y)//2
    resized = cv2.resize(bgr, (x, y), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(resized, top, 768-y-top, left, 432-x-left, cv2.BORDER_CONSTANT)


def encode(video, output, paint, stride=None):
    """Sample a constant-rate video and encode RGB dashboard images without audio."""
    cap = cv2.VideoCapture(str(video.resolve()))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not total or fps <= 0:
        raise ValueError("Expected video with a known frame count and rate")
    stride = stride or max(1, round(fps / 30))
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps / stride), "-i", "pipe:0",
           "-c:v", "libx264", "-threads", "4", "-crf", "19", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as pipe:
                for index in range(total):
                    if not cap.grab():
                        raise ValueError(f"Decode stopped at frame {index} of {total}")
                    if index % stride:
                        continue
                    ok, bgr = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot read frame {index}")
                    pipe.write(paint(bgr, index, total, fps).tobytes())
            if encoder.wait():
                raise ValueError("FFmpeg encode failed")
    finally:
        cap.release()
    return total, fps


def export(video, output, reference=None, credit=False):
    if not video.is_file():
        raise ValueError("Supply a local recording")
    report = output.with_suffix(".json")
    if output.suffix.lower() != ".mp4" or output.exists() or report.exists():
        raise ValueError("Choose a new .mp4 name with no existing .json report")
    output.parent.mkdir(exist_ok=True, parents=True)
    dashboard = Dashboard(reference, credit)
    samples = []

    def paint(bgr, index, total, fps):
        frame = letterbox(bgr)
        obs = observe(frame)
        samples.append({"frame": index, "box": obs.box, "pixels": obs.areas()})
        return dashboard.paint(frame, obs, index, total, fps)

    total, fps = encode(video, output, paint)
    summary = {"source_frames": total, "source_fps": fps, "sampled": len(samples),
               "with_cluster": sum(row["box"] is not None for row in samples)}
    report.write_text(json.dumps({**summary, "samples": samples}) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cubed-reference", type=Path,
                        help="Cubed Data V1 clip_ble_ground_truth.json for the matching video")
    args = parser.parse_args()
    try:
        ref = Reference.load(args.cubed_reference, args.video) if args.cubed_reference else None
        print(export(args.video, args.output, ref, credit=bool(ref)))
    except (ValueError, OSError, KeyError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
