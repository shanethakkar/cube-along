"""Camera-only review. No reference moves or sensor orientation enter this renderer."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .demo import render
from .faces import CENTERS, project_grid
from .geometry import COLORS, SOLVED, moved
from .review import CREDIT, HEIGHT, MINT, MUTED, PANEL, TEXT, WIDTH, encode, font, letterbox

SAMPLES = {"101c2ae4e4711f7ec2a6f2229da6f95113b0fa9fcf8e8b7bc39d1433d02825d2",
           "d18f6d82f23444bfad2361e99d3220f62ec148fd471a5f69861f5b9413e4d12f",
           "106abc779bb8ef3ddc6d6a86a62b4a0b2e5ab115ad1bdfb6b77ee8b1930c3d2f"}
LINES = [[(i, 0), (i, 3)] for i in range(4)] + [[(0, i), (3, i)] for i in range(4)]


def overlay(image, faces):
    panel = Image.fromarray((image*.52).astype(np.uint8))
    draw = ImageDraw.Draw(panel)
    for face in reversed(faces):
        corners = face["corners"]
        for a, b in project_grid(corners, LINES).reshape(-1, 2, 2):
            draw.line([tuple(a), tuple(b)], "#D2DFEA", width=1)
        for (x, y), c in zip(project_grid(corners, CENTERS), face["stickers"]):
            if c == "?":
                draw.ellipse((x-4, y-4, x+4, y+4), outline=MUTED, width=2)
            else:
                draw.ellipse((x-9, y-9, x+9, y+9), fill=COLORS[c], outline="#071321", width=2)
    return panel


def movie(video, rows, result, output):
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new MP4 path")
    header = result["source"]
    stride = header["stride"]
    output.parent.mkdir(exist_ok=True, parents=True)
    base = Image.new("RGB", (WIDTH, HEIGHT), "#0B101B")
    title, small, body, number = font(29, True), font(16, True), font(19), font(36, True)
    draw = ImageDraw.Draw(base)
    draw.text((24, 12), "CubeAlong", font=title, fill=TEXT)
    draw.text((222, 23), "CAMERA REPLAY     /     OFFLINE", font=small, fill=MINT)
    for x, label in [(24, "01    Recording"), (476, "02    Sticker observations"),
                     (928, "03    Reconstructed cube")]:
        draw.text((x, 74), label, font=body, fill=TEXT)
    draw.rounded_rectangle((928, 112, 1384, 879), 16, fill=PANEL)
    draw.text((958, 143), "ESTIMATED CAMERA VIEW", font=small, fill=MUTED)
    draw.line((958, 594, 1352, 594), fill="#38445A")
    draw.text((958, 766), "From video and starting scramble", font=body, fill=TEXT)
    draw.text((958, 806), "Hollow dots mark unreadable cells.", font=body, fill=MUTED)
    if header["sha256"] in SAMPLES:
        draw.text((24, 922), CREDIT, font=font(15), fill=MUTED)
    states = [SOLVED]
    for move in result["scramble"]:
        states[0] = moved(states[0], move)
    turns = result["turns"]
    for event in turns:
        states.append(moved(states[-1], event["move"]))
    times = [event["frame"] for event in turns]

    def paint(bgr, index, total, fps):
        sample = result["timeline"][index//stride]
        row = rows[index//stride]
        if sample["frame"] != index or row["frame"] != index:
            raise ValueError("Mismatched frame numbers")
        frame = letterbox(cv2.flip(bgr, 1) if header["mirrored"] else bgr)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        canvas = base.copy()
        canvas.paste(Image.fromarray(rgb), (24, 112))
        canvas.paste(overlay(rgb, row["faces"]), (476, 112))
        draw = ImageDraw.Draw(canvas)
        draw.text((1384, 25), f"{index/fps:05.2f} s    /    {total/fps:05.2f} s",
                  font=body, fill=MUTED, anchor="rt")
        count = int(np.searchsorted(times, index, side="right"))
        status = sample["status"]
        if status == "lost":
            draw.text((1156, 335), "View lost", font=title, fill="#FFC174", anchor="mm")
            draw.text((1156, 385), "Waiting for clearer faces", font=body, fill=MUTED, anchor="mm")
        else:
            rot = np.array(sample["rotation"])
            pixels = render(states[count], None, scale=2, background=PANEL,
                            basis=(rot[0], -rot[1], -rot[2]))
            cube = Image.frombytes("RGB", (640, 480), pixels).crop((80, 0, 560, 480))
            canvas.paste(cube.resize((332, 332), Image.Resampling.LANCZOS), (990, 172))
            caption = "Consistent reading" if status == "tracked" else "Limited evidence"
            draw.text((958, 501), caption, font=body, fill=MINT if status == "tracked" else "#FFC174")
            draw.text((958, 541), f"{sample['visible']} sticker colors   /   "
                      f"{sample['rms_px']:.1f} px fit error", font=body, fill=MUTED)
        draw.text((958, 624), f"ESTIMATED TURN   {count:02d} / {len(turns)}", font=small, fill=MUTED)
        for j, event in enumerate(turns[max(0, count-5):count]):
            draw.text((958 + j*81, 665), event["move"], font=number,
                      fill=MINT if j == min(count, 5)-1 else MUTED)
        draw.line((24, 902, 1384, 902), fill="#303A4E", width=4)
        draw.line((24, 902, 24+round(1360*index/total), 902), fill=MINT, width=4)
        return canvas

    encode(video, output, paint, stride)
