"""Camera-only review. No reference moves or sensor orientation enter this renderer."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .demo import render
from .faces import CENTERS, project_grid
from .geometry import COLORS, moved
from .tracking import starting_cube
from .review import CREDIT, HEIGHT, MINT, MUTED, PANEL, TEXT, WIDTH, encode, font, letterbox

SAMPLES = {"4d1905c9c63b1bbcde58ab040d36639cd08c07a1bdfdd4af4b6bf84145462aba",
           "bdda876555797590c8034875955ef4c54dcb5b1f56ab0bd396a0387dde2b42b7",
           "c364c2db31c664f9c2714fe119ce9b58747ec8c9fc82e189603a548dc11db288",
           "c687ae4eeb86362531a13bb939bcb0d74e91c08f13b24ef2d64d02cc0f550f6a",
           "12de8a02af84b933dda0ec7923396f717f335421bc4a18987bb0c03e4d25d733",
           "7b158221aa1edf0cb544bc86546a4e8627194fd4c5283a892c392427b1a2f95c",
           "101c2ae4e4711f7ec2a6f2229da6f95113b0fa9fcf8e8b7bc39d1433d02825d2",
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


def movie(video, rows, result, output, *, confirmed=False):
    if output.suffix.lower() != ".mp4" or output.exists():
        raise ValueError("Choose a new MP4 path")
    if confirmed and "confirmed" not in result:
        raise ValueError("This replay has no live decisions. Omit --confirmed")
    header = result["source"]
    stride = header["stride"]
    output.parent.mkdir(exist_ok=True, parents=True)
    base = Image.new("RGB", (WIDTH, HEIGHT), "#0B101B")
    title, small, body, number = font(29, True), font(16, True), font(19), font(36, True)
    draw = ImageDraw.Draw(base)
    draw.text((24, 12), "CubeAlong", font=title, fill=TEXT)
    mode = "DECISIONS AS THEY HAPPENED" if confirmed else "CAMERA REPLAY     /     OFFLINE"
    draw.text((222, 23), mode, font=small, fill=MINT)
    third = "03    Last confirmed state" if confirmed else "03    Reconstructed cube"
    for x, label in [(24, "01    Recording"), (476, "02    Sticker observations"),
                     (928, third)]:
        draw.text((x, 74), label, font=body, fill=TEXT)
    draw.rounded_rectangle((928, 112, 1384, 879), 16, fill=PANEL)
    draw.text((958, 143), "ESTIMATED CAMERA VIEW", font=small, fill=MUTED)
    draw.line((958, 594, 1352, 594), fill="#38445A")
    if not confirmed:
        draw.text((958, 766), "From video and starting state", font=body, fill=TEXT)
    draw.text((958, 806), "Hollow dots mark unreadable cells.", font=body, fill=MUTED)
    if header["sha256"] in SAMPLES:
        draw.text((24, 922), CREDIT, font=font(15), fill=MUTED)
    states = [starting_cube(result["scramble"], result.get("scan"))]
    turns = result["confirmed" if confirmed else "turns"]
    for event in turns:
        states.append(moved(states[-1], event["move"]))
    times = [event["confirmed_at" if confirmed else "frame"] for event in turns]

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
        rescan = confirmed and sample["decision"] == "rescan"
        if rescan:
            draw.text((1156, 335), "Tracking paused", font=title, fill="#FFC174", anchor="mm")
            draw.text((1156, 385), "Scan all six faces again", font=body, fill=TEXT, anchor="mm")
        elif status == "skipped":
            draw.text((1156, 335), "Frame skipped", font=title, fill="#FFC174", anchor="mm")
            draw.text((1156, 385), "Waiting for aligned layers", font=body, fill=MUTED, anchor="mm")
        elif status == "lost":
            draw.text((1156, 335), "View lost", font=title, fill="#FFC174", anchor="mm")
            draw.text((1156, 385), "Waiting for clearer faces", font=body, fill=MUTED, anchor="mm")
        else:
            rot = np.array(sample["rotation"])
            pixels = render(states[count], None, scale=2, background=PANEL,
                            basis=(rot[0], -rot[1], -rot[2]))
            cube = Image.frombytes("RGB", (640, 480), pixels).crop((80, 0, 560, 480))
            canvas.paste(cube.resize((332, 332), Image.Resampling.LANCZOS), (990, 172))
            caption = "Consistent reading" if status == "tracked" else "Limited evidence"
            if confirmed:
                caption = {"ready": "Consistent with confirmed state",
                           "uncertain": "Uncertain   /   coaching paused",
                           "provisional": "Checking a possible turn"}[sample["decision"]]
            clear = sample["decision"] == "ready" if confirmed else status == "tracked"
            draw.text((958, 501), caption, font=body, fill=MINT if clear else "#FFC174")
            draw.text((958, 541), f"{sample['visible']} sticker colors   /   "
                      f"{sample['rms_px']:.1f} px fit error", font=body, fill=MUTED)
        label = f"ESTIMATED TURN   {count:02d} / {len(turns)}"
        if confirmed:
            label = f"CONFIRMED TURNS    {count:02d}"
            if not rescan:
                pending = sample["pending"]
                message = "Provisional     " + "  ".join(pending[:5]) if pending else "No pending turns"
                draw.text((958, 766), message, font=body, fill="#FFC174" if pending else MUTED)
        draw.text((958, 624), label, font=small, fill=MUTED)
        for j, event in enumerate(turns[max(0, count-5):count]):
            draw.text((958 + j*81, 665), event["move"], font=number,
                      fill=MINT if j == min(count, 5)-1 else MUTED)
        draw.line((24, 902, 1384, 902), fill="#303A4E", width=4)
        draw.line((24, 902, 24+round(1360*index/total), 902), fill=MINT, width=4)
        return canvas

    encode(video, output, paint, stride)
