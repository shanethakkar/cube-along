"""Render a local comparison after camera-only prediction on a public evaluation video."""

import argparse
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from check_continuous import replay
from cubealong.estimation import sticker_map
from cubealong.geometry import view
from cubealong.model_view import PANEL, render
from cubealong.recovery import evidence
from cubealong.review import CREDIT, HEIGHT, MINT, MUTED, TEXT, WIDTH, encode, font, letterbox
from cubealong.teacher import BURSTS, DEV, FRESH, TEST
from cubealong.tracking import load_grids, measured_faces
from cubealong.turns import predictions


@lru_cache(maxsize=48)
def pictures(layout):
    state = sticker_map(np.frombuffer(layout, np.uint8))
    return (render(state, np.asarray(view(145, 25)), size=316),
            render(state, np.asarray(view(-35, -25)), size=252))


def comparison(video, output, header, times, observations, layouts, updates, reference, previous=None):
    base = Image.new("RGB", (WIDTH, HEIGHT), "#0B101B")
    title, body, small = font(29, True), font(20), font(16, True)
    draw = ImageDraw.Draw(base)
    draw.text((24, 20), "CubeAlong", font=title, fill=TEXT)
    heading = "CONTINUOUS REPLAY" if previous is None else "PARTIAL VIEWS AND RAPID TURNS"
    draw.text((224, 32), heading, font=small, fill=MINT)
    draw.text((24, 79), "Recording", font=body, fill=TEXT)
    for x, label in ((480, "Camera estimate"), (944, "Sensor reference")):
        draw.text((x, 79), label, font=body, fill=TEXT)
        draw.rounded_rectangle((x, 116, x+440, 884), 18, fill=PANEL)
        draw.text((x+220, 150), "WHITE UP    /    GREEN FRONT", font=small, anchor="mm", fill=MUTED)
        draw.text((x+220, 518), "OPPOSITE VIEW", font=small, anchor="mm", fill=MUTED)
    draw.text((24, 918), CREDIT, font=font(15), fill=MUTED)
    stamps = np.array([times[i] for i, _, _ in updates])

    def paint(bgr, index, total, fps):
        i = index//header["stride"]
        ms = times[i]
        canvas = base.copy()
        rgb = cv2.cvtColor(letterbox(bgr), cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(rgb), (24, 116))
        draw = ImageDraw.Draw(canvas)
        draw.text((1384, 33), f"{ms/1000:.1f} s   /   {total/fps:.1f} s", font=body, fill=MUTED, anchor="rt")
        for x, state in ((700, layouts[i]), (1164, reference[i])):
            front, back = pictures(state.tobytes())
            canvas.paste(front, (x-158, 173))
            canvas.paste(back, (x-126, 538))
        last = np.searchsorted(stamps, ms, side="right")-1
        recent = (last >= 0 and ms-stamps[last] < 350 and
                  np.array_equal(layouts[i], updates[last][1]))
        views, patterns = observations[i]
        if not len(views):
            status = "Partial pattern · guess only" if patterns and previous is not None else "Grip lost · guess only"
        elif len(views) > 1:
            status = "Ambiguous grip · guess only"
        elif recent:
            status = "Provisional update"
        else:
            status = "Checking stickers"
        draw.text((700, 839), status, font=body, anchor="mm", fill=MINT if recent and len(views) == 1 else MUTED)
        errors = np.count_nonzero(reference[i] != layouts[i])
        label = f"{errors} of 54 stickers differ" if errors else "All 54 stickers match"
        draw.text((1164, 839), label, font=body, anchor="mm", fill="#FFC174" if errors else MINT)
        if previous is not None:
            old_errors = np.count_nonzero(reference[i] != previous[i])
            draw.text((1164, 870), f"Previous tracker   ·   {old_errors} differences",
                      font=small, anchor="mm", fill=MUTED)
        return canvas

    encode(video, output, paint, header["stride"])


def review(root, grids, model, activity, key, output, captures, device, combined=False):
    if output.exists() or output.suffix.lower() != ".mp4":
        raise ValueError("Choose a new MP4 path")
    clip, = captures.glob(key+"*")
    video = clip/"video.mp4"
    header, rows = load_grids(grids/(key+".jsonl"))
    _, digest, prob, motion, _ = next(predictions(root, [key], model, activity, device))
    with video.open("rb") as stream:
        if digest != header["sha256"] or digest != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError("Incompatible video")
    times = np.array([row["frame"]*1000/header["fps"] for row in rows])
    observations = [evidence(measured_faces(row)) for row in rows]
    with np.load(root/key/"sequence.npz") as data:
        if len(rows) != len(prob) or not np.allclose(times, data["times"]):
            raise ValueError("Incompatible timing")
        start = data["states"][0]
        layouts, updates = replay(times, observations, start, motion, prob, partial=combined, rapid=combined)
        previous = replay(times, observations, start, motion, prob)[0] if combined else None
        reference = data["states"][data["layout"]]
    comparison(video, output, header, times, observations, layouts, updates, reference, previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("grids", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("activity", type=Path)
    parser.add_argument("key", choices=DEV+TEST+FRESH+BURSTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--captures", type=Path, default=Path("local-data/cubed-v1/captures"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--combined", action="store_true", help="Enable partial views and rapid turns")
    review(**vars(parser.parse_args()))
