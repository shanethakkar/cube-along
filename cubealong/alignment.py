"""Second pass for offline replay using Cubed's optional alignment classifier."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .tracking import decode

MODEL = Path("checkpoints/alignment-v7.onnx")
SHA256 = "e314ed3e89f5535634618a0b40b0c2fe733dd2fd188d3daa2ab9206726dacf96"


def scores(video, header):
    import onnxruntime as ort

    with video.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != header["sha256"]:
            raise ValueError("The retry video must match the measured grids")
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the Cubed v1.1.0 alignment classifier")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    net = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    source = cv2.VideoCapture(str(video.resolve()))
    values = []
    try:
        for i in range(header["frames"]):
            if not source.grab():
                raise ValueError(f"Missing frame {i}")
            if i % header["stride"]:
                continue
            ok, image = source.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {i}")
            if header["mirrored"]:
                image = cv2.flip(image, 1)
            blob = cv2.dnn.blobFromImage(image, 1/255, (224, 224), swapRB=True, crop=True)
            values.append(float(net.run(None, {"images": blob})[0][0, 0]))
    finally:
        source.release()
    return values


def support(result):
    return sum(t["status"] == "tracked" and t["visible"] >= 10 for t in result["timeline"])


def retry(original, rows, values):
    """Compare two complete histories without seeing the solution or reference."""
    if len(values) != len(rows) or not np.all((np.array(values) >= 0) & (np.array(values) <= 1)):
        raise ValueError("Expected one alignment probability per sample")
    filtered = [row if value >= .5 else dict(row, faces=[]) for row, value in zip(rows, values)]
    candidate = decode(original["source"], filtered, original["scramble"], original.get("scan"))
    before, after = support(original), support(candidate)
    # Count skipped frames against the retry. Require an absolute gain of
    # ten percentage points across ALL samples, not just the retained subset.
    selected = after - before >= .10 * len(rows)
    best = candidate if selected else original
    # Future evidence selected the history. Never export it as live decisions.
    output = {key: best[key] for key in ("source", "scramble", "scan", "turns", "revisions")}
    output["timeline"] = []
    for t, value in zip(best["timeline"], values):
        item = {k: v for k, v in t.items() if k not in ("decision", "pending", "confirmed_count")}
        if selected and value < .5:
            item["status"] = "skipped"
        output["timeline"].append(item)
    output["alignment_retry"] = dict(model_sha256=SHA256, samples=len(rows),
                                     original_support=before, filtered_support=after,
                                     selected=selected)
    return output
