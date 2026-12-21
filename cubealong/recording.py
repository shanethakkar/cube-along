"""Save an explicitly requested local replay of the camera crop and estimates."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tempfile
from time import strftime

DIRECTORY = Path(__file__).resolve().parents[1] / "recordings"


class Recording:
    def __init__(self, directory=None):
        directory = Path(directory or DIRECTORY)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(dir=directory, prefix=strftime("check-%Y%m%d-%H%M%S-")))
        self.video = self.folder/"camera.mp4"
        self.log = (self.folder/"frames.jsonl").open("x")
        self.first = None
        self.frames = 0
        try:
            # Video pixels from the preview are the only input. FFmpeg never
            # opens a device. Wall-clock timestamps preserve variable cadence.
            self.encoder = subprocess.Popen([
                "ffmpeg", "-nostdin", "-v", "error", "-n", "-use_wallclock_as_timestamps", "1",
                "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "432x768",
                "-framerate", "1000", "-i", "pipe:0", "-an",
                # Keep a tick for every millisecond. An inferred encoder
                # frame rate can merge distinct frames during a long capture.
                "-enc_time_base", "1:1000", "-fps_mode", "passthrough",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "3",
                "-bf", "0", "-pix_fmt", "yuv420p", str(self.video),
            ], stdin=subprocess.PIPE)
        except OSError:
            self.log.close()
            raise

    def write(self, image, ms, sample, moves, phase=None, *, faces=None, flow=None):
        if self.first is None:
            self.first = ms
        self.encoder.stdin.write(image.tobytes())
        row = dict(frame=self.frames, sync="index", ms=ms-self.first, phase=phase, view=sample["view"],
                   decision=sample["decision"], estimates=moves)
        for key in ("layer_preview", "pose_forecast", "path_recovered", "comparison", "practice"):
            if key in sample:
                row[key] = sample[key]
        if "layout" in sample:
            row.update(layout=sample["layout"], grip=sample["grip"], history_gap=sample["history_gap"],
                       recovered_layout=sample.get("recovered_layout", False))
        if faces is not None:
            # Preserve the tracker inputs before video compression. The scan
            # and its calibration samples stay in memory.
            row["flow"] = asdict(flow) if flow else None
            row["faces"] = []
            for face in faces:
                grid = dict(confidence=float(face.confidence), corners=face.corners.tolist(),
                            stickers=face.stickers, projected=face.projected)
                if face.votes is not None:
                    grid["votes"] = face.votes.tolist()
                if face.visibility is not None:
                    grid["visibility"] = face.visibility.tolist()
                row["faces"].append(grid)
        print(json.dumps(row), file=self.log)
        self.frames += 1

    def close(self):
        try:
            self.encoder.stdin.close()
        finally:
            code = self.encoder.wait()
            self.log.close()
        if code or not self.frames or not self.video.is_file():
            raise OSError("Recording incomplete")
        return self.video
