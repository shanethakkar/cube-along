"""Stream local video as timestamped, letterboxed RGB frames."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import subprocess
from threading import Thread

WIDTH, HEIGHT = 320, 240
FRAME_BYTES = WIDTH * HEIGHT * 3


@dataclass(frozen=True)
class Frame:
    ms: int
    rgb: bytes


def frames(path):
    """Preserve presentation timing, including pauses in variable-rate video."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected a local video file")
    filters = (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:reset_sar=1,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,format=rgb24,"
        "settb=1/1000,setpts=PTS-STARTPTS,showinfo=checksum=0"
    )
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror",
        "-protocol_whitelist", "file", "-i", str(path), "-map", "0:V:0",
        "-vf", filters, "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
    ]
    # Drain stderr independently so FFmpeg can write a full frame to stdout.
    # Pair the filter's integer PTS with each raw frame in presentation order.
    timestamps = SimpleQueue()
    diagnostic = deque(maxlen=3)

    def read_log(stream):
        try:
            for line in stream:
                if b"Parsed_showinfo_" in line:
                    match = re.search(rb"\bpts:\s*(-?\d+)\s", line)
                    if match:
                        timestamps.put(int(match[1]))
                else:
                    diagnostic.append(line.decode(errors="replace").strip())
        finally:
            timestamps.put(None)

    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        reader = Thread(target=read_log, args=(proc.stderr,))
        reader.start()
        last = -1
        try:
            while pixels := proc.stdout.read(FRAME_BYTES):
                if len(pixels) != FRAME_BYTES:
                    raise ValueError("Incomplete RGB frame")
                try:
                    ms = timestamps.get(timeout=5)
                except Empty as exc:
                    raise ValueError("FFmpeg did not report a presentation timestamp") from exc
                if ms is None or ms <= last:
                    raise ValueError("Missing or non-increasing frame timestamp")
                last = ms
                yield Frame(ms, pixels)
            status = proc.wait()
            reader.join()
            if status or last < 0 or timestamps.get() is not None:
                raise ValueError("Video decoding failed: " + " ".join(diagnostic))
        finally:
            if proc.poll() is None:
                proc.kill()
            reader.join()
