"""Native GStreamer frame capture for OpenCV wheels without GStreamer."""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import threading

import numpy as np


def limit_delivery_rate(pipeline: str, delivery_fps: int | None) -> str:
    """Drop surplus frames before CPU color conversion, keeping native pixels."""
    if delivery_fps is None:
        return pipeline
    if type(delivery_fps) is not int or delivery_fps <= 0:
        raise ValueError("delivery_fps must be a positive integer")
    marker = "videoconvert !"
    if marker not in pipeline:
        raise ValueError("Delivery rate limiting requires the native CSI conversion pipeline")
    return pipeline.replace(marker, f"videorate drop-only=true max-rate={delivery_fps} ! {marker}", 1)


class GstPipeCapture:
    """Read native GStreamer BGR output when the OpenCV wheel lacks GStreamer."""

    def __init__(self, pipeline: str, width: int, height: int, *, delivery_fps: int | None = None):
        self.width, self.height = width, height
        # GStreamer raw rows are padded to four bytes.
        self.stride = (width * 3 + 3) & ~3
        self.log = tempfile.TemporaryFile()
        read_fd, write_fd = os.pipe()
        # Argus also prints diagnostics on stdout; dedicate a separate FD to pixels.
        pipeline = limit_delivery_rate(pipeline, delivery_fps).rsplit("appsink", 1)[0] + (
            "queue leaky=downstream max-size-buffers=1 max-size-bytes=0 max-size-time=0 ! "
            f"fdsink fd={write_fd} sync=false"
        )
        try:
            self.process = subprocess.Popen(
                ["gst-launch-1.0", "-q", *shlex.split(pipeline)],
                stdout=self.log, stderr=self.log, pass_fds=(write_fd,),
            )
        except Exception:
            os.close(read_fd)
            self.log.close()
            raise
        finally:
            os.close(write_fd)
        self.pipe = os.fdopen(read_fd, "rb")
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = self.read_sequence = 0
        self.closed = False
        self.error = None
        self.reader = threading.Thread(target=self._pump, daemon=True)
        self.reader.start()

    def isOpened(self):
        return self.process.poll() is None

    def _pump(self):
        size = self.stride * self.height
        try:
            while not self.closed:
                data = self.pipe.read(size)
                if len(data) != size:
                    self.log.seek(0)
                    detail = self.log.read(4000).decode(errors="replace")
                    raise RuntimeError(f"Camera pipeline stopped. {detail}")
                frame = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.stride)
                with self.condition:
                    self.latest = frame[:, :self.width * 3].reshape(self.height, self.width, 3)
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = str(exc)
                self.condition.notify_all()

    def read(self):
        # Continuously drain the pipe so focus/exposure changes are not scored
        # against old frames queued while JPEG encoding or focus scoring ran.
        with self.condition:
            ready = self.condition.wait_for(lambda: self.sequence > self.read_sequence or self.error or self.closed, timeout=10)
            if self.sequence > self.read_sequence and not self.closed:
                self.read_sequence = self.sequence
                return True, self.latest
            if not ready or self.error:
                raise RuntimeError(self.error or "No camera frame received for 10 seconds.")
            return False, None

    def terminate(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def release(self):
        self.terminate()
        self.reader.join(timeout=5)
        self.pipe.close()
        self.log.close()
