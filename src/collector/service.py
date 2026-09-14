from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

import cv2
import numpy as np

from src.collector.camera import open_camera
from src.collector.imaging import ImagingSettings, crop_roi, enhance, focus_score, metrics


class CollectionError(RuntimeError):
    pass


class Collector:
    def __init__(self, root: Path, sources=("csi:0", "csi:1"), *, width=3280,
                 height=2464, fps=21, autofocus=True, demo=False):
        self.root = root.resolve()
        self.sources = sources
        self.options = dict(width=width, height=height, framerate=fps)
        settings_file = self.root / ".imaging-settings.json"
        self.imaging = [ImagingSettings(), ImagingSettings()]
        if settings_file.exists():
            saved = json.loads(settings_file.read_text())
            if len(saved) != 2:
                raise ValueError("Expected imaging settings for two cameras")
            self.imaging = [ImagingSettings.model_validate(item) for item in saved]
        self.autofocus, self.demo = autofocus, demo
        self.lock = threading.RLock()
        self.save_lock = threading.RLock()
        self.stop_event = threading.Event()
        self.batch_wake = threading.Event()
        self.threads = []
        self.cameras = [dict(source=s, status="starting", frame=None, jpeg=None,
                             sequence=0, monotonic=0, timestamp=None, capture=None,
                             revision=0, focus=None, metrics=None)
                        for s in sources]
        self.batch = None
        self.last_batch = None
        self.last_capture = None
        self.last_sequences = {}
        self.saved_pairs = 0
        self.error = None

    def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for index in range(2):
            thread = threading.Thread(target=self._camera_loop, args=(index,), daemon=True)
            thread.start()
            self.threads.append(thread)
        thread = threading.Thread(target=self._batch_loop, daemon=True)
        thread.start()
        self.threads.append(thread)

    def close(self):
        self.stop_event.set()
        self.batch_wake.set()
        with self.lock:
            captures = [c["capture"] for c in self.cameras]
        for capture in captures:
            if hasattr(capture, "terminate"):
                capture.terminate()
        for thread in self.threads:
            thread.join(timeout=5)

    def _camera_loop(self, index):
        camera = self.cameras[index]
        while not self.stop_event.is_set():
            with self.lock:
                config = self.imaging[index]
                revision = camera["revision"]
                force_focus = camera.pop("force_focus", False)
                camera["focus_warning"] = None
            capture = None
            try:
                if not self.demo:
                    options = {**self.options, **{key: getattr(config, key) for key in
                        ("exposure_us", "analog_gain", "digital_gain", "tnr_mode", "ee_mode")}}
                    capture, spec = open_camera(camera["source"], **options)
                    with self.lock:
                        camera["capture"] = capture
                    if not capture.isOpened():
                        raise RuntimeError("Cannot open camera; check connection and stop the counter first.")
                    if spec.sensor_id is not None and (self.autofocus or force_focus or config.focus_position is not None):
                        from src.capsule_yolo.arducam_focus import autofocus_capture, focus_bus_for_sensor, set_focus
                        bus = config.focus_bus if config.focus_bus is not None else focus_bus_for_sensor(spec.sensor_id)
                        with self.lock:
                            camera["status"] = "autofocusing"
                        try:
                            if config.focus_position is not None:
                                for _ in range(10):
                                    capture.read()
                                set_focus(bus, config.focus_position)
                                for _ in range(4):
                                    capture.read()
                                result = dict(position=config.focus_position, bus=bus, mode="manual")
                            else:
                                def progress(message):
                                    with self.lock:
                                        camera["status"] = "autofocus: " + message
                                scan = autofocus_capture(capture, bus, stop_event=self.stop_event,
                                    progress=progress, settle_seconds=0.5,
                                    score_frame=lambda frame: focus_score(crop_roi(frame, config)))
                                result = dict(position=scan.best_position, bus=bus, mode="scan",
                                    score=scan.best_score, ratio=scan.score_ratio if np.isfinite(scan.score_ratio) else None)
                                if scan.score_ratio < 1.2:
                                    with self.lock:
                                        camera["focus_warning"] = "Focus scan found little change in detail. Place a capsule or textured target in the selected region and refocus."
                            with self.lock:
                                camera["focus"] = result
                        except InterruptedError:
                            return
                        except Exception as exc:
                            with self.lock:
                                camera["focus_warning"] = str(exc)
                last_preview = 0
                while not self.stop_event.is_set() and camera["revision"] == revision:
                    if self.demo:
                        frame = np.zeros((self.options["height"], self.options["width"], 3), np.uint8)
                        frame[:] = (45, 30 + index * 30, 20)
                        cv2.putText(frame, f"DEMO CAMERA {index + 1} / {time.time():.1f}",
                                    (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                        self.stop_event.wait(0.1)
                    else:
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("Camera stopped delivering frames.")
                    now = time.monotonic()
                    timestamp = datetime.now(timezone.utc).isoformat()
                    jpeg = None
                    quality = None
                    if now - last_preview >= 0.25:
                        with self.lock:
                            processing = self.imaging[index]
                        quality = metrics(frame, processing)
                        scale = min(1, 960 / frame.shape[1])
                        preview = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                        preview = enhance(preview, processing)
                        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            jpeg = encoded.tobytes()
                        last_preview = now
                    with self.lock:
                        if camera["revision"] != revision:
                            break
                        camera.update(frame=frame, monotonic=now, timestamp=timestamp, status="live")
                        camera["sequence"] += 1
                        if jpeg:
                            camera["jpeg"] = jpeg
                            camera["metrics"] = quality
            except Exception as exc:
                with self.lock:
                    if camera["revision"] == revision:
                        camera.update(status=str(exc), frame=None, jpeg=None)
            finally:
                if capture is not None:
                    capture.release()
                with self.lock:
                    camera["capture"] = None
            if camera["revision"] == revision:
                self.stop_event.wait(5)

    def configure(self, index, updates, *, refocus=False):
        with self.save_lock:
            with self.lock:
                if self.batch:
                    raise CollectionError("Stop timed capture before changing imaging settings.")
                old = self.imaging[index]
                config = ImagingSettings.model_validate({**old.model_dump(), **updates})
                if config.exposure_us > int(1e6 / self.options["framerate"]):
                    raise CollectionError("Exposure must fit within the camera frame period. Lower FPS for longer exposures.")
                if refocus:
                    config = config.model_copy(update={"focus_position": None})
                settings = list(self.imaging)
                settings[index] = config
                temporary = self.root / ".imaging-settings.tmp"
                temporary.write_text(json.dumps([s.model_dump() for s in settings], indent=2))
                temporary.replace(self.root / ".imaging-settings.json")
                self.imaging = settings
                hardware = set(ImagingSettings.model_fields) - {"gamma", "clahe", "save_enhanced"}
                restart = refocus or any(getattr(old, key) != getattr(config, key) for key in hardware)
                camera = self.cameras[index]
                capture = camera["capture"] if restart else None
                if restart:
                    camera["force_focus"] = refocus
                    camera["revision"] += 1
                    camera.update(frame=None, jpeg=None, focus=None, metrics=None, status="applying settings")
            if hasattr(capture, "terminate"):
                capture.terminate()
        return config.model_dump()

    def inspection(self, index, *, processed=False, roi=False):
        with self.lock:
            camera = self.cameras[index]
            if camera["frame"] is None or time.monotonic() - camera["monotonic"] > 2:
                raise CollectionError("Camera is not ready.")
            frame = camera["frame"].copy()
            config = self.imaging[index]
        if processed:
            frame = enhance(frame, config)
        if roi:
            frame = crop_roi(frame, config)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
        if not ok:
            raise CollectionError("Could not encode inspection image.")
        return jpeg.tobytes()

    def _frames(self):
        now = time.monotonic()
        with self.lock:
            if any(c["frame"] is None or now - c["monotonic"] > 2 for c in self.cameras):
                raise CollectionError("Both cameras must be live with fresh frames before capturing.")
            sequences = tuple(c["sequence"] for c in self.cameras)
            return [(c["frame"].copy(), c["timestamp"], c["monotonic"]) for c in self.cameras], sequences

    @staticmethod
    def validate_session(session):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", session):
            raise CollectionError("Use 1–64 letters, numbers, hyphens or underscores for the session.")

    def capture(self, session, *, automatic=False):
        self.validate_session(session)
        with self.save_lock:
            with self.lock:
                if self.batch and not automatic:
                    raise CollectionError("Stop timed capture before taking a manual pair.")
            frames, sequences = self._frames()
            previous = self.last_sequences.get(session)
            if previous and any(a == b for a, b in zip(previous, sequences)):
                raise CollectionError("Waiting for a new frame from both cameras; nothing was saved.")
            required = sum(frame.nbytes for frame, _, _ in frames) * 2
            if shutil.disk_usage(self.root).free < max(512 * 1024**2, required):
                raise CollectionError("Storage is almost full. Free space or transfer images before continuing.")
            session_dir = self.root / session
            session_dir.mkdir(exist_ok=True)
            capture_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ_") + uuid4().hex[:8]
            staging = session_dir / (".pending-" + capture_id)
            staging.mkdir()
            record = dict(id=capture_id, session=session, demo=self.demo, cameras=[],
                          frame_skew_ms=round(abs(frames[0][2] - frames[1][2]) * 1000, 2))
            try:
                for index, (frame, timestamp, _) in enumerate(frames):
                    filename = f"{capture_id}_camera-{index + 1}.jpg"
                    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
                    if not ok:
                        raise CollectionError("JPEG encoding failed; pair was not saved.")
                    with (staging / filename).open("xb") as output:
                        output.write(encoded.tobytes())
                        output.flush()
                        os.fsync(output.fileno())
                    record["cameras"].append(dict(file=filename, source=self.sources[index],
                        timestamp=timestamp, width=frame.shape[1], height=frame.shape[0],
                        sequence=sequences[index], imaging=self.imaging[index].model_dump(),
                        focus=self.cameras[index]["focus"], quality=metrics(frame, self.imaging[index])))
                    if self.imaging[index].save_enhanced:
                        enhanced_file = filename.replace(".jpg", "_enhanced.jpg")
                        ok, enhanced = cv2.imencode(".jpg", enhance(frame, self.imaging[index]), [cv2.IMWRITE_JPEG_QUALITY, 97])
                        if not ok:
                            raise CollectionError("Enhanced JPEG encoding failed.")
                        with (staging / enhanced_file).open("xb") as output:
                            output.write(enhanced.tobytes())
                            output.flush()
                            os.fsync(output.fileno())
                        record["cameras"][-1]["enhanced_file"] = enhanced_file
                with (staging / "metadata.json").open("x") as output:
                    json.dump(record, output, indent=2)
                    output.flush()
                    os.fsync(output.fileno())
                staging.rename(session_dir / capture_id)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            with self.lock:
                self.last_sequences[session] = sequences
                self.saved_pairs += 1
                self.last_capture = record
                self.error = None
            return record

    def start_batch(self, session, interval, limit):
        self.validate_session(session)
        with self.save_lock:
            self._frames()
            with self.lock:
                if self.batch:
                    raise CollectionError("Timed capture is already running.")
                self.batch = dict(session=session, interval=interval, limit=limit,
                                  captured=0, next_capture=time.monotonic())
                self.error = None
        self.batch_wake.set()

    def stop_batch(self):
        # Wait for a committed pair; no additional writes after this returns.
        with self.save_lock:
            with self.lock:
                if self.batch:
                    self.last_batch = self.batch.copy()
                self.batch = None
        self.batch_wake.set()

    def _batch_loop(self):
        while not self.stop_event.is_set():
            self.batch_wake.wait(0.1)
            self.batch_wake.clear()
            with self.save_lock:
                with self.lock:
                    batch = self.batch
                    due = batch and time.monotonic() >= batch["next_capture"]
                if not due:
                    continue
                try:
                    self.capture(batch["session"], automatic=True)
                    with self.lock:
                        batch["captured"] += 1
                        batch["next_capture"] = time.monotonic() + batch["interval"]
                        if batch["limit"] and batch["captured"] >= batch["limit"]:
                            self.last_batch, self.batch = batch.copy(), None
                except Exception as exc:
                    with self.lock:
                        self.error = str(exc)
                        self.last_batch, self.batch = batch.copy(), None

    def status(self):
        with self.lock:
            return dict(demo=self.demo, storage=str(self.root),
                host_storage=os.getenv("COLLECTOR_HOST_STORAGE", str(self.root)),
                free_gb=round(shutil.disk_usage(self.root).free / 1024**3, 1),
                saved_pairs=self.saved_pairs, saved_images=self.saved_pairs * 2,
                batch=dict(self.batch) if self.batch else None,
                last_batch=dict(self.last_batch) if self.last_batch else None,
                last_capture=self.last_capture, error=self.error,
                cameras=[dict(source=c["source"], status=c["status"],
                    ready=c["frame"] is not None and time.monotonic() - c["monotonic"] <= 2,
                    width=c["frame"].shape[1] if c["frame"] is not None else None,
                    height=c["frame"].shape[0] if c["frame"] is not None else None,
                    focus_warning=c.get("focus_warning"), focus=c["focus"], metrics=c["metrics"],
                    imaging=self.imaging[index].model_dump()) for index, c in enumerate(self.cameras)])

    def preview(self, index):
        with self.lock:
            return self.cameras[index]["jpeg"]
