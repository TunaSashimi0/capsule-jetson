"""HX711 acquisition and calibrated chamber measurements (grams).

No tare is restored from disk: each run must zero an empty chamber. Only the
calibration factor survives a restart. GPIO is imported only in hardware mode.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import statistics
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol


class RawScale(Protocol):
    def read(self) -> int: ...
    def close(self) -> None: ...


def _tegra_channel(gpio_impl, physical_pin: int) -> str:
    """Resolve a physical header pin without changing shared GPIO numbering."""
    board = gpio_impl._channel_data_by_mode["BOARD"]
    if physical_pin not in board:
        raise ValueError(f"Physical pin {physical_pin} is not a supported GPIO")
    physical = board[physical_pin]
    for channel, candidate in gpio_impl._channel_data_by_mode["TEGRA_SOC"].items():
        if (candidate.gpio_chip, candidate.line_offset) == (physical.gpio_chip, physical.line_offset):
            return channel
    raise ValueError(f"Physical pin {physical_pin} has no Tegra GPIO mapping")


class HX711:
    """Channel A, gain 128; configuration uses physical header pin numbers.

    Resolve header pins to TEGRA_SOC names so Blinka's global GPIO mode is
    compatible with the HX711 when the I2C valve library is loaded.

    Sample DOUT after the falling edge so Python input overhead never extends
    the clock-high pulse. Reject any high pulse outside the datasheet limit.
    Linux is not realtime; a scheduling interruption can invalidate a read.
    """

    def __init__(self, dt_pin: int = 29, sck_pin: int = 31, timeout: float = 1.0):
        if dt_pin == sck_pin or timeout <= 0:
            raise ValueError("DT and SCK must differ and timeout must be positive")
        self.dt_pin, self.sck_pin, self.timeout = dt_pin, sck_pin, timeout
        self._lease = open(f"/tmp/capsule-hx711-{dt_pin}-{sck_pin}.lock", "a")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lease.close()
            raise RuntimeError("HX711 pins are already owned by another scale process")
        self._gpio = None
        self._owned: list[str] = []
        try:
            import Jetson.GPIO as GPIO
            from Jetson.GPIO import gpio as gpio_impl
            from src.capsule_yolo.hx711_native import load_clock

            self._gpio = GPIO
            # Blinka's MCP230xx import selects TEGRA_SOC globally. Use the
            # same mode while keeping configuration/calibration in physical
            # pin numbers, so the scale and I2C valves can coexist.
            self._dt_channel = _tegra_channel(gpio_impl, dt_pin)
            self._sck_channel = _tegra_channel(gpio_impl, sck_pin)
            GPIO.setmode(GPIO.TEGRA_SOC)
            GPIO.setup(self._dt_channel, GPIO.IN)
            self._owned.append(self._dt_channel)
            GPIO.setup(self._sck_channel, GPIO.OUT, initial=GPIO.LOW)
            self._owned.append(self._sck_channel)
            # The high/low pair runs in C so fcntl.ioctl's GIL release cannot
            # hand execution to inference/preview threads halfway through it.
            clock_handle = gpio_impl._channel_data[self._sck_channel].line_handle
            self._native_clock = load_clock()
            self._clock_pulse = lambda: self._native_clock.hx711_clock_pulse(clock_handle)
            self._reset()
        except Exception:
            self.close()
            raise

    def _reset(self) -> None:
        self._gpio.output(self._sck_channel, 1)
        time.sleep(0.0001)
        self._gpio.output(self._sck_channel, 0)
        time.sleep(0.4)  # Channel A / 128 settling after power-up, at 10 SPS.

    def _pulse(self) -> None:
        result = self._clock_pulse()
        if result < 0:
            raise OSError(-result, os.strerror(-result))
        if result:
            self._reset()
            raise RuntimeError("HX711 clock pulse exceeded 50 us; discarded sample and reset ADC")

    def read(self) -> int:
        deadline = time.monotonic() + self.timeout
        while self._gpio.input(self._dt_channel):
            if time.monotonic() >= deadline:
                raise TimeoutError("HX711 not ready: check DT=29, SCK=31, power and wiring")
            time.sleep(0.001)
        value = 0
        for _ in range(24):
            self._pulse()
            value = (value << 1) | int(self._gpio.input(self._dt_channel))
        self._pulse()  # 25 pulses select channel A / gain 128 for the next read.
        if value & 0x800000:
            value -= 1 << 24
        if value in (-0x800000, 0x7FFFFF):
            raise RuntimeError("HX711 ADC is saturated; check load cell capacity and wiring")
        return value

    def close(self) -> None:
        try:
            if self._gpio is not None and getattr(self, "_sck_channel", None) in self._owned:
                self._gpio.output(self._sck_channel, 0)
        finally:
            try:
                if self._gpio is not None and self._owned:
                    self._gpio.cleanup(self._owned)
                    self._owned.clear()
            finally:
                self._lease.close()


class DemoScale:
    """Explicit simulation for the test UI; never opens GPIO."""

    def __init__(self) -> None:
        self.grams = 0.0

    def read(self) -> int:
        time.sleep(0.1)
        return round(100_000 + self.grams * 1000)

    def close(self) -> None:
        pass


@dataclass(frozen=True)
class WeighingSettings:
    enabled: bool = False
    dt_pin: int = 29
    sck_pin: int = 31
    samples: int = 10
    stability_grams: float = 0.02
    settle_seconds: float = 5.0
    timeout_seconds: float = 15.0
    count_mode: str = "consensus"
    calibration_path: Path = Path("data/weighing/calibration.json")
    records_path: Path = Path("data/weighing/measurements.jsonl")

    def __post_init__(self) -> None:
        if self.dt_pin == self.sck_pin:
            raise ValueError("scale DT and SCK pins must differ")
        if not 2 <= self.samples <= 100:
            raise ValueError("scale samples must be between 2 and 100")
        for name in ("stability_grams", "settle_seconds", "timeout_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.timeout_seconds <= self.settle_seconds:
            raise ValueError("scale timeout must exceed settling time")
        if self.count_mode != "consensus":
            raise ValueError("Both cameras view the same capsules; count mode must be consensus")


def chamber_handshake(snapshot: dict, *, after: float = 0.0) -> dict:
    """Require fresh results from both views of the same physical chamber."""
    cameras = snapshot.get("cameras", [])
    counts = [camera.get("capsule_count") for camera in cameras]
    pending = {"status": "waiting", "capsule_count": None, "counts": counts,
               "error": "Fresh inference from both cameras after settling is required"}
    now = time.monotonic()
    if snapshot.get("status") != "running" or len(cameras) != 2 or {
        camera.get("camera_index") for camera in cameras
    } != {0, 1} or any(
        camera.get("status") != "running"
        or not isinstance(camera.get("frame_time"), (int, float))
        or camera["frame_time"] < after
        or not 0 <= now - camera["frame_time"] <= 5.0 for camera in cameras
    ):
        return pending
    if any(type(count) is not int or count < 0 for count in counts):
        return {**pending, "error": "Camera capsule counts must be non-negative integers"}
    if counts[0] != counts[1]:
        return {**pending, "status": "mismatch", "error": f"Camera count mismatch: {counts[0]} vs {counts[1]}"}
    return {"status": "agreed", "capsule_count": counts[0], "counts": counts, "error": None}


def chamber_count(snapshot: dict, mode: str = "consensus", *, after: float = 0.0) -> int:
    if mode != "consensus":
        raise ValueError("Shared chamber requires camera consensus")
    handshake = chamber_handshake(snapshot, after=after)
    if handshake["status"] != "agreed":
        raise RuntimeError(handshake["error"])
    return handshake["capsule_count"]


class WeighingService:
    def __init__(self, settings: WeighingSettings, *, factory: Callable[[], RawScale] | None = None):
        self.settings = settings
        self._factory = factory or (lambda: HX711(settings.dt_pin, settings.sck_pin))
        self._lock = threading.RLock()
        self._operation = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: deque[tuple[float, int]] = deque(maxlen=settings.samples)
        self._factor: float | None = None
        self._reference_grams: float | None = None
        self._last_reference_check: dict | None = None
        self._tare_generation = 0
        self._offset: float | None = None
        self._error: str | None = None
        self._last_record: dict | None = None
        if settings.enabled and settings.calibration_path.exists():
            payload = json.loads(settings.calibration_path.read_text())
            if payload.get("dt_pin") != settings.dt_pin or payload.get("sck_pin") != settings.sck_pin:
                raise ValueError("Saved scale calibration belongs to different GPIO pins")
            if payload.get("channel") != "A" or payload.get("gain") != 128:
                raise ValueError("Saved calibration must use HX711 channel A at gain 128")
            self._factor = self._valid_factor(payload["counts_per_gram"])
            reference = payload.get("known_grams")
            if isinstance(reference, (int, float)) and math.isfinite(reference) and reference > 0:
                self._reference_grams = float(reference)

    @staticmethod
    def _valid_factor(value: float) -> float:
        if not math.isfinite(value) or value == 0:
            raise ValueError("Calibration factor must be finite, nonzero counts per gram")
        return float(value)

    @property
    def admission_path(self) -> Path:
        return self.settings.calibration_path.with_name("chamber-state.json")

    @property
    def pending_admission(self) -> bool:
        return self.admission_path.exists()

    def mark_admitted(self, cycle_id: int) -> None:
        """Persist before moving intake, so a process restart cannot erase a load."""
        path = self.admission_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            json.dump({"cycle_id": cycle_id, "may_contain_capsules": True}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        self._sync_admission_directory()

    def acknowledge_empty(self) -> None:
        self.admission_path.unlink(missing_ok=True)
        if self.admission_path.parent.exists():
            self._sync_admission_directory()

    def _sync_admission_directory(self) -> None:
        descriptor = os.open(self.admission_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def start(self) -> None:
        with self._lock:
            if not self.settings.enabled or (self._thread and self._thread.is_alive()):
                return
            self._stop.clear()
            self._samples.clear()
            self._offset = None
            self._thread = threading.Thread(target=self._run, name="hx711", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        reader = None
        try:
            reader = self._factory()
            while not self._stop.is_set():
                try:
                    raw = reader.read()
                    with self._lock:
                        self._samples.append((time.monotonic(), raw))
                        self._error = None
                except Exception as exc:
                    with self._lock:
                        self._samples.clear()
                        self._error = str(exc)
                    self._stop.wait(0.1)
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            if reader is not None:
                reader.close()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread:
            thread.join(timeout=3.0)
        with self._lock:
            self._offset = None
            self._samples.clear()

    def stats(self) -> dict:
        with self._lock:
            raw = statistics.mean(value for _, value in self._samples) if self._samples else None
            fresh = bool(self._samples and time.monotonic() - self._samples[-1][0] < 2.0)
            spread = (max(value for _, value in self._samples) - min(value for _, value in self._samples)) if self._samples else None
            grams = (raw - self._offset) / self._factor if raw is not None and self._offset is not None and self._factor is not None and fresh else None
            return {
                "enabled": self.settings.enabled,
                "status": "disabled" if not self.settings.enabled else "error" if self._error else "reading" if fresh else "waiting",
                "error": self._error, "raw_counts": raw,
                "weight_grams": grams, "counts_per_gram": self._factor,
                "calibrated": self._factor is not None,
                "reference_grams": self._reference_grams,
                "last_reference_check": self._last_reference_check,
                "sample_time": self._samples[-1][0] if fresh else None,
                "tare_generation": self._tare_generation,
                "tared": self._offset is not None, "fresh": fresh,
                "stable": bool(fresh and self._factor and len(self._samples) == self.settings.samples and spread / abs(self._factor) <= self.settings.stability_grams),
                "spread_counts": spread, "sample_count": len(self._samples),
                "dt_pin": self.settings.dt_pin, "sck_pin": self.settings.sck_pin,
                "count_mode": self.settings.count_mode,
                "settle_seconds": self.settings.settle_seconds,
                "pending_admission": self.pending_admission,
                "last_record": self._last_record,
            }

    def _window(self, cancel: threading.Event | None = None, *, require_stable: bool = True,
                settle_seconds: float | None = None) -> tuple[float, float, float]:
        if not self.settings.enabled:
            raise RuntimeError("Weighing is disabled")
        started = time.monotonic()
        settling = self.settings.settle_seconds if settle_seconds is None else settle_seconds
        deadline = started + self.settings.timeout_seconds
        while time.monotonic() < deadline:
            if self._stop.is_set() or (cancel is not None and cancel.is_set()):
                raise RuntimeError("Weighing cancelled")
            with self._lock:
                samples = list(self._samples)
                factor = self._factor
            if len(samples) == self.settings.samples and samples[0][0] >= started + settling:
                values = [value for _, value in samples]
                spread = max(values) - min(values)
                if not require_stable or (factor is not None and spread / abs(factor) <= self.settings.stability_grams):
                    return statistics.mean(values), samples[-1][0], spread
            self._stop.wait(0.05)
        raise TimeoutError("No settled scale reading before timeout; check calibration, vibration and wiring")

    def tare(self, cancel: threading.Event | None = None, *, empty_snapshot: Callable[[], dict] | None = None,
             already_settled: bool = False, verify_previous_zero: bool = False) -> None:
        with self._operation:
            with self._lock:
                previous_offset, factor = self._offset, self._factor
                self._offset = None
            raw, _, _ = self._window(cancel, require_stable=self._factor is not None,
                                      settle_seconds=0.0 if already_settled else None)
            if empty_snapshot is not None and chamber_count(empty_snapshot()) != 0:
                raise RuntimeError("Both cameras must confirm an empty chamber before zeroing")
            if verify_previous_zero and previous_offset is not None and factor is not None:
                if abs((raw - previous_offset) / factor) > self.settings.stability_grams:
                    raise RuntimeError("Residual weight remains after discharge; clear the chamber before zeroing")
            with self._lock:
                self._offset = raw
                self._tare_generation += 1
                self._last_reference_check = None

    def require_calibrated(self) -> None:
        with self._lock:
            if self._factor is None:
                raise ValueError("Calibrate the scale before enabling automatic intake")

    def calibrate(self, known_grams: float) -> float:
        if not math.isfinite(known_grams) or known_grams <= 0:
            raise ValueError("Known calibration mass must be finite and greater than zero")
        with self._operation:
            with self._lock:
                offset = self._offset
            if offset is None:
                raise ValueError("Zero the empty scale before placing the calibration weight")
            raw, _, spread = self._window(require_stable=False)
            factor = self._valid_factor((raw - offset) / known_grams)
            if spread / abs(factor) > self.settings.stability_grams:
                raise ValueError("Calibration load is unstable; let it settle and try again")
            payload = {"counts_per_gram": factor, "dt_pin": self.settings.dt_pin, "sck_pin": self.settings.sck_pin, "known_grams": known_grams, "channel": "A", "gain": 128}
            path = self.settings.calibration_path
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            try:
                with pending.open("w") as stream:
                    json.dump(payload, stream, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
            with self._lock:
                self._factor = factor
                self._reference_grams = float(known_grams)
                self._last_reference_check = None
                self._offset = None  # Remove test mass and tare again before admission.
            return factor

    def check_reference(self) -> dict:
        """Compare the original known mass without changing gain or tare."""
        with self._operation:
            with self._lock:
                factor, offset, expected = self._factor, self._offset, self._reference_grams
            if factor is None or offset is None or expected is None:
                raise ValueError("Complete initial calibration and zero the empty chamber before checking the reference")
            raw, _, _ = self._window()
            measured = (raw - offset) / factor
            result = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "expected_grams": expected, "measured_grams": measured,
                "difference_grams": measured - expected,
            }
            with self._lock:
                self._last_reference_check = result
            return result

    def record(self, snapshot: Callable[[], dict], *, cycle_id: int | None = None,
               cancel: threading.Event | None = None, after: float = 0.0,
               phase: Callable[[str], None] | None = None, already_settled: bool = False) -> dict:
        with self._operation:
            with self._lock:
                factor, offset = self._factor, self._offset
            if factor is None or offset is None:
                raise ValueError("Calibrate and zero the empty scale before weighing capsules")
            if phase:
                phase("settling_weight")
            raw, sampled_at, _ = self._window(cancel, settle_seconds=0.0 if already_settled else None)
            # Both views must infer after the weight window and then agree.
            settled_after = max(after, sampled_at)
            if phase:
                phase("waiting_for_count_agreement")
            deadline = time.monotonic() + self.settings.timeout_seconds
            while True:
                if self._stop.is_set() or (cancel is not None and cancel.is_set()):
                    raise RuntimeError("Weighing cancelled")
                inference = snapshot()
                handshake = chamber_handshake(inference, after=settled_after)
                if handshake["status"] == "agreed":
                    count = handshake["capsule_count"]
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(handshake["error"])
                self._stop.wait(0.05)
            # Recheck the scale while using the agreed counts; it must still
            # match the stable window, so adding/removing load invalidates it.
            with self._lock:
                latest = list(self._samples)
                error = self._error
            if error or len(latest) != self.settings.samples or time.monotonic() - latest[-1][0] > 2:
                raise RuntimeError("Scale samples are no longer fresh")
            if max(abs(value - raw) for _, value in latest) / abs(factor) > self.settings.stability_grams:
                raise RuntimeError("Chamber weight changed during the camera handshake; scan again")
            cameras = inference["cameras"]
            grams = (raw - offset) / factor
            if count <= 0:
                raise ValueError("No capsules detected; average weight cannot be calculated")
            if grams <= 0:
                raise ValueError("Non-positive capsule weight; check zero and calibration")
            record = {
                "id": uuid.uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(),
                "cycle_id": cycle_id, "total_weight_grams": grams,
                "capsule_count": count, "average_capsule_weight_grams": grams / count,
                "count_mode": self.settings.count_mode, "raw_counts": raw,
                "tare_counts": offset, "counts_per_gram": factor,
                "sampled_at_monotonic": sampled_at,
                "cameras": [{key: camera.get(key) for key in ("camera_index", "capsule_count", "good_count", "defect_count", "frame_time", "inference_count")} for camera in cameras],
            }
            path = self.settings.records_path
            if self._stop.is_set() or (cancel is not None and cancel.is_set()):
                raise RuntimeError("Weighing cancelled before saving")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            with self._lock:
                self._last_record = record
            return record
