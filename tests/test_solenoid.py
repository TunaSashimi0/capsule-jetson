from __future__ import annotations

import threading
import time
import unittest
import json
import tempfile
from pathlib import Path

from src.capsule_yolo.solenoid import SolenoidCycleController, SolenoidSettings
from src.capsule_yolo.weighing import WeighingService, WeighingSettings


class FakeDriver:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[tuple[float, str, int | None, bool | None]] = []

    def set_channel(self, channel: int, active: bool) -> None:
        with self.lock:
            self.events.append((time.monotonic(), "set", channel, active))

    def all_off(self) -> None:
        with self.lock:
            self.events.append((time.monotonic(), "all_off", None, None))

    def close(self) -> None:
        self.all_off()

    def set_events(self) -> list[tuple[float, int, bool]]:
        with self.lock:
            return [
                (at, int(channel), bool(active))
                for at, kind, channel, active in self.events
                if kind == "set"
            ]


class IncrementingInference:
    def __init__(self, *, stall_camera_1: bool = False) -> None:
        self.counts = [0, 0]
        self.stall_camera_1 = stall_camera_1
        self.lock = threading.Lock()

    def __call__(self) -> dict[str, object]:
        with self.lock:
            self.counts[0] += 1
            if not self.stall_camera_1:
                self.counts[1] += 1
            cameras = [
                {
                    "camera_index": index,
                    "status": "running",
                    "inference_count": count,
                    "frame_time": time.monotonic(),
                }
                for index, count in enumerate(self.counts)
            ]
            return {
                "status": "running",
                "cameras": cameras,
                "inference_count": sum(self.counts),
            }


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class SolenoidCycleControllerTests(unittest.TestCase):
    @staticmethod
    def settings() -> SolenoidSettings:
        return SolenoidSettings(
            enabled=True,
            intake_seconds=0.03,
            inspection_seconds=0.12,
            discharge_seconds=0.04,
            cooldown_seconds=0.08,
        )

    def test_cycle_uses_requested_timeline(self) -> None:
        driver = FakeDriver()
        controller = SolenoidCycleController(
            self.settings(),
            inference_snapshot=IncrementingInference(),
            driver_factory=lambda _: driver,
        )
        controller.start()
        try:
            self.assertTrue(
                wait_until(
                    lambda: (1, False) in [
                        (channel, active) for _, channel, active in driver.set_events()
                    ]
                )
            )
        finally:
            controller.stop()

        events = driver.set_events()[:4]
        self.assertEqual(
            [(channel, active) for _, channel, active in events],
            [(0, True), (0, False), (1, True), (1, False)],
        )
        self.assertAlmostEqual(events[1][0] - events[0][0], 0.03, delta=0.025)
        self.assertAlmostEqual(events[2][0] - events[0][0], 0.12, delta=0.03)
        self.assertAlmostEqual(events[3][0] - events[2][0], 0.04, delta=0.025)

    def test_discharge_stays_closed_when_one_camera_does_not_infer(self) -> None:
        driver = FakeDriver()
        controller = SolenoidCycleController(
            self.settings(),
            inference_snapshot=IncrementingInference(stall_camera_1=True),
            driver_factory=lambda _: driver,
        )
        controller.start()
        try:
            self.assertTrue(
                wait_until(
                    lambda: controller.stats()["status"] == "waiting_for_inference"
                    and controller.stats()["cycle_id"] == 1,
                    timeout=0.5,
                )
            )
            time.sleep(0.28)
        finally:
            controller.stop()

        events = driver.set_events()
        self.assertEqual(sum(channel == 0 and active for _, channel, active in events), 1)
        self.assertFalse(any(channel == 1 and active for _, channel, active in events))

    def test_disabled_controller_never_opens_the_i2c_driver(self) -> None:
        opened = False

        def factory(_: SolenoidSettings) -> FakeDriver:
            nonlocal opened
            opened = True
            return FakeDriver()

        controller = SolenoidCycleController(
            SolenoidSettings(enabled=False),
            inference_snapshot=IncrementingInference(),
            driver_factory=factory,
        )
        controller.start()
        controller.stop()
        self.assertFalse(opened)
        self.assertEqual(controller.stats()["status"], "disabled")

    def test_stale_camera_frame_is_not_inference_ready(self) -> None:
        stale_snapshot = {
            "status": "running",
            "cameras": [
                {
                    "camera_index": 0,
                    "status": "running",
                    "inference_count": 1,
                    "frame_time": time.monotonic() - 1.0,
                }
            ],
        }
        controller = SolenoidCycleController(
            SolenoidSettings(enabled=False),
            inference_snapshot=lambda: stale_snapshot,
            max_frame_age_seconds=0.05,
        )

        self.assertFalse(controller._inference_ready(stale_snapshot))

    def test_inspection_rejects_inference_count_from_a_stale_frame(self) -> None:
        stale_snapshot = {
            "status": "running",
            "cameras": [
                {
                    "camera_index": 0,
                    "status": "running",
                    "inference_count": 1,
                    "frame_time": time.monotonic() - 1.0,
                }
            ],
        }
        controller = SolenoidCycleController(
            SolenoidSettings(enabled=False),
            inference_snapshot=lambda: stale_snapshot,
            max_frame_age_seconds=0.05,
        )
        controller._inspection_start_counts = {0: 0}

        self.assertFalse(controller._finish_inspection())


class WeighedSolenoidCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        calibration = root / "calibration.json"
        calibration.write_text(json.dumps({"dt_pin": 29, "sck_pin": 31, "channel": "A", "gain": 128, "counts_per_gram": 1000}))
        self.raw = 100_000
        self.capsules = 0
        self.mismatch = False
        self.stale = False
        self.inferences = 0
        self.events = []
        owner = self

        class Reader:
            def read(self):
                time.sleep(0.005)
                return owner.raw

            def close(self):
                pass

        class Driver(FakeDriver):
            def set_channel(self, channel, active):
                owner.events.append((time.monotonic(), channel, active))
                super().set_channel(channel, active)
                if channel == 0 and active:
                    owner.raw, owner.capsules = 102_000, 4
                if channel == 1 and active:
                    # The measurement must be durable before discharge starts.
                    assert owner.scale.settings.records_path.exists()
                    owner.raw, owner.capsules = 100_000, 0

        self.scale = WeighingService(WeighingSettings(
            enabled=True, samples=3, settle_seconds=0.02, timeout_seconds=0.3,
            calibration_path=calibration, records_path=root / "records.jsonl",
        ), factory=Reader)
        self.scale.start()
        self.addCleanup(self.scale.stop)
        self.driver = Driver()
        self.controller = SolenoidCycleController(
            SolenoidSettings(enabled=True, intake_seconds=0.02, inspection_seconds=0.04,
                             discharge_seconds=0.02, cooldown_seconds=0.5),
            inference_snapshot=self.snapshot, driver_factory=lambda _: self.driver,
            weighing=self.scale,
        )
        self.addCleanup(self.controller.stop)

    def snapshot(self):
        self.inferences += 1
        return {"status": "running", "cameras": [
            {"camera_index": index, "status": "running", "inference_count": self.inferences,
             "capsule_count": self.capsules - (1 if self.mismatch and index == 1 and self.capsules else 0),
             "frame_time": time.monotonic() - (10 if self.stale else 0)}
            for index in (0, 1)
        ]}

    def test_complete_cycle_saves_once_then_discharges_and_zeroes(self):
        self.controller.start()
        self.assertTrue(wait_until(lambda: self.controller.stats()["status"] == "cooldown", timeout=2))
        self.controller.stop()
        self.assertEqual([(channel, active) for _, channel, active in self.events],
                         [(0, True), (0, False), (1, True), (1, False)])
        record = json.loads(self.scale.settings.records_path.read_text())
        self.assertEqual(record["capsule_count"], 4)
        self.assertEqual(record["average_capsule_weight_grams"], 0.5)
        self.assertAlmostEqual(self.scale.stats()["weight_grams"], 0)
        self.assertFalse(self.controller.stats()["requires_empty_reset"])
        self.assertGreaterEqual(self.events[2][0] - self.events[1][0], 0.02 + 0.04)

    def test_mismatch_holds_discharge_and_prevents_second_intake(self):
        self.mismatch = True
        self.controller.start()
        self.assertTrue(wait_until(lambda: self.controller.stats()["status"] == "error", timeout=2))
        self.assertIn("mismatch", self.controller.stats()["error"])
        self.assertEqual([(channel, active) for _, channel, active in self.events], [(0, True), (0, False)])
        self.assertFalse(self.scale.settings.records_path.exists())
        self.controller.start()
        self.assertTrue(wait_until(lambda: "Previous cycle" in str(self.controller.stats()["error"]), timeout=1))
        self.assertEqual(sum(active for _, channel, active in self.events if channel == 0), 1)

    def test_uncalibrated_scale_cannot_open_any_valve(self):
        self.scale._factor = None
        self.controller.start()
        self.assertEqual(self.controller.stats()["status"], "waiting_for_calibration")
        self.assertFalse(self.events)

    def test_nonempty_startup_cannot_tare_or_admit(self):
        self.capsules, self.raw = 4, 102_000
        self.controller.start()
        self.assertTrue(wait_until(lambda: self.controller.stats()["status"] == "error", timeout=1))
        self.assertIn("Empty chamber", self.controller.stats()["error"])
        self.assertFalse(self.scale.stats()["tared"])
        self.assertFalse(self.events)

    def test_stop_after_admission_does_not_admit_again(self):
        self.controller.start()
        self.assertTrue(wait_until(lambda: self.capsules == 4))
        self.controller.stop()
        self.controller.start()
        self.assertTrue(wait_until(lambda: self.controller.stats()["status"] == "error"))
        self.assertTrue(self.controller.stats()["requires_empty_reset"])
        self.assertEqual(sum(active for _, channel, active in self.events if channel == 0), 1)

    def test_process_restart_remembers_possible_capsules(self):
        self.scale.mark_admitted(42)
        fresh = SolenoidCycleController(
            self.controller._settings, inference_snapshot=self.snapshot,
            driver_factory=lambda _: self.driver, weighing=self.scale,
        )
        self.addCleanup(fresh.stop)
        fresh.start()
        self.assertTrue(wait_until(lambda: fresh.stats()["status"] == "error"))
        self.assertIn("Previous cycle", fresh.stats()["error"])
        self.assertFalse(self.events)
        fresh.stop()
        self.scale.tare()
        fresh.acknowledge_empty_chamber()
        self.assertFalse(self.scale.pending_admission)


if __name__ == "__main__":
    unittest.main()
