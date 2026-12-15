from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.capsule_yolo.weighing import HX711, WeighingService, WeighingSettings, chamber_count, chamber_handshake, _tegra_channel


class FakeScale:
    def __init__(self):
        self.raw = 100_000
        self.noise = 0
        self.closed = False
        self.tick = 0

    def read(self):
        time.sleep(0.005)
        self.tick += 1
        return self.raw + (self.noise if self.tick % 2 else 0)

    def close(self):
        self.closed = True


class WeighingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.settings = WeighingSettings(
            enabled=True, samples=4, settle_seconds=0.01,
            timeout_seconds=0.3, stability_grams=0.02,
            calibration_path=root / "calibration.json", records_path=root / "records.jsonl",
        )
        self.reader = FakeScale()
        self.service = WeighingService(self.settings, factory=lambda: self.reader)
        self.service.start()
        self.addCleanup(self.service.stop)

    @staticmethod
    def snapshot(count=4, *, age=0):
        return {"status": "running", "cameras": [
            {"camera_index": index, "status": "running", "capsule_count": count,
             "good_count": count - 1, "defect_count": 1, "inference_count": 3,
             "frame_time": time.monotonic() - age}
            for index in (0, 1)
        ]}

    def calibrate(self):
        self.service.tare()
        self.reader.raw = 105_000
        self.assertAlmostEqual(self.service.calibrate(5.0), 1000)
        self.assertFalse(self.service.stats()["tared"])
        self.reader.raw = 100_000
        self.service.tare()

    def test_calibration_tare_and_record_use_agreed_count_without_double_counting(self):
        self.calibrate()
        self.reader.raw = 102_000
        record = self.service.record(self.snapshot, cycle_id=7)
        self.assertEqual(record["capsule_count"], 4)
        self.assertEqual(record["total_weight_grams"], 2)
        self.assertEqual(record["average_capsule_weight_grams"], 0.5)
        self.assertEqual(record["cycle_id"], 7)
        saved = json.loads(self.settings.records_path.read_text())
        self.assertEqual(saved["id"], record["id"])
        restored = WeighingService(self.settings)
        self.assertEqual(restored.stats()["counts_per_gram"], 1000)
        self.assertFalse(restored.stats()["tared"])

    def test_uncalibrated_scale_cannot_record(self):
        with self.assertRaisesRegex(ValueError, "Calibrate"):
            self.service.record(self.snapshot)
        self.assertFalse(self.settings.records_path.exists())

    def test_repeated_zeroes_and_restart_preserve_the_initial_calibration(self):
        self.calibrate()
        saved = self.settings.calibration_path.read_bytes()
        for _ in range(3):
            self.service.tare()
            self.assertEqual(self.service.stats()["counts_per_gram"], 1000)
            self.assertEqual(self.service.stats()["reference_grams"], 5)
        self.assertEqual(self.settings.calibration_path.read_bytes(), saved)
        restored = WeighingService(self.settings)
        self.assertTrue(restored.stats()["calibrated"])
        self.assertEqual(restored.stats()["reference_grams"], 5)
        self.assertFalse(restored.stats()["tared"])

    def test_reference_check_reports_error_without_recalibrating_or_zeroing(self):
        self.calibrate()
        saved = self.settings.calibration_path.read_bytes()
        self.reader.raw = 105_200
        result = self.service.check_reference()
        self.assertEqual(result["expected_grams"], 5)
        self.assertAlmostEqual(result["measured_grams"], 5.2)
        self.assertAlmostEqual(result["difference_grams"], 0.2)
        self.assertEqual(self.settings.calibration_path.read_bytes(), saved)
        self.assertEqual(self.service.stats()["counts_per_gram"], 1000)
        self.assertTrue(self.service.stats()["tared"])

    def test_stale_or_future_inference_never_saves_weight(self):
        self.calibrate()
        self.reader.raw = 102_000
        for age in (10, -10):
            with self.assertRaisesRegex(RuntimeError, "Fresh inference"):
                self.service.record(lambda: self.snapshot(age=age))
        self.assertFalse(self.settings.records_path.exists())

    def test_zero_count_never_divides_or_saves(self):
        self.calibrate()
        self.reader.raw = 102_000
        with self.assertRaisesRegex(ValueError, "No capsules"):
            self.service.record(lambda: self.snapshot(count=0))
        self.assertFalse(self.settings.records_path.exists())

    def test_unstable_load_times_out_without_saving(self):
        self.calibrate()
        self.reader.raw = 102_000
        self.reader.noise = 100
        with self.assertRaises(TimeoutError):
            self.service.record(self.snapshot)
        self.assertFalse(self.settings.records_path.exists())

    def test_cancellation_prevents_recording(self):
        self.calibrate()
        cancel = threading.Event()
        cancel.set()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.service.record(self.snapshot, cancel=cancel)
        self.assertFalse(self.settings.records_path.exists())

    def test_calibration_requires_zero_and_positive_known_mass(self):
        with self.assertRaisesRegex(ValueError, "Zero"):
            self.service.calibrate(5)
        for mass in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.service.calibrate(mass)

    def test_reversed_load_cell_polarity_is_supported(self):
        self.service.tare()
        self.reader.raw = 95_000
        self.assertAlmostEqual(self.service.calibrate(5), -1000)
        self.reader.raw = 100_000
        self.service.tare()
        self.reader.raw = 98_000
        self.assertEqual(self.service.record(self.snapshot)["total_weight_grams"], 2)

    def test_camera_handshake_requires_matching_counts(self):
        snapshot = self.snapshot()
        self.assertEqual(chamber_count(snapshot), 4)
        snapshot["cameras"][1]["capsule_count"] = 3
        self.assertEqual(chamber_handshake(snapshot)["status"], "mismatch")
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            chamber_count(snapshot)
        with self.assertRaises(ValueError):
            chamber_count(snapshot, "sum")

    def test_camera_mismatch_does_not_save_a_weight(self):
        self.calibrate()
        self.reader.raw = 102_000
        def mismatch():
            payload = self.snapshot()
            payload["cameras"][1]["capsule_count"] = 3
            return payload
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.service.record(mismatch)
        self.assertFalse(self.settings.records_path.exists())

    def test_handshake_waits_for_both_cameras_to_update_after_weighing(self):
        self.calibrate()
        self.reader.raw = 102_000
        old = self.snapshot()
        started = time.monotonic()
        calls = []
        def delayed():
            calls.append(time.monotonic())
            return old if time.monotonic() - started < 0.12 else self.snapshot()
        record = self.service.record(delayed)
        self.assertEqual(record["capsule_count"], 4)
        self.assertGreater(len(calls), 1)

    def test_missing_duplicate_and_pre_settle_camera_frames_cannot_agree(self):
        snapshot = self.snapshot()
        self.assertEqual(chamber_handshake(snapshot, after=time.monotonic() + 1)["status"], "waiting")
        snapshot["cameras"][1]["camera_index"] = 0
        self.assertEqual(chamber_handshake(snapshot)["status"], "waiting")
        snapshot["cameras"].pop()
        self.assertEqual(chamber_handshake(snapshot)["status"], "waiting")

    def test_automatic_tare_rejects_capsules_in_chamber(self):
        with self.assertRaisesRegex(RuntimeError, "empty chamber"):
            self.service.tare(empty_snapshot=self.snapshot)
        self.assertFalse(self.service.stats()["tared"])

    def test_post_discharge_tare_rejects_residual_weight_even_if_cameras_miss_it(self):
        self.calibrate()
        self.reader.raw = 100_500
        with self.assertRaisesRegex(RuntimeError, "Residual weight"):
            self.service.tare(empty_snapshot=lambda: self.snapshot(count=0), verify_previous_zero=True)
        self.assertFalse(self.service.stats()["tared"])

    def test_reader_closes_on_stop(self):
        self.service.stop()
        self.assertTrue(self.reader.closed)


class HX711ProtocolTests(unittest.TestCase):
    def test_physical_pins_map_to_the_same_chip_and_line_in_tegra_mode(self):
        def pin(chip, line):
            return SimpleNamespace(gpio_chip=chip, line_offset=line)
        gpio = SimpleNamespace(_channel_data_by_mode={
            "BOARD": {29: pin("main", 105), 31: pin("main", 106)},
            "TEGRA_SOC": {"wrong_chip": pin("aon", 105), "GP65": pin("main", 105), "GP66": pin("main", 106)},
        })
        self.assertEqual(_tegra_channel(gpio, 29), "GP65")
        self.assertEqual(_tegra_channel(gpio, 31), "GP66")
        with self.assertRaisesRegex(ValueError, "not a supported GPIO"):
            _tegra_channel(gpio, 30)

    def test_missing_tegra_mapping_is_rejected(self):
        gpio = SimpleNamespace(_channel_data_by_mode={
            "BOARD": {29: SimpleNamespace(gpio_chip="main", line_offset=105)}, "TEGRA_SOC": {},
        })
        with self.assertRaisesRegex(ValueError, "no Tegra GPIO mapping"):
            _tegra_channel(gpio, 29)

    def test_reads_signed_24_bits_and_sends_25_clock_pulses(self):
        for signed in (0, 123456, -123456):
            raw = signed & 0xFFFFFF
            bits = iter([0] + [(raw >> bit) & 1 for bit in range(23, -1, -1)])
            events = []

            class GPIO:
                def input(self, pin):
                    return next(bits)

                def output(self, pin, value):
                    events.append(value)

            reader = HX711.__new__(HX711)
            reader._gpio = GPIO()
            reader.dt_pin, reader.sck_pin, reader.timeout = 29, 31, 1
            reader._dt_channel, reader._sck_channel = "GP65", "GP66"
            def pulse():
                reader._gpio.output(reader.sck_pin, 1)
                reader._gpio.output(reader.sck_pin, 0)
                return 0
            reader._clock_pulse = pulse
            self.assertEqual(reader.read(), signed)
            self.assertEqual(events, [1, 0] * 25)

    def test_overlong_clock_pulse_discards_sample_and_resets(self):
        reader = HX711.__new__(HX711)
        events = []

        class GPIO:
            def output(self, pin, value):
                events.append(value)

        reader._gpio, reader.sck_pin = GPIO(), 31
        def pulse():
            events.extend([1, 0])
            return 1
        reader._clock_pulse = pulse
        resets = []
        reader._reset = lambda: resets.append(True)
        with self.assertRaisesRegex(RuntimeError, "discarded sample"):
            reader._pulse()
        self.assertEqual(events, [1, 0])
        self.assertEqual(resets, [True])


if __name__ == "__main__":
    unittest.main()
