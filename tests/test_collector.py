import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.collector.service import CollectionError, Collector
from src.collector.main import BatchRequest, CaptureRequest
from src.collector.imaging import ImagingSettings, crop_roi, enhance, focus_score


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.collector = Collector(Path(self.temp.name), autofocus=False)
        self.frames()

    def frames(self):
        with self.collector.lock:
            for index, camera in enumerate(self.collector.cameras):
                camera.update(frame=np.full((240, 321, 3), 40 + index * 100, np.uint8),
                              sequence=camera["sequence"] + 1, monotonic=time.monotonic(),
                              timestamp="2026-09-14T12:00:00+00:00", status="live")

    def test_saves_original_pair_and_metadata_without_overwrite(self):
        first = self.collector.capture("batch-1")
        self.frames()
        second = self.collector.capture("batch-1")
        self.assertNotEqual(first["id"], second["id"])
        for record in [first, second]:
            directory = Path(self.temp.name) / "batch-1" / record["id"]
            self.assertEqual(json.loads((directory / "metadata.json").read_text()), record)
            for index, camera in enumerate(record["cameras"]):
                image = cv2.imread(str(directory / camera["file"]))
                self.assertEqual(image.shape, (240, 321, 3))
                self.assertAlmostEqual(float(image.mean()), 40 + index * 100, delta=2)
        self.assertEqual(self.collector.status()["saved_images"], 4)

    def test_rejects_missing_stale_and_duplicate_frames(self):
        self.collector.capture("batch")
        with self.assertRaises(CollectionError):
            self.collector.capture("batch")
        self.frames()
        self.collector.cameras[1]["monotonic"] -= 10
        with self.assertRaises(CollectionError):
            self.collector.capture("batch")
        self.collector.cameras[1]["frame"] = None
        with self.assertRaises(CollectionError):
            self.collector.capture("batch")
        self.assertEqual(self.collector.saved_pairs, 1)

    def test_session_validation_and_request_bounds(self):
        for session in ["../escape", "/tmp/foo", "", "a/b", "a b", "x" * 65]:
            with self.assertRaises(CollectionError):
                self.collector.capture(session)
            with self.assertRaises(ValueError):
                CaptureRequest(session=session)
        for interval in [0, -1, float("nan"), float("inf"), 3601]:
            with self.assertRaises(ValueError):
                BatchRequest(session="batch", interval=interval)

    def test_partial_pair_is_removed_on_write_failure(self):
        original = cv2.imencode
        count = 0
        def encode(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("disk full")
            return original(*args)
        with patch("src.collector.service.cv2.imencode", side_effect=encode):
            with self.assertRaises(OSError):
                self.collector.capture("batch")
        self.assertEqual(list((Path(self.temp.name) / "batch").iterdir()), [])
        self.assertEqual(self.collector.saved_pairs, 0)

    def test_low_disk_space_prevents_writes(self):
        with patch("src.collector.service.shutil.disk_usage") as disk:
            disk.return_value.free = 10
            with self.assertRaises(CollectionError):
                self.collector.capture("batch")
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_processing_preserves_originals_and_records_derivatives(self):
        self.collector.configure(0, {"gamma": 2, "clahe": 1.5, "save_enhanced": True})
        original = self.collector.cameras[0]["frame"].copy()
        record = self.collector.capture("processed")
        camera = record["cameras"][0]
        directory = Path(self.temp.name) / "processed" / record["id"]
        image = cv2.imread(str(directory / camera["file"]))
        enhanced = cv2.imread(str(directory / camera["enhanced_file"]))
        self.assertAlmostEqual(float(image.mean()), float(original.mean()), delta=2)
        self.assertGreater(float(enhanced.mean()), float(image.mean()) + 30)
        np.testing.assert_array_equal(self.collector.cameras[0]["frame"], original)
        self.assertEqual(camera["imaging"]["gamma"], 2)
        self.assertIn("quality", camera)
        self.assertNotIn("enhanced_file", record["cameras"][1])

    def test_settings_persist_and_only_hardware_changes_invalidate_frames(self):
        self.collector.configure(0, {"gamma": 1.5})
        self.assertIsNotNone(self.collector.cameras[0]["frame"])
        self.assertEqual(self.collector.cameras[0]["revision"], 0)
        self.collector.configure(0, {"exposure_us": 40000, "focus_position": 220})
        self.assertIsNone(self.collector.cameras[0]["frame"])
        self.assertEqual(self.collector.cameras[0]["revision"], 1)
        reopened = Collector(Path(self.temp.name))
        self.assertEqual(reopened.imaging[0].gamma, 1.5)
        self.assertEqual(reopened.imaging[0].focus_position, 220)

    def test_invalid_imaging_and_active_batch_rejected(self):
        for updates in [{"analog_gain": 0}, {"gamma": float("nan")}, {"roi_x": .9}, {"unknown": 1}]:
            with self.assertRaises(ValueError):
                self.collector.configure(0, updates)
        self.collector.start_batch("batch", 2, 2)
        with self.assertRaises(CollectionError):
            self.collector.configure(0, {"gamma": 1.5})
        self.assertEqual(self.collector.imaging[0].gamma, 1)

    def test_focus_region_and_score_distinguish_blur(self):
        image = np.zeros((240, 320, 3), np.uint8)
        image[100:140, 140:180] = 255
        region = crop_roi(image, ImagingSettings())
        self.assertEqual(region.shape, (120, 160, 3))
        blurred = cv2.GaussianBlur(region, (21, 21), 5)
        self.assertGreater(focus_score(region), focus_score(blurred) * 5)
        np.testing.assert_array_equal(enhance(image, ImagingSettings()), image)

    def test_autofocus_uses_region_score_and_configured_settling(self):
        from src.capsule_yolo.arducam_focus import autofocus_capture
        position = 0
        class Capture:
            def read(self):
                return True, np.full((4, 4, 3), position, dtype=np.float32)
        def move(bus, value):
            nonlocal position
            position = value
        with patch("src.capsule_yolo.arducam_focus.set_focus", side_effect=move), \
             patch("src.capsule_yolo.arducam_focus.time.sleep") as sleep:
            result = autofocus_capture(Capture(), 10, settle_seconds=.5,
                score_frame=lambda frame: 1000 / (1 + abs(float(frame.mean()) - 300)))
        self.assertEqual(result.best_position, 300)
        self.assertEqual(position, 300)
        self.assertGreater(result.score_ratio, 2)
        self.assertTrue(all(call.args == (.5,) for call in sleep.call_args_list))

    def run_scheduler(self):
        thread = threading.Thread(target=self.collector._batch_loop)
        thread.start()
        def cleanup():
            self.collector.stop_event.set()
            self.collector.batch_wake.set()
            thread.join(3)
        self.addCleanup(cleanup)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(predicate())

    def test_batch_limit_and_manual_exclusion(self):
        self.collector.start_batch("batch", 0.1, 2)
        with self.assertRaises(CollectionError):
            self.collector.capture("manual")
        self.run_scheduler()
        self.wait_for(lambda: self.collector.saved_pairs == 1)
        self.frames()
        self.wait_for(lambda: self.collector.batch is None)
        self.assertEqual(self.collector.saved_pairs, 2)
        self.assertEqual(self.collector.last_batch["captured"], 2)

    def test_batch_stops_on_camera_failure(self):
        self.collector.start_batch("batch", 0.1, 0)
        self.collector.cameras[1]["frame"] = None
        self.run_scheduler()
        self.wait_for(lambda: self.collector.batch is None)
        self.assertIn("Both cameras", self.collector.error)
        self.assertEqual(self.collector.saved_pairs, 0)

    def test_stop_waits_for_inflight_write_and_prevents_later_capture(self):
        entered, release = threading.Event(), threading.Event()
        original = cv2.imencode
        def slow_encode(*args):
            entered.set()
            release.wait(3)
            return original(*args)
        with patch("src.collector.service.cv2.imencode", side_effect=slow_encode):
            self.collector.start_batch("batch", 0.5, 0)
            self.run_scheduler()
            self.assertTrue(entered.wait(2))
            stopped = threading.Event()
            stopper = threading.Thread(target=lambda: (self.collector.stop_batch(), stopped.set()))
            stopper.start()
            self.assertFalse(stopped.wait(0.05))
            release.set()
            stopper.join(3)
            self.assertTrue(stopped.is_set())
        self.frames()
        time.sleep(0.6)
        self.assertEqual(self.collector.saved_pairs, 1)
        self.assertIsNone(self.collector.batch)


if __name__ == "__main__":
    unittest.main()
