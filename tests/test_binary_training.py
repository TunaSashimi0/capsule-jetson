import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.capsule_yolo import prepare_dataset, train


class BinaryTrainingTests(unittest.TestCase):
    def test_existing_preparer_preserves_multiple_labels_and_reports_orphans(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source", root / "prepared"
            (source / "images").mkdir(parents=True)
            (source / "labels").mkdir()
            (source / "classes.txt").write_text("capsule_defect\ncapsule_good\n")
            rows = "0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n1 0.5 0.5 0.9 0.5 0.9 0.9 0.5 0.9\n"
            for index in range(12):
                Image.new("RGB", (16, 16), (index, 0, 0)).save(source / "images" / f"{index}.png")
                (source / "labels" / f"{index}.txt").write_text(rows)
            (source / "labels" / "orphan.txt").write_text(rows)
            command = ["prepare", "--source", str(source), "--output", str(output),
                       "--data-yaml", str(root / "data.yaml"), "--stratify", "--allow-orphan-labels"]
            with patch.object(sys, "argv", command), contextlib.redirect_stdout(io.StringIO()):
                prepare_dataset.main()
            report = json.loads((output / "preparation_report.json").read_text())
            self.assertEqual(report["excluded_orphan_labels"], ["orphan.txt"])
            self.assertEqual(sum(s["images"] for s in report["splits"].values()), 12)
            self.assertEqual(sum(sum(s["boxes"].values()) for s in report["splits"].values()), 24)
            files = [f["image"] for s in report["splits"].values() for f in s["files"]]
            self.assertEqual(len(set(files)), 12)
            self.assertEqual((source / "labels" / "0.txt").read_text(), rows)
            for subset in ("train", "val", "test"):
                self.assertTrue(all(len(p.read_text().splitlines()) == 2 for p in (output / "labels" / subset).glob("*.txt")))
            with patch.object(sys, "argv", command), self.assertRaises(FileExistsError):
                prepare_dataset.main()

    @patch("src.capsule_yolo.train.YOLO")
    def test_dry_run_respects_config_and_cli_without_loading_or_training(self, yolo):
        command = ["train", "--config", "configs/train_binary_1280.yaml", "--batch", "2", "--dry-run"]
        output = io.StringIO()
        with patch.object(sys, "argv", command), contextlib.redirect_stdout(output):
            train.main()
        settings = json.loads(output.getvalue().split("\nSettings validated.")[0])
        self.assertEqual(settings["batch"], 2)
        self.assertEqual(settings["imgsz"], 1280)
        self.assertEqual(settings["epochs"], 200)
        self.assertTrue(settings["amp"])
        self.assertFalse(settings["single_cls"])
        yolo.assert_not_called()
