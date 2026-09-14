# Capsule good/bad training

Each oriented capsule box retains its own label: 0 = bad (`capsule_defect`),
1 = good (`capsule_good`). An image may contain several capsules of either class.
Use OBB detection to locate and classify each capsule in the existing camera pipeline.

The prepared dataset is `data/prepared_binary_1280_complete`, with a seeded random
74/16/10 split stratified by which classes are present in each image:

| Split | Images | Bad capsules | Good capsules |
| --- | ---: | ---: | ---: |
| Train | 248 | 217 | 193 |
| Validation | 54 | 49 | 46 |
| Test | 33 | 34 | 40 |

All 335 images decoded successfully, with no duplicate pixel content. The 157
images initially absent from `labeled_data/images` were recovered from the older
`data/prepared/images` folders. All 335 labels now have matching source images;
no labels are excluded. The report is
`data/prepared_binary_1280_complete/preparation_report.json`. Original labels are
preserved. The earlier 178-image split is superseded. Images stay at native resolution on disk. Training resizes and
pads them to 1280 x 1280 (`rect: false`, `multi_scale: 0.0`).

Preparation is already complete. To reproduce it, choose a **new output folder**
and matching dataset YAML; the audited mode refuses to overwrite an existing split.
The existing preparation entry point accepts:

```powershell
.\.venv\Scripts\python.exe -m src.capsule_yolo.prepare_dataset --stratify --output data/prepared_binary_1280_complete --data-yaml configs/data/capsule_binary.yaml --seed 42
```

Run these commands from the repository root. Review settings without training:

```powershell
.\.venv\Scripts\python.exe -m src.capsule_yolo.train --config configs/train_binary_1280.yaml --output-model models/trained/capsule_binary_1280_best.pt --dry-run
```

After confirming the settings, start training manually in your terminal:

```powershell
.\.venv\Scripts\python.exe -m src.capsule_yolo.train --config configs/train_binary_1280.yaml --output-model models/trained/capsule_binary_1280_best.pt
```

The configuration uses the local pretrained YOLO11s OBB checkpoint, FP16 automatic
mixed precision, batch 4, AdamW, cosine learning-rate decay, up to 200 epochs,
and early stopping after 40 epochs without validation improvement. Mild geometric
and lighting augmentation preserves small surface defects; mosaic and mixup are
disabled. Classification loss gain is 1.0 rather than the default 0.5. These are
initial settings, not empirically optimized hyperparameters. Both classes remain
separate (`single_cls: false`). The training set has 217 bad and 193 good capsules;
do not assume overall accuracy reflects equal performance on both classes.

The Quadro RTX 5000 (16 GB, compute capability 7.5) passed the Ultralytics AMP
check. It lacks native BF16 support. AMP uses FP16 for eligible operations and
FP32 where needed for stable training. Batch 4 is conservative but its training
memory footprint has not been measured; if it runs out of GPU memory, rerun with
`--batch 2`. Training has not been started by the assistant.

Training artifacts are under `runs/train/capsule_binary_1280` (automatically
incremented if present). The best validation checkpoint is copied to
`models/trained/capsule_binary_1280_best.pt`; the existing deployed model is not
replaced. Ultralytics chooses `best.pt` by its OBB validation fitness, not by a
specified false-accept rate.

Evaluate validation results while choosing settings and operating thresholds:

```powershell
.\.venv\Scripts\python.exe -m src.capsule_yolo.validate --model models/trained/capsule_binary_1280_best.pt --data configs/data/capsule_binary.yaml --imgsz 1280 --batch 4 --device 0 --half --task obb --split val
```

Review class-specific precision/recall and the confusion matrix, especially bad
capsules classified as good, missed bad capsules, and good capsules rejected.
Choose an operating confidence threshold on validation data, based on the
acceptable miss/reject rates. A missed detection is not evidence of a good capsule.
Once model settings are fixed, evaluate the held-out test set once:

```powershell
.\.venv\Scripts\python.exe -m src.capsule_yolo.validate --model models/trained/capsule_binary_1280_best.pt --data configs/data/capsule_binary.yaml --imgsz 1280 --batch 4 --device 0 --half --task obb --split test
```

The test split contains 34 bad and 40 good capsules. This remains a small sample;
more independent labeled examples are needed before making a strong claim about
generalization.

Environment used for preparation: Python 3.11, PyTorch 2.13.0+cu130,
Ultralytics 8.4.103. These installed versions differ from the repository's
dependency pins; no dependencies were changed for this task.
