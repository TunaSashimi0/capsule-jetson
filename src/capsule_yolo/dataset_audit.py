"""Prepare an audited, stratified random split for per-capsule good/bad training."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .config import IMAGE_SUFFIXES
from .prepare_dataset import (
    DatasetSplit, copy_split_files, load_class_names, split_pairs,
    validate_obb_labels, write_data_yaml,
)


def prepare(source: Path, output: Path, data_yaml: Path, seed: int, allow_orphans: bool,
            split: DatasetSplit = DatasetSplit()) -> dict:
    split.validate()
    if any(value <= 0 for value in (split.train, split.val, split.test)):
        raise ValueError("Audited preparation requires positive train/val/test ratios")
    names = load_class_names(source)
    if names != ["capsule_defect", "capsule_good"]:
        raise ValueError("Expected class 0=capsule_defect and class 1=capsule_good")
    # Never replace an existing split or erase source data.
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new output directory: {output}")
    images = sorted(p for p in (source / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Duplicate image stems make label matching ambiguous")
    pairs = [(p, source / "labels" / f"{p.stem}.txt") for p in images]
    missing = [im.name for im, lb in pairs if not lb.exists()]
    if missing:
        raise ValueError(f"Images missing labels: {missing}")
    orphans = sorted(p.name for p in (source / "labels").glob("*.txt") if p.stem not in {im.stem for im in images})
    if orphans and not allow_orphans:
        raise ValueError("Unmatched labels found; use --allow-orphan-labels to exclude and report them")
    validate_obb_labels([lb for _, lb in pairs], len(names))
    strata = defaultdict(list)
    dimensions = Counter()
    seen = {}
    image_hashes = {}
    counts = {}
    for im, lb in pairs:
        with Image.open(im) as picture:
            picture.load()  # Fail before writing output if any image cannot decode.
            dimensions[str(picture.size)] += 1
            digest = hashlib.sha256(str((picture.mode, picture.size)).encode() + picture.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate pixels: {seen[digest]} and {im.name}; resolve before splitting")
        seen[digest] = im.name
        image_hashes[im.name] = hashlib.sha256(im.read_bytes()).hexdigest()
        counts[im.name] = Counter(int(row.split()[0]) for row in lb.read_text().splitlines() if row.strip())
        strata[tuple(sorted(counts[im.name]))].append((im, lb))
    splits = {subset: [] for subset in ("train", "val", "test")}
    for signature in sorted(strata):
        for subset, subset_pairs in split_pairs(strata[signature], split, seed).items():
            splits[subset].extend(subset_pairs)
    report = {
        "source": str(source), "seed": seed, "classes": names,
        "method": "Random split within image class-presence strata; no session grouping requested",
        "ratios": {"train": split.train, "val": split.val, "test": split.test},
        "dimensions": dict(dimensions), "excluded_orphan_labels": orphans,
        "splits": {},
    }
    for subset, subset_pairs in splits.items():
        boxes = Counter()
        for im, _ in subset_pairs:
            boxes.update(counts[im.name])
        if any(boxes[c] == 0 for c in range(2)):
            raise ValueError(f"Both classes must be represented in {subset}")
        report["splits"][subset] = {
            "images": len(subset_pairs), "boxes": {names[c]: boxes[c] for c in range(2)},
            "files": [{"image": im.name, "sha256": image_hashes[im.name],
                       "label_sha256": hashlib.sha256(lb.read_bytes()).hexdigest()} for im, lb in subset_pairs],
        }
    # output was checked absent above; copy_split_files cannot delete an earlier dataset.
    clipped_boxes, clipped_coordinates = copy_split_files(splits, output, len(names))
    report["boundary_clipping"] = {"boxes": clipped_boxes, "coordinates": clipped_coordinates}
    write_data_yaml(output, data_yaml, names)
    (output / "preparation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for subset, details in report["splits"].items():
        print(f"{subset}: {details['images']} images; {details['boxes']}")
    print(f"Excluded {len(orphans)} orphan labels. Report: {output / 'preparation_report.json'}")
    return report
