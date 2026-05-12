from __future__ import annotations

from pathlib import Path
from typing import Iterable

import yaml


def _label_files(dataset_dir: Path) -> Iterable[Path]:
    for split in ("train", "valid", "val", "test"):
        labels_dir = dataset_dir / split / "labels"
        if labels_dir.exists():
            yield from labels_dir.glob("*.txt")


def merge_all_classes(dataset_dir: Path, class_name: str = "pen_tip") -> dict[str, int]:
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")

    label_files = list(_label_files(dataset_dir))
    changed_lines = 0
    total_lines = 0

    for label_file in label_files:
        new_lines = []
        for line in label_file.read_text().splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            total_lines += 1
            if parts[0] != "0":
                changed_lines += 1
            parts[0] = "0"
            new_lines.append(" ".join(parts))
        label_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))

    config = yaml.safe_load(data_yaml.read_text()) or {}
    config["nc"] = 1
    config["names"] = [class_name]
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False))

    return {
        "label_files": len(label_files),
        "total_boxes": total_lines,
        "remapped_boxes": changed_lines,
    }
