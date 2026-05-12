import os
from pathlib import Path

from roboflow import Roboflow

from yolo_class_merge import merge_all_classes


WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "-ryayv")
PROJECT = os.getenv("ROBOFLOW_PROJECT", "pencil-merged-yolo")
VERSION = int(os.getenv("ROBOFLOW_VERSION", "1"))
FORMAT = os.getenv("ROBOFLOW_FORMAT", "yolov8")
OUTPUT_DIR = Path(os.getenv("DATASET_DIR", "datasets")) / f"{PROJECT}-{VERSION}"
MERGE_CLASSES = os.getenv("MERGE_CLASSES", "1") != "0"
MERGED_CLASS_NAME = os.getenv("MERGED_CLASS_NAME", "pen_tip")


def main() -> None:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY before running this script.")

    rf = Roboflow(api_key=api_key)
    version = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION)

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    dataset = version.download(FORMAT, location=str(OUTPUT_DIR), overwrite=True)
    if MERGE_CLASSES:
        summary = merge_all_classes(Path(dataset.location), MERGED_CLASS_NAME)
        print(f"Merged YOLO classes into '{MERGED_CLASS_NAME}': {summary}")

    print(f"Dataset downloaded to: {dataset.location}")
    print(f"YOLO data file: {Path(dataset.location) / 'data.yaml'}")


if __name__ == "__main__":
    main()
