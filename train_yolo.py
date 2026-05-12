import os
import shutil
from pathlib import Path

from ultralytics import YOLO

from metrics_summary import write_summary


DATA = os.getenv("YOLO_DATA", "datasets/pencil-merged-yolo-1/data.yaml")
MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")
EPOCHS = int(os.getenv("YOLO_EPOCHS", "100"))
IMGSZ = int(os.getenv("YOLO_IMGSZ", "640"))
BATCH = int(os.getenv("YOLO_BATCH", "16"))
DEVICE = os.getenv("YOLO_DEVICE")
RUNS_DIR = os.getenv("YOLO_PROJECT", "runs/pen_tip")
RUN_NAME = os.getenv("YOLO_RUN_NAME", "yolov8n")
PATIENCE = int(os.getenv("YOLO_PATIENCE", "50"))
WORKERS = int(os.getenv("YOLO_WORKERS", "8"))
TARGET_MAP50 = float(os.getenv("TARGET_MAP50", "0.95"))
EXPORT_DIR = Path(os.getenv("EXPORT_DIR", "artifacts"))


def main() -> None:
    data_path = Path(DATA)
    if not data_path.exists():
        raise SystemExit(f"Dataset config not found: {data_path}")

    model = YOLO(MODEL)
    train_args = {
        "data": str(data_path),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "project": RUNS_DIR,
        "name": RUN_NAME,
        "patience": PATIENCE,
        "workers": WORKERS,
        "plots": True,
        "save": True,
        "exist_ok": True,
    }
    if DEVICE:
        train_args["device"] = DEVICE

    model.train(**train_args)

    run_dir = Path(RUNS_DIR) / RUN_NAME
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, EXPORT_DIR / "pen_tip_best.pt")

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(results_csv, EXPORT_DIR / "results.csv")
        summary = write_summary(results_csv, run_dir / "metrics_summary.json", TARGET_MAP50)
        write_summary(results_csv, EXPORT_DIR / "metrics_summary.json", TARGET_MAP50)
        print(f"Training metrics log: {results_csv}")
        print(f"Metrics summary: {run_dir / 'metrics_summary.json'}")
        print(f"Best mAP50: {summary['best_map50']}")
        print(f"Meets target mAP50 >= {TARGET_MAP50}: {summary['meets_target_map50']}")
    else:
        print(f"Run finished, but results.csv was not found at: {results_csv}")


if __name__ == "__main__":
    main()
