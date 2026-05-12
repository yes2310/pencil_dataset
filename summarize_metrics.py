import argparse
import json
from pathlib import Path

from metrics_summary import write_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Ultralytics YOLO results.csv.")
    parser.add_argument("--results", default="runs/pen_tip/yolov8n/results.csv")
    parser.add_argument("--output", default="artifacts/metrics_summary.json")
    parser.add_argument("--target-map50", type=float, default=0.95)
    args = parser.parse_args()

    summary = write_summary(Path(args.results), Path(args.output), args.target_map50)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
