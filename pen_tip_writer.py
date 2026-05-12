import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def pick_tip(results, class_name: str | None, min_conf: float):
    if not results.boxes:
        return None

    names = results.names
    best = None
    for box in results.boxes:
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        if conf < min_conf:
            continue
        if class_name and names.get(cls_id) != class_name:
            continue

        x1, y1, x2, y2 = map(float, box.xyxy[0])
        area = max((x2 - x1) * (y2 - y1), 1.0)
        score = conf / area
        if best is None or score > best[0]:
            best = (score, int((x1 + x2) / 2), int((y1 + y2) / 2), conf, names.get(cls_id, str(cls_id)))

    if best is None:
        return None
    _, x, y, conf, label = best
    return x, y, conf, label


def main() -> None:
    parser = argparse.ArgumentParser(description="Track a pen-tip YOLO detection and draw handwriting strokes.")
    parser.add_argument("--weights", default="runs/pen_tip/yolov8n/weights/best.pt")
    parser.add_argument("--source", default="0", help="Camera index, video path, or stream URL.")
    parser.add_argument("--class-name", default=None, help="Use this class only, e.g. pen_tip.")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--max-jump", type=int, default=80, help="Ignore jumps larger than this many pixels.")
    parser.add_argument("--output", default="pen_tip_writer.mp4")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(
        args.output,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width * 2, height),
    )

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    last_point = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(frame, conf=args.conf, verbose=False)[0]
        tip = pick_tip(result, args.class_name, args.conf)

        if tip:
            x, y, conf, label = tip
            current = (x, y)
            if last_point is not None:
                dist = np.linalg.norm(np.array(current) - np.array(last_point))
                if dist <= args.max_jump:
                    cv2.line(canvas, last_point, current, (0, 0, 0), 4, cv2.LINE_AA)
            last_point = current
            cv2.circle(frame, current, 6, (0, 255, 0), -1)
            cv2.putText(frame, f"{label} {conf:.2f}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            last_point = None

        combined = np.hstack([frame, canvas])
        writer.write(combined)
        if args.show:
            cv2.imshow("pen-tip writer", combined)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved output to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
