# Pencil Tip YOLO

Roboflow project:

- Workspace: `-ryayv`
- Project: `pencil-merged-yolo`
- Version: `1`
- Export format: `yolov8`

Server setup with uv:

```bash
uv python install 3.11
uv sync
uv run python -c "import torch; print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
export ROBOFLOW_API_KEY="your_key_here"
uv run python download_dataset.py
YOLO_DEVICE=0 YOLO_EPOCHS=150 YOLO_MODEL=yolov8s.pt YOLO_RUN_NAME=yolov8s_150e uv run python train_yolo.py
```

What this does:

- Downloads Roboflow `pencil-merged-yolo` version `1` as YOLOv8.
- Merges all YOLO classes into one class named `pen_tip`.
- Trains YOLO and leaves mAP/loss history in `runs/pen_tip/yolov8s_150e/results.csv`.
- Copies the CSV metrics log to `artifacts/results.csv`.
- Writes mAP/loss summary to `artifacts/metrics_summary.json`.
- Copies the final best weights to `artifacts/pen_tip_best.pt`.

Run pen-tip tracking after training:

```bash
uv run python pen_tip_writer.py --weights artifacts/pen_tip_best.pt --source 0 --class-name pen_tip --output pen_tip_writer.mp4
```

Package final deliverables:

```bash
tar -czf pen_tip_delivery.tgz artifacts/pen_tip_best.pt artifacts/results.csv artifacts/metrics_summary.json
```

For actual handwriting, the label should be the pen tip itself, not the whole pencil. If the dataset boxes cover the full pencil body, retrain after relabeling only the nib/tip area or add a separate `pen_tip` class.
