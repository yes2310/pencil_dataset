from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _find_column(columns: list[str], *needles: str) -> str | None:
    normalized = {column: column.replace(" ", "").lower() for column in columns}
    for column, value in normalized.items():
        if all(needle.lower() in value for needle in needles):
            return column
    return None


def summarize_results_csv(results_csv: Path, target_map50: float = 0.95) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with results_csv.open(newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append({key.strip(): value.strip() for key, value in row.items() if key is not None})

    if not rows:
        raise ValueError(f"No rows found in {results_csv}")

    columns = list(rows[0].keys())
    epoch_col = _find_column(columns, "epoch") or "epoch"
    map50_col = _find_column(columns, "map50(b)") or _find_column(columns, "map50")
    map5095_col = _find_column(columns, "map50-95")

    def best_for(column: str | None) -> dict[str, Any] | None:
        if not column:
            return None
        best_row = None
        best_value = None
        for row in rows:
            value = _float(row.get(column))
            if value is None:
                continue
            if best_value is None or value > best_value:
                best_value = value
                best_row = row
        if best_row is None:
            return None
        return {
            "epoch": int(float(best_row.get(epoch_col, "0"))),
            "value": best_value,
            "column": column,
        }

    loss_columns = [
        column
        for column in columns
        if "loss" in column.lower() or column in {"lr/pg0", "lr/pg1", "lr/pg2"}
    ]
    metric_columns = [
        column
        for column in columns
        if column.lower().startswith("metrics/")
    ]
    final_row = rows[-1]

    best_map50 = best_for(map50_col)
    summary = {
        "results_csv": str(results_csv),
        "epochs_completed": len(rows),
        "target_map50": target_map50,
        "best_map50": best_map50,
        "best_map50_95": best_for(map5095_col),
        "meets_target_map50": bool(best_map50 and best_map50["value"] >= target_map50),
        "final_epoch": int(float(final_row.get(epoch_col, "0"))),
        "final_losses": {column: _float(final_row.get(column)) for column in loss_columns},
        "final_metrics": {column: _float(final_row.get(column)) for column in metric_columns},
    }
    return summary


def write_summary(results_csv: Path, output: Path, target_map50: float = 0.95) -> dict[str, Any]:
    summary = summarize_results_csv(results_csv, target_map50)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary
