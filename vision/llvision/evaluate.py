import argparse
import csv
import html
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import CLASSES, Split
from .model import load_model, select_device


def calculate_metrics(actual: list[int], predicted: list[int], class_count: int):
    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted labels must have equal lengths")
    if not actual:
        raise ValueError("Cannot evaluate an empty dataset")
    if class_count < 1:
        raise ValueError("class_count must be positive")
    if any(type(label) is not int or not 0 <= label < class_count
           for label in actual + predicted):
        raise ValueError("Labels must be integer class indices in range")

    matrix = [[0 for _ in range(class_count)] for _ in range(class_count)]
    for truth, guess in zip(actual, predicted):
        matrix[truth][guess] += 1

    per_class = []
    for index, (key, name) in enumerate(CLASSES[:class_count]):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(class_count) if row != index)
        false_negative = sum(matrix[index][column] for column in range(class_count)
                             if column != index)
        precision = (true_positive / (true_positive + false_positive)
                     if true_positive + false_positive else 0.0)
        recall = (true_positive / (true_positive + false_negative)
                  if true_positive + false_negative else 0.0)
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class.append({
            "key": key,
            "name": name,
            "support": sum(matrix[index]),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    correct = sum(matrix[index][index] for index in range(class_count))
    return {
        "sample_count": len(actual),
        "top1_accuracy": correct / len(actual),
        "macro_f1": sum(item["f1"] for item in per_class) / class_count,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def predict(model, loader, device):
    actual, predicted, confidence = [], [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            probabilities = model(images.to(device)).softmax(dim=1)
            scores, guesses = probabilities.max(dim=1)
            actual.extend(labels.tolist())
            predicted.extend(guesses.cpu().tolist())
            confidence.extend(scores.cpu().tolist())
    return actual, predicted, confidence


def _percentage(value: float) -> str:
    return f"{value * 100:.2f}%"


def _load_training_history(checkpoint: Path) -> tuple[dict | None, Path]:
    path = checkpoint.with_name(f"{checkpoint.stem}.history.json")
    if not path.is_file():
        return None, path

    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read training history {path}: {exc}") from exc

    if not isinstance(history, dict) or not isinstance(history.get("epochs"), list):
        raise ValueError(f"Invalid training history format: {path}")

    required = (
        "epoch", "train_loss", "train_accuracy",
        "validation_loss", "validation_accuracy",
    )
    for row in history["epochs"]:
        if not isinstance(row, dict) or any(key not in row for key in required):
            raise ValueError(f"Invalid epoch entry in training history: {path}")
        for key in required:
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid {key} value in training history: {path}")
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {key} value in training history: {path}")
    return history, path


def _line_chart_svg(
    title: str,
    epochs: list[int],
    training_values: list[float],
    validation_values: list[float],
    *,
    percentage: bool = False,
) -> str:
    if not epochs:
        return '<p class="note">No epoch history was recorded.</p>'

    width, height = 760, 300
    left, right, top, bottom = 64, 24, 42, 48
    plot_width = width - left - right
    plot_height = height - top - bottom

    all_values = training_values + validation_values
    y_min = 0.0
    y_max = 1.0 if percentage else max(all_values, default=1.0) * 1.12
    if y_max <= 0:
        y_max = 1.0

    def x_position(index: int) -> float:
        if len(epochs) == 1:
            return left + plot_width / 2
        return left + index * plot_width / (len(epochs) - 1)

    def y_position(value: float) -> float:
        bounded = min(max(value, y_min), y_max)
        return top + (y_max - bounded) * plot_height / (y_max - y_min)

    def points(values: list[float]) -> str:
        return " ".join(
            f"{x_position(index):.1f},{y_position(value):.1f}"
            for index, value in enumerate(values)
        )

    grid = []
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = y_position(value)
        label = f"{value * 100:.0f}%" if percentage else f"{value:.2f}"
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#526071">{label}</text>'
        )

    x_ticks = []
    tick_indices = sorted(set(
        [0, len(epochs) - 1] +
        list(range(0, len(epochs), max(1, math.ceil(len(epochs) / 8))))
    ))
    for index in tick_indices:
        x = x_position(index)
        x_ticks.append(
            f'<text x="{x:.1f}" y="{height-18}" text-anchor="middle" '
            f'font-size="11" fill="#526071">{epochs[index]}</text>'
        )

    train_color = "#2878b5"
    validation_color = "#df7b32"
    train_points = points(training_values)
    validation_points = points(validation_values)
    markers = []
    for index, value in enumerate(training_values):
        markers.append(
            f'<circle cx="{x_position(index):.1f}" cy="{y_position(value):.1f}" '
            f'r="3.2" fill="{train_color}"/>'
        )
    for index, value in enumerate(validation_values):
        markers.append(
            f'<circle cx="{x_position(index):.1f}" cy="{y_position(value):.1f}" '
            f'r="3.2" fill="{validation_color}"/>'
        )

    parts = [
        f'<svg class="curve" role="img" aria-label="{html.escape(title)}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
        f'<text x="{left}" y="22" font-size="15" font-weight="600" fill="#202733">'
        f'{html.escape(title)}</text>',
        "".join(grid),
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#718096"/>',
        f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#718096"/>',
        "".join(x_ticks),
        f'<polyline points="{train_points}" fill="none" stroke="{train_color}" '
        'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>',
        f'<polyline points="{validation_points}" fill="none" stroke="{validation_color}" '
        'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>',
        "".join(markers),
        f'<g transform="translate({left}, {height-4})">',
        f'<line x1="0" y1="0" x2="22" y2="0" stroke="{train_color}" stroke-width="3"/>',
        '<text x="29" y="1" font-size="11" fill="#364152">Training</text>',
        f'<line x1="112" y1="0" x2="134" y2="0" stroke="{validation_color}" stroke-width="3"/>',
        '<text x="141" y="1" font-size="11" fill="#364152">Validation</text>',
        '</g></svg>',
    ]
    return "".join(parts)


def _training_history_html(history: dict | None, expected_path: Path) -> str:
    if history is None:
        return (
            '<h3>Training history</h3><p class="note">'
            'No training-history file was found.'
            'Retrain this checkpoint to generate learning curves.'
            f'Expected sidecar: <code>{html.escape(expected_path.name)}</code>.'
            '</p>'
        )

    rows = history["epochs"]
    if not rows:
        return '<h3>Training history</h3><p class="note">No completed epochs were recorded.</p>'

    epochs = [int(row["epoch"]) for row in rows]
    loss_chart = _line_chart_svg(
        "Loss by epoch",
        epochs,
        [float(row["train_loss"]) for row in rows],
        [float(row["validation_loss"]) for row in rows],
    )
    accuracy_chart = _line_chart_svg(
        "Accuracy by epoch",
        epochs,
        [float(row["train_accuracy"]) for row in rows],
        [float(row["validation_accuracy"]) for row in rows],
        percentage=True,
    )
    mode = html.escape(str(history.get("mode", "training")))
    best_epoch = history.get("best_epoch")
    best_text = (
        f"Best validation-accuracy checkpoint: epoch {best_epoch}."
        if best_epoch is not None else "No best checkpoint epoch was recorded."
    )
    return (
        '<h3>Training history</h3>'
        f'<p class="note">Mode: {mode}. {html.escape(best_text)} '
        f'{len(rows)} completed epochs recorded.</p>'
        '<div class="curves">'
        f'<div>{loss_chart}</div><div>{accuracy_chart}</div>'
        '</div>'
    )


def _confusion_table(matrix: list[list[int]]) -> str:
    keys = [key for key, _ in CLASSES]
    maximum = max((max(row) for row in matrix), default=0)
    headings = "".join(f'<th scope="col">{html.escape(key)}</th>' for key in keys)
    rows = []
    for key, row in zip(keys, matrix):
        cells = []
        for value in row:
            strength = value / maximum if maximum else 0
            shade = round(248 - 100 * strength)
            cells.append(
                f'<td style="background:rgb({shade},{shade + 3 if shade <= 252 else 255},255)">'
                f'{value}</td>'
            )
        rows.append(f'<tr><th scope="row">{html.escape(key)}</th>{"".join(cells)}</tr>')
    return (
        '<div class="table-wrap"><table class="matrix"><caption>'
        'Rows = actual class; columns = predicted class</caption>'
        f'<thead><tr><th scope="col">Actual \\ Predicted</th>{headings}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def build_html_report(split_name: str, results: list[dict]) -> str:
    sections = []
    for result in results:
        metrics = result["metrics"]
        per_class_rows = "".join(
            "<tr>"
            f'<th scope="row">{html.escape(item["name"])}</th>'
            f'<td>{item["support"]}</td>'
            f'<td>{_percentage(item["precision"])}</td>'
            f'<td>{_percentage(item["recall"])}</td>'
            f'<td>{_percentage(item["f1"])}</td>'
            "</tr>"
            for item in metrics["per_class"]
        )
        history_path = result.get(
            "history_path",
            Path(result["checkpoint"]).with_name(
                f"{Path(result['checkpoint']).stem}.history.json"
            ),
        )
        history_html = _training_history_html(result.get("history"), history_path)
        sections.append(
            f'<section><h2>{html.escape(result["checkpoint"])}</h2>'
            '<div class="summary">'
            f'<div><span>Top-1 accuracy</span><strong>{_percentage(metrics["top1_accuracy"])}</strong></div>'
            f'<div><span>Macro-F1</span><strong>{_percentage(metrics["macro_f1"])}</strong></div>'
            f'<div><span>Images evaluated</span><strong>{metrics["sample_count"]}</strong></div>'
            '</div>'
            f'{history_html}'
            '<h3>Per-category metrics</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            '<th>Category</th><th>Images</th><th>Precision</th><th>Recall</th><th>F1</th>'
            f'</tr></thead><tbody>{per_class_rows}</tbody></table></div>'
            '<h3>Confusion matrix</h3>'
            f'{_confusion_table(metrics["confusion_matrix"])}'
            '</section>'
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LL-Vision {html.escape(split_name)} evaluation</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; color: #202733; margin: 2rem auto; padding: 0 1rem; max-width: 1100px; }}
h1, h2, h3 {{ line-height: 1.2; }} section {{ border-top: 1px solid #d9dee7; margin-top: 2rem; padding-top: 1rem; }}
.summary {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0 1.5rem; }}
.summary div {{ background: #f3f5f8; border-radius: 8px; padding: .8rem 1rem; min-width: 150px; }}
.summary span, .summary strong {{ display: block; }} .summary span {{ color: #596579; font-size: .9rem; }}
.summary strong {{ font-size: 1.5rem; }}
.table-wrap {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; margin: .5rem 0 1.5rem; }}
th, td {{ border: 1px solid #d9dee7; padding: .45rem .6rem; text-align: center; white-space: nowrap; }}
thead th, tbody th {{ background: #f3f5f8; }} .matrix td {{ min-width: 2rem; }}
.matrix caption {{ text-align: left; padding: .4rem 0; color: #596579; }}
.note {{ color: #596579; }}
</style>
</head>
<body>
<h1>LL-Vision evaluation: {html.escape(split_name)}</h1>
{''.join(sections)}
</body>
</html>"""


def evaluate_checkpoints(data: Path, split_name: str, checkpoints: list[Path],
                         output_dir: Path, batch_size: int = 32):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    split_dir = data / split_name
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split does not exist: {split_dir}")
    for checkpoint in checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")

    dataset = Split(split_dir, training=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    device = select_device()
    print(f"device={device} split={split_name} images={len(dataset)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    used_names = set()
    for checkpoint in checkpoints:
        label = checkpoint.stem
        if label in used_names:
            raise ValueError(f"Checkpoint names must be unique (duplicate: {label})")
        used_names.add(label)
        model = load_model(checkpoint, device)
        actual, predicted, confidence = predict(model, loader, device)
        metrics = calculate_metrics(actual, predicted, len(CLASSES))
        history, history_path = _load_training_history(checkpoint)
        results.append({"checkpoint": str(checkpoint), "label": label, "metrics": metrics, "history": history, "history_path": history_path})

        prediction_path = output_dir / f"predictions_{label}.csv"
        with prediction_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "actual", "predicted", "confidence", "correct"])
            for (image_path, _), truth, guess, score in zip(
                    dataset.samples, actual, predicted, confidence):
                writer.writerow([
                    image_path.relative_to(split_dir).as_posix(),
                    CLASSES[truth][0], CLASSES[guess][0], f"{score:.6f}", truth == guess,
                ])

        print(f"{label}: top1_accuracy={metrics['top1_accuracy']:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f}")

    json_path = output_dir / "metrics.json"
    json_path.write_text(json.dumps({
        "split": split_name,
        "image_count": len(dataset),
        "class_order": [key for key, _ in CLASSES],
        "results": [
            {
                "checkpoint": result["checkpoint"],
                "label": result["label"],
                "metrics": result["metrics"],
                "training_history": result["history"],
            }
            for result in results
        ],
    }, indent=2), encoding="utf-8")
    report_path = output_dir / "index.html"
    report_path.write_text(build_html_report(split_name, results), encoding="utf-8")
    print(f"Report: {report_path}")
    print(f"Metrics: {json_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved checkpoints on validation or test images"
    )
    parser.add_argument("--data", type=Path, required=True,
                        help="Parent folder containing train/, validation/ and test/")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                        help="One or more saved .pt/.pth checkpoints to compare")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    args = parser.parse_args()
    evaluate_checkpoints(
        data=args.data,
        split_name=args.split,
        checkpoints=args.checkpoints,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )

if __name__ == "__main__":
    main()
