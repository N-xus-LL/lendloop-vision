import argparse
import csv
import html
import json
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
        sections.append(
            f'<section><h2>{html.escape(result["checkpoint"])}</h2>'
            '<div class="summary">'
            f'<div><span>Top-1 accuracy</span><strong>{_percentage(metrics["top1_accuracy"])}</strong></div>'
            f'<div><span>Macro-F1</span><strong>{_percentage(metrics["macro_f1"])}</strong></div>'
            f'<div><span>Images evaluated</span><strong>{metrics["sample_count"]}</strong></div>'
            '</div>'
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
        results.append({"checkpoint": str(checkpoint), "label": label, "metrics": metrics})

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
        "results": results,
    }, indent=2), encoding="utf-8")
    report_path = output_dir / "index.html"
    report_path.write_text(build_html_report(split_name, results), encoding="utf-8")
    print(f"Report: {report_path}")
    print(f"Metrics: {json_path}")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved LL-Vision checkpoints on validation or test images"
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
