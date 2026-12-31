import argparse
import csv
import itertools
import json
import math
import random
import shutil
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.models import MobileNet_V3_Small_Weights

# The position is a logit index. Only the external JSON defines database IDs.
CLASSES = [
    ("tools_diy", "Tools & DIY Equipment"),
    ("computing_electronics", "Computing & Electronics"),
    ("photography_media", "Photography & Media Equipment"),
    ("sports_fitness", "Sports & Fitness Equipment"),
    ("outdoor_travel", "Outdoor & Travel Equipment"),
    ("educational", "Educational & Learning Materials"),
    ("games_entertainment", "Games & Entertainment"),
]
WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
EVAL = WEIGHTS.transforms()
PREPROCESS = {
    "color": "EXIF-oriented RGB",
    "resize": EVAL.resize_size,
    "center_crop": EVAL.crop_size,
    "interpolation": EVAL.interpolation.value,
    "antialias": EVAL.antialias,
    "mean": EVAL.mean,
    "std": EVAL.std,
}
TRAIN = T.Compose([
    T.RandomResizedCrop(EVAL.crop_size[0], scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomRotation(8, interpolation=EVAL.interpolation),
    T.ColorJitter(brightness=0.15, contrast=0.15),
    T.ToTensor(),
    T.Normalize(EVAL.mean, EVAL.std),
])


def preprocess(image: Image.Image, training: bool = False):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return (TRAIN if training else EVAL)(rgb)


def load_ids(path: Path) -> dict[str, int | str]:
    ids = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(ids, dict) or set(ids) != set(dict(CLASSES)):
        raise ValueError("Expected exactly the seven category keys")
    for value in ids.values():
        if type(value) is not int and not (isinstance(value, str) and value.strip()):
            raise ValueError("Every category needs an integer or nonblank string ID")
    if len(set(map(str, ids.values()))) != len(CLASSES):
        raise ValueError("Category IDs must be unique")
    return ids


class Split(Dataset):
    def __init__(self, directory: Path, training: bool):
        self.training = training
        self.samples = []
        folders = {p.name for p in directory.iterdir() if p.is_dir()}
        if folders != set(dict(CLASSES)):
            raise ValueError(f"Check class folders in {directory}: {folders ^ set(dict(CLASSES))}")
        for label, (key, _) in enumerate(CLASSES):
            paths = sorted(p for p in (directory / key).rglob("*")
                           if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not paths:
                raise ValueError(f"No JPEG/PNG images in {directory / key}")
            self.samples.extend((path, label) for path in paths)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            with Image.open(path, formats=["JPEG", "PNG"]) as image:
                return preprocess(image, self.training), label
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot decode image: {path}") from exc


def prepared_splits(root: Path):
    train = Split(root / "train", training=True)
    validation = Split(root / "validation", training=False)
    hashes = {sha256(p.read_bytes()).digest(): p for p, _ in train.samples}
    for path, _ in validation.samples:
        duplicate = hashes.get(sha256(path.read_bytes()).digest())
        if duplicate:
            raise ValueError(f"Duplicate across splits: {duplicate} and {path}")
    return train, validation


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = ("train", "validation", "test")

def _validate_split_ratios(train_ratio: float, validation_ratio: float,
                            test_ratio: float) -> tuple[float, float, float]:
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(not math.isfinite(value) or value <= 0 for value in ratios):
        raise ValueError("All split ratios must be finite and greater than zero")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Train, validation and test ratios must sum to 1.0")
    return ratios


def _target_split_counts(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    raw = [total * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw]
    remainder = total - sum(counts)
    order = sorted(
        range(3),
        key=lambda index: (raw[index] - counts[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return tuple(counts)


def _stratified_group_counts(
    group_sizes: dict[str, int],
    target_counts: tuple[int, int, int],
    ratios: tuple[float, float, float],
    rng: random.Random,
) -> dict[str, tuple[int, int, int]]:
    
    labels = list(group_sizes)
    rng.shuffle(labels)
    base_by_label: dict[str, list[int]] = {}
    fractions_by_label: dict[str, list[float]] = {}
    residual_by_label: dict[str, int] = {}

    for label in labels:
        size = group_sizes[label]
        ideals = [size * ratio for ratio in ratios]
        base = [math.floor(value) for value in ideals]
        base_by_label[label] = base
        fractions_by_label[label] = [value - math.floor(value) for value in ideals]
        residual_by_label[label] = size - sum(base)

    base_totals = [
        sum(base_by_label[label][index] for label in labels)
        for index in range(3)
    ]
    deficits = [target_counts[index] - base_totals[index] for index in range(3)]
    if any(deficit < 0 for deficit in deficits):
        raise RuntimeError("Could not meet the requested per-split image counts")

    # State stores (extra validation, extra test); extra training is implied.
    dp: dict[tuple[int, int], tuple[float, list[tuple[int, ...]]]] = {
        (0, 0): (0.0, [])
    }
    residuals_processed = 0

    for label in labels:
        residual = residual_by_label[label]
        fractions = fractions_by_label[label]
        options = list(itertools.combinations(range(3), residual))
        rng.shuffle(options)
        next_dp: dict[tuple[int, int], tuple[float, list[tuple[int, ...]]]] = {}
        residuals_after = residuals_processed + residual

        for (extra_validation, extra_test), (score, choices) in dp.items():
            for option in options:
                new_validation = extra_validation + (1 if 1 in option else 0)
                new_test = extra_test + (1 if 2 in option else 0)
                new_training = residuals_after - new_validation - new_test
                if (
                    new_validation > deficits[1]
                    or new_test > deficits[2]
                    or new_training > deficits[0]
                ):
                    continue

                candidate_score = (
                    score + sum(fractions[index] for index in option)
                    + rng.random() * 1e-10
                )
                state = (new_validation, new_test)
                current = next_dp.get(state)
                if current is None or candidate_score > current[0]:
                    next_dp[state] = (candidate_score, choices + [option])

        dp = next_dp
        residuals_processed = residuals_after
        if not dp:
            raise RuntimeError(
                "Could not balance item types to the exact split sizes. "
                "Try another seed or different split ratios."
            )

    wanted_state = (deficits[1], deficits[2])
    if wanted_state not in dp:
        raise RuntimeError(
            "No exact item-type allocation was found. Try another seed or ratios."
        )

    result: dict[str, tuple[int, int, int]] = {}
    selected_roundups = dp[wanted_state][1]
    for label, selected in zip(labels, selected_roundups):
        counts = base_by_label[label].copy()
        for index in selected:
            counts[index] += 1
        result[label] = tuple(counts)

    actual_totals = tuple(
        sum(result[label][index] for label in result)
        for index in range(3)
    )
    if actual_totals != target_counts:
        raise RuntimeError(
            f"Internal allocation error: expected {target_counts}, got {actual_totals}"
        )
    return result


def create_splits(
    source: Path,
    output: Path,
    *,
    train_ratio: float = 0.60,
    validation_ratio: float = 0.20,
    test_ratio: float = 0.20,
    expected_per_class: int | None = 180,
    seed: int = 42,
) -> Path:
    ratios = _validate_split_ratios(train_ratio, validation_ratio, test_ratio)
    if expected_per_class is not None and expected_per_class < 1:
        raise ValueError("expected_per_class must be positive, or None to disable the check")

    source_dir = source.expanduser().resolve()
    output_dir = output.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("Output must not be the source folder or a folder inside it")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output folder is not empty: {output_dir}. Choose a new folder or "
            "remove the previous generated split first."
        )

    # Validate all category folders and counts before creating output folders.
    category_images: dict[str, list[Path]] = {}
    errors = []
    for category, _ in CLASSES:
        category_dir = source_dir / category
        if not category_dir.is_dir():
            errors.append(f"Missing category folder: {category_dir}")
            continue
        images = sorted(
            path for path in category_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            errors.append(f"No JPG/JPEG/PNG images found in {category_dir}")
        if expected_per_class is not None and len(images) != expected_per_class:
            errors.append(
                f"{category}: expected {expected_per_class} images, found {len(images)}"
            )
        category_images[category] = images
    if errors:
        raise ValueError("\n".join(errors))

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_NAMES:
        for category, _ in CLASSES:
            (output_dir / split_name / category).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    manifest_rows = []
    try:
        for category, _ in CLASSES:
            images = category_images[category]
            grouped: dict[str, list[Path]] = defaultdict(list)
            for image_path in images:
                item_type = image_path.stem.split("-", 1)[0]
                grouped[item_type].append(image_path)

            targets = _target_split_counts(len(images), ratios)
            allocations = _stratified_group_counts(
                {item_type: len(paths) for item_type, paths in grouped.items()},
                targets,
                ratios,
                rng,
            )
            category_counts = {name: 0 for name in SPLIT_NAMES}
            subtype_coverage = {name: set() for name in SPLIT_NAMES}

            for item_type, paths in grouped.items():
                rng.shuffle(paths)
                offset = 0
                for index, split_name in enumerate(SPLIT_NAMES):
                    count = allocations[item_type][index]
                    selected = paths[offset:offset + count]
                    offset += count
                    for source_path in selected:
                        relative_path = source_path.relative_to(source_dir / category)
                        destination = output_dir / split_name / category / relative_path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source_path, destination)
                        category_counts[split_name] += 1
                        subtype_coverage[split_name].add(item_type)
                        manifest_rows.append({
                            "category": category,
                            "item_type": item_type,
                            "filename": source_path.name,
                            "split": split_name,
                            "source_path": str(source_path),
                            "destination_path": str(destination),
                        })
                if offset != len(paths):
                    raise RuntimeError(f"Not all images were assigned for {category}/{item_type}")

            print(f"\n{category}")
            for split_name in SPLIT_NAMES:
                print(
                    f"  {split_name:10s}: {category_counts[split_name]:3d} images, "
                    f"{len(subtype_coverage[split_name])} item types represented"
                )
            print(f"  Total     : {sum(category_counts.values())} images")

        manifest_path = output_dir / "split_manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=("category", "item_type", "filename", "split",
                            "source_path", "destination_path"),
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
    except Exception:
        print(
            "\nAn error occurred while copying. The output folder may be partial; "
            "delete it before trying again."
        )
        raise

    print("\nDataset split completed.")
    print(f"Original images left untouched: {source_dir}")
    print(f"Prepared dataset: {output_dir}")
    print(f"Split manifest: {output_dir / 'split_manifest.csv'}")
    return output_dir


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="LL-Vision dataset preparation utilities"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    split_parser = subparsers.add_parser(
        "split", help="Create stratified train/validation/test folders"
    )
    split_parser.add_argument("--source", type=Path, required=True,
                              help="Folder containing the seven category folders")
    split_parser.add_argument("--output", type=Path, required=True,
                              help="New output folder (must be empty or not exist)")
    split_parser.add_argument("--train-ratio", type=float, default=0.60)
    split_parser.add_argument("--validation-ratio", type=float, default=0.20)
    split_parser.add_argument("--test-ratio", type=float, default=0.20)
    split_parser.add_argument("--expected-per-class", type=int, default=180,
                              help="Expected image count per category; use 0 to disable")
    split_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "split":
        create_splits(
            args.source,
            args.output,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            expected_per_class=args.expected_per_class or None,
            seed=args.seed,
        )

if __name__ == "__main__":
    _main()
