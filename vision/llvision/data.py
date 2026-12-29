import json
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
