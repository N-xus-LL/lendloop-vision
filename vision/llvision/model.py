from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import mobilenet_v3_small

from .data import CLASSES, PREPROCESS, WEIGHTS, preprocess

METADATA = {
    "version": 1,
    "architecture": "mobilenet_v3_small",
    "classes": CLASSES,
    "preprocessing": PREPROCESS,
}


def select_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(*, pretrained: bool = True):
    model = mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model.features.requires_grad_(False)
    return model.eval()


def load_model(path: Path, device: torch.device, *, allow_synthetic=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if any(checkpoint.get(k) != v for k, v in METADATA.items()):
        raise ValueError("Incompatible checkpoint architecture, classes or preprocessing")
    if not allow_synthetic and checkpoint.get("weights") != WEIGHTS.name:
        raise ValueError("Expected a pretrained baseline checkpoint")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


class Predictor:
    def __init__(self, path: Path, *, synthetic=False):
        self.device = torch.device("cpu") if synthetic else select_device()
        self.model = load_model(path, self.device, allow_synthetic=synthetic)

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> tuple[str, float]:
        batch = preprocess(image).unsqueeze(0).to(self.device)
        confidence, index = self.model(batch).softmax(dim=1)[0].max(dim=0)
        return CLASSES[index.item()][0], confidence.item()
