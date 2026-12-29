import pytest
import torch
from PIL import Image

from llvision.data import CLASSES, prepared_splits, preprocess
from llvision.model import Predictor, build_model
from llvision.train import run_epoch, train


@pytest.fixture
def prepared(tmp_path):
    for split, blue in [("train", 30), ("validation", 60)]:
        for index, (key, _) in enumerate(CLASSES):
            folder = tmp_path / split / key
            folder.mkdir(parents=True)
            Image.new("RGB", (96, 80), (index * 30, 20, blue)).save(folder / "sample.png")
    return tmp_path


def test_preprocess():
    image = Image.new("L", (320, 280), 255)
    x = preprocess(image)
    assert x.shape == preprocess(image, training=True).shape == (3, 224, 224)
    assert torch.equal(x, preprocess(image))
    assert x[0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229)


def test_duplicate_and_corrupt(prepared):
    path = prepared / "validation/tools_diy/sample.png"
    path.write_bytes((prepared / "train/tools_diy/sample.png").read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        prepared_splits(prepared)
    path.write_bytes(b"bad")
    _, validation = prepared_splits(prepared)
    with pytest.raises(ValueError, match="sample.png"):
        validation[0]


def test_frozen_features():
    model = build_model(pretrained=False)
    images = torch.randn(2, 3, 224, 224)
    assert model(images).shape == (2, 7)
    assert not any(p.requires_grad for p in model.features.parameters())
    before = {k: v.clone() for k, v in model.features.state_dict().items()}
    optimizer = torch.optim.Adam(model.classifier.parameters())
    run_epoch(model, [(images, torch.tensor([1, 2]))], "cpu", optimizer)
    assert model.classifier.training
    assert all(torch.equal(before[k], v) for k, v in model.features.state_dict().items())


def test_synthetic_cpu_smoke(prepared):
    path = prepared / "synthetic.pt"
    train(prepared, path, epochs=1, batch_size=4, synthetic=True)
    with pytest.raises(ValueError, match="pretrained"):
        Predictor(path)
    predict = Predictor(path, synthetic=True)
    assert not predict.model.training
    key, confidence = predict(Image.new("RGB", (240, 240)))
    assert key in dict(CLASSES) and 0 <= confidence <= 1
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["classes"].reverse()
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Incompatible"):
        Predictor(path, synthetic=True)
