# LL-Vision

LL-Vision suggests a category when someone lists an item for lending on LendLoop.
It takes a single JPEG or PNG and returns the most likely of seven categories,
its database ID, a confidence score and a flag indicating whether to show the suggestion.

The intended flow is **camera or gallery → Android or web app → Ktor → FastAPI → Ktor → listing form**.
The user can accept the suggestion, correct it or choose a category manually.
Ktor saves the confirmed item. This repository contains the Python classifier and vision service.

## Current status

**You can run the tests and open the API documentation now.** For real predictions,
you need a trained checkpoint and the seven category IDs from the target backend.
Neither is bundled with the code.

| Area | Available here | Remaining work |
|---|---|---|
| Data | Ordered class mapping, split loader and exact duplicate check | Complete collection, check usage rights, clean labels and prepare splits |
| Training | MobileNetV3 Small baseline, augmentation, validation and checkpoint selection | Train on prepared photos and share the best checkpoint and run log |
| Evaluation | Training and validation loss and accuracy | Fine-tune, select a model, evaluate on held-out photos and export compatible weights |
| Service | FastAPI upload, readiness check, inference, ID lookup and confidence filtering | Supply real IDs and verify predictions with trained weights |
| Application | HTTP contract and fallback behavior | Verify Ktor, Android and React integration, persistence and response time in the application repositories |

The last Windows CPU run passed **12 tests**. It covered a synthetic training
epoch, checkpoint reload, inference and API behavior with injected test predictions.
A local Uvicorn check also confirmed the expected 503 without configuration.
Real classification quality, end-to-end latency, Linux and CUDA remain unverified.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
The classifier and API share an isolated Python 3.12 project. Leave any root
or aggregator environment unchanged.

From the repository root, use the same commands in Windows PowerShell or Linux Bash.
Stay in `vision/` for the remaining commands.

```sh
cd vision
uv python install 3.12
uv sync --locked
uv run --locked --offline python -m pytest -q
```

To see the training loop in action without a dataset, run the smoke test separately.

```sh
uv run --locked --offline python -m pytest -q -s tests/test_model.py::test_synthetic_cpu_smoke
```

The lock uses CPU PyTorch 2.10.0 and Torchvision 0.25.0. Tests create temporary
images, use random weights and inject fake predictions for HTTP success cases.
The smoke test runs one CPU epoch, reloads the checkpoint and predicts one image.
Its numbers say nothing about real classifier quality. The service rejects these
checkpoints.

To explore the service before training, start it with the command below and open
[Swagger UI](http://127.0.0.1:8000/docs). Stop it with Ctrl+C.
A 503 from [health](http://127.0.0.1:8000/health) is expected until both
[required files](#configure-and-run-the-api) are valid. The service never substitutes a test prediction.

```sh
uv run --locked python -m uvicorn llvision.api:app --host 127.0.0.1 --port 8000
```

## Where to make changes

| File | Responsibility |
|---|---|
| [pyproject.toml](vision/pyproject.toml) and [uv.lock](vision/uv.lock) | Dependencies and locked CPU environment |
| [data.py](vision/llvision/data.py) | Class order, ID validation, transforms and prepared image loading |
| [model.py](vision/llvision/model.py) | Network construction, device selection, checkpoint validation and prediction |
| [train.py](vision/llvision/train.py) | CLI, training and validation loops, best checkpoint |
| [api.py](vision/llvision/api.py) | Configuration, startup, upload checks and HTTP responses |
| [Model tests](vision/tests/test_model.py) and [API tests](vision/tests/test_api.py) | Offline regression tests |

## Prepare the dataset

Data is ignored by Git, so another checkout may have different files or none at all.
The public image aggregator was absent from this checkout. Obtain its output
and source records separately. Training never downloads or splits raw data.

### Create the dataset splits

```sh
uv run --locked python -m llvision.data split --source ../Data/Cleaned --output ../Data/Prepared --train-ratio 0.60 --validation-ratio 0.20 --test-ratio 0.20 --expected-per-class 180 --seed 42
```

Splits the cleaned images into training (60%), validation (20%) and test (20%) sets. It uses the item names in the filenames to distribute different item types across the splits and creates a split_manifest.csv documenting the result.

### Collection targets

| Split | Public images | Original photos | Total | Per category |
|---|---:|---:|---:|---:|
| Training | 1,050 | 210 | 1,260 | 180 |
| Validation | 210 | 210 | 420 | 60 |
| Independent test | 0 | 420 | 420 | 60 |
| **Total** | **1,260** | **840** | **2,100** | **300** |

Aim for 180 public images and 120 original photos per category. Coordinate
collection in pairs of categories (tools and computing, photography and sports,
outdoor and educational), with Games & Entertainment shared by everyone.
Record actual counts after cleaning and explain deviations from these targets.

1. For public images, record source, license and attribution requirements.
   Open Images, Kaggle and Roboflow Universe are candidate sources in the plan.
2. Photograph items from different angles and under varied lighting and backgrounds.
   Track physical object IDs so related views stay together.
3. Review labels, remove unsuitable files and group duplicates, edits and near
   duplicates before splitting. Keep each physical item in one split only.
4. Reserve the original-photo test set for independent evaluation. Keep it
   separate from development and model selection. Version the split manifest.

### Folder layout and class order

Pass the parent of `train/` and `validation/` to `--data`. The training command
below assumes this layout relative to `vision/`.

```text
../Data/Prepared/
├── train/
│   ├── tools_diy/
│   ├── computing_electronics/
│   ├── photography_media/
│   ├── sports_fitness/
│   ├── outdoor_travel/
│   ├── educational/
│   └── games_entertainment/
└── validation/
    └── (same seven folders)
```

Each split must contain exactly these seven folders with at least one JPEG or PNG
per class, e.g. `../Data/Prepared/train/tools_diy/drill.jpg`. Subfolders within
a class are allowed. The order in `llvision/data.py` defines the logits.

| Index | Folder and ID lookup key | Category |
|---|---|---|
| 0 | tools_diy | Tools & DIY Equipment |
| 1 | computing_electronics | Computing & Electronics |
| 2 | photography_media | Photography & Media Equipment |
| 3 | sports_fitness | Sports & Fitness Equipment |
| 4 | outdoor_travel | Outdoor & Travel Equipment |
| 5 | educational | Educational & Learning Materials |
| 6 | games_entertainment | Games & Entertainment |

Confirm the three proposed keys at indices 1–3 before preparing the missing
classes. Keep this order consistent across training, checkpoints and inference.
Indices select model outputs. The database supplies IDs separately.

The loader rejects missing, extra or empty class folders and byte-identical
files shared between training and validation. It reports corrupt images by path.
Visual similarity and physical object overlap still require review during preparation.

## Train the baseline

PowerShell and Linux Bash, after preparing the two splits

```sh
uv run --locked python -m llvision.train --data ../Data/Prepared --epochs 5 --batch-size 16 --lr 0.001 --seed 42 --checkpoint artifacts/baseline.pt
```

The first real run may fetch Torchvision MobileNetV3 Small IMAGENET1K_V1
weights. Choose a fresh checkpoint path for each run, as an improving epoch
overwrites the selected file. Python and PyTorch are seeded. Device differences
can affect reproducibility.

### How training works

Images are EXIF-oriented and converted to RGB. Validation and inference use
the weights' bilinear resize to a 256-pixel short edge, 224×224 center crop,
scaling to [0,1] and ImageNet normalization (mean 0.485/0.456/0.406, standard
deviation 0.229/0.224/0.225). Training instead takes a random resized crop
(80–100% target area), rotates up to 8 degrees and varies brightness and
contrast by up to 15% before the same scaling and normalization.

The classifier trains with Adam and cross-entropy over seven logits.
The feature extractor stays frozen in evaluation mode, including BatchNorm.
Each epoch reports sample-averaged loss and accuracy for both splits.
The first epoch achieving the highest validation accuracy wins.

### Fine-tune the baseline

```sh
uv run --locked python -m llvision.train --data ../Data/Prepared --fine-tune-from artifacts/baseline.pt --epochs 5 --batch-size 16 --classifier-lr 0.0001 --backbone-lr 0.00001 --unfreeze-last 2 --seed 42 --checkpoint artifacts/finetuned.pt
```

### Evaluate the baseline on validation data

```sh
uv run --locked python -m llvision.evaluate --data ../Data/Prepared --split validation --checkpoints artifacts/baseline.pt --output-dir artifacts/baseline_validation
```

Evaluates a saved checkpoint using top-1 accuracy, Macro-F1, per-category precision/recall/F1 and a confusion matrix. Creates an HTML report, JSON metrics file and CSV with individual predictions.

```sh
uv run --locked python -m llvision.evaluate --data ../Data/Prepared --split test --checkpoints artifacts/selected_model.pt --output-dir artifacts/final_test
```

Evaluates the selected model on the independent test split and generates the same metrics and reports.

```sh
uv run --locked python -m llvision.evaluate --data ../Data/Prepared --split validation --checkpoints artifacts/baseline.pt artifacts/finetuned.pt --output-dir artifacts/validation_comparison
```

Evaluates multiple saved checkpoints on the same validation images, making it easier to compare the initial and fine-tuned models.

### Share and reload a checkpoint

Share the trusted `.pt` privately with the team alongside the code revision,
data version, command and epoch log. Keep images and weights out of Git.
The version 1 dictionary contains `architecture`, ordered `classes` (key, name),
`preprocessing`, source `weights`, `state_dict`, `epoch`, `val_loss`, `val_accuracy`,
`seed`, `batch_size` and `lr`. It omits optimizer state.

Run the following from a Python session started with `uv run --locked python`
inside `vision/`. Use an existing validation photo in place of `item.jpg`.
Local inference returns a folder key and score without requiring database IDs.

```python
from pathlib import Path
from PIL import Image
from llvision.model import Predictor, load_model, select_device

path = Path("artifacts/baseline.pt")
predict = Predictor(path)  # construct once
with Image.open("item.jpg") as image:
    key, confidence = predict(image)
print(key, confidence)

# Load the network directly for further training.
model = load_model(path, select_device())
```

## Configure and run the API

Place a trusted checkpoint at `vision/artifacts/baseline.pt` or set
`LL_CHECKPOINT`. The [ID template](vision/category_ids.example.json) contains
placeholders for all seven keys.

Create the local mapping once. In PowerShell use

```powershell
if (!(Test-Path category_ids.json)) { Copy-Item category_ids.example.json category_ids.json }
```

In Linux Bash use

```bash
cp -n category_ids.example.json category_ids.json
```

Replace every null with the matching real ID from the target LendLoop database.
Use distinct integers or nonblank strings, preserving the backend type.
Never derive IDs from indices. Restart after changing IDs or weights.

PowerShell and Linux Bash

```sh
uv run --locked python -m uvicorn llvision.api:app --host 127.0.0.1 --port 8000
```

| Environment variable | Default | Meaning |
|---|---|---|
| LL_CHECKPOINT | artifacts/baseline.pt | Trusted baseline file |
| LL_CATEGORY_IDS | category_ids.json | Seven real IDs |
| LL_THRESHOLD | 0.5 | Inclusive suggestion threshold in [0,1] |
| LL_MAX_BYTES | 10485760 | Maximum image file size (10 MiB) |
| LL_MAX_PIXELS | 20000000 | Maximum width × height |

Paths are relative to the working directory. Set overrides before starting,
e.g. `$env:LL_CHECKPOINT = "artifacts/run2.pt"` in PowerShell or
`export LL_CHECKPOINT=artifacts/run2.pt` in Bash.

## HTTP contract

- `GET /health` returns 200 with `{"status":"ok"}` when ready. Model and mapping
  initialize once per worker. Missing or incompatible files produce 503 with
  a JSON `detail` on health and valid prediction requests.
- `POST /predict` takes multipart/form-data with file field `image`. Send
  JPEG or PNG. The service checks the actual bytes regardless of filename
  or MIME type. Inspect the interactive endpoint at `http://127.0.0.1:8000/docs`.
- A 200 JSON object contains `category` (display name), `category_id` (configured
  integer or string), `confidence` (top-1 softmax score from 0 to 1) and
  `suggest` (boolean, true when confidence ≥ threshold). Softmax scores are
  uncalibrated. When false, hide the suggestion even though the fields are present.
- Errors include 400 empty or corrupt content, 413 byte or pixel limit,
  415 recognized unsupported format, 422 missing file field, 500 inference
  failure and 503 unavailable or busy. File limits apply after multipart
  parsing. An upstream request limit can also bound transport and spooling.
- One synchronous worker-thread prediction runs at a time per process.
  Concurrent predictions receive 503 while busy. Use one Uvicorn worker for
  one model instance. The five-second end-to-end target includes upload and
  response. Ktor should enforce the remaining time budget and immediately
  offer manual category selection on timeout, error or low confidence.
  A client timeout cannot guarantee cancellation of running inference.
  Ktor alone persists the user's confirmed category.

Try a local file from PowerShell with `curl.exe -F "image=@item.jpg" http://127.0.0.1:8000/predict`
or from Bash with `curl -F "image=@item.jpg" http://127.0.0.1:8000/predict`.

## Continue development

1. **Establish the baseline.** Agree on folder keys and database IDs, prepare
   the two development splits and run the training command. Keep the epoch log
   for learning curves. Check that the best checkpoint reloads and that a real
   validation image produces the same category locally and through the API.
2. **Fine-tune and compare.** Load the baseline, unfreeze selected layers of
   `model.features` and include them in a new optimizer. Set layer modes explicitly.
   The current baseline loop forces the feature extractor into evaluation mode
   and optimizes only the classifier. Keep that baseline reproducible.
3. **Select on validation data.** Add macro-F1 alongside accuracy. The plan
   suggests trying ResNet18 if validation macro-F1 falls below roughly 0.75,
   or EfficientNet-B0 if lighting and background changes cause frequent errors.
   These are conditional experiments. A different architecture also requires
   matching model construction, preprocessing, checkpoint checks and tests.
4. **Evaluate and package.** Freeze the model choice before using the independent
   test set. Report top-1 accuracy, macro-F1 and a seven-class confusion matrix.
   Include actual sample counts and interpret per-class results cautiously.
   Save the selected artifact separately and verify it loads through the service.
   The current loader checks the architecture, ordered classes, preprocessing
   and source weights. A bare state dictionary will fail those checks.
5. **Verify the application flow.** Test both clients with accepted and corrected
   suggestions, low confidence, service outages and timeouts. Verify the saved
   category matches the user's choice. Measure upload-to-response time against
   the five-second target. If enough usage data is available, report the share
   of displayed suggestions accepted without correction.

Run the offline suite after changes. Keep datasets, local ID mappings, weights
and large outputs outside Git. Share the dataset manifest, training logs,
evaluation results and artifact location alongside the code revision.

## Optional CUDA setup

For optional NVIDIA CUDA use a separate environment. With a compatible driver,
these commands select CUDA 12.8 wheels on supported x86-64 machines. This is a
large optional installation. Use the resulting Python directly for all commands
in place of `uv run --locked python`. The classifier selects CUDA when available
and falls back to CPU.

PowerShell

```powershell
uv venv --python 3.12 .venv-cuda
uv pip install --python .venv-cuda/Scripts/python.exe --torch-backend cu128 --no-sources -r pyproject.toml
.venv-cuda/Scripts/python.exe -c "import torch, torchvision; print(torch.cuda.is_available())"
```

Linux Bash

```bash
uv venv --python 3.12 .venv-cuda
uv pip install --python .venv-cuda/bin/python --torch-backend cu128 --no-sources -r pyproject.toml
.venv-cuda/bin/python -c "import torch, torchvision; print(torch.cuda.is_available())"
```
