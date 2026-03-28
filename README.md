# KOA Project

Knee OA (KOA) grading: Python pipeline that extracts Haralick features from knee images, trains a small PyTorch MLP, and serves a FastAPI web app for uploads.

## Prerequisites

- **Python 3.10+** (3.11 recommended)
- **Dataset layout** before you build features: under the repo root, a folder `test` with subfolders `0` … `4` (one per grade), each containing `.jpg`, `.jpeg`, `.png`, or `.bmp` images. You can use another root path; see [Build the feature dataset](#1-build-the-feature-dataset).

## One-time setup (virtual environment + dependencies)

Open a terminal at the **repository root** (`koa_project_repo`), then:

### Windows (PowerShell)

```powershell
cd python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (Command Prompt)

```cmd
cd python
python -m venv .venv
.venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Keep the virtual environment **activated** for all steps below.

## Run the full pipeline (every session)

All commands below assume your current directory is the **`python`** folder **and** the venv is active.

### 1. Build the feature dataset

Scans image folders, computes Haralick features, and writes a tab-separated CSV at the repo root.

```bash
python -m koa_ml.build_dataset
```

- **Default image root:** `<repo>/test` with subfolders `0`–`4`.
- **Default output:** `<repo>/koa_features_py.csv`.

Custom paths:

```bash
python -m koa_ml.build_dataset --root "C:\path\to\your\images_root" --output "C:\path\to\koa_features_py.csv"
```

If you see “No rows written”, add images under `test/0` … `test/4` (or fix `--root`).

### 2. Train the model

Trains the MLP and saves weights + scaler + labels under `python/artifacts/`.

```bash
python -m koa_ml.train_model
```

- Uses `koa_features_py.csv` when it exists at the repo root (preferred for the web app).
- Artifacts: `python/artifacts/model.pt`, `scaler.joblib`, `label_classes.json`.

Useful options:

```bash
python -m koa_ml.train_model --epochs 50 --val-split 0.2
python -m koa_ml.train_model --val-split 0 --epochs 100
```

(`--val-split 0` trains on all data; no validation early stopping.)

### 3. Run the API server

```bash
uvicorn koa_ml.serve:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

Stop the server with `Ctrl+C`.

## Quick reference (copy-paste)

After venv is created once, typical workflow:

```powershell
cd python
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m koa_ml.build_dataset
python -m koa_ml.train_model
uvicorn koa_ml.serve:app --reload --host 127.0.0.1 --port 8000
```

Only `pip install` is needed again if `requirements.txt` changed; skip `build_dataset` / `train_model` if the CSV and `artifacts/` are already up to date.

## Troubleshooting

| Issue | What to do |
|--------|------------|
| `Missing ... model.pt` | Run `python -m koa_ml.train_model` from `python/` with a valid feature CSV. |
| Web predictions feel wrong vs training | Train on **Python** features: run `build_dataset` first so `koa_features_py.csv` exists, then `train_model`. |
| `pip` permission errors | Always use a venv and activate it before installing. |
| Torch CUDA | Optional; training and inference use CPU if CUDA is not available. |

## Repository layout (relevant paths)

```
koa_project_repo/
  test/                  # default image folders 0..4
  koa_features_py.csv    # produced by build_dataset (repo root)
  python/
    requirements.txt
    .venv/               # local venv (not committed)
    artifacts/           # model.pt, scaler.joblib, label_classes.json after training
    koa_ml/
```
