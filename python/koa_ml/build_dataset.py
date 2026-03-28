"""
Build koa_features_py.csv from folder layout matching read_allfiles.m.

Run order (from repo):
  1. cd python && python -m koa_ml.build_dataset
  2. python -m koa_ml.train_model
  3. uvicorn koa_ml.serve:app --reload --host 127.0.0.1 --port 8000

Expects: <root>/0, <root>/1, ... <root>/4 with .jpg, .jpeg, .png, .bmp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from koa_ml.haralick_features import haralick_from_gray

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(grade_dir: Path) -> list[Path]:
    if not grade_dir.is_dir():
        return []
    out: list[Path] = []
    for p in grade_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Haralick feature CSV from test/0..4 image folders")
    ap.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT / "test",
        help="Root folder containing subfolders 0,1,...,4 (default: <repo>/test)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "koa_features_py.csv",
        help="Output CSV path (default: <repo>/koa_features_py.csv)",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    rows: list[np.ndarray] = []
    counts: dict[int, int] = {}

    for grade in range(5):
        folder = root / str(grade)
        files = collect_images(folder)
        counts[grade] = 0
        print(f"Grade {grade} folder: {folder}")
        print(f"  Files found: {len(files)}")

        for fp in files:
            try:
                img = Image.open(fp)
                arr = np.array(img)
                feat = haralick_from_gray(arr).reshape(-1)
                row = np.concatenate([feat, np.array([float(grade)], dtype=np.float64)])
                rows.append(row)
                counts[grade] += 1
            except Exception as e:
                print(f"  WARNING skip {fp.name}: {e}")

    if not rows:
        raise SystemExit(
            f"No rows written. Add images under {root}/0 .. {root}/4 or pass --root to your dataset."
        )

    matrix = np.vstack(rows)
    np.savetxt(args.output, matrix, delimiter="\t", fmt="%.18e")
    print("\n====================================")
    print(f"Completed. Total rows: {matrix.shape[0]}")
    for g in range(5):
        print(f"  Grade {g}: {counts[g]}")
    print(f"Written: {args.output.resolve()}")
    print("====================================")


if __name__ == "__main__":
    main()
