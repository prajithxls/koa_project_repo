"""
Haralick-style GLCM features aligned with haralick.m:
offsets (row,col): (0,1), (-1,1), (-1,0), (-1,-1); NumLevels=8; Symmetric;
normalize GLCM, round(glcm_norm * 255), then contrast/correlation/energy/homogeneity.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


# MATLAB graycomatrix default offsets as [row_offset, col_offset] rows
OFFSETS = np.array(
    [
        [0, 1],
        [-1, 1],
        [-1, 0],
        [-1, -1],
    ],
    dtype=np.int32,
)

NUM_LEVELS = 8


def _to_gray_2d(arr: np.ndarray) -> np.ndarray:
    """Convert image array to 2D grayscale uint8 (MATLAB im2gray-style for uint8)."""
    if arr.ndim == 2:
        g = arr
    elif arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[..., :3]
        if arr.shape[2] >= 3:
            r = arr[..., 0].astype(np.float64)
            gch = arr[..., 1].astype(np.float64)
            b = arr[..., 2].astype(np.float64)
            g = (0.2989 * r + 0.5870 * gch + 0.1140 * b).astype(np.uint8)
        else:
            g = arr[..., 0]
    else:
        raise ValueError("Image must be 2D or 3D array")
    if g.dtype != np.uint8:
        g = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(g)


def _quantize_numlevels(gray: np.ndarray, num_levels: int = NUM_LEVELS) -> np.ndarray:
    """
    Bin intensities into num_levels levels (0 .. num_levels-1), matching MATLAB
    graycomatrix scaling for integer images with NumLevels specified.
    """
    g = gray.astype(np.float64)
    gmin = float(g.min())
    gmax = float(g.max())
    if gmax == gmin:
        return np.zeros(g.shape, dtype=np.int32)
    scaled = (g - gmin) / (gmax - gmin) * (num_levels - 1)
    q = np.round(scaled).astype(np.int32)
    return np.clip(q, 0, num_levels - 1)


def _glcm_for_offset(
    quantized: np.ndarray,
    dr: int,
    dc: int,
    num_levels: int = NUM_LEVELS,
    symmetric: bool = True,
) -> np.ndarray:
    """Build num_levels x num_levels GLCM for one offset; symmetric => G + G.T."""
    h, w = quantized.shape
    glcm = np.zeros((num_levels, num_levels), dtype=np.float64)
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    for r in range(r0, r1):
        for c in range(c0, c1):
            i = int(quantized[r, c])
            j = int(quantized[r + dr, c + dc])
            glcm[i, j] += 1.0
    if symmetric:
        glcm = glcm + glcm.T
    return glcm


def _graycoprops_matlab_like(glcm_rescaled: np.ndarray) -> tuple[float, float, float, float]:
    """
    Same statistics as MATLAB graycoprops after normalizing the rescaled matrix to sum 1.
    Uses 1-based spatial indices for correlation (MATLAB convention).
    """
    p = glcm_rescaled.astype(np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0, 0.0, 0.0, 0.0
    p = p / s
    n = p.shape[0]
    i = np.arange(1, n + 1, dtype=np.float64)
    j = np.arange(1, n + 1, dtype=np.float64)
    ii, jj = np.meshgrid(i, j, indexing="ij")

    contrast = float(np.sum(((ii - jj) ** 2) * p))
    energy = float(np.sum(p * p))
    homogeneity = float(np.sum(p / (1.0 + np.abs(ii - jj))))

    p_i = p.sum(axis=1)
    p_j = p.sum(axis=0)
    mu_i = float(np.dot(i, p_i))
    mu_j = float(np.dot(j, p_j))
    var_i = float(np.dot((i - mu_i) ** 2, p_i))
    var_j = float(np.dot((j - mu_j) ** 2, p_j))
    sigma_i = np.sqrt(var_i) if var_i > 0 else 0.0
    sigma_j = np.sqrt(var_j) if var_j > 0 else 0.0
    if sigma_i > 0 and sigma_j > 0:
        correlation = float(np.sum((ii - mu_i) * (jj - mu_j) * p) / (sigma_i * sigma_j))
    else:
        correlation = 0.0

    return contrast, correlation, energy, homogeneity


def haralick_from_gray(gray: np.ndarray) -> np.ndarray:
    """
    Compute 1x16 feature vector: [4 contrasts, 4 correlations, 4 energies, 4 homogeneities]
    for offsets in the same order as haralick.m.
    """
    g2 = _to_gray_2d(gray)
    q = _quantize_numlevels(g2, NUM_LEVELS)

    contrasts = []
    correlations = []
    energies = []
    homogeneities = []

    for k in range(OFFSETS.shape[0]):
        dr, dc = int(OFFSETS[k, 0]), int(OFFSETS[k, 1])
        glcm = _glcm_for_offset(q, dr, dc, NUM_LEVELS, symmetric=True)
        total = glcm.sum()
        if total <= 0:
            glcm_norm = glcm
        else:
            glcm_norm = glcm / total
        glcm_rescaled = np.round(glcm_norm * 255.0)
        c, r, e, h = _graycoprops_matlab_like(glcm_rescaled)
        contrasts.append(c)
        correlations.append(r)
        energies.append(e)
        homogeneities.append(h)

    feat = np.array(contrasts + correlations + energies + homogeneities, dtype=np.float64)
    return feat.reshape(1, -1)


def haralick_from_path(path: str) -> np.ndarray:
    """Load image from path and return (1, 16) features."""
    img = Image.open(path)
    arr = np.array(img)
    return haralick_from_gray(arr)


def haralick_from_bytes(data: bytes) -> np.ndarray:
    """Decode image bytes (e.g. uploaded file) and return (1, 16) features."""
    from io import BytesIO

    img = Image.open(BytesIO(data))
    arr = np.array(img)
    return haralick_from_gray(arr)
