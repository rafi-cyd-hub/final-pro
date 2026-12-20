"""
Shared HOG descriptor utilities with OpenCV 4.x native support and
pure-NumPy fallback for OpenCV 5.x environments lacking cv2.HOGDescriptor.
"""

from typing import Any, Optional
import cv2
import numpy as np

_CACHED_CV2_HOG: Any = None
_CHECKED_CV2_HOG = False


def create_hog_descriptor() -> Any:
    """Create standard 64x64 OpenCV HOGDescriptor when available, else None."""
    if hasattr(cv2, "HOGDescriptor"):
        return cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    return None


def _get_default_hog() -> Any:
    global _CACHED_CV2_HOG, _CHECKED_CV2_HOG
    if not _CHECKED_CV2_HOG:
        _CACHED_CV2_HOG = create_hog_descriptor()
        _CHECKED_CV2_HOG = True
    return _CACHED_CV2_HOG


def _numpy_hog_64x64(gray_64x64: np.ndarray) -> np.ndarray:
    """Compute a 1764-d L2-normalized HOG descriptor in pure NumPy."""
    img = gray_64x64.astype(np.float32)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]

    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    bins = 9
    bin_width = 180.0 / bins
    bin_pos = ang / bin_width
    b0 = np.floor(bin_pos).astype(np.int32) % bins
    b1 = (b0 + 1) % bins
    w1 = bin_pos - np.floor(bin_pos)
    w0 = 1.0 - w1

    # 8x8 cells of 8x8 pixels -> (8, 8, 9)
    cells = np.zeros((8, 8, bins), dtype=np.float32)
    for cy in range(8):
        y0, y1 = cy * 8, (cy + 1) * 8
        for cx in range(8):
            x0, x1 = cx * 8, (cx + 1) * 8
            m_cell = mag[y0:y1, x0:x1].ravel()
            b0_c = b0[y0:y1, x0:x1].ravel()
            b1_c = b1[y0:y1, x0:x1].ravel()
            w0_c = w0[y0:y1, x0:x1].ravel()
            w1_c = w1[y0:y1, x0:x1].ravel()
            np.add.at(cells[cy, cx], b0_c, m_cell * w0_c)
            np.add.at(cells[cy, cx], b1_c, m_cell * w1_c)

    # 7x7 blocks of 2x2 cells -> 7 * 7 * 36 = 1764 features
    blocks = []
    eps = 1e-5
    for by in range(7):
        for bx in range(7):
            blk = cells[by:by + 2, bx:bx + 2, :].ravel()
            norm = np.sqrt(np.sum(blk * blk) + eps * eps)
            blk = np.clip(blk / norm, 0.0, 0.2)
            norm2 = np.sqrt(np.sum(blk * blk) + eps * eps)
            blocks.append(blk / norm2)

    return np.concatenate(blocks).astype(np.float32)


def compute_normalized_hog(
    gray_64x64: np.ndarray,
    hog: Any = None,
    min_norm: float = 1e-6,
) -> Optional[np.ndarray]:
    """Compute an L2-normalized 1764-d float32 HOG vector for a 64x64 grayscale face."""
    if gray_64x64 is None or gray_64x64.shape[:2] != (64, 64):
        return None

    descriptor_obj = hog if hog is not None else _get_default_hog()
    if descriptor_obj is not None:
        desc = descriptor_obj.compute(gray_64x64).flatten().astype(np.float32)
    else:
        desc = _numpy_hog_64x64(gray_64x64)

    norm = float(np.linalg.norm(desc))
    if norm > min_norm:
        return (desc / norm).astype(np.float32)
    return None
