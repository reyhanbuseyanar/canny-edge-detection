"""
Canny Edge Detection Algorithm (From Scratch) — Grayscale & Color (RGB)
=======================================================================

Complete, from-scratch NumPy implementation of the Canny edge detector
supporting both grayscale (2D) and color RGB (3D) images:

1. Gaussian Smoothing
   - Analytic 2D Gaussian kernel + 2D convolution with reflect padding.
   - Applied directly to grayscale images and independently per channel for RGB.

2. Gradient Calculation (Sobel Operators)
   - Horizontal (Gx) and vertical (Gy) Sobel derivatives.
   - For RGB images, gradients are computed on each individual R, G, B channel
     and combined without sign cancellation via:
       * 'di_zenzo'    : Di Zenzo (1986) color structure tensor (default)
       * 'max_channel' : Dominant-channel magnitude and direction
       * 'l2_norm'     : Euclidean norm across channels + dominant direction

3. Non-Maximum Suppression (NMS)
   - Gradient directions quantized to the nearest 45 deg (0, 45, 90, 135 deg).
   - Image-coordinate consistent neighbor comparisons (+x right, +y down).
   - Retains local maxima along the gradient direction and suppresses others.

4. Bonus: Complete Canny Edge Detector
   A. Double Thresholding: classifies pixels into Strong (255), Weak (75),
      and Non-Edge (0) using high and low thresholds.
   B. Edge Tracking by Hysteresis: exact 8-connected BFS flood-fill retaining
      weak edges connected (directly or transitively) to strong edges and
      removing unconnected weak edges.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

ColorGradientMethod = Literal["di_zenzo", "max_channel", "l2_norm"]

STRONG_EDGE = np.uint8(255)
WEAK_EDGE = np.uint8(75)
NON_EDGE = np.uint8(0)

# Standard Sobel correlation masks in image coordinates (+x right, +y down):
#   Gx > 0 when intensity increases left -> right
#   Gy > 0 when intensity increases top  -> bottom
SOBEL_X_CORR = np.array(
    [
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

SOBEL_Y_CORR = np.array(
    [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class CannyResult:
    """Stores all intermediate and final outputs of the Canny pipeline."""

    mode: Literal["grayscale", "rgb"]
    color_method: Optional[ColorGradientMethod]
    original: np.ndarray
    smoothed: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    magnitude: np.ndarray
    direction: np.ndarray  # radians, in [-pi, pi] or [0, pi)
    quantized_angle: np.ndarray  # uint8 values in {0, 45, 90, 135}
    nms: np.ndarray
    thresholded: np.ndarray  # uint8 values in {0, 75, 255}
    edges: np.ndarray  # uint8 binary edge map in {0, 255}
    low_threshold: float
    high_threshold: float
    channel_gradients: Optional[Dict[str, Dict[str, np.ndarray]]] = None


# ---------------------------------------------------------------------------
# Low-level image utilities (from scratch)
# ---------------------------------------------------------------------------


def load_image(path: str | Path, mode: Literal["grayscale", "rgb"] = "rgb") -> np.ndarray:
    """Load an image from disk as a float64 NumPy array in [0, 255]."""
    img = Image.open(path)
    if mode == "grayscale":
        return np.asarray(img.convert("L"), dtype=np.float64)
    if mode == "rgb":
        return np.asarray(img.convert("RGB"), dtype=np.float64)
    raise ValueError(f"Unsupported mode: {mode!r}. Expected 'grayscale' or 'rgb'.")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to grayscale using ITU-R BT.601 luminance weights."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    raise ValueError(f"Expected 2D or 3D (H, W, 3+) image, got shape {arr.shape}.")


def convolve2d(
    channel: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """
    Perform exact 2D discrete convolution on a single-channel 2D array.

    True mathematical convolution flips the kernel by 180 degrees before sliding
    across the padded image. Reflect padding is used by default to avoid
    spurious border edges caused by zero-padding.
    """
    if channel.ndim != 2:
        raise ValueError(f"convolve2d expects a 2D array, got shape {channel.shape}.")
    if kernel.ndim != 2:
        raise ValueError(f"kernel must be 2D, got shape {kernel.shape}.")

    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError(f"Kernel dimensions must be odd, got {kernel.shape}.")

    ph, pw = kh // 2, kw // 2
    padded = np.pad(channel.astype(np.float64), ((ph, ph), (pw, pw)), mode=pad_mode)

    # Flip kernel 180 degrees for true convolution
    flipped_kernel = kernel[::-1, ::-1]

    # Vectorized sliding window inner product (exact discrete 2D convolution)
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, flipped_kernel, optimize=True)


def correlate2d(
    channel: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """2D cross-correlation (equivalent to convolve2d with a 180-deg flipped kernel)."""
    return convolve2d(channel, kernel[::-1, ::-1], pad_mode=pad_mode)


# ---------------------------------------------------------------------------
# Step 1: Gaussian Smoothing
# ---------------------------------------------------------------------------


def gaussian_kernel(kernel_size: int = 5, sigma: float = 1.4) -> np.ndarray:
    """
    Generate a normalized 2D Gaussian kernel of shape (kernel_size, kernel_size).

    G(x, y) = (1 / (2 * pi * sigma^2)) * exp(-(x^2 + y^2) / (2 * sigma^2))
    """
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    radius = kernel_size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel


def gaussian_smoothing(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.4,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """
    Step 1: Apply 2D Gaussian smoothing to a grayscale (H, W) or RGB (H, W, 3) image.

    Reduces high-frequency noise and suppresses small intensity fluctuations
    before gradient estimation.
    """
    arr = np.asarray(image, dtype=np.float64)
    kernel = gaussian_kernel(kernel_size=kernel_size, sigma=sigma)

    if arr.ndim == 2:
        return convolve2d(arr, kernel, pad_mode=pad_mode)
    if arr.ndim == 3 and arr.shape[2] == 3:
        smoothed = np.empty_like(arr, dtype=np.float64)
        for ch in range(3):
            smoothed[:, :, ch] = convolve2d(arr[:, :, ch], kernel, pad_mode=pad_mode)
        return smoothed
    raise ValueError(f"Expected shape (H, W) or (H, W, 3), got {arr.shape}.")


# ---------------------------------------------------------------------------
# Step 2: Gradient Calculation (Sobel Operators)
# ---------------------------------------------------------------------------


def sobel_gradients_channel(
    channel: np.ndarray,
    pad_mode: str = "reflect",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Sobel horizontal/vertical gradients, magnitude, and direction for a 2D channel.

    Uses image coordinates (+x right, +y down):
      - Gx > 0 when intensity increases toward the right.
      - Gy > 0 when intensity increases downward.
      - magnitude = sqrt(Gx^2 + Gy^2)
      - direction = atan2(Gy, Gx) in radians [-pi, pi]
    """
    gx = correlate2d(channel, SOBEL_X_CORR, pad_mode=pad_mode)
    gy = correlate2d(channel, SOBEL_Y_CORR, pad_mode=pad_mode)
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx)
    return gx, gy, magnitude, direction


def sobel_gradients(
    smoothed: np.ndarray,
    color_method: ColorGradientMethod = "di_zenzo",
    pad_mode: str = "reflect",
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[Dict[str, Dict[str, np.ndarray]]],
]:
    """
    Step 2: Calculate image gradients using Sobel operators for grayscale or RGB images.

    For grayscale (H, W):
        Computes Gx, Gy, magnitude, and direction directly.

    For RGB (H, W, 3):
        Computes Sobel gradients (Gx, Gy, magnitude, direction) on each individual
        R, G, and B channel, then combines them according to `color_method`:

        - 'di_zenzo' (default):
            Di Zenzo (1986) color structure tensor (first fundamental form):
                g_xx = sum_c Gx_c^2
                g_yy = sum_c Gy_c^2
                g_xy = sum_c Gx_c * Gy_c
                lambda_max = 0.5 * ((g_xx + g_yy) + sqrt((g_xx - g_yy)^2 + 4 * g_xy^2))
                magnitude = sqrt(lambda_max)
                direction = 0.5 * atan2(2 * g_xy, g_xx - g_yy)
            Captures chromatic edges without opposite-sign channel cancellation
            and produces smooth orientation fields.

        - 'max_channel':
            At each pixel, selects the RGB channel with the largest gradient
            magnitude and uses that channel's (Gx, Gy, magnitude, direction).

        - 'l2_norm':
            Combined magnitude = sqrt(M_R^2 + M_G^2 + M_B^2), with direction
            taken from the dominant (largest-magnitude) channel at each pixel.

    Returns:
        (gx, gy, magnitude, direction, channel_gradients)
        For grayscale images, `channel_gradients` is None.
    """
    arr = np.asarray(smoothed, dtype=np.float64)

    if arr.ndim == 2:
        gx, gy, mag, direction = sobel_gradients_channel(arr, pad_mode=pad_mode)
        return gx, gy, mag, direction, None

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected shape (H, W) or (H, W, 3), got {arr.shape}.")

    # Compute individual Sobel gradients on R, G, B channels
    channel_names = ("R", "G", "B")
    channel_gradients: Dict[str, Dict[str, np.ndarray]] = {}
    gx_list, gy_list, mag_list, dir_list = [], [], [], []

    for idx, name in enumerate(channel_names):
        c_gx, c_gy, c_mag, c_dir = sobel_gradients_channel(arr[:, :, idx], pad_mode=pad_mode)
        channel_gradients[name] = {
            "gx": c_gx,
            "gy": c_gy,
            "magnitude": c_mag,
            "direction": c_dir,
        }
        gx_list.append(c_gx)
        gy_list.append(c_gy)
        mag_list.append(c_mag)
        dir_list.append(c_dir)

    gx_stack = np.stack(gx_list, axis=0)  # (3, H, W)
    gy_stack = np.stack(gy_list, axis=0)  # (3, H, W)
    mag_stack = np.stack(mag_list, axis=0)  # (3, H, W)
    dir_stack = np.stack(dir_list, axis=0)  # (3, H, W)

    rows, cols = np.indices(arr.shape[:2])
    dominant_idx = np.argmax(mag_stack, axis=0)

    if color_method == "di_zenzo":
        g_xx = np.sum(gx_stack**2, axis=0)
        g_yy = np.sum(gy_stack**2, axis=0)
        g_xy = np.sum(gx_stack * gy_stack, axis=0)

        discriminant = np.hypot(g_xx - g_yy, 2.0 * g_xy)
        lambda_max = 0.5 * ((g_xx + g_yy) + discriminant)
        magnitude = np.sqrt(np.maximum(lambda_max, 0.0))
        direction = 0.5 * np.arctan2(2.0 * g_xy, g_xx - g_yy)

        # Effective directional components along principal eigenvector
        gx = magnitude * np.cos(direction)
        gy = magnitude * np.sin(direction)

    elif color_method == "max_channel":
        gx = gx_stack[dominant_idx, rows, cols]
        gy = gy_stack[dominant_idx, rows, cols]
        magnitude = mag_stack[dominant_idx, rows, cols]
        direction = dir_stack[dominant_idx, rows, cols]

    elif color_method == "l2_norm":
        magnitude = np.sqrt(np.sum(mag_stack**2, axis=0))
        direction = dir_stack[dominant_idx, rows, cols]
        gx = magnitude * np.cos(direction)
        gy = magnitude * np.sin(direction)

    else:
        raise ValueError(
            f"Unknown color_method: {color_method!r}. "
            "Choose from 'di_zenzo', 'max_channel', or 'l2_norm'."
        )

    return gx, gy, magnitude, direction, channel_gradients


# ---------------------------------------------------------------------------
# Step 3: Non-Maximum Suppression
# ---------------------------------------------------------------------------


def quantize_direction(direction_rad: np.ndarray) -> np.ndarray:
    """
    Quantize gradient directions (in radians) to the nearest 45 degrees:
    {0, 45, 90, 135} degrees.

    Directions are mapped modulo 180 degrees because opposite gradient vectors
    (theta and theta + 180 deg) define the exact same normal axis across an edge.
    """
    angle_deg = np.degrees(direction_rad) % 180.0
    quantized = np.zeros(angle_deg.shape, dtype=np.uint8)

    # 0 deg:   [0, 22.5) U [157.5, 180)
    # 45 deg:  [22.5, 67.5)
    # 90 deg:  [67.5, 112.5)
    # 135 deg: [112.5, 157.5)
    quantized[(angle_deg >= 22.5) & (angle_deg < 67.5)] = 45
    quantized[(angle_deg >= 67.5) & (angle_deg < 112.5)] = 90
    quantized[(angle_deg >= 112.5) & (angle_deg < 157.5)] = 135
    return quantized


def non_maximum_suppression(
    magnitude: np.ndarray,
    direction_rad: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Step 3: Non-Maximum Suppression (NMS).

    Thins gradient ridges to 1-pixel-wide edge candidates by comparing each
    interior pixel's magnitude with its two neighbors along the quantized
    gradient direction (in image coordinates where +x is right, +y is down):

      - 0 deg   (horizontal gradient): (r, c - 1) and (r, c + 1)
      - 45 deg  (NW-SE gradient):      (r - 1, c - 1) and (r + 1, c + 1)
      - 90 deg  (vertical gradient):   (r - 1, c) and (r + 1, c)
      - 135 deg (NE-SW gradient):      (r - 1, c + 1) and (r + 1, c - 1)

    Tie-breaking uses (center >= n1) & (center > n2) so symmetric 2-pixel step
    plateaus are cleanly thinned to 1 pixel and flat zero regions remain 0.

    Returns:
        (nms_magnitude, quantized_angle)
    """
    h, w = magnitude.shape
    quantized = quantize_direction(direction_rad)
    nms = np.zeros_like(magnitude, dtype=np.float64)

    if h < 3 or w < 3:
        return nms, quantized

    center = magnitude[1:-1, 1:-1]
    q_inner = quantized[1:-1, 1:-1]

    # Neighbor pairs for each quantized direction in image coordinates (+x right, +y down)
    n1_0, n2_0 = magnitude[1:-1, 0:-2], magnitude[1:-1, 2:]  # left, right
    n1_45, n2_45 = magnitude[0:-2, 0:-2], magnitude[2:, 2:]  # top-left, bottom-right
    n1_90, n2_90 = magnitude[0:-2, 1:-1], magnitude[2:, 1:-1]  # top, bottom
    n1_135, n2_135 = magnitude[0:-2, 2:], magnitude[2:, 0:-2]  # top-right, bottom-left

    keep = (
        ((q_inner == 0) & (center >= n1_0) & (center > n2_0))
        | ((q_inner == 45) & (center >= n1_45) & (center > n2_45))
        | ((q_inner == 90) & (center >= n1_90) & (center > n2_90))
        | ((q_inner == 135) & (center >= n1_135) & (center > n2_135))
    )

    nms[1:-1, 1:-1] = np.where(keep, center, 0.0)
    return nms, quantized


# ---------------------------------------------------------------------------
# Step 4A (Bonus): Double Thresholding
# ---------------------------------------------------------------------------


def double_threshold(
    nms: np.ndarray,
    low_threshold: Optional[float] = None,
    high_threshold: Optional[float] = None,
    low_ratio: float = 0.05,
    high_ratio: float = 0.15,
) -> Tuple[np.ndarray, float, float]:
    """
    Step 4A: Double Thresholding.

    Classifies each pixel in the NMS magnitude map as:
      - STRONG_EDGE (255): magnitude >= high_threshold (and > 0)
      - WEAK_EDGE   (75) : low_threshold <= magnitude < high_threshold (and > 0)
      - NON_EDGE    (0)  : magnitude < low_threshold

    If `high_threshold` or `low_threshold` is not explicitly given, it is
    computed adaptively as `high_ratio * max(nms)` and `low_ratio * max(nms)`.
    """
    max_val = float(np.max(nms)) if nms.size > 0 else 0.0

    if high_threshold is None and high_ratio < 0:
        raise ValueError(f"high_ratio must be non-negative, got {high_ratio}.")
    if low_threshold is None and low_ratio < 0:
        raise ValueError(f"low_ratio must be non-negative, got {low_ratio}.")
    if low_threshold is None and high_threshold is None and low_ratio > high_ratio:
        raise ValueError(f"low_ratio ({low_ratio}) must be <= high_ratio ({high_ratio}).")

    if high_threshold is None:
        high_threshold = max_val * high_ratio
    if low_threshold is None:
        low_threshold = max_val * low_ratio

    if low_threshold < 0 or high_threshold < 0:
        raise ValueError("Thresholds must be non-negative.")
    if low_threshold > high_threshold:
        raise ValueError(
            f"low_threshold ({low_threshold}) must be <= high_threshold ({high_threshold})."
        )

    result = np.full(nms.shape, NON_EDGE, dtype=np.uint8)
    if max_val <= 0.0:
        return result, float(low_threshold), float(high_threshold)

    strong_mask = (nms >= high_threshold) & (nms > 0.0)
    weak_mask = (nms >= low_threshold) & (nms < high_threshold) & (nms > 0.0)

    result[strong_mask] = STRONG_EDGE
    result[weak_mask] = WEAK_EDGE
    return result, float(low_threshold), float(high_threshold)


# ---------------------------------------------------------------------------
# Step 4B (Bonus): Edge Tracking by Hysteresis
# ---------------------------------------------------------------------------


def hysteresis(
    thresholded: np.ndarray,
    strong_val: int = int(STRONG_EDGE),
    weak_val: int = int(WEAK_EDGE),
) -> np.ndarray:
    """
    Step 4B: Edge Tracking by Hysteresis via 8-connected BFS flood-fill.

    Retains all strong edges and promotes every weak edge that is connected to
    a strong edge through any 8-connected chain of weak edge pixels. All
    unconnected weak edges are suppressed to 0.
    """
    h, w = thresholded.shape
    edges = np.zeros((h, w), dtype=np.uint8)

    strong_coords = np.argwhere(thresholded == strong_val)
    if strong_coords.size == 0:
        return edges

    # Mark initial strong pixels and seed BFS queue
    queue: deque[Tuple[int, int]] = deque()
    for r, c in strong_coords:
        ri, ci = int(r), int(c)
        edges[ri, ci] = STRONG_EDGE
        queue.append((ri, ci))

    # 8-connectivity neighborhood offsets
    neighbors_8 = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    while queue:
        r, c = queue.popleft()
        for dr, dc in neighbors_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                if thresholded[nr, nc] == weak_val and edges[nr, nc] == 0:
                    edges[nr, nc] = STRONG_EDGE
                    queue.append((nr, nc))

    return edges


# ---------------------------------------------------------------------------
# End-to-End Canny Edge Detector Pipeline
# ---------------------------------------------------------------------------


def canny_edge_detector(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.4,
    low_threshold: Optional[float] = None,
    high_threshold: Optional[float] = None,
    low_ratio: float = 0.05,
    high_ratio: float = 0.15,
    color_method: ColorGradientMethod = "di_zenzo",
    pad_mode: str = "reflect",
) -> CannyResult:
    """
    Run the complete Canny edge detection pipeline on a grayscale or RGB image.

    Args:
        image: 2D array (H, W) for grayscale or 3D array (H, W, 3) for RGB.
        kernel_size: Odd integer Gaussian kernel size (default 5).
        sigma: Gaussian standard deviation (default 1.4).
        low_threshold: Optional absolute low threshold for Step 4A.
        high_threshold: Optional absolute high threshold for Step 4A.
        low_ratio: Relative low threshold as a fraction of max(NMS) if low_threshold is None.
        high_ratio: Relative high threshold as a fraction of max(NMS) if high_threshold is None.
        color_method: Multi-channel gradient aggregation for RGB images:
                      'di_zenzo' (default), 'max_channel', or 'l2_norm'.
        pad_mode: Border padding mode for 2D convolution (default 'reflect').

    Returns:
        CannyResult containing every intermediate stage and the final binary edge map.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]  # Drop alpha channel from RGBA input

    if arr.ndim == 2:
        mode: Literal["grayscale", "rgb"] = "grayscale"
        used_color_method: Optional[ColorGradientMethod] = None
    elif arr.ndim == 3 and arr.shape[2] == 3:
        mode = "rgb"
        used_color_method = color_method
    else:
        raise ValueError(
            f"Unsupported image shape {arr.shape}. Expected (H, W), (H, W, 1), (H, W, 3), or (H, W, 4)."
        )

    # 1. Gaussian Smoothing
    smoothed = gaussian_smoothing(arr, kernel_size=kernel_size, sigma=sigma, pad_mode=pad_mode)

    # 2. Gradient Calculation (Sobel Operators)
    gx, gy, magnitude, direction, channel_gradients = sobel_gradients(
        smoothed, color_method=color_method, pad_mode=pad_mode
    )

    # 3. Non-Maximum Suppression
    nms, quantized_angle = non_maximum_suppression(magnitude, direction)

    # 4A. Double Thresholding
    thresholded, low_t, high_t = double_threshold(
        nms,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        low_ratio=low_ratio,
        high_ratio=high_ratio,
    )

    # 4B. Edge Tracking by Hysteresis
    edges = hysteresis(thresholded)

    return CannyResult(
        mode=mode,
        color_method=used_color_method,
        original=arr,
        smoothed=smoothed,
        gx=gx,
        gy=gy,
        magnitude=magnitude,
        direction=direction,
        quantized_angle=quantized_angle,
        nms=nms,
        thresholded=thresholded,
        edges=edges,
        low_threshold=low_t,
        high_threshold=high_t,
        channel_gradients=channel_gradients,
    )


def _normalize_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale a non-negative array to uint8 [0, 255] for saving as an image."""
    max_val = float(np.max(arr))
    if max_val <= 0.0:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip(np.round((arr / max_val) * 255.0), 0, 255).astype(np.uint8)


def _to_uint8_image(arr: np.ndarray) -> np.ndarray:
    """Convert an image array in [0, 255] or normalized [0, 1] range to uint8."""
    if arr.size > 0 and float(np.min(arr)) >= -1e-6 and float(np.max(arr)) <= 1.0 + 1e-6:
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def save_stage_outputs(result: CannyResult, output_dir: str | Path, prefix: str) -> None:
    """Save each pipeline stage as an individual PNG image in `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Original & Smoothed
    if result.mode == "rgb":
        Image.fromarray(_to_uint8_image(result.original)).save(
            out / f"{prefix}_0_original.png"
        )
        Image.fromarray(_to_uint8_image(result.smoothed)).save(
            out / f"{prefix}_1_gaussian_smoothed.png"
        )
    else:
        Image.fromarray(_to_uint8_image(result.original), mode="L").save(
            out / f"{prefix}_0_original.png"
        )
        Image.fromarray(_to_uint8_image(result.smoothed), mode="L").save(
            out / f"{prefix}_1_gaussian_smoothed.png"
        )

    # Sobel Magnitude, NMS, Double Threshold, Final Edges
    Image.fromarray(_normalize_uint8(result.magnitude), mode="L").save(
        out / f"{prefix}_2_sobel_magnitude.png"
    )
    Image.fromarray(_normalize_uint8(result.nms), mode="L").save(
        out / f"{prefix}_3_nms.png"
    )
    Image.fromarray(result.thresholded, mode="L").save(
        out / f"{prefix}_4a_double_threshold.png"
    )
    Image.fromarray(result.edges, mode="L").save(
        out / f"{prefix}_4b_final_edges.png"
    )

    # For RGB images, also save per-channel Sobel magnitudes
    if result.channel_gradients is not None:
        for ch_name, ch_data in result.channel_gradients.items():
            Image.fromarray(_normalize_uint8(ch_data["magnitude"]), mode="L").save(
                out / f"{prefix}_2_sobel_{ch_name.lower()}_channel.png"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="From-scratch Canny Edge Detector for Grayscale and Color (RGB) images."
    )
    parser.add_argument("--input", "-i", required=True, help="Path to input image.")
    parser.add_argument(
        "--output", "-o", default="outputs/cli", help="Directory to save output images."
    )
    parser.add_argument(
        "--mode",
        choices=["grayscale", "rgb", "both"],
        default="both",
        help="Run grayscale, RGB, or both pipelines (default: both).",
    )
    parser.add_argument(
        "--color-method",
        choices=["di_zenzo", "max_channel", "l2_norm"],
        default="di_zenzo",
        help="RGB gradient combination method (default: di_zenzo).",
    )
    parser.add_argument("--kernel-size", type=int, default=5, help="Odd Gaussian kernel size.")
    parser.add_argument("--sigma", type=float, default=1.4, help="Gaussian standard deviation.")
    parser.add_argument("--low-ratio", type=float, default=0.05, help="Relative low threshold.")
    parser.add_argument("--high-ratio", type=float, default=0.15, help="Relative high threshold.")
    parser.add_argument("--low-threshold", type=float, default=None, help="Absolute low threshold.")
    parser.add_argument("--high-threshold", type=float, default=None, help="Absolute high threshold.")
    args = parser.parse_args()

    input_path = Path(args.input)
    modes = ["grayscale", "rgb"] if args.mode == "both" else [args.mode]

    for m in modes:
        img = load_image(input_path, mode=m)  # type: ignore[arg-type]
        res = canny_edge_detector(
            img,
            kernel_size=args.kernel_size,
            sigma=args.sigma,
            low_threshold=args.low_threshold,
            high_threshold=args.high_threshold,
            low_ratio=args.low_ratio,
            high_ratio=args.high_ratio,
            color_method=args.color_method,  # type: ignore[arg-type]
        )
        prefix = f"{input_path.stem}_{m}"
        save_stage_outputs(res, args.output, prefix=prefix)
        edge_pct = 100.0 * float(np.mean(res.edges > 0))
        print(
            f"[{m.upper()}] {input_path.name} -> saved to {args.output}/{prefix}_*.png "
            f"(low={res.low_threshold:.2f}, high={res.high_threshold:.2f}, edges={edge_pct:.2f}%)"
        )


if __name__ == "__main__":
    main()
