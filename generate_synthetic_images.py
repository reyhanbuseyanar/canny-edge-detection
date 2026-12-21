"""
Generate deterministic synthetic grayscale and isoluminant RGB test images
for testing and demonstrating the Canny edge detection pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def create_synthetic_grayscale(height: int = 400, width: int = 560, seed: int = 42) -> np.ndarray:
    """
    Create a grayscale test image containing:
      - Vertical and horizontal edges (0 deg and 90 deg gradients)
      - 45 deg and 135 deg diagonal edges (rotated diamond & diagonal stripes)
      - Curved edges (filled circle and ring)
      - Mild additive Gaussian noise (sigma = 7.5) to demonstrate Step 1 smoothing
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    img = np.full((height, width), 38.0, dtype=np.float64)

    # Smooth subtle background illumination ramp
    img += 25.0 * (xx / float(width))

    # 1. Crisp bright rectangle (horizontal & vertical edges)
    img[45:165, 45:195] = 220.0
    img[75:135, 80:160] = 95.0  # inner nested rectangle

    # 2. Rotated diamond (exact 45 deg and 135 deg edges)
    dc_y, dc_x = 125, 340
    diamond_mask = (np.abs(yy - dc_y) + np.abs(xx - dc_x)) <= 78
    img[diamond_mask] = 235.0
    inner_diamond = (np.abs(yy - dc_y) + np.abs(xx - dc_x)) <= 38
    img[inner_diamond] = 60.0

    # 3. Circle & concentric ring (all gradient orientations 0..360 deg)
    cc_y, cc_x = 290, 150
    dist_sq = (yy - cc_y) ** 2 + (xx - cc_x) ** 2
    img[dist_sq <= 76**2] = 210.0
    img[(dist_sq <= 48**2) & (dist_sq >= 30**2)] = 55.0

    # 4. Right triangle (vertical, horizontal, and sloped edges)
    tri_mask = (yy >= 220) & (yy <= 355) & (xx >= 290) & ((xx - 290) <= (yy - 220) * 1.45)
    img[tri_mask] = 195.0

    # 5. Lower-contrast vertical bar to test edge detection under reduced contrast
    img[45:165, 465:520] = 125.0

    # Add mild Gaussian noise to show the importance of Step 1 Gaussian smoothing
    noise = rng.normal(0.0, 7.5, size=img.shape)
    img = np.clip(img + noise, 0.0, 255.0)
    return np.round(img).astype(np.uint8)


def create_synthetic_isoluminant_rgb(
    height: int = 400, width: int = 560, seed: int = 7
) -> np.ndarray:
    """
    Create an RGB color test image specifically designed to showcase why
    per-channel RGB Sobel gradients outperform grayscale conversion:

      - Left & center shapes use vibrant colors (Red, Green, Blue, Magenta, Teal)
        calibrated to the EXACT SAME ITU-R BT.601 luminance (Y ~ 128) as the
        neutral gray (128, 128, 128) background.
        -> Invisible to Grayscale Canny, crisp in RGB Color Canny!

      - Right shapes include strong luminance contrast (dark navy & warm cream)
        -> Visible in BOTH Grayscale and RGB Color Canny!
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    # Background with Y = 128.0
    img = np.full((height, width, 3), 128.0, dtype=np.float64)

    # Isoluminant color palette (all have 0.299*R + 0.587*G + 0.114*B ~ 128.0)
    iso_red = np.array([255.0, 80.0, 42.0])      # Y = 127.99
    iso_green = np.array([40.0, 190.0, 40.0])    # Y = 128.05
    iso_blue = np.array([95.0, 120.0, 255.0])    # Y = 127.92
    iso_magenta = np.array([210.0, 70.0, 211.0]) # Y = 127.93
    iso_teal = np.array([30.0, 165.0, 194.0])    # Y = 127.94

    # Luminance-contrast colors (visible in grayscale too)
    dark_navy = np.array([22.0, 32.0, 68.0])     # Y = 33.1
    bright_cream = np.array([245.0, 238.0, 200.0])  # Y = 235.8

    # 1. Isoluminant Red square with isoluminant Green inner square
    img[40:180, 35:175] = iso_red
    img[75:145, 70:140] = iso_green

    # 2. Isoluminant Blue diamond overlapping Teal band (45 deg & 135 deg chromatic edges)
    img[220:360, 35:235] = iso_teal
    dc_y, dc_x = 290, 135
    img[(np.abs(yy - dc_y) + np.abs(xx - dc_x)) <= 52] = iso_blue

    # 3. Isoluminant Magenta circle with isoluminant Red core
    cc_y, cc_x = 120, 290
    dist_sq = (yy - cc_y) ** 2 + (xx - cc_x) ** 2
    img[dist_sq <= 72**2] = iso_magenta
    img[dist_sq <= 34**2] = iso_red

    # 4. Isoluminant Green triangle
    tri_mask = (yy >= 225) & (yy <= 360) & (xx >= 265) & ((xx - 265) <= (yy - 225) * 1.1)
    img[tri_mask] = iso_green

    # 5. Luminance-contrast objects on the right (detected by BOTH grayscale & RGB)
    img[40:180, 405:525] = dark_navy
    img[75:145, 435:495] = bright_cream

    cc2_y, cc2_x = 290, 465
    dist2_sq = (yy - cc2_y) ** 2 + (xx - cc2_x) ** 2
    img[dist2_sq <= 62**2] = bright_cream
    img[dist2_sq <= 28**2] = dark_navy

    # Mild sensor noise
    noise = rng.normal(0.0, 3.5, size=img.shape)
    img = np.clip(img + noise, 0.0, 255.0)
    return np.round(img).astype(np.uint8)


def generate_all(output_dir: str | Path = "sample_images") -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    gray = create_synthetic_grayscale()
    Image.fromarray(gray, mode="L").save(out / "synthetic_grayscale.png")

    iso_rgb = create_synthetic_isoluminant_rgb()
    Image.fromarray(iso_rgb, mode="RGB").save(out / "synthetic_isoluminant_rgb.png")
    print(f"Generated synthetic test images in {out.resolve()}")


if __name__ == "__main__":
    generate_all()
