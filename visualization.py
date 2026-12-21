"""
Visualization helpers for the Canny Edge Detection homework.

Produces clean, labeled multi-panel figures using Matplotlib when available,
and falls back cleanly to pure Pillow rendering so the project runs seamlessly
in minimal Python environments (NumPy + Pillow only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canny_edge_detector import CannyResult, STRONG_EDGE, WEAK_EDGE, to_grayscale

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _to_uint8_display(arr: np.ndarray, normalize: bool = False) -> np.ndarray:
    if normalize:
        max_val = float(np.max(arr))
        if max_val <= 0.0:
            return np.zeros(arr.shape, dtype=np.uint8)
        return np.clip(np.round((arr / max_val) * 255.0), 0, 255).astype(np.uint8)
    if arr.size > 0 and float(np.min(arr)) >= -1e-6 and float(np.max(arr)) <= 1.0 + 1e-6:
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def colorize_double_threshold(thresholded: np.ndarray) -> np.ndarray:
    """
    Color-code Step 4A (Double Thresholding):
      - Non-edge (0)   -> Dark charcoal (12, 14, 20)
      - Weak edge (75) -> Warm amber/orange (255, 165, 35)
      - Strong (255)   -> Crisp cyan-white (110, 245, 255)
    """
    h, w = thresholded.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    vis[:, :] = (12, 14, 20)
    vis[thresholded == WEAK_EDGE] = (255, 165, 35)
    vis[thresholded == STRONG_EDGE] = (110, 245, 255)
    return vis


def colorize_quantized_direction(
    quantized_angle: np.ndarray,
    magnitude: np.ndarray,
    threshold_ratio: float = 0.08,
) -> np.ndarray:
    """
    Color-code the 4 quantized gradient directions on significant gradient pixels:
      - 0 deg   (East-West / vertical edge)   -> Red    (235, 64, 52)
      - 45 deg  (NW-SE / '/' diagonal edge)   -> Yellow (245, 208, 45)
      - 90 deg  (North-South / horizontal)    -> Green  (52, 211, 102)
      - 135 deg (NE-SW / '\\' diagonal edge)  -> Blue   (66, 153, 245)
    """
    h, w = quantized_angle.shape
    vis = np.full((h, w, 3), (15, 17, 24), dtype=np.uint8)
    max_val = float(np.max(magnitude))
    if max_val <= 0.0:
        return vis

    active = magnitude >= (max_val * threshold_ratio)
    vis[active & (quantized_angle == 0)] = (235, 64, 52)
    vis[active & (quantized_angle == 45)] = (245, 208, 45)
    vis[active & (quantized_angle == 90)] = (52, 211, 102)
    vis[active & (quantized_angle == 135)] = (66, 153, 245)
    return vis


def create_edge_diff_overlay(gray_edges: np.ndarray, rgb_edges: np.ndarray) -> np.ndarray:
    """
    Visual comparison overlay between Grayscale Canny and RGB Color Canny:
      - White  (245, 245, 245): Detected by BOTH Grayscale and RGB
      - Cyan   (0, 225, 255)  : Detected ONLY by RGB Color Canny
      - Coral  (255, 85, 85)  : Detected ONLY by Grayscale Canny
      - Black  (12, 14, 20)   : Background
    """
    g = gray_edges > 0
    c = rgb_edges > 0
    vis = np.full((*gray_edges.shape, 3), (12, 14, 20), dtype=np.uint8)
    vis[g & c] = (245, 245, 245)
    vis[(~g) & c] = (0, 225, 255)
    vis[g & (~c)] = (255, 85, 85)
    return vis


def _ensure_rgb_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    return Image.fromarray(arr, mode="RGB")


def _pil_grid_figure(
    panels: List[Tuple[str, np.ndarray]],
    nrows: int,
    ncols: int,
    suptitle: str,
    save_path: Path,
    footer: str = "",
) -> None:
    """Render a clean labeled multi-panel figure using pure Pillow (no Matplotlib required)."""
    cell_w, cell_h = 420, 300
    title_h = 34
    pad = 16
    header_h = 54
    footer_h = 34 if footer else 12

    canvas_w = ncols * cell_w + (ncols + 1) * pad
    canvas_h = header_h + nrows * (cell_h + title_h + pad) + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 249, 252))
    draw = ImageDraw.Draw(canvas)

    try:
        font_header = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        font_footer = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except OSError:
        font_header = ImageFont.load_default()
        font_title = ImageFont.load_default()
        font_footer = ImageFont.load_default()

    draw.text((pad, 14), suptitle, fill=(24, 28, 38), font=font_header)

    for idx, (label, arr) in enumerate(panels):
        r = idx // ncols
        c = idx % ncols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + r * (cell_h + title_h + pad)

        draw.text((x0 + 2, y0 + 6), label, fill=(45, 52, 68), font=font_title)

        img = _ensure_rgb_pil(arr)
        img.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)

        # Center thumbnail inside cell frame
        frame_y = y0 + title_h
        draw.rectangle(
            [x0 - 1, frame_y - 1, x0 + cell_w, frame_y + cell_h],
            fill=(18, 20, 26),
            outline=(210, 214, 224),
            width=1,
        )
        ox = x0 + (cell_w - img.width) // 2
        oy = frame_y + (cell_h - img.height) // 2
        canvas.paste(img, (ox, oy))

    if footer:
        draw.text((pad, canvas_h - footer_h + 8), footer, fill=(90, 98, 115), font=font_footer)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(save_path)


def save_pipeline_figure(
    result: CannyResult,
    title: str,
    save_path: str | Path,
) -> None:
    """Save a 2x3 visual summary covering all Canny stages (Original -> Final Edges)."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    orig_u8 = _to_uint8_display(result.original)
    smooth_u8 = _to_uint8_display(result.smoothed)
    mag_u8 = _to_uint8_display(result.magnitude, normalize=True)
    nms_u8 = _to_uint8_display(result.nms, normalize=True)
    thresh_vis = colorize_double_threshold(result.thresholded)
    edges_u8 = result.edges

    method_tag = f" ({result.color_method})" if result.color_method else ""
    strong_px = int(np.sum(result.thresholded == STRONG_EDGE))
    weak_px = int(np.sum(result.thresholded == WEAK_EDGE))
    final_px = int(np.sum(result.edges > 0))
    promoted_px = final_px - strong_px

    panels = [
        ("0. Original Input", orig_u8),
        ("1. Gaussian Smoothing", smooth_u8),
        (f"2. Sobel Magnitude{method_tag}", mag_u8),
        ("3. Non-Maximum Suppression", nms_u8),
        (
            f"4A. Double Thresholding (L={result.low_threshold:.1f}, H={result.high_threshold:.1f})",
            thresh_vis,
        ),
        (f"4B. Hysteresis Final Edges ({final_px:,} px)", edges_u8),
    ]
    footer = (
        f"Double Thresholding: Cyan = Strong ({strong_px:,} px), "
        f"Amber = Weak ({weak_px:,} px) | "
        f"Hysteresis promoted {promoted_px:,} connected weak px and removed {weak_px - promoted_px:,} isolated weak px."
    )

    if not HAS_MATPLOTLIB:
        _pil_grid_figure(panels, 2, 3, title, path, footer=footer)
        return

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.4), dpi=150)
    fig.patch.set_facecolor("#F8F9FC")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#181C26", y=0.975)

    for ax, (label, img_arr) in zip(axes.flat, panels):
        if img_arr.ndim == 2:
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_arr)
        ax.set_title(label, fontsize=11, fontweight="semibold", color="#262D3D", pad=8)
        ax.axis("off")

    # Legend for Double Thresholding panel
    legend_handles = [
        Patch(facecolor=(110 / 255, 245 / 255, 255 / 255), label="Strong Edge"),
        Patch(facecolor=(255 / 255, 165 / 255, 35 / 255), label="Weak Edge"),
        Patch(facecolor=(12 / 255, 14 / 255, 20 / 255), edgecolor="#666", label="Non-Edge"),
    ]
    axes[1, 1].legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8,
        framealpha=0.88,
        facecolor="#11131A",
        labelcolor="white",
    )

    fig.text(0.5, 0.018, footer, ha="center", fontsize=9.5, color="#4A5266")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06, hspace=0.18, wspace=0.05)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_rgb_channels_figure(
    result: CannyResult,
    title: str,
    save_path: str | Path,
) -> None:
    """Save a 2x3 breakdown showing individual R, G, B Sobel magnitudes and quantized direction."""
    if result.channel_gradients is None:
        raise ValueError("save_rgb_channels_figure requires an RGB CannyResult.")

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    orig_u8 = _to_uint8_display(result.original)
    r_mag = _to_uint8_display(result.channel_gradients["R"]["magnitude"], normalize=True)
    g_mag = _to_uint8_display(result.channel_gradients["G"]["magnitude"], normalize=True)
    b_mag = _to_uint8_display(result.channel_gradients["B"]["magnitude"], normalize=True)
    comb_mag = _to_uint8_display(result.magnitude, normalize=True)
    dir_vis = colorize_quantized_direction(result.quantized_angle, result.magnitude)

    # Dark-background RGB-tinted channel visualizations for high contrast
    r_vis = np.stack([r_mag, (r_mag * 0.22).astype(np.uint8), (r_mag * 0.22).astype(np.uint8)], axis=-1)
    g_vis = np.stack([(g_mag * 0.22).astype(np.uint8), g_mag, (g_mag * 0.28).astype(np.uint8)], axis=-1)
    b_vis = np.stack([(b_mag * 0.25).astype(np.uint8), (b_mag * 0.55).astype(np.uint8), b_mag], axis=-1)

    panels = [
        ("Original RGB Image", orig_u8),
        ("Red Channel Sobel |∇R|", r_vis),
        ("Green Channel Sobel |∇G|", g_vis),
        ("Blue Channel Sobel |∇B|", b_vis),
        (f"Combined RGB Magnitude ({result.color_method})", comb_mag),
        ("Quantized Gradient Direction (0°/45°/90°/135°)", dir_vis),
    ]
    footer = "Quantized Directions: Red = 0° (H-grad), Yellow = 45°, Green = 90° (V-grad), Blue = 135°"

    if not HAS_MATPLOTLIB:
        _pil_grid_figure(panels, 2, 3, title, path, footer=footer)
        return

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.4), dpi=150)
    fig.patch.set_facecolor("#F8F9FC")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#181C26", y=0.975)

    for ax, (label, img_arr) in zip(axes.flat, panels):
        if img_arr.ndim == 2:
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_arr)
        ax.set_title(label, fontsize=11, fontweight="semibold", color="#262D3D", pad=8)
        ax.axis("off")

    dir_handles = [
        Patch(facecolor=(235 / 255, 64 / 255, 52 / 255), label="0°"),
        Patch(facecolor=(245 / 255, 208 / 255, 45 / 255), label="45°"),
        Patch(facecolor=(52 / 255, 211 / 255, 102 / 255), label="90°"),
        Patch(facecolor=(66 / 255, 153 / 255, 245 / 255), label="135°"),
    ]
    axes[1, 2].legend(
        handles=dir_handles,
        loc="lower right",
        ncol=2,
        fontsize=8,
        framealpha=0.88,
        facecolor="#11131A",
        labelcolor="white",
    )

    fig.text(0.5, 0.018, footer, ha="center", fontsize=9.5, color="#4A5266")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06, hspace=0.18, wspace=0.05)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_gray_vs_rgb_comparison(
    rgb_image: np.ndarray,
    gray_result: CannyResult,
    rgb_result: CannyResult,
    title: str,
    save_path: str | Path,
) -> None:
    """Save a 2x2 comparison contrasting Grayscale Canny vs. RGB Color Canny."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    orig_u8 = _to_uint8_display(rgb_image)
    gray_u8 = _to_uint8_display(to_grayscale(rgb_image))
    diff_vis = create_edge_diff_overlay(gray_result.edges, rgb_result.edges)

    g_px = int(np.sum(gray_result.edges > 0))
    c_px = int(np.sum(rgb_result.edges > 0))
    rgb_only = int(np.sum((rgb_result.edges > 0) & (gray_result.edges == 0)))

    panels = [
        ("Original Color (RGB) Image", orig_u8),
        ("Converted Grayscale (BT.601 Luminance)", gray_u8),
        (f"Grayscale Canny Edges ({g_px:,} px)", gray_result.edges),
        (
            f"RGB Canny ({rgb_result.color_method}, {c_px:,} px) — Diff Overlay",
            diff_vis,
        ),
    ]
    footer = (
        f"Diff Overlay: White = Shared edges | Cyan = RGB-only edges (+{rgb_only:,} px, e.g. chromatic boundaries) | "
        f"Coral = Grayscale-only edges."
    )

    if not HAS_MATPLOTLIB:
        _pil_grid_figure(panels, 2, 2, title, path, footer=footer)
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.6), dpi=150)
    fig.patch.set_facecolor("#F8F9FC")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#181C26", y=0.975)

    for ax, (label, img_arr) in zip(axes.flat, panels):
        if img_arr.ndim == 2:
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_arr)
        ax.set_title(label, fontsize=11.5, fontweight="semibold", color="#262D3D", pad=8)
        ax.axis("off")

    diff_handles = [
        Patch(facecolor=(245 / 255, 245 / 255, 245 / 255), label="Both Gray & RGB"),
        Patch(facecolor=(0.0, 225 / 255, 1.0), label="RGB Color Only"),
        Patch(facecolor=(1.0, 85 / 255, 85 / 255), label="Grayscale Only"),
    ]
    axes[1, 1].legend(
        handles=diff_handles,
        loc="lower right",
        fontsize=8.5,
        framealpha=0.9,
        facecolor="#11131A",
        labelcolor="white",
    )

    fig.text(0.5, 0.018, footer, ha="center", fontsize=9.5, color="#4A5266")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06, hspace=0.18, wspace=0.05)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_color_methods_comparison(
    rgb_image: np.ndarray,
    results_by_method: Dict[str, CannyResult],
    title: str,
    save_path: str | Path,
) -> None:
    """Save a 2x2 comparison of Original vs. Di Zenzo, Max-Channel, and L2-Norm RGB Canny."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    panels: List[Tuple[str, np.ndarray]] = [("Original RGB Image", _to_uint8_display(rgb_image))]
    for method_name, res in results_by_method.items():
        px = int(np.sum(res.edges > 0))
        panels.append((f"RGB Canny — {method_name} ({px:,} px)", res.edges))

    footer = "All three RGB methods compute Sobel gradients independently on R, G, and B channels before aggregation."

    if not HAS_MATPLOTLIB:
        _pil_grid_figure(panels, 2, 2, title, path, footer=footer)
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.6), dpi=150)
    fig.patch.set_facecolor("#F8F9FC")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#181C26", y=0.975)

    for ax, (label, img_arr) in zip(axes.flat, panels):
        if img_arr.ndim == 2:
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_arr)
        ax.set_title(label, fontsize=11.5, fontweight="semibold", color="#262D3D", pad=8)
        ax.axis("off")

    fig.text(0.5, 0.018, footer, ha="center", fontsize=9.5, color="#4A5266")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06, hspace=0.18, wspace=0.05)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
