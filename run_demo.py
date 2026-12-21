"""
Complete Canny Edge Detection Homework Demo Runner
===================================================

Runs the from-scratch Canny edge detector on both grayscale and color (RGB)
images (realistic photographs + synthetic diagnostic images), saves all
intermediate stage images, and generates annotated summary & comparison figures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from canny_edge_detector import (
    CannyResult,
    STRONG_EDGE,
    WEAK_EDGE,
    canny_edge_detector,
    load_image,
    save_stage_outputs,
    to_grayscale,
)
from generate_synthetic_images import generate_all
from visualization import (
    HAS_MATPLOTLIB,
    save_color_methods_comparison,
    save_gray_vs_rgb_comparison,
    save_pipeline_figure,
    save_rgb_channels_figure,
)


def summarize_result(label: str, res: CannyResult) -> str:
    strong = int(np.sum(res.thresholded == STRONG_EDGE))
    weak = int(np.sum(res.thresholded == WEAK_EDGE))
    final = int(np.sum(res.edges > 0))
    promoted = final - strong
    dropped = weak - promoted
    edge_pct = 100.0 * final / float(res.edges.size)
    return (
        f"  {label:<38} | L={res.low_threshold:6.2f}, H={res.high_threshold:6.2f} | "
        f"Strong={strong:6,d}, Weak={weak:6,d} -> Promoted={promoted:5,d}, Dropped={dropped:5,d} | "
        f"Final={final:6,d} px ({edge_pct:4.2f}%)"
    )


def run_demo(
    sample_dir: str | Path = "sample_images",
    output_dir: str | Path = "outputs",
) -> None:
    sample_path = Path(sample_dir)
    out_path = Path(output_dir)
    figures_dir = out_path / "figures"
    stages_dir = out_path / "stages"
    figures_dir.mkdir(parents=True, exist_ok=True)
    stages_dir.mkdir(parents=True, exist_ok=True)

    # Ensure synthetic images exist
    if not (sample_path / "synthetic_grayscale.png").exists() or not (
        sample_path / "synthetic_isoluminant_rgb.png"
    ).exists():
        generate_all(sample_path)

    renderer = "Matplotlib" if HAS_MATPLOTLIB else "Pillow"
    print(f"=== Canny Edge Detection Demo (Figure renderer: {renderer}) ===\n")

    # ------------------------------------------------------------------
    # 1. Grayscale Images
    # ------------------------------------------------------------------
    grayscale_cases = [
        (
            "grayscale_architecture.png",
            "Grayscale Architecture (Real Photo)",
            dict(kernel_size=5, sigma=1.4, low_ratio=0.06, high_ratio=0.16),
        ),
        (
            "synthetic_grayscale.png",
            "Synthetic Grayscale (Shapes + Noise)",
            dict(kernel_size=5, sigma=1.5, low_ratio=0.06, high_ratio=0.18),
        ),
    ]

    print("[1] Grayscale Canny Edge Detection")
    for filename, title, params in grayscale_cases:
        img_file = sample_path / filename
        if not img_file.exists():
            print(f"  Skipping missing sample: {img_file}")
            continue
        img = load_image(img_file, mode="grayscale")
        res = canny_edge_detector(img, **params)
        stem = img_file.stem

        save_stage_outputs(res, stages_dir / stem, prefix=stem)
        save_pipeline_figure(
            res,
            title=f"Canny Edge Detection (Grayscale) — {title}",
            save_path=figures_dir / f"{stem}_pipeline.png",
        )
        print(summarize_result(filename, res))

    # ------------------------------------------------------------------
    # 2. Color (RGB) Images + Grayscale Comparison + RGB Methods
    # ------------------------------------------------------------------
    rgb_cases = [
        (
            "color_scene.png",
            "Color Still-Life Scene (Real Photo)",
            dict(kernel_size=5, sigma=1.4, low_ratio=0.05, high_ratio=0.15),
        ),
        (
            "synthetic_isoluminant_rgb.png",
            "Synthetic Isoluminant RGB (Chromatic vs. Luminance Edges)",
            dict(kernel_size=5, sigma=1.4, low_ratio=0.08, high_ratio=0.20),
        ),
    ]

    print("\n[2] Color (RGB) Canny Edge Detection & Grayscale Comparison")
    for filename, title, params in rgb_cases:
        img_file = sample_path / filename
        if not img_file.exists():
            print(f"  Skipping missing sample: {img_file}")
            continue
        rgb_img = load_image(img_file, mode="rgb")
        gray_img = to_grayscale(rgb_img)
        stem = img_file.stem

        # Primary RGB run (Di Zenzo vector gradient)
        res_di_zenzo = canny_edge_detector(rgb_img, color_method="di_zenzo", **params)
        res_max = canny_edge_detector(rgb_img, color_method="max_channel", **params)
        res_l2 = canny_edge_detector(rgb_img, color_method="l2_norm", **params)
        res_gray = canny_edge_detector(gray_img, **params)

        # Save individual stage outputs for the main RGB run
        save_stage_outputs(res_di_zenzo, stages_dir / f"{stem}_rgb", prefix=f"{stem}_rgb")
        save_stage_outputs(res_gray, stages_dir / f"{stem}_gray", prefix=f"{stem}_gray")

        # 2x3 Full RGB Pipeline Figure
        save_pipeline_figure(
            res_di_zenzo,
            title=f"Canny Edge Detection (Color RGB — Di Zenzo) — {title}",
            save_path=figures_dir / f"{stem}_rgb_pipeline.png",
        )

        # 2x3 Individual RGB Channels & Quantized Direction Figure
        save_rgb_channels_figure(
            res_di_zenzo,
            title=f"Per-Channel RGB Sobel Gradients & Direction Quantization — {title}",
            save_path=figures_dir / f"{stem}_rgb_channels.png",
        )

        # 2x2 Grayscale vs. RGB Comparison Figure
        save_gray_vs_rgb_comparison(
            rgb_img,
            gray_result=res_gray,
            rgb_result=res_di_zenzo,
            title=f"Grayscale vs. Color (RGB) Canny Comparison — {title}",
            save_path=figures_dir / f"{stem}_gray_vs_rgb.png",
        )

        # 2x2 RGB Gradient Aggregation Methods Comparison
        methods: Dict[str, CannyResult] = {
            "Di Zenzo Tensor": res_di_zenzo,
            "Max Channel": res_max,
            "L2 Norm": res_l2,
        }
        save_color_methods_comparison(
            rgb_img,
            results_by_method=methods,
            title=f"RGB Gradient Aggregation Comparison — {title}",
            save_path=figures_dir / f"{stem}_rgb_methods.png",
        )

        print(summarize_result(f"{filename} [RGB di_zenzo]", res_di_zenzo))
        print(summarize_result(f"{filename} [RGB max_channel]", res_max))
        print(summarize_result(f"{filename} [RGB l2_norm]", res_l2))
        print(summarize_result(f"{filename} [Grayscale]", res_gray))

    print(f"\nAll figures saved to: {figures_dir.resolve()}")
    print(f"All individual stage outputs saved to: {stages_dir.resolve()}")


if __name__ == "__main__":
    run_demo()
