# Canny Edge Detection (Grayscale & Color RGB)

A complete, **from-scratch Python/NumPy** implementation of the **Canny Edge Detection** algorithm for both **grayscale (2D)** and **color RGB (3D)** images — including the bonus completion stages (**Double Thresholding** and **Edge Tracking by Hysteresis**).

No built-in OpenCV or SciPy filtering/edge-detection functions are used. Gaussian kernel construction, 2D convolution, Sobel operators, per-channel RGB gradient aggregation, 45° direction quantization, Non-Maximum Suppression (NMS), Double Thresholding, and 8-connected BFS Hysteresis are implemented entirely from scratch in pure NumPy.

> Full mathematical derivation, figures, and verification benchmarks are available in **[Canny_Edge_Detection_Report.pdf](Canny_Edge_Detection_Report.pdf)**.

---

## Visual Highlights

### Color (RGB) Canny Pipeline — Di Zenzo Vector Gradient
![Color RGB Canny Pipeline](outputs/figures/color_scene_rgb_pipeline.png)

### Why Per-Channel RGB Matters — Isoluminant Chromatic Boundaries
Shapes on the left share the exact same luminance (`Y ≈ 128`) as the background, making them invisible after grayscale conversion. Per-channel RGB gradients detect all chromatic and luminance edges cleanly:

![Grayscale vs RGB Comparison](outputs/figures/synthetic_isoluminant_rgb_gray_vs_rgb.png)

---

## Algorithm Stages

### 1. Gaussian Smoothing (`gaussian_kernel`, `gaussian_smoothing`)

Constructs a normalized 2D Gaussian kernel of odd size `k × k` with standard deviation `σ`:

```math
G(x, y) = \frac{1}{Z} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \qquad Z = \sum_{x, y} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)
```

- Uses exact 2D discrete convolution (`convolve2d` with 180° kernel flip) and `reflect` border padding to suppress noise without creating artificial border edges.
- Applied directly to 2D grayscale images and independently to each `R`, `G`, `B` channel for color images.

### 2. Gradient Calculation with Sobel Operators (`sobel_gradients`)

Computes horizontal (`Gx`) and vertical (`Gy`) derivatives in image coordinates (`+x` right, `+y` down) using the 3×3 Sobel operators:

```math
K_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad K_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix}
```

#### Grayscale Images

```math
M = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \mathrm{atan2}(G_y, G_x)
```

#### Color (RGB) Images

Sobel gradients are computed **individually on each R, G, and B channel** and combined without opposite-sign channel cancellation using one of three supported `color_method` options:

1. **`di_zenzo` (default)** — Di Zenzo (1986) color structure tensor:

```math
g_{xx} = \sum_{c \in \{R, G, B\}} G_{x,c}^2, \qquad g_{yy} = \sum_{c \in \{R, G, B\}} G_{y,c}^2, \qquad g_{xy} = \sum_{c \in \{R, G, B\}} G_{x,c} G_{y,c}
```

```math
M = \sqrt{\frac{1}{2}\left((g_{xx} + g_{yy}) + \sqrt{(g_{xx} - g_{yy})^2 + 4 g_{xy}^2}\right)}, \qquad \theta = \frac{1}{2}\,\mathrm{atan2}(2 g_{xy},\; g_{xx} - g_{yy})
```

2. **`max_channel`** — Selects the channel with the strongest gradient magnitude at each pixel:

```math
c^{\ast} = \arg\max_{c \in \{R, G, B\}} M_c, \qquad M = M_{c^{\ast}}, \qquad \theta = \theta_{c^{\ast}}
```

3. **`l2_norm`** — Euclidean norm across RGB channels with orientation from the dominant channel:

```math
M = \sqrt{M_R^2 + M_G^2 + M_B^2}, \qquad \theta = \theta_{c^{\ast}}
```

### 3. Non-Maximum Suppression (`quantize_direction`, `non_maximum_suppression`)

Maps gradient directions modulo 180° into `[0°, 180°)` and quantizes each pixel to the nearest 45° axis, retaining only local maxima along the gradient direction to thin edges to 1-pixel width:

| Quantized Angle | Angle Interval | Compared Neighbors of `(r, c)` | Edge Orientation |
| :---: | :---: | :---: | :--- |
| **0°** | `[0°, 22.5°) ∪ [157.5°, 180°)` | `(r, c - 1)` and `(r, c + 1)` | Vertical (`│`) |
| **45°** | `[22.5°, 67.5°)` | `(r - 1, c - 1)` and `(r + 1, c + 1)` | Diagonal (`/`) |
| **90°** | `[67.5°, 112.5°)` | `(r - 1, c)` and `(r + 1, c)` | Horizontal (`—`) |
| **135°** | `[112.5°, 157.5°)` | `(r - 1, c + 1)` and `(r + 1, c - 1)` | Diagonal (`\`) |

### 4. Bonus: Complete Canny Edge Detector

#### 4A. Double Thresholding (`double_threshold`)

Classifies NMS pixels using low (`T_low`) and high (`T_high`) thresholds (either explicit values or adaptive ratios relative to `max(NMS)`):

| Class | Label Value | Condition |
| :--- | :---: | :--- |
| **Strong Edge** | `255` | `NMS >= T_high` (and `> 0`) |
| **Weak Edge** | `75` | `T_low <= NMS < T_high` (and `> 0`) |
| **Non-Edge** | `0` | `NMS < T_low` |

#### 4B. Edge Tracking by Hysteresis (`hysteresis`)

Runs an exact **8-connected Breadth-First Search (BFS)** seeded at all strong edge pixels (`255`). Every weak edge (`75`) connected directly or transitively to a strong edge is promoted to a final edge (`255`); all isolated weak edges are suppressed to `0`.

---

## Project Structure

```text
.
├── canny_edge_detector.py           # Core from-scratch implementation + CLI
├── generate_synthetic_images.py     # Generates grayscale & isoluminant RGB test images
├── visualization.py                 # Multi-panel pipeline, RGB channel & diff figures
├── run_demo.py                      # Runs full demo on all grayscale & RGB sample images
├── test_canny.py                    # 13 automated unit & mathematical invariant tests
├── Canny_Edge_Detection_Report.pdf  # Detailed methodology, results & verification report
├── sample_images/
│   ├── grayscale_architecture.png
│   ├── synthetic_grayscale.png
│   ├── color_scene.png
│   └── synthetic_isoluminant_rgb.png
└── outputs/
    ├── figures/                     # 10 annotated multi-panel summary & comparison figures
    └── stages/                      # 42 individual PNG outputs for every pipeline stage
```

---

## Requirements & Usage

### Requirements
- Python 3.9+
- `numpy`, `pillow` (required)
- `matplotlib` (optional — `visualization.py` automatically falls back to Pillow if unavailable)

```bash
pip install numpy pillow matplotlib
```

### Run on Your Own Image (CLI)

```bash
# Run both grayscale and RGB Canny pipelines on any image
python3 canny_edge_detector.py --input path/to/image.jpg --mode both --output outputs/my_image

# Run RGB Canny with custom parameters
python3 canny_edge_detector.py --input sample_images/color_scene.png \
    --mode rgb --color-method di_zenzo --kernel-size 5 --sigma 1.4 \
    --low-ratio 0.05 --high-ratio 0.15 --output outputs/custom
```

### Run Full Demo & Unit Tests

```bash
# Reproduce all 10 figures and 42 stage outputs
python3 run_demo.py

# Run all 13 unit and mathematical-invariant tests
python3 -m unittest test_canny.py -v
```

---

## Experimental Summary

| Test Image | Mode / Method | Thresholds (`L / H`) | Strong px | Weak px (Promoted / Dropped) | Final Edge px |
| :--- | :--- | :---: | ---: | :---: | ---: |
| `grayscale_architecture.png` | Grayscale | 30.6 / 81.6 | 16,853 | 11,272 (4,422 / 6,850) | 21,275 (5.41%) |
| `synthetic_grayscale.png` | Grayscale | 25.2 / 75.5 | 3,865 | 18 (0 / 18) | 3,865 (1.73%) |
| `color_scene.png` | Grayscale | 18.6 / 55.7 | 5,080 | 4,065 (1,468 / 2,597) | 6,548 (1.67%) |
| `color_scene.png` | RGB (`di_zenzo`) | 30.2 / 90.5 | 6,150 | 3,757 (1,702 / 2,055) | **7,852 (2.00%)** |
| `color_scene.png` | RGB (`max_channel`) | 24.0 / 71.9 | 6,401 | 3,069 (1,527 / 1,542) | 7,928 (2.02%) |
| `color_scene.png` | RGB (`l2_norm`) | 30.2 / 90.5 | 6,165 | 3,772 (1,720 / 2,052) | 7,885 (2.01%) |
| `synthetic_isoluminant_rgb.png` | Grayscale | 37.4 / 93.6 | 1,444 | 0 (0 / 0) | 1,444 (0.64%) |
| `synthetic_isoluminant_rgb.png` | RGB (`di_zenzo`) | 61.1 / 152.8 | 4,709 | 0 (0 / 0) | **4,709 (2.10%)** |
| `synthetic_isoluminant_rgb.png` | RGB (`max_channel`) | 41.4 / 103.5 | 4,711 | 0 (0 / 0) | 4,711 (2.10%) |
| `synthetic_isoluminant_rgb.png` | RGB (`l2_norm`) | 61.1 / 152.8 | 4,710 | 0 (0 / 0) | 4,710 (2.10%) |

### Key Observations

1. **Isoluminant Chromatic Edges:** On `synthetic_isoluminant_rgb.png` (where red, green, blue, magenta, and teal shapes share the exact same luminance `Y ≈ 128` as the background), grayscale conversion erases chromatic boundaries (`1,444 px`), while per-channel RGB Canny recovers all boundaries (`4,709 px`, a 3.26× increase).
2. **Real-World Color Advantage:** On `color_scene.png`, RGB Canny captures full contours of the yellow cylinder against the light-gray table and fine internal segments of the sliced orange that partially fade out in grayscale luminance (`7,852 px` vs. `6,548 px`, +19.9%).
3. **Reference Verification:** Independent cross-checking of the grayscale pipeline against `cv2.Canny(..., L2gradient=True)` on `grayscale_architecture.png` achieves **F1 = 0.994** (1-px tolerance, Precision = 0.994, Recall = 0.993), and hysteresis matches `scipy.ndimage.label` with **0 pixel mismatches**.

### Additional Pipeline Preview (Grayscale)
![Grayscale Architecture Pipeline](outputs/figures/grayscale_architecture_pipeline.png)
