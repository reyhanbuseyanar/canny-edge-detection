# Canny Edge Detection — Grayscale & Color (RGB) Implementation

From-scratch Python/NumPy implementation of the **Canny Edge Detection** algorithm for both **grayscale** and **color (RGB)** images, including all core stages and the bonus completion stages (**Double Thresholding** and **Edge Tracking by Hysteresis**).

No built-in OpenCV/SciPy filtering or edge detection functions are used — Gaussian kernel construction, 2D convolution, Sobel operators, multi-channel RGB gradient aggregation, 45° direction quantization, Non-Maximum Suppression (NMS), Double Thresholding, and 8-connected BFS Hysteresis are implemented entirely from scratch in pure NumPy.

---

## Implemented Stages

### 1. Gaussian Smoothing (`gaussian_kernel`, `gaussian_smoothing`)
- Constructs a normalized 2D Gaussian kernel of size $k \times k$ (odd $k$, standard deviation $\sigma$):
  $$G(x, y) = \frac{1}{Z} \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right), \qquad Z = \sum_{x, y} \exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$
- Performs exact 2D discrete convolution (`convolve2d`) with `reflect` border padding to suppress noise without introducing artificial border edges.
- Applied directly to 2D grayscale images and independently per channel (`R`, `G`, `B`) for RGB images.

### 2. Gradient Calculation with Sobel Operators (`sobel_gradients`)
- Computes horizontal ($G_x$) and vertical ($G_y$) derivatives in image coordinates ($+x$ right, $+y$ down) using the $3 \times 3$ Sobel operators:
  $$K_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad K_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ +1 & +2 & +1 \end{bmatrix}$$
- **Grayscale images:**
  $$M = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x)$$
- **Color (RGB) images:** Sobel gradients $(G_{x,c}, G_{y,c}, M_c, \theta_c)$ are computed **individually on the R, G, and B channels**, then aggregated without opposite-sign channel cancellation using any of three supported methods (`color_method`):
  1. **`di_zenzo` (default)** — Di Zenzo (1986) color structure tensor:
     $$g_{xx} = \sum_{c \in \{R,G,B\}} G_{x,c}^2, \quad g_{yy} = \sum_{c \in \{R,G,B\}} G_{y,c}^2, \quad g_{xy} = \sum_{c \in \{R,G,B\}} G_{x,c} G_{y,c}$$
     $$M = \sqrt{\frac{1}{2}\!\left((g_{xx}+g_{yy}) + \sqrt{(g_{xx}-g_{yy})^2 + 4g_{xy}^2}\right)}, \qquad \theta = \frac{1}{2}\operatorname{atan2}(2g_{xy},\; g_{xx}-g_{yy})$$
  2. **`max_channel`** — Selects the channel $c^* = \arg\max_c M_c$ with the strongest gradient at each pixel: $M = M_{c^*},\; \theta = \theta_{c^*}$.
  3. **`l2_norm`** — Euclidean norm across RGB channels $M = \sqrt{M_R^2 + M_G^2 + M_B^2}$ with direction from the dominant channel $c^*$.

### 3. Non-Maximum Suppression (`quantize_direction`, `non_maximum_suppression`)
- Maps gradient angles modulo $180^\circ$ into $[0^\circ, 180^\circ)$ and quantizes each pixel to the nearest $45^\circ$:
  - **$0^\circ$** ($[0^\circ, 22.5^\circ) \cup [157.5^\circ, 180^\circ)$): compares $(r, c)$ against $(r, c-1)$ and $(r, c+1)$
  - **$45^\circ$** ($[22.5^\circ, 67.5^\circ)$): compares $(r, c)$ against $(r-1, c-1)$ and $(r+1, c+1)$
  - **$90^\circ$** ($[67.5^\circ, 112.5^\circ)$): compares $(r, c)$ against $(r-1, c)$ and $(r+1, c)$
  - **$135^\circ$** ($[112.5^\circ, 157.5^\circ)$): compares $(r, c)$ against $(r-1, c+1)$ and $(r+1, c-1)$
- Retains local maxima along the gradient direction and suppresses all other pixels to `0`, thinning edges to 1-pixel width.

### 4. Bonus: Complete Canny Edge Detector
- **4A. Double Thresholding (`double_threshold`):**
  Classifies NMS pixels into **Strong edges (`255`)** ($\ge T_{\text{high}}$), **Weak edges (`75`)** ($T_{\text{low}} \le M < T_{\text{high}}$), and **Non-edges (`0`)** ($< T_{\text{low}}$). Supports both explicit thresholds and adaptive ratio thresholds relative to $\max(\text{NMS})$.
- **4B. Edge Tracking by Hysteresis (`hysteresis`):**
  Uses an exact **8-connected Breadth-First Search (BFS)** seeded at all strong pixels to promote every weak edge connected (directly or through a chain of weak edges) to a strong edge, and removes all isolated weak edges.

---

## Project Structure

```text
.
├── canny_edge_detector.py        # Core from-scratch implementation + CLI
├── generate_synthetic_images.py  # Generates grayscale & isoluminant RGB diagnostic tests
├── visualization.py              # Multi-panel stage, RGB channel, and diff figures
├── run_demo.py                   # Runs full demo on all grayscale & RGB sample images
├── test_canny.py                 # Automated unit & mathematical invariant test suite
├── Canny_Edge_Detection_Report.pdf  # Detailed methodology, results & verification report
├── sample_images/
│   ├── grayscale_architecture.png
│   ├── synthetic_grayscale.png
│   ├── color_scene.png
│   └── synthetic_isoluminant_rgb.png
└── outputs/
    ├── figures/                  # Annotated multi-panel summary & comparison figures
    └── stages/                   # Individual PNG outputs for every pipeline stage
```

---

## Usage

### Run on Your Own Image (CLI)
```bash
# Run both grayscale and RGB Canny pipelines on any image
python3 canny_edge_detector.py --input path/to/image.jpg --mode both --output outputs/my_image

# Run RGB Canny with a specific gradient aggregation method and thresholds
python3 canny_edge_detector.py --input sample_images/color_scene.png \
    --mode rgb --color-method di_zenzo --kernel-size 5 --sigma 1.4 \
    --low-ratio 0.05 --high-ratio 0.15 --output outputs/custom
```

### Run the Full Homework Demo
```bash
python3 run_demo.py
```

### Run Automated Unit Tests
```bash
python3 -m unittest test_canny.py -v
```

---

## Experimental Summary

| Test Image | Mode / Method | Thresholds ($L / H$) | Strong px | Weak px (Promoted / Dropped) | Final Edge px |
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
1. **Isoluminant Chromatic Edges:** On `synthetic_isoluminant_rgb.png` (where red, green, blue, magenta, and teal shapes share the exact same luminance $Y \approx 128$ as the background), grayscale conversion erases all chromatic boundaries (`1,444 px` detected), whereas per-channel RGB Canny detects every chromatic and luminance boundary cleanly (`4,709 px`).
2. **Real-World Color Advantage:** On `color_scene.png`, RGB Canny captures full contours of the yellow cylinder against the light-gray table and fine internal segments of the sliced orange that partially fade out in grayscale luminance.
3. **Reference Verification:** Independent cross-checking of our from-scratch grayscale pipeline against `cv2.Canny(..., L2gradient=True)` on `grayscale_architecture.png` achieves **F1 = 0.994** (1-px tolerance, Precision = 0.994, Recall = 0.993).
