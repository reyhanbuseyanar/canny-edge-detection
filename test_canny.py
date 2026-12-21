"""
Unit and mathematical-invariant tests for the from-scratch Canny Edge Detector.
Run with: python3 -m unittest test_canny.py -v
"""

from __future__ import annotations

import unittest

import numpy as np

from canny_edge_detector import (
    NON_EDGE,
    STRONG_EDGE,
    WEAK_EDGE,
    canny_edge_detector,
    double_threshold,
    gaussian_kernel,
    gaussian_smoothing,
    hysteresis,
    non_maximum_suppression,
    quantize_direction,
    sobel_gradients,
    to_grayscale,
)


class TestGaussianSmoothing(unittest.TestCase):
    def test_kernel_properties(self) -> None:
        k = gaussian_kernel(kernel_size=5, sigma=1.4)
        self.assertEqual(k.shape, (5, 5))
        self.assertAlmostEqual(float(np.sum(k)), 1.0, places=12)
        self.assertTrue(np.all(k > 0))
        # Radial symmetry
        np.testing.assert_allclose(k, k[::-1, :])
        np.testing.assert_allclose(k, k[:, ::-1])
        np.testing.assert_allclose(k, k.T)
        # Peak strictly at center
        self.assertEqual(np.unravel_index(np.argmax(k), k.shape), (2, 2))

    def test_smoothing_reduces_noise_and_preserves_mean(self) -> None:
        rng = np.random.default_rng(123)
        noisy_gray = 120.0 + rng.normal(0.0, 20.0, size=(64, 64))
        smoothed = gaussian_smoothing(noisy_gray, kernel_size=5, sigma=1.5)
        self.assertEqual(smoothed.shape, noisy_gray.shape)
        self.assertLess(float(np.std(smoothed)), float(np.std(noisy_gray)) * 0.45)
        self.assertAlmostEqual(float(np.mean(smoothed)), float(np.mean(noisy_gray)), delta=1.5)

    def test_smoothing_rgb_channelwise(self) -> None:
        rng = np.random.default_rng(456)
        rgb = rng.uniform(0.0, 255.0, size=(48, 60, 3))
        smoothed_rgb = gaussian_smoothing(rgb, kernel_size=5, sigma=1.2)
        self.assertEqual(smoothed_rgb.shape, rgb.shape)
        for ch in range(3):
            expected = gaussian_smoothing(rgb[:, :, ch], kernel_size=5, sigma=1.2)
            np.testing.assert_allclose(smoothed_rgb[:, :, ch], expected, atol=1e-12)


class TestSobelGradients(unittest.TestCase):
    def test_analytical_ramps_all_four_orientations(self) -> None:
        yy, xx = np.mgrid[0:40, 0:40].astype(np.float64)

        # Horizontal ramp I(r, c) = c -> Gx = 8, Gy = 0, angle = 0 deg
        gx, gy, mag, direction, _ = sobel_gradients(xx)
        np.testing.assert_allclose(gx[2:-2, 2:-2], 8.0, atol=1e-10)
        np.testing.assert_allclose(gy[2:-2, 2:-2], 0.0, atol=1e-10)
        self.assertTrue(np.all(quantize_direction(direction[2:-2, 2:-2]) == 0))

        # Vertical ramp I(r, c) = r -> Gx = 0, Gy = 8, angle = 90 deg
        gx, gy, mag, direction, _ = sobel_gradients(yy)
        np.testing.assert_allclose(gx[2:-2, 2:-2], 0.0, atol=1e-10)
        np.testing.assert_allclose(gy[2:-2, 2:-2], 8.0, atol=1e-10)
        self.assertTrue(np.all(quantize_direction(direction[2:-2, 2:-2]) == 90))

        # Diagonal ramp I(r, c) = r + c -> Gx = 8, Gy = 8, angle = 45 deg
        gx, gy, mag, direction, _ = sobel_gradients(xx + yy)
        np.testing.assert_allclose(gx[2:-2, 2:-2], 8.0, atol=1e-10)
        np.testing.assert_allclose(gy[2:-2, 2:-2], 8.0, atol=1e-10)
        self.assertTrue(np.all(quantize_direction(direction[2:-2, 2:-2]) == 45))

        # Opposite diagonal ramp I(r, c) = c - r -> Gx = 8, Gy = -8, angle = -45 -> 135 deg
        gx, gy, mag, direction, _ = sobel_gradients(xx - yy)
        np.testing.assert_allclose(gx[2:-2, 2:-2], 8.0, atol=1e-10)
        np.testing.assert_allclose(gy[2:-2, 2:-2], -8.0, atol=1e-10)
        self.assertTrue(np.all(quantize_direction(direction[2:-2, 2:-2]) == 135))

    def test_rgb_isoluminant_edge_detection(self) -> None:
        """
        Verify that an isoluminant Red/Green boundary produces ~0 gradient in
        grayscale, yet a strong gradient across all RGB color methods (proving
        per-channel RGB Sobel computation without opposite-sign cancellation).
        """
        img = np.zeros((40, 40, 3), dtype=np.float64)
        # Both colors have identical BT.601 luminance Y = 128.0
        img[:, :20] = [255.0, 80.0, 42.0]   # Y = 127.993
        img[:, 20:] = [40.0, 190.0, 40.0]   # Y = 128.050

        gray = to_grayscale(img)
        _, _, gray_mag, _, _ = sobel_gradients(gray)
        self.assertLess(float(np.max(gray_mag)), 1.0)

        for method in ("di_zenzo", "max_channel", "l2_norm"):
            _, _, rgb_mag, rgb_dir, ch_grads = sobel_gradients(img, color_method=method)
            self.assertIsNotNone(ch_grads)
            assert ch_grads is not None
            self.assertEqual(set(ch_grads.keys()), {"R", "G", "B"})
            # Strong response right at the vertical edge (cols 19-20)
            self.assertGreater(float(np.max(rgb_mag[:, 19:21])), 500.0)
            # Gradient direction across vertical edge must quantize to 0 deg
            self.assertTrue(np.all(quantize_direction(rgb_dir[5:-5, 19:21]) == 0))


class TestNonMaximumSuppression(unittest.TestCase):
    def _assert_thinned_edge_retained(self, img: np.ndarray, expected_angle: int) -> None:
        smoothed = gaussian_smoothing(img, kernel_size=5, sigma=1.2)
        _, _, mag, direction, _ = sobel_gradients(smoothed)
        nms, quantized = non_maximum_suppression(mag, direction)

        # Edges must exist and NMS must strongly thin the Sobel ridge
        sobel_nonzero = int(np.sum(mag > np.max(mag) * 0.25))
        nms_nonzero = int(np.sum(nms > np.max(nms) * 0.25))
        self.assertGreater(nms_nonzero, 20)
        self.assertLess(nms_nonzero, sobel_nonzero * 0.55)

        # Retained strong NMS pixels should have the expected quantized direction
        strong_q = quantized[nms > np.max(nms) * 0.5]
        frac_expected = float(np.mean(strong_q == expected_angle))
        self.assertGreater(frac_expected, 0.90)

    def test_nms_all_four_edge_orientations(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64]

        # 1. Vertical edge -> 0 deg gradient
        vert = np.where(xx >= 32, 255.0, 0.0)
        self._assert_thinned_edge_retained(vert, expected_angle=0)

        # 2. Horizontal edge -> 90 deg gradient
        horiz = np.where(yy >= 32, 255.0, 0.0)
        self._assert_thinned_edge_retained(horiz, expected_angle=90)

        # 3. '/' diagonal edge (top-left dark, bottom-right bright) -> 45 deg gradient
        diag_45 = np.where((xx + yy) >= 64, 255.0, 0.0)
        self._assert_thinned_edge_retained(diag_45, expected_angle=45)

        # 4. '\' diagonal edge (bottom-left dark, top-right bright) -> 135 deg gradient
        diag_135 = np.where((xx - yy) >= 0, 255.0, 0.0)
        self._assert_thinned_edge_retained(diag_135, expected_angle=135)


class TestDoubleThresholdAndHysteresis(unittest.TestCase):
    def test_double_threshold_classification(self) -> None:
        nms = np.array(
            [
                [0.0, 10.0, 49.9],
                [50.0, 75.0, 99.9],
                [100.0, 150.0, 200.0],
            ],
            dtype=np.float64,
        )
        thresh, low_t, high_t = double_threshold(nms, low_threshold=50.0, high_threshold=100.0)
        self.assertEqual(low_t, 50.0)
        self.assertEqual(high_t, 100.0)
        expected = np.array(
            [
                [NON_EDGE, NON_EDGE, NON_EDGE],
                [WEAK_EDGE, WEAK_EDGE, WEAK_EDGE],
                [STRONG_EDGE, STRONG_EDGE, STRONG_EDGE],
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(thresh, expected)

    def test_flat_zero_image_handled_cleanly(self) -> None:
        flat = np.full((32, 32), 100.0, dtype=np.float64)
        res = canny_edge_detector(flat)
        self.assertEqual(int(np.sum(res.edges)), 0)

    def test_hysteresis_traces_meandering_8_connected_chain_and_drops_isolated(self) -> None:
        """
        Tests that BFS hysteresis follows a weak edge chain moving UPWARD and
        LEFTWARD (which single-pass top-down loops fail on!), including diagonal
        8-connected hops, while removing unconnected weak islands.
        """
        grid = np.zeros((7, 7), dtype=np.uint8)

        # Strong seed at bottom-right (5, 5)
        grid[5, 5] = STRONG_EDGE
        # Connected weak chain going up-left diagonally, then up, then left
        connected_chain = [(4, 4), (3, 4), (2, 3), (1, 2), (1, 1)]
        for r, c in connected_chain:
            grid[r, c] = WEAK_EDGE

        # Isolated weak cluster in bottom-left (NOT connected to any strong pixel)
        isolated_cluster = [(5, 0), (5, 1), (6, 1)]
        for r, c in isolated_cluster:
            grid[r, c] = WEAK_EDGE

        final_edges = hysteresis(grid)

        self.assertEqual(final_edges[5, 5], STRONG_EDGE)
        for r, c in connected_chain:
            self.assertEqual(final_edges[r, c], STRONG_EDGE, f"Missed connected weak pixel {(r, c)}")
        for r, c in isolated_cluster:
            self.assertEqual(final_edges[r, c], NON_EDGE, f"Failed to drop isolated weak pixel {(r, c)}")


class TestEndToEndPipeline(unittest.TestCase):
    def test_end_to_end_grayscale_and_rgb(self) -> None:
        # Non-square grayscale image with clear square
        gray = np.zeros((80, 120), dtype=np.uint8)
        gray[20:60, 30:90] = 220
        res_g = canny_edge_detector(gray)
        self.assertEqual(res_g.mode, "grayscale")
        self.assertEqual(res_g.edges.shape, (80, 120))
        self.assertEqual(set(np.unique(res_g.edges)).issubset({0, 255}), True)
        self.assertGreater(int(np.sum(res_g.edges == 255)), 150)

        # Non-square RGB image with isoluminant colored square
        rgb = np.full((80, 120, 3), [128, 128, 128], dtype=np.uint8)
        rgb[20:60, 30:90] = [255, 80, 42]  # isoluminant red
        res_c = canny_edge_detector(rgb, color_method="di_zenzo")
        self.assertEqual(res_c.mode, "rgb")
        self.assertEqual(res_c.edges.shape, (80, 120))
        self.assertIsNotNone(res_c.channel_gradients)
        self.assertGreater(int(np.sum(res_c.edges == 255)), 150)

        # Grayscale version of the exact same isoluminant image should have ~0 edges
        res_iso_gray = canny_edge_detector(to_grayscale(rgb), low_threshold=20.0, high_threshold=60.0)
        self.assertEqual(int(np.sum(res_iso_gray.edges == 255)), 0)

    def test_rgb_on_replicated_grayscale_matches_grayscale_exactly(self) -> None:
        yy, xx = np.mgrid[0:64, 0:64]
        gray = np.where((yy - 32) ** 2 + (xx - 32) ** 2 <= 20**2, 230.0, 40.0)
        rgb = np.stack([gray, gray, gray], axis=-1)

        res_g = canny_edge_detector(gray)
        active = res_g.magnitude > 1e-6

        # max_channel is bit-for-bit identical in magnitude, orientation, and final edges
        res_max = canny_edge_detector(rgb, color_method="max_channel")
        np.testing.assert_allclose(res_max.magnitude, res_g.magnitude, atol=1e-12)
        np.testing.assert_array_equal(res_max.edges, res_g.edges)

        # di_zenzo and l2_norm scale magnitude by exact sqrt(3) and match orientations identically
        for method in ("di_zenzo", "l2_norm"):
            res_c = canny_edge_detector(rgb, color_method=method)
            np.testing.assert_allclose(res_c.magnitude, np.sqrt(3.0) * res_g.magnitude, atol=1e-11)
            np.testing.assert_array_equal(
                res_c.quantized_angle[active], res_g.quantized_angle[active]
            )
            self.assertEqual(int(np.sum(res_c.edges > 0)), int(np.sum(res_g.edges > 0)))

    def test_isoluminant_rgb_all_four_orientations(self) -> None:
        yy, xx = np.mgrid[0:80, 0:80]
        iso_red = np.array([255.0, 80.0, 42.0])   # Y = 127.99
        iso_green = np.array([40.0, 190.0, 40.0]) # Y = 128.05

        for mask in (xx >= 40, yy >= 40, xx + yy >= 80, xx - yy >= 0):
            rgb_iso = np.where(mask[..., None], iso_red, iso_green)
            for method in ("di_zenzo", "max_channel", "l2_norm"):
                res = canny_edge_detector(rgb_iso, color_method=method)
                self.assertGreater(int(np.sum(res.edges[5:-5, 5:-5] > 0)), 60)

    def test_robustness_scale_rgba_and_tiny_inputs(self) -> None:
        # [0, 1] float scale invariance
        gray = np.zeros((48, 48), dtype=np.float64)
        gray[12:36, 12:36] = 200.0
        np.testing.assert_array_equal(
            canny_edge_detector(gray).edges,
            canny_edge_detector(gray / 255.0).edges,
        )

        # RGBA (H, W, 4) and (H, W, 1) inputs handled cleanly
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[8:24, 8:24, :3] = [255, 80, 42]
        rgba[:, :, 3] = 255
        res_rgba = canny_edge_detector(rgba)
        self.assertEqual(res_rgba.mode, "rgb")
        self.assertGreater(int(np.sum(res_rgba.edges > 0)), 40)

        gray_3d = gray[:, :, None]
        np.testing.assert_array_equal(
            canny_edge_detector(gray).edges,
            canny_edge_detector(gray_3d).edges,
        )

        # Tiny images (1x1..3x3) and orthogonal RGB crossing edges (no NaNs)
        for shape in ((1, 1), (2, 2), (3, 3), (3, 3, 3)):
            tiny = np.zeros(shape, dtype=np.float64)
            tiny.flat[-1] = 255.0
            res_tiny = canny_edge_detector(tiny)
            self.assertEqual(res_tiny.edges.shape, shape[:2])

        cross = np.zeros((48, 48, 3), dtype=np.float64)
        cross[:, 24:, 0] = 255.0
        cross[24:, :, 1] = 255.0
        res_cross = canny_edge_detector(cross, color_method="di_zenzo")
        self.assertFalse(np.any(np.isnan(res_cross.magnitude)))
        self.assertFalse(np.any(np.isnan(res_cross.direction)))
        self.assertGreater(int(np.sum(res_cross.edges > 0)), 70)


if __name__ == "__main__":
    unittest.main()
