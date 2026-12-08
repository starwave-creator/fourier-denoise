"""Resumable sweep helpers, figure writers and the raw-photo tool (on synthetic data, without rawpy)."""

import importlib.util
import os
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from fourier_denoise import config
from fourier_denoise.pipeline import parse_rows, partial_is_valid
from fourier_denoise.study import ROW_FIELDS, expected_rows_per_crop
from fourier_denoise.svg import Svg, nice_ticks, png_gray
from fourier_denoise.synthetic import poisson_gaussian, scene

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPipeline(unittest.TestCase):
    def test_expected_rows(self):
        grid = sum(len(config.method_grid(m)) for m in config.ALL_METHODS)
        self.assertEqual(grid, 153)
        self.assertEqual(expected_rows_per_crop(), 4 * (1 + 2 * (grid + 4)))

    def test_missing_partial_is_not_valid(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(partial_is_valid(Path(d), "nothing"))

    def test_parse_rows_types(self):
        row = ["c", "s", "100", "250", "1", "vst", "ideal", "0.1", "grid"] + ["1.5"] * 15 + [""]
        self.assertEqual(len(row), len(ROW_FIELDS))
        typed = parse_rows([row])[0]
        self.assertEqual(typed[2], 100)
        self.assertEqual(typed[9], 1.5)
        self.assertTrue(np.isnan(typed[-1]))


class TestWriters(unittest.TestCase):
    def test_svg_is_deterministic(self):
        def build():
            s = Svg(100, 50, "t", "d")
            s.line(0, 0, 10.004, 5)
            s.text(1, 2, "a < b")
            return s.to_string()

        self.assertEqual(build(), build())
        self.assertIn("a &lt; b", build())
        self.assertIn('x2="10"', build())

    def test_nice_ticks(self):
        self.assertEqual(nice_ticks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1.0])

    def test_png_header_and_pixels(self):
        img = np.linspace(0, 1, 12).reshape(3, 4)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.png")
            png_gray(img, path)
            data = open(path, "rb").read()
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        idat = data.index(b"IDAT")
        length = int.from_bytes(data[idat - 4:idat], "big")
        raw = zlib.decompress(data[idat + 4:idat + 4 + length])
        self.assertEqual(len(raw), 3 * (1 + 4))
        self.assertEqual(raw[1], 0)
        self.assertEqual(raw[-1], 255)


class TestRawTool(unittest.TestCase):
    def test_noise_estimate_and_denoising(self):
        tool = load_tool("denoise_raw")
        a, b = 1e-3, 4e-6
        # Noise estimate on a smooth image (the estimator assumes most pixels are not on fine texture).
        yy, xx = np.mgrid[0:256, 0:256] / 256.0
        smooth = 0.01 + 0.15 * (xx + yy) / 2 + 0.01 * np.sin(2 * np.pi * 3 * xx)
        a_hat, b_hat = tool.estimate_noise(poisson_gaussian(smooth, a, b, seed_extra=7))
        self.assertLess(abs(a_hat / a - 1.0), 0.2)
        # Denoising the synthetic scene with the known model.
        clean = scene(256) * 0.2
        noisy = poisson_gaussian(clean, a, b, seed_extra=8)
        den, params = tool.denoise_plane(noisy, a, b, "wiener_white", 0)
        mse_in = float(np.mean((noisy - clean) ** 2))
        mse_out = float(np.mean((den - clean) ** 2))
        self.assertLess(mse_out, 0.8 * mse_in)  # at least about 1 dB better than the input


if __name__ == "__main__":
    unittest.main()
