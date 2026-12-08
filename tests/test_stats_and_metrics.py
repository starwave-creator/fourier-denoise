"""Statistics (Wilcoxon, Holm, bootstrap, KS, Spearman), metrics and the alignment audit."""

import unittest

import numpy as np

from fourier_denoise.align import phase_correlation
from fourier_denoise.config import rng
from fourier_denoise.metrics import band_energy, psnr_from_mse, ssim
from fourier_denoise.stats import cluster_bootstrap, holm, ks_two_sample, spearman_permutation, wilcoxon_exact
from fourier_denoise.synthetic import scene


class TestWilcoxon(unittest.TestCase):
    def test_all_positive_twelve(self):
        r = wilcoxon_exact(np.arange(1, 13, dtype=float))
        self.assertAlmostEqual(r["p"], 2.0 / 4096.0)
        self.assertEqual(r["rank_biserial"], 1.0)

    def test_symmetric_case(self):
        r = wilcoxon_exact(np.array([1.0, -1.0, 2.0, -2.0]))
        self.assertEqual(r["p"], 1.0)

    def test_matches_scipy_when_available(self):
        try:
            from scipy.stats import wilcoxon
        except ImportError:
            self.skipTest("SciPy is not installed (optional cross-check)")
        d = rng("tests", 30).normal(0.3, 1.0, size=11)
        self.assertAlmostEqual(wilcoxon_exact(d)["p"], float(wilcoxon(d, method="exact").pvalue), places=10)


class TestHolm(unittest.TestCase):
    def test_known_values(self):
        for got, want in zip(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, want, places=12)


class TestBootstrap(unittest.TestCase):
    def test_deterministic_and_covers_mean(self):
        vals = np.array([1.0, 1.2, 0.8, 1.1, 2.0, 2.1, 1.9, 2.2])
        scenes = ["a"] * 4 + ["b"] * 4
        r1 = cluster_bootstrap(vals, scenes, tag=1, resamples=2000)
        r2 = cluster_bootstrap(vals, scenes, tag=1, resamples=2000)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1["low"], r1["mean"])
        self.assertGreaterEqual(r1["high"], r1["mean"])


class TestKS(unittest.TestCase):
    def test_same_distribution_small_d(self):
        g = rng("tests", 31)
        r = ks_two_sample(g.standard_normal(20_000), g.standard_normal(20_000))
        self.assertLess(r["d"], 0.03)
        self.assertGreater(r["p"], 0.001)

    def test_shifted_distribution(self):
        g = rng("tests", 32)
        r = ks_two_sample(g.standard_normal(5_000), g.standard_normal(5_000) + 0.5)
        self.assertGreater(r["d"], 0.1)
        self.assertLess(r["p"], 1e-6)


class TestSpearman(unittest.TestCase):
    def test_monotone(self):
        r = spearman_permutation(np.arange(10.0), np.arange(10.0) ** 2, tag=1, permutations=2000)
        self.assertAlmostEqual(r["rho"], 1.0)
        self.assertLess(r["p_one_sided"], 0.01)


class TestMetrics(unittest.TestCase):
    def test_psnr(self):
        self.assertAlmostEqual(float(psnr_from_mse(1e-4)), 40.0)

    def test_ssim_identity(self):
        x = scene(64)
        self.assertAlmostEqual(ssim(x, x, 0.6), 1.0, places=12)

    def test_band_energy_sums_to_total(self):
        e = rng("tests", 33).standard_normal((64, 64))
        self.assertAlmostEqual(float(band_energy(e).sum()), float(np.sum(np.abs(np.fft.fft2(e)) ** 2)), delta=1e-6)


class TestAlignment(unittest.TestCase):
    def test_detects_integer_shift(self):
        x = scene(128)
        dy, dx, _ = phase_correlation(np.roll(x, (3, -2), axis=(0, 1)), x)
        self.assertAlmostEqual(dy, 3.0, delta=0.15)
        self.assertAlmostEqual(dx, -2.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
