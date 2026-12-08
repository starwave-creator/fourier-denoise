"""Noise model calibration, the generalized Anscombe transform and the Wiener filter on the synthetic scene."""

import unittest

import numpy as np

from fourier_denoise.config import rng
from fourier_denoise.denoise import DomainPlane
from fourier_denoise.metrics import psnr_from_mse
from fourier_denoise.noise import calibration_bins, fit_gain, fit_gain_offset, fit_model, synthetic_short
from fourier_denoise.synthetic import scene, white_gaussian
from fourier_denoise.vst import expected_gat, gat_forward, gat_inverse_algebraic, gat_inverse_unbiased


class TestAnscombe(unittest.TestCase):
    def test_algebraic_round_trip(self):
        y = np.linspace(0.0, 1.0, 1001)
        for a, b in ((1e-3, 1e-7), (2e-2, 4e-4), (0.5, 0.0)):
            back = gat_inverse_algebraic(gat_forward(y, a, b), a, b)
            # PROTOCOL.md, Section 12: exact to 1e-12.
            self.assertLess(float(np.max(np.abs(back - y))), 1e-12)

    def test_unbiased_inverse_recovers_lambda(self):
        g = rng("tests", 20)
        a, b = 1.0, 0.8  # Poisson units with a Gaussian variance of 0.8
        for lam in (1.0, 3.0, 10.0, 40.0):
            z = a * g.poisson(lam, size=400_000) + g.normal(0.0, np.sqrt(b), size=400_000)
            d = float(np.mean(gat_forward(z, a, b)))
            back = float(gat_inverse_unbiased(np.array([d]), a, b)[0])
            # PROTOCOL.md, Section 12: within 1 % for lambda >= 1.
            self.assertLess(abs(back - lam) / lam, 0.01, lam)

    def test_expected_value_is_monotonic(self):
        lam = np.linspace(0.0, 150.0, 500)
        e = expected_gat(lam, 1.0, 0.3)
        self.assertTrue(np.all(np.diff(e) >= 0))

    def test_stabilized_variance_near_one(self):
        g = rng("tests", 21)
        a, b = 0.01, 0.01**2 * 2.0
        for mu in (0.05, 0.2, 0.6):
            y = a * g.poisson(mu / a, size=200_000) + g.normal(0.0, np.sqrt(b), size=200_000)
            self.assertLess(abs(float(np.var(gat_forward(y, a, b))) - 1.0), 0.05, mu)


class TestCalibration(unittest.TestCase):
    def test_recovers_known_parameters(self):
        """Synthetic pairs from a known model: alpha within 5 %, read-noise variance within 10 % (PROTOCOL.md, Section 12)."""
        true = np.array([[2.0e-6, 3.0e-7, 1.5e-13]] * 4)
        g = rng("tests", 22)
        base = scene(256)
        scene_data, masks = [], {}
        for i, (iso, k) in enumerate(((250, 100.0), (800, 250.0), (2000, 300.0), (6400, 100.0), (500, 250.0), (4000, 300.0))):
            crops = []
            for j in range(2):
                long_ = np.stack([base * (0.6 + 0.2 * c) * (1.0 + 0.3 * j) for c in range(4)])
                short = np.empty_like(long_)
                for c in range(4):
                    a = true[c, 0] * iso
                    b = true[c, 1] + true[c, 2] * iso**2
                    short[c] = synthetic_short(long_[c] / k, a, b, g)
                cid = f"s{i}_{j}"
                crops.append({"crop_id": cid, "short": short, "long": long_})
                masks[cid] = np.zeros(base.shape, dtype=bool)
            shorts = [p for c in crops for p in c["short"]]
            longs = [p for c in crops for p in c["long"]]
            kk = fit_gain(shorts, longs)
            self.assertLess(abs(kk / k - 1.0), 0.03)
            # With a black offset of -2e-4 added to every plane, the joint fit recovers both the gain and the offset.
            ko, offsets = fit_gain_offset([s - 2e-4 for s in shorts], longs, [p for _ in crops for p in range(4)])
            self.assertLess(abs(ko / k - 1.0), 0.03)
            np.testing.assert_allclose(offsets, -2e-4, atol=5e-5)
            scene_data.append({"scene": str(i), "iso": iso, "k": k, "crops": crops})
        params = fit_model(calibration_bins(scene_data, masks))
        for c in range(4):
            self.assertLess(abs(params[c, 0] / true[c, 0] - 1.0), 0.05)
            for iso in (250, 6400):
                read_true = true[c, 1] + true[c, 2] * iso**2
                read_fit = params[c, 1] + params[c, 2] * iso**2
                self.assertLess(abs(read_fit / read_true - 1.0), 0.10, (c, iso))


class TestWienerSynthetic(unittest.TestCase):
    def test_white_wiener_gains_three_db(self):
        clean = scene(256)
        sigma = 0.1  # strong noise, as in the low-light inputs
        noisy = white_gaussian(clean, sigma)
        plane = DomainPlane(noisy, sigma * sigma, None)
        out = plane.run_one("wiener_white", (1.0,))
        gain = psnr_from_mse(np.mean((out - clean) ** 2)) - psnr_from_mse(np.mean((noisy - clean) ** 2))
        # PROTOCOL.md, Section 12: at least 3 dB.
        self.assertGreaterEqual(float(gain), 3.0)


if __name__ == "__main__":
    unittest.main()
