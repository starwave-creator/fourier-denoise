"""Transforms: own FFT against numpy.fft, mirror-extension noise factor, convolution theorem, wavelets."""

import unittest

import numpy as np

from fourier_denoise.config import rng
from fourier_denoise.fft import fft2_radix2, fft_radix2, ifft2_radix2
from fourier_denoise.filters_freq import Spectrum, gaussian_transfer, interpolate_shape, mirror_extend, mirror_factor
from fourier_denoise.filters_space import gaussian_blur
from fourier_denoise.wavelets import dwt2, idwt2, wavelet_denoise


class TestOwnFFT(unittest.TestCase):
    def test_fft2_matches_numpy(self):
        x = rng("tests", 1).standard_normal((256, 256))
        ref = np.fft.fft2(x)
        own = fft2_radix2(x)
        # PROTOCOL.md, Section 12: max abs error <= 1e-9 * max |X|.
        self.assertLessEqual(np.max(np.abs(own - ref)), 1e-9 * np.max(np.abs(ref)))

    def test_inverse_round_trip(self):
        x = rng("tests", 2).standard_normal((64, 128))
        self.assertLess(np.max(np.abs(ifft2_radix2(fft2_radix2(x)).real - x)), 1e-12)

    def test_1d_complex(self):
        x = rng("tests", 3).standard_normal(32) + 1j * rng("tests", 4).standard_normal(32)
        np.testing.assert_allclose(fft_radix2(x), np.fft.fft(x), atol=1e-12)

    def test_rejects_non_power_of_two(self):
        with self.assertRaises(ValueError):
            fft_radix2(np.zeros(12))


class TestMirrorExtension(unittest.TestCase):
    def test_extension_is_symmetric(self):
        x = rng("tests", 5).standard_normal((8, 8))
        e = mirror_extend(x)
        np.testing.assert_array_equal(e[:8, 8:], x[:, ::-1])
        np.testing.assert_array_equal(e[8:, :8], x[::-1, :])

    def test_white_noise_factor(self):
        g = rng("tests", 6)
        acc = None
        for _ in range(200):
            p = Spectrum(g.standard_normal((32, 32))).periodogram()
            acc = p if acc is None else acc + p
        mean = acc / 200
        m = mirror_factor((64, 64))
        ok = m > 0
        ratio = mean[ok] / m[ok]
        self.assertLess(abs(float(np.mean(ratio)) - 1.0), 0.02)
        self.assertLess(float(np.max(mean[~ok])), 1e-20)

    def test_interpolate_flat_shape(self):
        s = interpolate_shape(np.ones((16, 16)), (32, 32))
        np.testing.assert_allclose(s, 1.0)


class TestConvolutionTheorem(unittest.TestCase):
    def test_gaussian_lowpass_equals_gaussian_blur(self):
        x = rng("tests", 7).random((128, 128))
        spec = Spectrum(x)
        for sigma in (1.5, 2.0, 3.0):
            freq = spec.apply(gaussian_transfer(spec.rho, sigma))
            space = gaussian_blur(x, sigma)
            diff = freq - space
            # PROTOCOL.md, Section 12: max <= 1e-3, RMS <= 1e-4 (data in [0, 1]).
            self.assertLessEqual(float(np.max(np.abs(diff))), 1e-3, sigma)
            self.assertLessEqual(float(np.sqrt(np.mean(diff**2))), 1e-4, sigma)


class TestWavelets(unittest.TestCase):
    def test_perfect_reconstruction(self):
        x = rng("tests", 8).standard_normal((64, 64))
        for name in ("haar", "d4"):
            a, d = dwt2(x, name, 3)
            np.testing.assert_allclose(idwt2(a, d, name), x, atol=1e-10)

    def test_orthonormal_energy(self):
        x = rng("tests", 9).standard_normal((32, 32))
        a, d = dwt2(x, "d4", 2)
        energy = np.sum(a**2) + sum(np.sum(b**2) for lvl in d for b in lvl)
        self.assertAlmostEqual(float(energy), float(np.sum(x**2)), places=8)

    def test_shrinkage_reduces_error(self):
        g = rng("tests", 10)
        clean = np.kron(np.array([[0.2, 0.6], [0.4, 0.1]]), np.ones((32, 32)))
        noisy = clean + 0.05 * g.standard_normal(clean.shape)
        out = wavelet_denoise(noisy, 0.05, "haar", 3)
        self.assertLess(np.mean((out - clean) ** 2), 0.5 * np.mean((noisy - clean) ** 2))


if __name__ == "__main__":
    unittest.main()
