"""Running every method on one Bayer plane, in the linear or the VST domain.

A `DomainPlane` holds the plane in the working domain (z), the noise level
of that domain, the real FFT of the mirror extension and the two noise
spectra used by the Wiener filters. `run_all` yields the output of every
grid point of a method; `run_one` gives one parameter value.
"""

from __future__ import annotations

import numpy as np

from . import config
from .filters_freq import (
    Spectrum,
    butterworth_transfer,
    gaussian_transfer,
    ideal_transfer,
    interpolate_shape,
    mirror_factor,
    radial_profile,
    smooth_spectrum,
    wiener_transfer,
)
from .filters_space import gaussian_blur, median_filter, nlm
from .noise import noise_variance_map
from .vst import gat_forward, gat_inverse_unbiased
from .wavelets import wavelet_denoise


class Domain:
    """Forward and inverse maps of a domain for one plane, with the noise description it implies."""

    def __init__(self, name: str, y: np.ndarray, a_in: float, b_in: float):
        self.name = name
        self.a_in, self.b_in = a_in, b_in
        if name == "vst":
            self.z = gat_forward(y, a_in, b_in)
            self.var_map = np.ones_like(self.z)
            self.sigma2 = 1.0
        elif name == "linear":
            self.z = np.asarray(y, dtype=np.float64)
            self.var_map = noise_variance_map(self.z, a_in, b_in)
            self.sigma2 = float(self.var_map.mean())
        else:
            raise KeyError(name)

    def inverse(self, out: np.ndarray) -> np.ndarray:
        if self.name == "vst":
            return gat_inverse_unbiased(out, self.a_in, self.b_in)
        return out


class DomainPlane:
    def __init__(self, z: np.ndarray, sigma2: float, measured_shape: np.ndarray | None):
        self.z = z
        self.sigma2 = sigma2
        self.sigma = float(np.sqrt(sigma2))
        self.spec = Spectrum(z)
        self.mfac = mirror_factor(self.spec.ext_shape)
        self.power = smooth_spectrum(self.spec.periodogram(), self.spec.ext_shape, config.WIENER_SMOOTH_BINS)
        self.noise_white = sigma2 * self.mfac
        if measured_shape is not None:
            self.noise_measured = sigma2 * self.mfac * interpolate_shape(measured_shape, self.spec.ext_shape)
        else:
            self.noise_measured = self.noise_white

    # ------------------------------------------------------------------ single runs
    def run_one(self, method: str, params: tuple) -> np.ndarray:
        rho = self.spec.rho
        if method == "noisy":
            return self.z
        if method == "ideal":
            return self.spec.apply(ideal_transfer(rho, params[0]))
        if method == "gaussian":
            return self.spec.apply(gaussian_transfer(rho, params[0]))
        if method == "butterworth":
            return self.spec.apply(butterworth_transfer(rho, params[0], int(params[1])))
        if method == "wiener_measured":
            return self.spec.apply(wiener_transfer(self.power, self.noise_measured, params[0]))
        if method == "wiener_white":
            return self.spec.apply(wiener_transfer(self.power, self.noise_white, params[0]))
        if method == "blur":
            return gaussian_blur(self.z, params[0])
        if method == "median":
            return median_filter(self.z, int(params[0]))
        if method == "nlm":
            p, s, c = params
            return nlm(self.z, self.sigma, int(p), int(s), [c])[c]
        if method == "wavelet_haar":
            return wavelet_denoise(self.z, self.sigma, "haar", int(params[0]))
        if method == "wavelet_d4":
            return wavelet_denoise(self.z, self.sigma, "d4", int(params[0]))
        raise KeyError(method)

    def run_all(self, method: str):
        """Yield (params, output) for every grid point of the method."""
        if method == "nlm":
            for p in config.NLM_PATCHES:
                for s in config.NLM_SEARCH:
                    outs = nlm(self.z, self.sigma, p, s, list(config.NLM_FACTORS))
                    for c in config.NLM_FACTORS:
                        yield (p, s, c), outs[c]
            return
        for params in config.method_grid(method):
            yield params, self.run_one(method, params)

    # ------------------------------------------------------------------ physical cut
    def physical_rho(self) -> float:
        """Smallest rho where the whitened input power falls to twice the noise power (signal = noise)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            whitened = np.where(self.mfac > 0, self.spec.periodogram() / self.mfac, np.nan)
        ok = np.isfinite(whitened)
        centers, prof = radial_profile(np.where(ok, whitened, 0.0), self.spec.rho, config.PHYSICAL_BINS, weights=ok.astype(np.float64))
        k = config.PHYSICAL_SMOOTH
        padded = np.concatenate([np.full(k // 2, prof[0]), prof, np.full(k // 2, prof[-1])])
        smooth = np.convolve(padded, np.ones(k) / k, mode="valid")
        below = np.nonzero(smooth <= 2.0 * self.sigma2)[0]
        return float(centers[below[0]]) if below.size else 0.5

    def physical_params(self) -> dict:
        rho = max(self.physical_rho(), 1e-3)
        sigma = float(np.sqrt(np.log(2.0) / (2.0 * np.pi**2 * rho**2)))
        return {
            "rho": rho,
            "ideal": (rho,),
            "gaussian": (sigma,),
            "butterworth": (rho, config.PHYSICAL_BUTTERWORTH_ORDER),
            "wiener_measured": (1.0,),
            "wiener_white": (1.0,),
        }


def sure_value(z: np.ndarray, out: np.ndarray, out_perturbed: np.ndarray, probe: np.ndarray, eps: float, var_map: np.ndarray) -> float:
    """Monte-Carlo SURE per pixel: (||f(z) - z||^2 - sum v + 2 sum v b (f(z + eps b) - f(z)) / eps) / N."""
    n = z.size
    fit = float(np.sum((out - z) ** 2))
    div = float(np.sum(var_map * probe * (out_perturbed - out))) / eps
    return (fit - float(np.sum(var_map)) + 2.0 * div) / n
