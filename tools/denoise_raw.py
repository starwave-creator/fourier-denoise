"""Denoise your own raw photo (DNG or ARW) with a Fourier filter in the VST domain.

What it does: reads the Bayer mosaic with rawpy, subtracts the black level
read from the file (per channel) and divides by (white - black), splits the
four Bayer planes, estimates a Poisson-Gaussian noise model for each plane
from the image itself, applies the generalized Anscombe transform, filters
each plane in the Fourier domain with the parameter chosen by SURE, applies
the exact unbiased inverse and writes the denoised planes (.npy) and a
before/after preview (PNG, mean of the four planes, gamma 1/2.2).

What it does not do: no demosaicking, white balance or colour processing; the
noise estimate from a single image is rough (it uses the quietest blocks at
each brightness), so the result is a demonstration, not a camera pipeline.

Usage:
    python tools/denoise_raw.py PHOTO.dng [--method wiener_white] [--crop 512] [--out DIR]

    --method   ideal, gaussian, butterworth or wiener_white (default wiener_white)
    --crop     process only a centred square of N plane pixels per side (faster)
    --out      output folder (default: next to the photo)
Requires: numpy, rawpy (pip install -r requirements-optional.txt).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fourier_denoise import config  # noqa: E402
from fourier_denoise.denoise import Domain, DomainPlane, sure_value  # noqa: E402
from fourier_denoise.filters_space import gaussian_blur, gaussian_kernel  # noqa: E402
from fourier_denoise.svg import png_gray  # noqa: E402

BLOCK = 16


def read_planes(path: str):
    """Four normalized Bayer planes (in mosaic order) and their colour names."""
    try:
        import rawpy
    except ImportError:
        sys.exit("rawpy is not installed: pip install -r requirements-optional.txt")
    with rawpy.imread(path) as raw:
        mosaic = raw.raw_image_visible.astype(np.float64)
        pattern = np.asarray(raw.raw_pattern)
        black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
        white = float(raw.white_level)
        desc = raw.color_desc.decode("ascii", "replace")
    planes, names = [], []
    for dy in range(2):
        for dx in range(2):
            ch = int(pattern[dy, dx])
            plane = mosaic[dy::2, dx::2]
            planes.append((plane - black[ch]) / (white - black[ch]))
            names.append(desc[ch] if ch < len(desc) else str(ch))
    h = min(p.shape[0] for p in planes)
    w = min(p.shape[1] for p in planes)
    return [p[:h, :w] for p in planes], names


def estimate_noise(plane: np.ndarray) -> tuple[float, float]:
    """Rough (a, b) of Var = a * mean + b: robust variance of a high-pass residual in bins of local brightness.

    The residual is the plane minus its Gaussian blur (sigma 1); its variance
    for white noise is `gain` times the noise variance. Pixels are grouped in
    20 quantile bins of the local mean (blur, sigma 2) and, in each bin, the
    variance is the squared normalized median absolute deviation, so that the
    few pixels on edges do not inflate it.
    """
    k = gaussian_kernel(1.0)
    k2 = np.outer(k, k)
    centre = k2.shape[0] // 2
    delta = np.zeros_like(k2)
    delta[centre, centre] = 1.0
    gain = float(np.sum((delta - k2) ** 2))  # variance of the high-pass output for unit white noise
    high = (plane - gaussian_blur(plane, 1.0)).ravel()
    mean = gaussian_blur(plane, 2.0).ravel()
    order = np.argsort(mean, kind="stable")
    xs, ys = [], []
    for part in np.array_split(order, 20):
        if part.size < 64:
            continue
        h = high[part]
        mad = float(np.median(np.abs(h - np.median(h))))
        xs.append(float(np.mean(mean[part])))
        ys.append((1.4826 * mad) ** 2 / gain)
    x, y = np.array(xs), np.array(ys)
    design = np.column_stack([x, np.ones_like(x)])
    a, b = np.linalg.lstsq(design, y, rcond=None)[0]
    if a <= 0:
        a, b = 1e-6, float(np.mean(y))
    return float(a), float(max(b, 1e-12))


def denoise_plane(plane: np.ndarray, a: float, b: float, method: str, seed: int) -> tuple[np.ndarray, tuple]:
    dom = Domain("vst", plane, a, b)
    dp = DomainPlane(dom.z, 1.0, None)
    eps = config.SURE_EPS
    probe = np.random.default_rng(np.random.SeedSequence([config.BASE_SEED, seed])).standard_normal(dom.z.shape)
    pert = DomainPlane(dom.z + eps * probe, 1.0, None)
    best = None
    for params in config.method_grid(method):
        out = dp.run_one(method, params)
        s = sure_value(dom.z, out, pert.run_one(method, params), probe, eps, dom.var_map)
        if best is None or s < best[0]:
            best = (s, params, out)
    return dom.inverse(best[2]), best[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo")
    parser.add_argument("--method", default="wiener_white", choices=["ideal", "gaussian", "butterworth", "wiener_white"])
    parser.add_argument("--crop", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    planes, names = read_planes(args.photo)
    if args.crop:
        h, w = planes[0].shape
        n = min(args.crop, h, w)
        y0, x0 = (h - n) // 2, (w - n) // 2
        planes = [p[y0:y0 + n, x0:x0 + n] for p in planes]
    out_dir = args.out or os.path.dirname(os.path.abspath(args.photo))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.photo))[0]
    result = []
    for i, (plane, name) in enumerate(zip(planes, names)):
        a, b = estimate_noise(plane)
        den, params = denoise_plane(plane, a, b, args.method, i)
        result.append(den)
        print(f"plane {i} ({name}): a = {a:.3g}, b = {b:.3g}, {args.method} parameter {params} chosen by SURE")
    np.save(os.path.join(out_dir, f"{stem}_denoised_planes.npy"), np.stack(result))
    before, after = np.mean(planes, axis=0), np.mean(result, axis=0)
    white = float(np.percentile(before, 99.5)) or 1.0
    png_gray(np.clip(np.concatenate([before, after], axis=1) / white, 0, 1) ** (1 / 2.2), os.path.join(out_dir, f"{stem}_before_after.png"))
    print(f"Written: {stem}_denoised_planes.npy and {stem}_before_after.png in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
