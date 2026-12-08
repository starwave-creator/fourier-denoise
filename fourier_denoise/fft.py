"""A reference 2-D discrete Fourier transform: iterative radix-2 Cooley-Tukey.

It exists to show and test the transform; the rest of the package uses
numpy.fft for speed. Sizes must be powers of two.

Forward transform: X[k] = sum_n x[n] exp(-2 pi i k n / N), the same
convention as numpy.fft.fft.
"""

from __future__ import annotations

import numpy as np


def _bit_reverse_indices(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft_radix2(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """1-D FFT along the last axis (any leading shape), iterative and in place on a copy."""
    a = np.asarray(x, dtype=np.complex128)
    n = a.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError("length must be a power of two")
    a = a[..., _bit_reverse_indices(n)].copy()
    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        twiddle = np.exp(sign * 2j * np.pi * np.arange(half) / size)
        blocks = a.reshape(a.shape[:-1] + (n // size, size))
        even = blocks[..., :half].copy()
        odd = blocks[..., half:] * twiddle
        blocks[..., :half] = even + odd
        blocks[..., half:] = even - odd
        a = blocks.reshape(a.shape)
        size *= 2
    if inverse:
        a = a / n
    return a


def fft2_radix2(x: np.ndarray) -> np.ndarray:
    """2-D FFT: rows, then columns."""
    rows = fft_radix2(np.asarray(x))
    return np.swapaxes(fft_radix2(np.swapaxes(rows, -1, -2)), -1, -2)


def ifft2_radix2(x: np.ndarray) -> np.ndarray:
    rows = fft_radix2(np.asarray(x), inverse=True)
    return np.swapaxes(fft_radix2(np.swapaxes(rows, -1, -2), inverse=True), -1, -2)
