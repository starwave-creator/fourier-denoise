"""fourier-denoise: a compact study of frequency-domain denoising on raw low-light images.

The package removes noise from raw Bayer planes by attenuating spatial
frequencies (ideal, Gaussian, Butterworth and Wiener filters), and compares
those filters with spatial filters (Gaussian blur, median, non-local means)
and wavelet shrinkage, with and without a variance-stabilizing transform.

Everything is plain NumPy. No learned model is used anywhere.
"""

__version__ = "1.0.0"
