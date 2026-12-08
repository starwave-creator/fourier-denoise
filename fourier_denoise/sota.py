"""Comparison 10: published state-of-the-art figures, quoted from their sources and never recomputed.

These numbers come from other images, other noise and other pipelines; they
are listed for orientation only and are not comparable one to one with the
results of this study (PROTOCOL.md, Section 10, item 10).
"""

QUOTED = [
    {
        "method": "SID: end-to-end convolutional network, raw input to sRGB output",
        "source": "C. Chen, Q. Chen, J. Xu and V. Koltun, \"Learning to see in the dark,\" CVPR 2018",
        "data": "Full Sony alpha 7S II test set of SID (all exposure ratios), full-resolution images",
        "metric_domain": "sRGB output of the whole processing pipeline, compared with the long exposure processed by a conventional pipeline",
        "psnr_db": 28.88,
        "ssim": 0.787,
    },
    {
        "method": "BM3D: block matching and 3-D collaborative filtering",
        "source": "K. Dabov, A. Foi, V. Katkovnik and K. Egiazarian, \"Image denoising by sparse 3-D transform-domain collaborative filtering,\" IEEE Trans. Image Process., 2007",
        "data": "Grayscale test image Lena (512 x 512) with additive white Gaussian noise, sigma = 25 on the 0-255 scale",
        "metric_domain": "8-bit grayscale intensities, synthetic white Gaussian noise of known level",
        "psnr_db": 32.08,
        "ssim": None,
    },
]

NOTE = ("Not comparable one to one: different images, noise that is synthetic (BM3D) or real but processed to sRGB (SID), "
        "and metrics computed in a different domain. This study measures PSNR on linear raw Bayer planes of {n} crops "
        "of 512 x 512 sensor pixels; its numbers can only be compared among the methods it runs.")


def state_of_the_art(n_crops: int) -> dict:
    return {"quoted": QUOTED, "note": NOTE.format(n=n_crops)}
