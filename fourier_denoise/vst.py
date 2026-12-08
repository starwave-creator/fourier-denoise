"""Generalized Anscombe transform (GAT) and its exact unbiased inverse.

Model: y = a * P + G with P ~ Poisson(lambda) and G ~ N(0, b). In units of
z = y / a the Gaussian part has variance s2 = b / a^2 and

    f(z) = 2 * sqrt(max(z + 3/8 + s2, 0))

has a variance close to 1. Applying the plain algebraic inverse of f to a
denoised value introduces a bias at low counts; the exact unbiased inverse
returns the lambda whose expected transformed value E[f(z) | lambda] equals
the denoised value (Makitalo and Foi, 2013). Here E[f | lambda] is tabulated
numerically: a Poisson sum over the counts and Gauss-Hermite quadrature for
the Gaussian part.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import GAT_HERMITE_NODES, GAT_LAMBDA_MAX


def gat_forward(y: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.asarray(y, dtype=np.float64) / a
    s2 = b / (a * a)
    return 2.0 * np.sqrt(np.maximum(z + 0.375 + s2, 0.0))


def gat_inverse_algebraic(d: np.ndarray, a: float, b: float) -> np.ndarray:
    s2 = b / (a * a)
    return a * ((np.asarray(d) / 2.0) ** 2 - 0.375 - s2)


def _log_factorials(kmax: int) -> np.ndarray:
    out = np.zeros(kmax + 1)
    out[1:] = np.cumsum(np.log(np.arange(1, kmax + 1)))
    return out


@lru_cache(maxsize=512)
def _table(s2_key: float) -> tuple[np.ndarray, np.ndarray]:
    """(lambda grid, E[f | lambda]) for the Gaussian variance s2 (in Poisson units)."""
    s2 = float(s2_key)
    lam = np.concatenate([np.linspace(0.0, 1.0, 201)[:-1], np.geomspace(1.0, GAT_LAMBDA_MAX, 1600)])
    kmax = int(GAT_LAMBDA_MAX + 12 * np.sqrt(GAT_LAMBDA_MAX) + 40)
    k = np.arange(kmax + 1, dtype=np.float64)
    nodes, weights = np.polynomial.hermite.hermgauss(GAT_HERMITE_NODES)
    if s2 > 0:
        g = np.sqrt(2.0 * s2) * nodes
        fk = (weights[None, :] * 2.0 * np.sqrt(np.maximum(k[:, None] + g[None, :] + 0.375 + s2, 0.0))).sum(axis=1) / np.sqrt(np.pi)
    else:
        fk = 2.0 * np.sqrt(k + 0.375)
    logfact = _log_factorials(kmax)
    with np.errstate(divide="ignore", invalid="ignore"):
        loglam = np.log(lam)
        logp = k[None, :] * loglam[:, None] - lam[:, None] - logfact[None, :]
    logp[0, :] = -np.inf
    logp[0, 0] = 0.0  # lambda = 0: all the mass at k = 0
    p = np.exp(logp)
    expected = p @ fk
    return lam, np.maximum.accumulate(expected)


def gat_inverse_unbiased(d: np.ndarray, a: float, b: float) -> np.ndarray:
    """Exact unbiased inverse of the GAT, returned in the units of y."""
    s2 = round(float(b / (a * a)), 10)
    lam, expected = _table(s2)
    d = np.asarray(d, dtype=np.float64)
    out = np.interp(d, expected, lam)
    above = d > expected[-1]
    if np.any(above):
        out[above] = (d[above] / 2.0) ** 2 - 0.125 - s2
    out[d <= expected[0]] = 0.0
    return a * out


def expected_gat(lam: np.ndarray, a: float, b: float) -> np.ndarray:
    """E[f(z) | lambda] from the table (used by the tests)."""
    s2 = round(float(b / (a * a)), 10)
    grid, expected = _table(s2)
    return np.interp(np.asarray(lam, dtype=np.float64), grid, expected)
