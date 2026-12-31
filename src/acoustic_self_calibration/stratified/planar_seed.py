"""Planar initialization from complete fitting events and all receivers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .factorization import factor_corrected_ranges
from .planar import upgrade_metric_planar


def initialize_planar(delays_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover a metric seed from an event-by-receiver matrix of relative ranges.

    Each event may have an arbitrary common offset. Only fitting events belong
    here. The caller must still check independent observations and fit uncertainty.
    """
    delays = np.asarray(delays_m, dtype=float)
    if delays.ndim != 2 or not np.isfinite(delays).all():
        raise ValueError("relative ranges must be a complete finite matrix")
    events, receivers = delays.shape
    # Removing emission times leaves M-1 observations per event. The
    # receiver plane has 2M-3 free coordinates, plus three per source.
    if events < 4 or receivers < 6 or events * (receivers - 4) < 2 * receivers - 3:
        raise ValueError("insufficient observations for a planar seed")
    scale = float(np.ptp(delays, axis=1).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("no measurable delay spread")

    # Work in units of the observed spread. A mean arrival reference treats
    # every channel symmetrically, even when the input used a reference star.
    delta = (delays - delays.mean(axis=1, keepdims=True)) / scale
    lower = -delta.min(axis=1)

    def residual(ranges: np.ndarray) -> np.ndarray:
        # Double centering squared ranges cancels the source-only and
        # receiver-only terms, leaving a rank-two cross Gram matrix. Divide
        # by range because squaring amplifies noise at distant sources.
        squared = delta * (delta + 2 * ranges[:, None])
        squared -= squared.mean(axis=1, keepdims=True)
        squared -= squared.mean(axis=0)
        basis = np.linalg.svd(squared, full_matrices=False)[2][:2]
        remainder = squared - (squared @ basis.T) @ basis
        return (remainder / np.maximum(ranges[:, None], 1e-12)).ravel()

    profile = least_squares(residual, lower + 1, bounds=(lower, np.inf), max_nfev=100, gtol=1e-12)
    if not profile.success or not np.all(np.isfinite(profile.x)):
        raise ValueError("planar range profile did not converge")
    if np.linalg.matrix_rank(profile.jac) < events:
        raise ValueError("unidentifiable planar event ranges")
    corrected = ((delta + profile.x[:, None]) * scale).T
    if np.any(corrected <= 0):
        raise ValueError("planar seed requires strictly positive ranges")
    factorization = factor_corrected_ranges(corrected, dimension=2)
    metric = upgrade_metric_planar(factorization, corrected, acceptance_rms_m=5e-3)
    if metric.status != "solved" or len(metric.candidates) != 1:
        raise ValueError(f"no unique planar metric seed: {metric.diagnostics.reasons}")
    candidate = metric.candidates[0]
    if metric.diagnostics.near_zero_height_count:
        raise ValueError("planar seed requires positive source heights")
    return candidate.microphone_positions_m, np.column_stack(
        [candidate.source_projected_positions_m, candidate.source_unsigned_heights_m]
    )
