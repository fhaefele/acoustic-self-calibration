"""Regularized effective arrival shifts for complete synchronized observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..measurements import EventTDOAMeasurements
from .robustness import covariance_whitener


@dataclass(frozen=True)
class ArrivalTiming:
    """Profile out one constant shift per microphone, with zero mean across channels.

    In independent contrasts of equal-variance arrivals the joint squared loss is
    sum_e ||r_e + U b||² + ||b||², where r is prediction minus observation and
    U has orthonormal rows perpendicular to the all-ones vector. Both shifts b
    and arrivals have the same assumed scale. Eliminating b divides the squared
    loss of the across-event mean by N+1, leaving other components unchanged.
    """

    event_count: int
    whitener: np.ndarray
    contrasts: np.ndarray
    sigma_s: float

    @classmethod
    def from_measurements(
        cls, measurements: EventTDOAMeasurements, mask: np.ndarray
    ) -> ArrivalTiming:
        incidence = measurements.pair_incidence_matrix()
        transform = covariance_whitener(incidence @ incidence.T)
        # One pooled arrival scale sets the units of the objective and local
        # uncertainty. It does not change the ratio of penalty to data loss.
        if measurements.covariance_s2 is None:
            variance = np.median(measurements.sigma_s[mask] ** 2) / 2
        else:
            covariance = transform @ measurements.covariance_s2[mask] @ transform.T
            variance = np.median(np.trace(covariance, axis1=1, axis2=2)) / len(transform)
        sigma = float(np.sqrt(variance))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("timing refinement requires positive arrival variance")
        return cls(int(mask.sum()), transform / sigma, transform @ incidence, sigma)

    def profile(self, values: np.ndarray) -> np.ndarray:
        """Apply the same square root of the profiled loss to residuals and Jacobians."""
        blocks = values.reshape(self.event_count, len(self.contrasts), *values.shape[1:])
        scale = 1 - 1 / np.sqrt(self.event_count + 1)
        return (blocks - scale * blocks.mean(axis=0)).reshape(values.shape)

    def offsets_s(self, unprofiled_residual: np.ndarray) -> np.ndarray:
        total = unprofiled_residual.reshape(self.event_count, -1).sum(axis=0)
        return -self.sigma_s * (self.contrasts.T @ total) / (self.event_count + 1)
