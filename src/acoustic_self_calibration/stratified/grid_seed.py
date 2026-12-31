"""Recover a rectangular array from range differences and occupied grid slots."""

from __future__ import annotations

import numpy as np

from ..array_configuration import ArrayConfiguration


def _axis(effects: np.ndarray, labels: np.ndarray, equal: bool):
    # With the reference slot at zero the axis effect is x² - 2 X x.
    # Subtracting its event mean leaves a rank-one matrix proportional to x.
    if equal:
        direction = labels.astype(float)
        direction /= np.linalg.norm(direction)
    else:
        _, singular, vt = np.linalg.svd(effects - effects.mean(axis=0), full_matrices=False)
        if singular[0] <= np.finfo(float).eps * np.linalg.norm(effects):
            raise ValueError("unobservable grid axis")
        direction = vt[0]
        if direction[-1] < direction[0]:
            direction = -direction
    if np.any(np.diff(direction) <= 0):
        raise ValueError("inconsistent grid ordering")
    scale, _, rank, _ = np.linalg.lstsq(
        np.column_stack((direction**2, direction)), effects.mean(axis=0), rcond=None
    )
    if rank < 2 or scale[0] <= 0:
        raise ValueError("unobservable grid scale")
    positions = np.sqrt(scale[0]) * direction
    projection = (positions**2 - effects) @ positions / (2 * scale[0])
    return positions, projection


def initialize_grid(
    delays_m: np.ndarray, microphone_ids: tuple[int, ...], configuration: ArrayConfiguration
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate both unknown axes without assuming an aperture or a complete grid.

    For each event, squared range differences d² + 2rd are additive row
    and column effects. Projecting away those effects gives a scalar equation
    for the reference range r. Only cycles of occupied slots supply this
    information. A disconnected or acyclic grid needs a different initializer.
    """
    delays_m = np.asarray(delays_m, dtype=float)
    if (
        delays_m.ndim != 2
        or delays_m.shape[1] != len(microphone_ids)
        or len(delays_m) < 2
        or not np.isfinite(delays_m).all()
    ):
        raise ValueError("expected complete event-by-microphone range differences")
    configuration.validate_ids(microphone_ids)
    if configuration.name != "grid" or configuration.metric_ambiguity_reason() is not None:
        raise ValueError("requires at least three rows and columns")
    slots = {i: (c, r) for i, r, c in configuration.grid_slots}
    indices = np.asarray([slots[i] for i in microphone_ids])
    labels, design = [], []
    for axis in indices.T:
        values, groups = np.unique(axis, return_inverse=True)
        labels.append((values - axis[0], groups))
        design.append(np.eye(len(values))[groups])
    # Choose the first input microphone as origin on both axes. The two
    # zero effects are omitted so the remaining columns are independent.
    basis = np.column_stack([a[:, a[0] == 0] for a in design])
    if len(basis) <= basis.shape[1] + 1 or np.linalg.matrix_rank(basis) != basis.shape[1]:
        raise ValueError("insufficient grid connectivity")
    d = delays_m - delays_m[:, :1]
    inverse = np.linalg.pinv(basis)
    perpendicular = d - (d @ inverse.T) @ basis.T
    strength = np.sum(perpendicular**2, axis=1)
    if np.any(strength <= np.finfo(float).eps * np.sum(d**2, axis=1)):
        raise ValueError("unobservable grid reference range")
    ranges = -np.sum(perpendicular * d**2, axis=1) / (2 * strength)
    if np.any(ranges + d.min(axis=1) <= 0):
        raise ValueError("nonpositive grid range")
    effects = (d * (d + 2 * ranges[:, None])) @ inverse.T
    mics = np.zeros((len(microphone_ids), 3))
    sources = np.zeros((len(d), 3))
    offset = 0
    for axis, ((values, groups), equal) in enumerate(
        zip(
            labels,
            (configuration.equal_column_spacing, configuration.equal_row_spacing),
            strict=True,
        )
    ):
        block = np.zeros((len(d), len(values)))
        block[:, values != 0] = effects[:, offset : offset + len(values) - 1]
        offset += len(values) - 1
        positions, sources[:, axis] = _axis(block, values, equal)
        mics[:, axis] = positions[groups]
    # Keep a noisy starting point off the zero-height stationary boundary.
    sources[:, 2] = np.sqrt(
        np.maximum(
            ranges**2 - np.sum(sources[:, :2] ** 2, axis=1), (0.01 * np.ptp(d, axis=1).max()) ** 2
        )
    )
    return mics, sources
