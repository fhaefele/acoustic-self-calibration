"""Range initialization from two declared, intersecting microphone lines."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from ..array_configuration import ArrayConfiguration


def _arm_profile(
    delta: np.ndarray, base_delta: np.ndarray, ranges: np.ndarray, *, derivative: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Residual after removing one arm's best rank-one centered component.

    If a microphone is at signed distance a along an arm from its local base,
    the squared range difference W is a² - 2 a p, with p the projection of
    the source relative to the same base. Centering W over events eliminates
    a², leaving an outer product with right singular vector proportional to a.
    """
    base_ranges = ranges + base_delta
    w = delta * (delta + 2 * base_ranges[:, None])
    centered = w - w.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    v = vectors[:, -1]
    projected = centered @ v
    error = centered - np.outer(projected, v)
    if not derivative:
        return w, v, error, None

    # Differentiate the dominant eigenvector of G = centered.T @ centered.
    # dv = (lambda I - G)^+ dG v. Each range changes only one row of W,
    # and centering that row cancels in dG because centered has zero mean.
    gaps = values[-1] - values[:-1]
    if gaps[-1] <= np.finfo(float).eps * values[-1]:
        raise ValueError("arm has no distinct projected direction")
    other = vectors[:, :-1]
    inverse = (other / gaps) @ other.T
    dw = 2 * delta
    dv = (centered * (dw @ v)[:, None] + dw * projected[:, None]) @ inverse
    center = np.eye(len(ranges)) - 1 / len(ranges)
    jac = center[:, None, :] * (dw - np.outer(dw @ v, v)).T
    jac -= (centered @ dv.T)[:, None, :] * v[None, :, None]
    jac -= projected[:, None, None] * dv.T
    return w, v, error, jac


def _fit_ranges(arms: list[tuple[np.ndarray, np.ndarray]], lower: np.ndarray) -> np.ndarray:
    """Fit one range per event, downweighting the effect of squaring long ranges."""

    def residual(r):
        errors = [_arm_profile(*arm, r)[2] for arm in arms]
        return (np.hstack(errors) / r[:, None]).ravel()

    def jacobian(r):
        events = np.arange(len(r))
        blocks = []
        for arm in arms:
            _, _, error, jac = _arm_profile(*arm, r, derivative=True)
            assert jac is not None
            jac[events, :, events] -= error / r[:, None]
            blocks.append(jac)
        return (np.concatenate(blocks, axis=1) / r[:, None, None]).reshape(-1, len(r))

    fit = least_squares(
        residual, lower + 1, jac=jacobian, bounds=(lower, np.inf), max_nfev=100, gtol=1e-12
    )
    if not fit.success or np.linalg.matrix_rank(fit.jac) < len(lower):
        raise ValueError("two-arm range search did not identify finite event ranges")
    return fit.x


def initialize_arms(
    delays_m: np.ndarray,
    microphone_ids: tuple[int, ...],
    configuration: ArrayConfiguration,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a two-line scene from complete fitting-event range differences.

    Columns follow microphone_ids. An arbitrary common shift per event cancels.
    The intersection is the origin. The first directed ray defines +x, the
    second has positive y, and sources are represented above the plane.
    """
    data = np.asarray(delays_m, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != len(microphone_ids)
        or len(data) < 3
        or not np.isfinite(data).all()
        or len(set(microphone_ids)) != len(microphone_ids)
    ):
        raise ValueError("expected complete event-by-microphone range differences")
    configuration.validate_ids(microphone_ids)
    groups, rays = configuration.arms, configuration.rays
    if groups is None or rays is None or configuration.angle_deg is None:
        raise ValueError("two arms with declared angle and directed rays are required")
    if min(map(len, groups)) < 3:
        raise ValueError("arm initialization requires at least three microphones per arm")
    shared = set(groups[0]) & set(groups[1])
    index = {mic: i for i, mic in enumerate(microphone_ids)}
    bases = [index[next(iter(shared)) if shared else start] for start, _ in rays]
    columns = [
        [index[mic] for mic in group if index[mic] != base]
        for group, base in zip(groups, bases, strict=True)
    ]
    # Work in units of measured delay span, independent of the array scale.
    span = float(np.ptp(data, axis=1).max())
    if not np.isfinite(span) or span <= 0:
        raise ValueError("zero or invalid range difference span")
    relative = (data - data[:, [bases[0]]]) / span
    arms = [
        (relative[:, ids] - relative[:, [base]], relative[:, base])
        for ids, base in zip(columns, bases, strict=True)
    ]
    lower = np.maximum(-relative.min(axis=1), np.sqrt(np.finfo(float).eps))
    ranges = _fit_ranges(arms, lower)
    projections = []
    coordinates = np.zeros(len(microphone_ids))
    for arm, ids, (start, end) in zip(arms, columns, rays, strict=True):
        w, v, _, _ = _arm_profile(*arm, ranges)
        # Regress mean(W) = scale² v² - 2 scale mean(p) v.
        coefficients, _, rank, _ = np.linalg.lstsq(
            np.column_stack((v * v, v)), w.mean(axis=0), rcond=None
        )
        squared = coefficients[0]
        if rank < 2 or squared <= 0:
            raise ValueError("arm has no physical scale")
        coordinates[ids] = v
        orientation = np.sign(coordinates[index[end]] - coordinates[index[start]])
        if orientation == 0:
            raise ValueError("collapsed directed arm ray")
        a = orientation * np.sqrt(squared) * v
        coordinates[ids] = a
        projections.append(((a * a - w) @ a) / (2 * squared))

    offsets = np.zeros(2)
    if not shared:
        # Bases at signed distances a,b from the intersection satisfy
        # r_B² - r_A² = 2 a p_A - 2 b p_B + (a² - b²). Fit the intercept too.
        d = relative[:, bases[1]]
        design = np.column_stack((2 * projections[0], -2 * projections[1], np.ones(len(d))))
        solution, _, rank, _ = np.linalg.lstsq(design, d * (2 * ranges + d), rcond=None)
        if rank < 3:
            raise ValueError("line intersection not determined by the source projections")
        offsets = solution[:2]

    theta = np.deg2rad(configuration.angle_deg)
    directions = np.array([[1.0, 0.0], [np.cos(theta), np.sin(theta)]])
    microphones = np.zeros((len(microphone_ids), 3))
    for ids, base, offset, direction in zip(columns, bases, offsets, directions, strict=True):
        members = [base, *ids]
        microphones[members, :2] = (coordinates[members] + offset)[:, None] * direction
    xy = np.linalg.solve(directions, np.array(projections) + offsets[:, None]).T
    relative_xy = xy - microphones[bases[0], :2]
    # Give a noisy, initially infeasible source a nonzero height gradient.
    height_squared = ranges**2 - np.sum(relative_xy**2, axis=1)
    height = np.sqrt(np.where(height_squared > 0, height_squared, 0.01**2))
    return microphones * span, np.column_stack((xy, height)) * span
