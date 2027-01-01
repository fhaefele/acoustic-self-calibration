from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.optimize import least_squares

from ..geometry import select_coordinate_gauge
from ..measurements import EventTDOAMeasurements
from .identifiability import (
    GeometryNoiseSensitivity,
    PlanarNoiseSensitivity,
    geometry_noise_sensitivity,
    planar_noise_sensitivity,
)
from .robustness import covariance_whitener, huber_loss
from .solver import PlanarCalibrationResult, StratifiedCalibrationResult, _with_planar_sensitivity
from .timing import ArrivalTiming

if TYPE_CHECKING:
    from ..array_configuration import ArrayConfiguration

RefinementKind = Literal["wls", "huber", "timing"]


@dataclass(frozen=True)
class RefinementDiagnostics:
    mode: RefinementKind
    attempted: bool
    accepted: bool
    initial_objective: float | None
    final_objective: float | None
    initial_tdoa_rms_s: float | None
    final_tdoa_rms_s: float | None
    independent_coordinate_count: int
    nfev: int
    termination: str
    reason: str
    max_nfev: int = 0
    improvement_tolerance: float = 0.0
    # In microphone-ID order, zero mean. Subtract b[j] - b[i] from pair (i, j).
    arrival_offsets_s: tuple[float, ...] | None = None
    corrected_tdoa_rms_s: float | None = None
    pooled_arrival_sigma_s: float | None = None


def _predict_tdoa(
    microphones: np.ndarray,
    sources: np.ndarray,
    measurements: EventTDOAMeasurements,
    speed_of_sound: float,
) -> np.ndarray:
    ranges = np.linalg.norm(
        microphones[:, None, :] - sources[None, :, :],
        axis=2,
    )
    id_to_index = {
        microphone_id: index for index, microphone_id in enumerate(measurements.microphone_ids)
    }
    predicted = np.empty_like(measurements.tdoa_s)
    for pair_index, (a, b) in enumerate(measurements.microphone_pairs):
        predicted[:, pair_index] = (
            ranges[id_to_index[b]] - ranges[id_to_index[a]]
        ) / speed_of_sound
    return predicted


class _MeasurementObjective:
    """Fixed measurement weighting shared by planar and spatial refinement."""

    def __init__(
        self,
        measurements: EventTDOAMeasurements,
        speed_of_sound: float,
        *,
        event_mask: np.ndarray | None = None,
        common_whitener: np.ndarray | None = None,
    ) -> None:
        self.measurements = measurements
        self.speed_of_sound = speed_of_sound
        id_to_index = {value: index for index, value in enumerate(measurements.microphone_ids)}
        self.pairs = np.asarray(
            [(id_to_index[a], id_to_index[b]) for a, b in measurements.microphone_pairs]
        )
        self.blocks: list[tuple[int, np.ndarray, np.ndarray]] = []
        for event in range(len(measurements.event_ids)):
            if event_mask is not None and not event_mask[event]:
                continue
            indices = np.flatnonzero(measurements.valid[event])
            if indices.size == 0:
                continue
            if common_whitener is not None:
                whitening = common_whitener
            elif measurements.covariance_s2 is None:
                whitening = np.diag(1.0 / measurements.sigma_s[event, indices])
            else:
                covariance = measurements.covariance_s2[event][np.ix_(indices, indices)]
                whitening = covariance_whitener(covariance)
            self.blocks.append((event, indices, whitening))
        if not self.blocks:
            raise ValueError("refinement requires at least one valid TDOA coordinate")

    def residual(self, microphones: np.ndarray, sources: np.ndarray) -> np.ndarray:
        predicted = _predict_tdoa(microphones, sources, self.measurements, self.speed_of_sound)
        return np.concatenate(
            [
                whitening @ (predicted[event, indices] - self.measurements.tdoa_s[event, indices])
                for event, indices, whitening in self.blocks
            ]
        )

    def jacobian(
        self,
        microphones: np.ndarray,
        sources: np.ndarray,
        free_microphone_indices: np.ndarray,
        *,
        microphone_dimension: int = 3,
    ) -> np.ndarray:
        difference = microphones[None, :, :] - sources[:, None, :]
        ranges = np.linalg.norm(difference, axis=2)
        direction = difference / np.maximum(ranges[:, :, None], np.finfo(float).tiny)
        direction /= self.speed_of_sound
        microphone_columns = len(free_microphone_indices)
        blocks = []
        for event, indices, whitening in self.blocks:
            pairs = self.pairs[indices]
            rows = np.arange(len(indices))
            microphone_jacobian = np.zeros((len(indices), len(microphones), microphone_dimension))
            microphone_jacobian[rows, pairs[:, 0]] -= direction[
                event, pairs[:, 0], :microphone_dimension
            ]
            microphone_jacobian[rows, pairs[:, 1]] += direction[
                event, pairs[:, 1], :microphone_dimension
            ]
            block = np.zeros((len(indices), microphone_columns + sources.size))
            block[:, :microphone_columns] = microphone_jacobian.reshape(len(indices), -1)[
                :, free_microphone_indices
            ]
            source_column = microphone_columns + 3 * event
            block[:, source_column : source_column + 3] = (
                direction[event, pairs[:, 0]] - direction[event, pairs[:, 1]]
            )
            blocks.append(whitening @ block)
        return np.vstack(blocks)


def _raw_tdoa_rms(
    microphones: np.ndarray,
    sources: np.ndarray,
    measurements: EventTDOAMeasurements,
    speed_of_sound: float,
    *,
    event_mask: np.ndarray | None = None,
) -> float:
    predicted = _predict_tdoa(
        microphones,
        sources,
        measurements,
        speed_of_sound,
    )
    valid = measurements.valid & np.isfinite(predicted)
    if event_mask is not None:
        valid &= event_mask[:, None]
    if not np.any(valid):
        return float("nan")
    residual = predicted[valid] - measurements.tdoa_s[valid]
    return float(np.sqrt(np.mean(residual * residual)))


def _objective(
    values: np.ndarray,
    *,
    mode: RefinementKind,
) -> float:
    if mode != "huber":
        return 0.5 * float(values @ values)
    return float(np.sum(huber_loss(values, delta=1.5)))


def _inverse_gauge(
    points: np.ndarray,
    origin_m: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    return np.asarray(points, dtype=float) @ basis.T + origin_m


def _diagnostics(
    *,
    mode: RefinementKind,
    attempted: bool,
    accepted: bool,
    initial_residual: np.ndarray | None,
    final_residual: np.ndarray | None,
    initial_rms: float | None,
    final_rms: float | None,
    nfev: int,
    termination: str,
    reason: str,
    max_nfev: int = 0,
    improvement_tolerance: float = 0.0,
) -> RefinementDiagnostics:
    return RefinementDiagnostics(
        mode=mode,
        attempted=attempted,
        accepted=accepted,
        initial_objective=(
            None if initial_residual is None else _objective(initial_residual, mode=mode)
        ),
        final_objective=(None if final_residual is None else _objective(final_residual, mode=mode)),
        initial_tdoa_rms_s=initial_rms,
        final_tdoa_rms_s=final_rms,
        independent_coordinate_count=(0 if final_residual is None else int(len(final_residual))),
        nfev=int(nfev),
        termination=termination,
        reason=reason,
        max_nfev=int(max_nfev),
        improvement_tolerance=float(improvement_tolerance),
    )


def _accept_refinement(
    initial_residual: np.ndarray,
    final_residual: np.ndarray,
    *,
    mode: RefinementKind,
    improvement_tolerance: float,
) -> bool:
    initial = _objective(initial_residual, mode=mode)
    final = _objective(final_residual, mode=mode)
    required = improvement_tolerance * max(1.0, initial)
    return np.isfinite(final) and final <= initial - required


def polish_huber_then_wls(
    calibration: StratifiedCalibrationResult | PlanarCalibrationResult,
    measurements: EventTDOAMeasurements,
    *,
    speed_of_sound: float,
    max_nfev: int = 500,
    improvement_tolerance: float = 1e-10,
) -> tuple[
    StratifiedCalibrationResult | PlanarCalibrationResult,
    RefinementDiagnostics,
]:
    """Huber for basin entry, then WLS so Gaussian goodness-of-fit stays calibrated.

    Huber does not minimize chi-square; assessing fit p-values at a Huber solution
    systematically rejects correct geometry. A linear-loss pass from the robust
    basin restores the chi-square optimum without changing the selected class.
    """
    polished, diagnostics = refine_calibration(
        calibration,
        measurements,
        speed_of_sound=speed_of_sound,
        mode="huber",
        max_nfev=max_nfev,
        improvement_tolerance=improvement_tolerance,
    )
    if not diagnostics.accepted:
        return polished, diagnostics
    # tolerance 0: tiny residuals make any positive required decrease impossible.
    linear, linear_diagnostics = refine_calibration(
        polished,
        measurements,
        speed_of_sound=speed_of_sound,
        mode="wls",
        max_nfev=max_nfev,
        improvement_tolerance=0.0,
    )
    if not linear_diagnostics.accepted:
        return polished, diagnostics
    linear_rms = linear.tdoa_rms_s
    robust_rms = polished.tdoa_rms_s
    if linear_rms is not None and robust_rms is not None and linear_rms > robust_rms:
        return polished, diagnostics
    return linear, linear_diagnostics


def _timing_sensitivity(
    calibration: StratifiedCalibrationResult | PlanarCalibrationResult,
    sensitivity: GeometryNoiseSensitivity,
) -> StratifiedCalibrationResult | PlanarCalibrationResult:
    if isinstance(calibration, PlanarCalibrationResult):
        return _with_planar_sensitivity(calibration, sensitivity)
    limit = calibration.diagnostics.spatial_relative_std_limit or 0.05
    weak = sensitivity.relative_weakest_std > limit
    return replace(
        calibration,
        status="weakly_identified" if weak else calibration.status,
        diagnostics=replace(
            calibration.diagnostics,
            spatial_microphone_rms_std_m=sensitivity.weakest_microphone_rms_std_m,
            spatial_relative_std=sensitivity.relative_weakest_std,
            spatial_observable_rank=sensitivity.observable_rank,
            spatial_parameter_count=sensitivity.parameter_count,
            spatial_relative_std_limit=limit,
            rejection_reasons=(
                *calibration.diagnostics.rejection_reasons,
                *(("timing_geometry_noise_sensitive",) if weak else ()),
            ),
        ),
    )


@dataclass(frozen=True)
class _ReceiverCoordinates:
    """Fixed gauge or reduced construction coordinates for a single refinement."""

    origin: np.ndarray
    basis: np.ndarray
    initial: np.ndarray
    lower: np.ndarray
    free: np.ndarray
    fixed_coordinates: np.ndarray | None
    mapping: np.ndarray | None
    tangent: np.ndarray | None

    @classmethod
    def for_scene(cls, calibration, microphones, gauge, dimension, configuration, *, timing: bool):
        if configuration is not None:
            from .structured import structured_coordinates

            if dimension != 2 or configuration.name not in {"cross", "t", "grid"}:
                raise ValueError("reduced coordinates require a planar cross, T or grid")
            configuration.validate_ids(calibration.microphone_ids)
            origin, basis, mapping, initial, lower = structured_coordinates(
                microphones, calibration.microphone_ids, configuration
            )
            return cls(
                origin, basis, initial, lower, np.arange(mapping.shape[0]), None, mapping, mapping
            )

        origin = gauge.origin_m
        basis = np.array(gauge.basis, copy=True)
        canonical_mics = ((microphones - origin) @ basis)[:, :dimension]
        fixed = np.zeros_like(canonical_mics, dtype=bool)
        fixed[gauge.origin_index, :] = True
        fixed[gauge.x_axis_index, 1:] = True
        if isinstance(calibration, StratifiedCalibrationResult):
            fixed[gauge.plane_index, 2] = True
        elif calibration.angle_constraint is not None:
            angle = calibration.angle_constraint
            for receiver_id in (
                angle.center_receiver,
                angle.arm_a_receiver,
                angle.arm_b_receiver,
                angle.arm_b_center_receiver if timing else None,
            ):
                if receiver_id is None:
                    continue
                fixed[calibration.microphone_ids.index(receiver_id), :] = True

        free = np.flatnonzero(~fixed.ravel())
        tangent = None
        if (
            isinstance(calibration, PlanarCalibrationResult)
            and calibration.angle_constraint is not None
        ):
            # The optimizer holds the declared angle anchors fixed.
            tangent = np.eye(canonical_mics.size)[:, free]
        initial = canonical_mics.ravel()[free]
        return cls(
            origin,
            basis,
            initial,
            np.full_like(initial, -np.inf),
            free,
            canonical_mics,
            None,
            tangent,
        )

    def unpack(self, parameters: np.ndarray) -> np.ndarray:
        if self.mapping is None:
            assert self.fixed_coordinates is not None
            coords = self.fixed_coordinates.copy()
            coords.flat[self.free] = parameters
        else:
            coords = (self.mapping @ parameters).reshape(-1, 2)
        return np.column_stack([coords, np.zeros(len(coords))]) if coords.shape[1] == 2 else coords


def refine_calibration(
    calibration: StratifiedCalibrationResult | PlanarCalibrationResult,
    measurements: EventTDOAMeasurements,
    *,
    speed_of_sound: float,
    mode: RefinementKind,
    configuration: ArrayConfiguration | None = None,
    max_nfev: int = 200,
    improvement_tolerance: float = 1e-10,
) -> tuple[
    StratifiedCalibrationResult | PlanarCalibrationResult,
    RefinementDiagnostics,
]:
    """Refine a selected geometry from TDOAs, preserving its validation score.

    Timing mode supports complete arrival-derived pairs on localized events.
    It jointly estimates geometry and regularized effective microphone shifts,
    using equal arrival weights. Supply the original construction for a cross,
    T or grid. Weak scenes remain weak. Reported geometry RMS uses raw pairs.
    """
    if mode not in {"wls", "huber", "timing"}:
        raise ValueError("refinement mode must be 'wls', 'huber', or 'timing'")
    if speed_of_sound <= 0.0:
        raise ValueError("speed_of_sound must be positive")
    if max_nfev < 1:
        raise ValueError("max_nfev must be positive")
    if improvement_tolerance < 0.0:
        raise ValueError("improvement_tolerance must be non-negative")

    def skip(reason: str):
        return calibration, _diagnostics(
            mode=mode,
            attempted=False,
            accepted=False,
            initial_residual=None,
            final_residual=None,
            initial_rms=calibration.tdoa_rms_s
            if reason == "calibration_status_not_solved"
            else None,
            final_rms=calibration.tdoa_rms_s if reason == "calibration_status_not_solved" else None,
            nfev=0,
            termination="not_started",
            reason=reason,
            max_nfev=max_nfev,
            improvement_tolerance=improvement_tolerance,
        )

    if calibration.status != "solved" and not (
        mode == "timing" and calibration.status == "weakly_identified"
    ):
        return skip("calibration_status_not_solved")
    microphones = calibration.microphone_positions_m
    sources = (
        calibration.source_representative_positions_m
        if isinstance(calibration, PlanarCalibrationResult)
        else calibration.source_positions_m
    )
    if microphones is None or sources is None:
        return skip("geometry_unavailable")
    # Keep unresolved events out of the fit and restore their NaNs on output.
    event_mask = np.isfinite(sources).all(axis=1)
    if not np.all(np.isfinite(microphones)) or not np.any(event_mask):
        return skip("partial_geometry")

    timing = None
    if mode == "timing":
        if measurements.measurement_origin != "derived_arrivals":
            return skip("requires_derived_arrivals")
        if calibration.microphone_ids != measurements.microphone_ids or not np.array_equal(
            calibration.event_ids, measurements.event_ids
        ):
            return skip("measurement_ids_mismatch")
        if not measurements.valid[event_mask].all() or not measurements.event_graph_connected(
            int(np.flatnonzero(event_mask)[0])
        ):
            return skip("incomplete_arrivals")
        timing = ArrivalTiming.from_measurements(measurements, event_mask)

    dimension = 2 if isinstance(calibration, PlanarCalibrationResult) else 3
    gauge = select_coordinate_gauge(microphones)
    if dimension == 2 and gauge.affine_rank != 2:
        return skip("receiver_geometry_not_planar")
    if configuration is not None and configuration.metric_ambiguity_reason() is not None:
        return skip("ambiguous_construction")
    receivers = _ReceiverCoordinates.for_scene(
        calibration, microphones, gauge, dimension, configuration, timing=timing is not None
    )
    origin, basis = receivers.origin, receivers.basis
    initial, mic_lower = receivers.initial, receivers.lower
    source_offset = len(initial)
    canonical_sources = (sources - origin) @ basis
    if dimension == 2:
        if np.nanmedian(canonical_sources[:, 2]) < 0:
            basis[:, 2] *= -1
        canonical_sources[:, 2] = np.abs(canonical_sources[:, 2])
    # In timing mode optimize only the supported sources. Keep the original
    # parameter ordering for the existing WLS and Huber paths.
    compact = timing is not None and not event_mask.all()
    initial_sources = (
        canonical_sources[event_mask]
        if compact
        else np.where(event_mask[:, None], canonical_sources, 0.0)
    )
    initial_vector = np.concatenate([initial, initial_sources.ravel()])
    lower = np.concatenate([mic_lower, np.full(initial_sources.size, -np.inf)])
    if dimension == 2:
        lower[source_offset + 2 :: 3] = 0.0

    def unpack(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mics = receivers.unpack(vector[:source_offset])
        points = vector[source_offset:].reshape(-1, 3)
        if compact:
            expanded = np.full_like(canonical_sources, np.nan)
            expanded[event_mask] = points
            return mics, expanded
        return mics, points

    objective = _MeasurementObjective(
        measurements,
        speed_of_sound,
        event_mask=event_mask,
        common_whitener=None if timing is None else timing.whitener,
    )

    def residual(vector: np.ndarray) -> np.ndarray:
        values = objective.residual(*unpack(vector))
        return values if timing is None else timing.profile(values)

    def jacobian(vector: np.ndarray) -> np.ndarray:
        jac = objective.jacobian(*unpack(vector), receivers.free, microphone_dimension=dimension)
        if receivers.mapping is not None:
            count = len(receivers.free)
            jac = np.column_stack([jac[:, :count] @ receivers.mapping, jac[:, count:]])
        if compact:
            jac = jac[:, np.r_[np.ones(source_offset, dtype=bool), np.repeat(event_mask, 3)]]
        return jac if timing is None else timing.profile(jac)

    # Compare against the actual pre-fit scene with no shifts applied.
    initial_residual = (
        objective.residual(microphones, sources) if timing is not None else residual(initial_vector)
    )
    if timing is not None and len(initial_residual) <= source_offset + 3 * timing.event_count:
        return skip("insufficient_timing_observations")
    initial_rms = _raw_tdoa_rms(
        microphones,
        sources,
        measurements,
        speed_of_sound,
        event_mask=event_mask,
    )
    optimized = least_squares(
        residual,
        initial_vector,
        jac=jacobian,
        bounds=(lower, np.inf),
        loss="huber" if mode == "huber" else "linear",
        f_scale=1.5,
        max_nfev=max_nfev,
    )
    refined_mics_c, refined_sources_c = unpack(optimized.x)
    if not np.all(event_mask):
        refined_sources_c = np.where(event_mask[:, None], refined_sources_c, np.nan)
    final_residual = residual(optimized.x)
    final_rms = _raw_tdoa_rms(
        refined_mics_c,
        refined_sources_c,
        measurements,
        speed_of_sound,
        event_mask=event_mask,
    )
    accepted = _accept_refinement(
        initial_residual,
        final_residual,
        mode=mode,
        improvement_tolerance=improvement_tolerance,
    )
    diagnostics = _diagnostics(
        mode=mode,
        attempted=True,
        accepted=accepted,
        initial_residual=initial_residual,
        final_residual=final_residual,
        initial_rms=initial_rms,
        final_rms=final_rms,
        nfev=optimized.nfev,
        termination=str(optimized.message),
        reason=(
            "accepted"
            if accepted and optimized.success
            else "accepted_at_budget"
            if accepted
            else "insufficient_improvement"
        ),
        max_nfev=max_nfev,
        improvement_tolerance=improvement_tolerance,
    )
    if timing is not None and not optimized.success:
        return calibration, replace(
            diagnostics, accepted=False, reason="timing_fit_did_not_converge"
        )
    if not accepted:
        return calibration, diagnostics

    if timing is not None:
        full_jac = objective.jacobian(
            refined_mics_c,
            refined_sources_c,
            np.arange(dimension * len(microphones)),
            microphone_dimension=dimension,
        )
        sensitivity = geometry_noise_sensitivity(
            timing.profile(full_jac),
            refined_mics_c[:, :dimension],
            whitened_residual=final_residual,
            coordinate_tangent=receivers.tangent,
        )
        if sensitivity.observable_rank < sensitivity.parameter_count:
            return calibration, replace(
                diagnostics, accepted=False, reason="timing_geometry_rank_deficient"
            )
        calibration = _timing_sensitivity(calibration, sensitivity)
        offsets = timing.offsets_s(objective.residual(refined_mics_c, refined_sources_c))
        predicted = _predict_tdoa(refined_mics_c, refined_sources_c, measurements, speed_of_sound)
        errors = (predicted - measurements.tdoa_s)[
            event_mask
        ] + measurements.pair_incidence_matrix() @ offsets
        diagnostics = replace(
            diagnostics,
            arrival_offsets_s=tuple(map(float, offsets)),
            corrected_tdoa_rms_s=float(np.sqrt(np.mean(errors**2))),
            pooled_arrival_sigma_s=timing.sigma_s,
        )

    refined_mics = _inverse_gauge(
        refined_mics_c,
        origin,
        basis,
    )
    refined_sources = _inverse_gauge(
        refined_sources_c,
        origin,
        basis,
    )
    refined_mics.setflags(write=False)
    refined_sources.setflags(write=False)
    if isinstance(calibration, StratifiedCalibrationResult):
        return replace(
            calibration,
            microphone_positions_m=refined_mics,
            source_positions_m=refined_sources,
            tdoa_rms_s=final_rms,
        ), diagnostics

    projected = np.array(refined_sources[:, :2], copy=True)
    heights = np.abs(refined_sources[:, 2])
    projected.setflags(write=False)
    heights.setflags(write=False)
    return replace(
        calibration,
        microphone_positions_m=refined_mics,
        source_projected_positions_m=projected,
        source_unsigned_heights_m=heights,
        source_representative_positions_m=refined_sources,
        tdoa_rms_s=final_rms,
    ), diagnostics


def estimate_planar_noise_sensitivity(
    microphones: np.ndarray,
    sources: np.ndarray,
    measurements: EventTDOAMeasurements,
    *,
    speed_of_sound: float = 343.0,
    event_mask: np.ndarray | None = None,
) -> PlanarNoiseSensitivity:
    """Estimate unconstrained microphone uncertainty at a fitted planar geometry.

    Geometry order must match the measurement microphone/event identifiers.
    Known angle constraints are not represented by this diagnostic. Events
    without a localized source are excluded from the estimation.
    """
    gauge = select_coordinate_gauge(microphones)
    if gauge.affine_rank != 2:
        raise ValueError("receiver geometry must be planar")
    if event_mask is None:
        event_mask = np.all(np.isfinite(sources), axis=1)
    if not np.any(event_mask):
        raise ValueError("at least one localized source is required")
    canonical_mics = (microphones - gauge.origin_m) @ gauge.basis
    canonical_sources = (sources - gauge.origin_m) @ gauge.basis
    objective = _MeasurementObjective(measurements, speed_of_sound, event_mask=event_mask)
    jacobian = objective.jacobian(
        canonical_mics,
        canonical_sources,
        np.arange(2 * len(microphones)),
        microphone_dimension=2,
    )
    return planar_noise_sensitivity(
        jacobian,
        canonical_mics[:, :2],
        whitened_residual=objective.residual(canonical_mics, canonical_sources),
    )


def estimate_spatial_noise_sensitivity(
    microphones: np.ndarray,
    sources: np.ndarray,
    measurements: EventTDOAMeasurements,
    *,
    speed_of_sound: float = 343.0,
) -> GeometryNoiseSensitivity:
    """Project out source nuisance coordinates and all six spatial rigid gauges."""
    event_mask = np.isfinite(sources).all(axis=1)
    if not np.any(event_mask):
        raise ValueError("at least one localized source is required")
    objective = _MeasurementObjective(measurements, speed_of_sound, event_mask=event_mask)
    return geometry_noise_sensitivity(
        objective.jacobian(microphones, sources, np.arange(microphones.size)),
        microphones,
        whitened_residual=objective.residual(microphones, sources),
    )
