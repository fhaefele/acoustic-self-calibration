"""Independent full-array fallback for failed or incomplete planar seeds."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from .arm_seed import initialize_arms
from .grid_seed import initialize_grid
from .identifiability import planar_quadratic_design, source_rms_uncertainty
from .planar import localize_planar_source_from_tdoa
from .planar_seed import initialize_planar
from .refinement import _MeasurementObjective, refine_calibration
from .robustness import covariance_whitener, huber_loss, summarize_independent_residuals
from .solver import (
    PlanarCalibrationResult,
    StratifiedCalibrationDiagnostics,
    _apply_source_half_space_prior,
    _assess_planar_noise_sensitivity,
    _split_events,
)
from .structured import refine_structured, structured_coordinates


def _validation_columns(mics, incidence):
    # Remove two low-leverage baselines, one at a time. The remaining
    # baselines should still span both axes and constrain the source range.
    features = incidence @ planar_quadratic_design(mics[:, :2])
    keep = np.arange(len(incidence))
    held = []
    for _ in range(2):
        design = features[keep]
        leverage = np.diag(design @ np.linalg.pinv(design))
        choice = int(np.argmin(leverage))
        held.append(keep[choice])
        keep = np.delete(keep, choice)
    return keep, np.asarray(held)


def _complete_sources(data, mics, events, speed):
    """Fit each new source on a geometry-selected subset, then score untouched pairs."""
    incidence = data.pair_incidence_matrix()
    keep, held = _validation_columns(mics, incidence)
    # A complete star on M receivers must still be a star on the retained M-2.
    columns = np.flatnonzero(np.any(incidence[keep], axis=0))
    transform = np.linalg.pinv(incidence[keep][:, columns])
    local_mics = mics[columns]
    completed, errors, whitened = [], [], []
    for event in events:
        observed = data.tdoa_s[event]
        relative = transform @ observed[keep] * speed
        start = localize_planar_source_from_tdoa(local_mics, relative - relative[0])
        if start.linear_rank < 3 or start.unsigned_height_m <= 0:
            raise ValueError("unobservable validation source")
        covariance = (
            np.diag(data.sigma_s[event] ** 2)
            if data.covariance_s2 is None
            else data.covariance_s2[event]
        )
        weight = covariance_whitener(covariance[np.ix_(keep, keep)])

        def residual(point):
            ranges = np.linalg.norm(point - mics, axis=1)
            return weight @ (incidence[keep] @ ranges / speed - observed[keep])

        fit = least_squares(
            residual,
            np.r_[start.projected_position_m, start.unsigned_height_m],
            bounds=([-np.inf, -np.inf, 0], np.inf),
            max_nfev=100,
        )
        if not fit.success or np.linalg.matrix_rank(fit.jac) < 3 or fit.x[2] <= 0:
            raise ValueError("validation localization failed")
        completed.append(fit.x)
        ranges = np.linalg.norm(fit.x - mics, axis=1)
        error = incidence[held] @ ranges / speed - observed[held]
        errors.append(error)
        # Propagate completion error and its shared-reference correlation
        # through the fitted source, conditional on the frozen receiver array.
        derivative = incidence[held] @ ((fit.x - mics) / ranges[:, None]) / speed
        response = derivative @ np.linalg.pinv(fit.jac) @ weight
        contrast = np.eye(len(incidence))[held]
        contrast[:, keep] -= response
        whitened.extend(covariance_whitener(contrast @ covariance @ contrast.T) @ error)
    values = np.asarray(errors)
    validation = summarize_independent_residuals(
        values, data.sigma_s[events][:, held], np.ones_like(values, dtype=bool)
    )
    validation = replace(
        validation,
        independent_coordinate_count=len(whitened),
        normalized_huber_score=float(np.mean(huber_loss(np.asarray(whitened)))),
        inlier_fraction=float(np.mean(np.abs(whitened) <= 3)),
    )
    return np.asarray(completed), validation, tuple(data.microphone_pairs[i] for i in held)


def _fit(scene, data, config, speed, max_nfev):
    if config is not None:
        return refine_structured(
            scene, data, config, speed_of_sound=speed, max_nfev=max_nfev, require_convergence=True
        )
    fitted, info = refine_calibration(
        scene, data, speed_of_sound=speed, mode="wls", max_nfev=max_nfev, improvement_tolerance=0.0
    )
    if not info.accepted or info.reason == "accepted_at_budget":
        raise ValueError("planar fit did not converge")
    return fitted


def _assess_sources(result, data, config, speed):
    mics = result.microphone_positions_m
    sources = result.source_representative_positions_m
    tangent = None
    if config is not None:
        origin, basis, tangent, _, _ = structured_coordinates(mics, data.microphone_ids, config)
        mics = (mics - origin) @ basis
        sources = (sources - origin) @ basis
    jac = _MeasurementObjective(data, speed).jacobian(
        mics, sources, np.arange(2 * len(mics)), microphone_dimension=2
    )
    uncertainty = source_rms_uncertainty(
        jac,
        mics[:, :2],
        coordinate_tangent=tangent,
        reduced_chi_square=result.diagnostics.planar_reduced_chi_square,
    )
    # A good timing fit can still leave source depth poorly determined.
    # Require predicted RMS uncertainty below the standard 10 cm target.
    weak = not np.isfinite(uncertainty) or uncertainty >= 0.10
    reasons = result.diagnostics.rejection_reasons
    if weak:
        reasons = (*reasons, "full_array_source_noise_sensitive")
    return replace(
        result,
        status="weakly_identified" if weak else result.status,
        diagnostics=replace(
            result.diagnostics,
            rejection_reasons=reasons,
            full_array_source_rms_std_m=uncertainty if np.isfinite(uncertainty) else None,
        ),
    )


def _recover(data, config, speed, max_nfev):
    train, check = map(np.asarray, _split_events(len(data.event_ids)))
    incidence = data.pair_incidence_matrix()
    delays = data.tdoa_s[train] @ np.linalg.pinv(incidence).T * speed
    ids = data.microphone_ids
    if config is None:
        mics, initial = initialize_planar(delays)
    elif config.name == "grid":
        mics, initial = initialize_grid(delays, ids, config)
    else:
        mics, initial = initialize_arms(delays, ids, config)

    # Do not include any validation variables in the training solve.
    # Masked residuals alone would leave three zero Jacobian columns per call.
    training = replace(
        data,
        event_ids=data.event_ids[train],
        receiver_event_times_s=data.receiver_event_times_s[train],
        tdoa_s=data.tdoa_s[train],
        sigma_s=data.sigma_s[train],
        valid=data.valid[train],
        confidence=data.confidence[train],
        covariance_s2=None if data.covariance_s2 is None else data.covariance_s2[train],
        arrival_valid=None if data.arrival_valid is None else data.arrival_valid[train],
        arrival_representatives_s=None
        if data.arrival_representatives_s is None
        else data.arrival_representatives_s[train],
        event_samples=None if data.event_samples is None else data.event_samples[train],
    )
    seed = PlanarCalibrationResult(
        status="solved",
        microphone_positions_m=mics,
        source_projected_positions_m=initial[:, :2],
        source_unsigned_heights_m=initial[:, 2],
        source_height_sign_known=np.zeros(len(initial), bool),
        source_representative_positions_m=initial,
        event_ids=training.event_ids,
        microphone_ids=ids,
        validation=None,
        tdoa_rms_s=None,
        angle_constraint=None if config is None else config.angle_constraint(),
        diagnostics=StratifiedCalibrationDiagnostics(
            attempted_subsets=1,
            generated_offset_roots=0,
            metric_candidates=1,
            completed_hypotheses=1,
            geometric_class_count=1,
            selected_support=1,
            fitting_event_count=len(train),
            validation_event_count=len(check),
            validation_independent_coordinates=0,
            rejection_reasons=(),
        ),
    )
    trained = _fit(seed, training, config, speed, max_nfev)
    if trained.status in {"failed", "degenerate"}:
        raise ValueError("invalid fitting geometry")
    completed, score, pairs = _complete_sources(data, trained.microphone_positions_m, check, speed)
    if score.rms_s >= 60e-6:
        raise ValueError("validation residual exceeds limit")
    sources = np.empty((len(data.event_ids), 3))
    sources[train] = trained.source_representative_positions_m
    sources[check] = completed
    full = replace(
        seed,
        event_ids=data.event_ids,
        source_height_sign_known=np.zeros(len(sources), bool),
        microphone_positions_m=trained.microphone_positions_m,
        source_representative_positions_m=sources,
        source_projected_positions_m=sources[:, :2],
        source_unsigned_heights_m=sources[:, 2],
        validation=score,
        diagnostics=replace(
            seed.diagnostics,
            validation_independent_coordinates=score.independent_coordinate_count,
            full_array_seed="planar" if config is None else config.name,
            validation_event_ids=tuple(map(int, data.event_ids[check])),
            validation_pairs=pairs,
        ),
    )
    result = _fit(full, data, config, speed, max_nfev)
    if config is None:
        result = _assess_planar_noise_sensitivity(result, data, speed)
    if result.status != "solved" or result.tdoa_rms_s is None or result.tdoa_rms_s >= 60e-6:
        raise ValueError("full array failed fit or sensitivity checks")
    if result.source_unsigned_heights_m is None or not np.all(
        result.source_unsigned_heights_m > 1e-12
    ):
        raise ValueError("nonpositive source height")
    return _assess_sources(result, data, config, speed)


def recover_planar(baseline, data, config, speed, *, source_half_space_sign=None, max_nfev=200):
    """Require a validated geometry and retain uncertainty warnings on its sources."""
    if baseline.status not in {"failed", "weakly_identified"}:
        return baseline
    sources = baseline.source_representative_positions_m
    if sources is not None and np.isfinite(sources).all():
        return baseline
    if data.measurement_basis != "reference_star" or not data.valid.all():
        return baseline
    try:
        candidate = _recover(data, config, speed, max_nfev)
        return _apply_source_half_space_prior(candidate, source_half_space_sign)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return replace(
            baseline,
            diagnostics=replace(
                baseline.diagnostics,
                rejection_reasons=(
                    *baseline.diagnostics.rejection_reasons,
                    f"full_array_seed: {exc}",
                ),
            ),
        )
