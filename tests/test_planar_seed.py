import numpy as np
import pytest

from acoustic_self_calibration.simulation import (
    myotis_cross_microphones,
    nondegenerate_planar_microphones,
    nondegenerate_planar_sources,
)
from acoustic_self_calibration.stratified.planar_seed import initialize_planar


def _ranges(microphones, sources):
    return np.linalg.norm(sources[:, None] - microphones, axis=2)


def test_planar_seed_recovers_exact_geometry_with_arbitrary_arrival_origins():
    microphones = nondegenerate_planar_microphones()[[3, 5, 2, 1, 0, 7, 4, 6]]
    sources = nondegenerate_planar_sources(np.linspace(0, 1, 16))
    ranges = _ranges(microphones, sources)
    estimated, calls = initialize_planar(ranges + np.linspace(-7, 5, len(sources))[:, None])
    np.testing.assert_allclose(
        _ranges(estimated, estimated), _ranges(microphones, microphones), atol=1e-7
    )
    np.testing.assert_allclose(_ranges(estimated, calls), ranges, atol=1e-7)
    np.testing.assert_allclose(estimated[:, 2], 0, atol=1e-12)
    assert np.all(calls[:, 2] > 0)


def test_planar_seed_uses_all_receivers_when_first_eight_are_collinear():
    rng = np.random.default_rng(814)
    microphones = rng.uniform(-1, 1, (24, 3))
    microphones[:, 2] = 0
    microphones[:8, 1] = 0
    calls = rng.uniform(-1, 1, (12, 3))
    calls[:, 2] += 2
    ranges = _ranges(microphones, calls)
    observations = ranges + rng.normal(0, 343 * 2e-6, ranges.shape)
    estimated, sources = initialize_planar(observations - observations[:, 7:8])
    # Only range differences are measured. Check the seed's predicted
    # differences and shape before downstream weighted optimization.
    errors = _ranges(estimated, sources) - ranges
    centered = errors - errors.mean(axis=1, keepdims=True)
    distances = _ranges(estimated, estimated) - _ranges(microphones, microphones)
    assert np.sqrt(np.mean(centered**2)) < 0.005
    assert np.sqrt(np.mean(distances**2)) < 0.05


def test_planar_seed_rejects_zero_height_source():
    microphones = nondegenerate_planar_microphones()
    sources = nondegenerate_planar_sources(np.linspace(0, 1, 16))
    sources[0, 1] = 0
    with pytest.raises(ValueError, match="positive source heights"):
        initialize_planar(_ranges(microphones, sources))


def test_planar_seed_rejects_ambiguous_conic():
    microphones = myotis_cross_microphones()
    sources = nondegenerate_planar_sources(np.linspace(0, 1, 16))
    with pytest.raises(ValueError, match="no unique planar metric"):
        initialize_planar(_ranges(microphones, sources))


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((12, 8)),
        np.ones((3, 8)),
        np.ones((4, 6)),
        np.ones((12, 5)),
        np.full((12, 8), np.nan),
    ],
)
def test_planar_seed_rejects_invalid_data(data):
    with pytest.raises(ValueError):
        initialize_planar(data)


def test_joint_source_uncertainty_includes_array_motion_and_rejects_unobservable_sources():
    from acoustic_self_calibration.stratified.identifiability import source_rms_uncertainty

    # Synthetic linear measurements of two events with six source coordinates.
    # A single receiver deformation contributes to the first coordinate as well.
    mics = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    direction = np.array([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0]) / np.sqrt(2)
    jacobian = np.zeros((7, 12))
    jacobian[:6, 6:] = np.eye(6)
    jacobian[0, :6] = 2 * direction
    jacobian[6, :6] = direction

    def estimate(jac, **options):
        return source_rms_uncertainty(jac, mics, coordinate_tangent=direction[:, None], **options)

    # Six unit variances plus four from receiver uncertainty, across two events.
    np.testing.assert_allclose(estimate(jacobian), np.sqrt(5))
    np.testing.assert_allclose(estimate(2 * jacobian), np.sqrt(5) / 2)
    np.testing.assert_allclose(estimate(jacobian, reduced_chi_square=4), 2 * np.sqrt(5))
    assert np.isinf(estimate(jacobian[:-1]))
    jacobian[:, -1] = 0
    assert np.isinf(estimate(jacobian))


@pytest.mark.parametrize("span", [2.0, 4.0])
def test_rapid_calls_with_uncertain_depth_remain_weak_despite_good_timing(span):
    from acoustic_self_calibration.chirps import make_chirp_scene
    from acoustic_self_calibration.measurements import reference_star_from_arrivals
    from acoustic_self_calibration.stratified.solver import calibrate_planar_tdoa

    scene = make_chirp_scene(
        8,
        seed=12,
        event_count=40,
        array_span_m=span,
        source_distance_range_m=(1.0, 1.5 * span),
        rapid=True,
    )
    arrivals = _ranges(scene.microphone_positions_m, scene.source_positions_at_events_m) / 343.0
    arrivals += np.random.default_rng(1725).normal(scale=2e-6, size=arrivals.shape)
    data = reference_star_from_arrivals(
        arrivals - arrivals[:, :1],
        np.full_like(arrivals, 2e-6),
        receiver_event_times_s=scene.event_times_s,
        reference_microphone=0,
    )
    result = calibrate_planar_tdoa(data, source_half_space_sign=1)
    assert result.status == "weakly_identified"
    assert result.validation is not None and result.validation.rms_s < 5e-6
    assert result.source_representative_positions_m is not None
    assert np.isfinite(result.source_representative_positions_m).all()
    assert "full_array_source_noise_sensitive" in result.diagnostics.rejection_reasons
    uncertainty = result.diagnostics.full_array_source_rms_std_m
    assert uncertainty is not None and uncertainty > 0.1


def test_source_uncertainty_is_invariant_to_receiver_frame_and_timing_reference():
    from acoustic_self_calibration.measurements import reference_star_from_arrivals
    from acoustic_self_calibration.stratified.identifiability import source_rms_uncertainty
    from acoustic_self_calibration.stratified.refinement import _MeasurementObjective

    rng = np.random.default_rng(413)
    mics = rng.uniform(-1, 1, (10, 3))
    mics[:, 2] = 0
    points = rng.uniform([-1, -1, 1], [1, 1, 3], (24, 3))
    times = _ranges(mics, points) / 343.0
    scales = rng.uniform(1e-6, 3e-6, times.shape)

    def estimate(receivers, sources, ref):
        data = reference_star_from_arrivals(
            times,
            scales,
            reference_microphone=ref,
            receiver_event_times_s=np.arange(len(times)),
        )
        jac = _MeasurementObjective(data, 343.0).jacobian(
            receivers, sources, np.arange(2 * len(receivers)), microphone_dimension=2
        )
        return source_rms_uncertainty(jac, receivers[:, :2])

    baseline = estimate(mics, points, 0)
    assert np.isfinite(baseline) and baseline > 0
    transform = np.eye(3)
    transform[:2, :2] = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    offset = np.array([3.0, 17.0, 0.0])
    np.testing.assert_allclose(
        estimate(mics @ transform + offset, points @ transform + offset, 7), baseline, rtol=1e-9
    )
