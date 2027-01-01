from dataclasses import replace

import numpy as np
import pytest

from acoustic_self_calibration.array_configuration import ArrayConfiguration
from acoustic_self_calibration.stratified.arm_seed import _arm_profile, initialize_arms


def _scene(*, shared: bool, degrees: float):
    ids = (38, 17, 91, 4, 82, 63, 23, 52)
    config = ArrayConfiguration(
        "cross",
        provenance="synthetic, directed baselines",
        arms=((38, 4, 17, 91), (63, 82, 52, 23, 17) if shared else (63, 82, 52, 23)),
        rays=((4, 17), (52, 82)),
        angle_deg=degrees,
    )
    mics = np.zeros((8, 3))
    mics[:4, 0] = [1.12, 0 if shared else 0.24, -0.3, -0.88]
    theta = np.deg2rad(degrees)
    mics[4:, :2] = np.array([0.89, -0.77, 0.27, -0.43])[:, None] * [np.cos(theta), np.sin(theta)]
    sources = np.random.default_rng(42).uniform(-1, 1, (20, 3))
    sources[:, 2] += 2
    ranges = np.linalg.norm(sources[:, None] - mics, axis=2)
    return ids, config, mics, sources, ranges


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("degrees", [60.0, 75.0, 90.0, 120.0])
def test_directed_arms_recover_scene_in_any_reference_and_column_order(shared, degrees):
    ids, config, mics, sources, ranges = _scene(shared=shared, degrees=degrees)
    order = [4, 1, 0, 2, 7, 5, 6, 3]
    differences = ranges[:, order] - ranges[:, [6]]
    estimate, points = initialize_arms(differences, tuple(ids[i] for i in order), config)
    np.testing.assert_allclose(estimate, mics[order], atol=1e-8)
    np.testing.assert_allclose(points, sources, atol=1e-8)


@pytest.mark.parametrize("shared", [True, False])
def test_seed_with_noisy_arrivals_is_close_before_joint_fit(shared):
    ids, config, mics, sources, ranges = _scene(shared=shared, degrees=75)
    noisy = ranges + np.random.default_rng(81).normal(scale=343 * 2e-6, size=ranges.shape)
    estimate, points = initialize_arms(noisy - noisy[:, [1]], ids, config)
    assert np.all(points[:, 2] > 0)
    assert np.linalg.norm(estimate - mics, axis=1).mean() < 0.02
    assert np.linalg.norm(points - sources, axis=1).mean() < 0.05


def test_arm_derivative_includes_change_in_fitted_line():
    rng = np.random.default_rng(76)
    delta = rng.normal(size=(11, 5))
    base = rng.uniform(-0.2, 0.2, size=11)
    ranges = rng.uniform(2, 4, size=11)
    _, _, _, jac = _arm_profile(delta, base, ranges, derivative=True)
    assert jac is not None
    step = rng.normal(size=11) * 1e-5
    plus = _arm_profile(delta, base, ranges + step)[2]
    minus = _arm_profile(delta, base, ranges - step)[2]
    np.testing.assert_allclose(jac @ step, (plus - minus) / 2, atol=1e-12)


def test_seed_rejects_unknown_angle_missing_data_and_repeated_source():
    ids, config, _, _, ranges = _scene(shared=False, degrees=90)
    with pytest.raises(ValueError, match="declared angle"):
        initialize_arms(ranges, ids, replace(config, angle_deg=None, rays=None))
    with pytest.raises(ValueError):
        initialize_arms(np.repeat(ranges[:1], len(ranges), axis=0), ids, config)
    ranges[3, 5] = np.nan
    with pytest.raises(ValueError, match="complete"):
        initialize_arms(ranges, ids, config)


def _observations(shared):
    from acoustic_self_calibration.measurements import reference_star_from_arrivals

    ids, config, mics, _, ranges = _scene(shared=shared, degrees=75)
    data = reference_star_from_arrivals(
        ranges / 343.0,
        np.full_like(ranges, 2e-6),
        receiver_event_times_s=np.arange(len(ranges)),
        event_ids=np.arange(100, 100 + len(ranges)),
        microphone_ids=ids,
        reference_microphone=ids[6],
    )
    return data, config, mics


@pytest.mark.parametrize("shared", [True, False])
def test_full_array_recovery_preserves_ids_and_validation_lineage(shared):
    from acoustic_self_calibration.stratified.planar_recovery import _recover
    from acoustic_self_calibration.stratified.solver import _split_events

    data, config, mics = _observations(shared)
    result = _recover(data, config, 343.0, 100)
    assert result.status == "solved" and result.microphone_ids == data.microphone_ids
    np.testing.assert_allclose(result.microphone_positions_m, mics, atol=1e-8)
    assert result.validation is not None and result.validation.rms_s < 1e-10
    check = _split_events(len(data.event_ids))[1]
    assert result.diagnostics.validation_event_ids == tuple(data.event_ids[list(check)])
    assert result.diagnostics.validation_independent_coordinates == 2 * len(check)
    assert len(set(result.diagnostics.validation_pairs)) == 2
    assert set(result.diagnostics.validation_pairs) <= set(data.microphone_pairs)


def test_scored_pairs_cannot_influence_source_completion_and_bad_validation_rolls_back():
    from acoustic_self_calibration.stratified.planar_recovery import (
        _complete_sources,
        _recover,
        recover_planar,
    )
    from acoustic_self_calibration.stratified.solver import _split_events

    data, config, mics = _observations(False)
    check = np.asarray(_split_events(len(data.event_ids))[1])
    points, _, pairs = _complete_sources(data, mics, check, 343.0)
    changed = data.tdoa_s.copy()
    changed[np.ix_(check, [data.microphone_pairs.index(pair) for pair in pairs])] += 1e-3
    corrupt = replace(data, tdoa_s=changed)
    after, score, _ = _complete_sources(corrupt, mics, check, 343.0)
    np.testing.assert_array_equal(points, after)
    assert score.rms_s == pytest.approx(1e-3)
    seed = _recover(data, config, 343.0, 100)
    failed = replace(
        seed,
        status="failed",
        microphone_positions_m=None,
        source_representative_positions_m=None,
        validation=None,
    )
    rejected = recover_planar(failed, corrupt, config, 343.0)
    assert rejected.status == "failed" and rejected.microphone_positions_m is None
    assert rejected.validation is None
    assert "validation residual" in rejected.diagnostics.rejection_reasons[-1]
    for status in ("degenerate", "ambiguous", "solved"):
        preserved = replace(failed, status=status)
        assert recover_planar(preserved, data, config, 343.0) is preserved
