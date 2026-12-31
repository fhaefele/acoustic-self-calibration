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
