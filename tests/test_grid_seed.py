import numpy as np
import pytest

from acoustic_self_calibration.array_configuration import ArrayConfiguration
from acoustic_self_calibration.stratified.grid_seed import initialize_grid


@pytest.mark.parametrize("equal_rows", [False, True])
@pytest.mark.parametrize("equal_columns", [False, True])
def test_grid_seed_recovers_missing_slots_and_independent_axes(equal_rows, equal_columns):
    # The input order, slot order and timing reference are independent. Gaps in
    # the row/column labels count as multiple pitches on a uniform axis.
    x = dict(
        zip((0, 1, 2, 4), (0, 0.6, 1.2, 2.4) if equal_columns else (0, 0.8, 1.3, 2.1), strict=True)
    )
    y = dict(zip((0, 1, 3), (0, 0.4, 1.2) if equal_rows else (0, 0.5, 1.1), strict=True))
    slots = tuple((100 + 10 * r + c, r, c) for r in y for c in x if (r, c) not in {(0, 0), (3, 2)})
    config = ArrayConfiguration(
        "grid",
        provenance="declared slot labels",
        grid_slots=slots,
        equal_row_spacing=equal_rows,
        equal_column_spacing=equal_columns,
    )
    positions = {i: (x[c], y[r], 0.0) for i, r, c in slots}
    ids = (111, 134, 101, 114, 110, 102, 131, 104, 112, 130)
    mics = np.array([positions[i] for i in ids])
    sources = np.random.default_rng(550).uniform([-1, -1, 0.6], [3, 2, 3], (20, 3))
    ranges = np.linalg.norm(sources[:, None] - mics, axis=2)
    estimated, calls = initialize_grid(ranges - ranges[:, [6]], ids, config)
    np.testing.assert_allclose(estimated, mics - mics[0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(calls, sources - mics[0], atol=1e-8, rtol=0)


@pytest.mark.parametrize(
    "cells, reason",
    [
        ([(r, c) for r in range(2) for c in range(4)], "at least three"),
        ([(r, c) for r in range(4) for c in range(2)], "at least three"),
        ([(r, c) for r in range(4) for c in range(4) if r // 2 == c // 2], "connectivity"),
        (
            [(r, 0) for r in range(4)] + [(0, c) for c in range(1, 5)],
            "connectivity|unobservable grid reference range",
        ),
    ],
)
def test_grid_seed_rejects_unobservable_geometry(cells, reason):
    slots = tuple((i, r, c) for i, (r, c) in enumerate(cells))
    config = ArrayConfiguration("grid", provenance="test", grid_slots=slots)
    ids = tuple(range(len(cells)))
    mics = np.array([(c, r, 0.0) for r, c in cells])
    sources = np.random.default_rng(551).uniform([-1, -1, 0.6], [3, 2, 3], (12, 3))
    ranges = np.linalg.norm(sources[:, None] - mics, axis=2)
    with pytest.raises(ValueError, match=reason):
        initialize_grid(ranges - ranges[:, :1], ids, config)


def test_grid_seed_rejects_symmetric_range_differences():
    # The array contains several rectangular cycles, but every call is
    # equidistant from the two columns that participate in those cycles.
    cells = [(r, c) for r in range(4) for c in (0, 2)] + [(0, 1)]
    slots = tuple((i, r, c) for i, (r, c) in enumerate(cells))
    config = ArrayConfiguration("grid", provenance="test", grid_slots=slots)
    mics = np.array([(c, r, 0.0) for r, c in cells])
    sources = np.array([(1.0, y, 2.0) for y in np.linspace(-1, 2, 12)])
    ranges = np.linalg.norm(sources[:, None] - mics, axis=2)
    with pytest.raises(ValueError, match="unobservable grid reference range"):
        initialize_grid(ranges - ranges[:, :1], tuple(range(len(cells))), config)


def test_grid_recovery_with_16_withheld_calls():
    from acoustic_self_calibration.measurements import reference_star_from_arrivals
    from acoustic_self_calibration.stratified.planar_recovery import _recover

    rng = np.random.default_rng(216)
    slots = tuple((50 + 4 * r + c, r, c) for r in range(4) for c in range(4))
    ids = tuple(m for m, _, _ in slots)
    config = ArrayConfiguration("grid", provenance="test", grid_slots=slots)
    microphones = np.array([([0, 0.5, 1.1, 2][c], [0, 0.7, 1.3, 1.8][r], 0) for _, r, c in slots])
    calls = rng.uniform([-1, -1, 1.0], [3, 3, 4], (40, 3))
    times = np.linalg.norm(calls[:, None] - microphones, axis=2) / 343.0
    data = reference_star_from_arrivals(
        times + rng.normal(0, 2e-6, times.shape),
        np.full_like(times, 2e-6),
        receiver_event_times_s=np.arange(40),
        microphone_ids=ids,
        reference_microphone=ids[4],
    )
    result = _recover(data, config, 343.0, 50)
    assert result.status == "solved" and result.diagnostics.validation_event_count == 16
    assert result.validation is not None and result.validation.independent_coordinate_count == 32
    assert (
        result.microphone_positions_m is not None
        and result.source_representative_positions_m is not None
    )
    np.testing.assert_allclose(result.microphone_positions_m, microphones, atol=0.005)
    np.testing.assert_allclose(result.source_representative_positions_m, calls, atol=0.05)
