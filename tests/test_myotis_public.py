from dataclasses import replace
from pathlib import Path

import numpy as np

from acoustic_self_calibration.array_configuration import ArrayConfiguration
from acoustic_self_calibration.export import calibration_result_to_dict
from acoustic_self_calibration.myotis_public import (
    calibrate_myotis_recording,
    evaluate_myotis_recording,
)
from acoustic_self_calibration.stratified.solver import calibrate_planar_tdoa

FIXTURE = Path(__file__).resolve().parents[1] / "data/myotis"


def _calibrate_without_reference(monkeypatch, **options):
    # Missing dedicated fixtures fail this gate; they are never substituted.
    assert (FIXTURE / "myotis.wav").is_file()
    assert (FIXTURE / "myotis_gt.json").is_file()
    config = ArrayConfiguration(
        "cross",
        provenance="fixture declaration; independent evidence unverified",
        arms=((0, 1, 2, 3, 4, 5, 6), (3, 7, 8, 9, 10, 11)),
        rays=((3, 0), (3, 11)),
        angle_deg=90,
    )
    import acoustic_self_calibration.myotis_public as module

    def forbidden(*args, **kwargs):
        raise AssertionError("calibration cannot read a reference")

    with monkeypatch.context() as patch:
        patch.setattr(module, "load_ground_truth_json", forbidden)
        return calibrate_myotis_recording(FIXTURE / "myotis.wav", config, **options)


def test_committed_myotis_public_run_freezes_before_reference(monkeypatch):
    result = _calibrate_without_reference(monkeypatch)
    assert result.microphone_positions_m is not None and len(result.microphone_positions_m) == 12
    assert result.source_positions_m is not None
    assert result.corrected_tdoa_s is None
    frozen_mics = result.microphone_positions_m.copy()
    frozen_sources = result.source_positions_m.copy()
    evaluation = evaluate_myotis_recording(result, FIXTURE / "myotis_gt.json")
    assert evaluation["microphone_rms_error_m"] < 0.2
    assert evaluation["source_rms_error_m"] < 0.3
    assert evaluation["localized_events"] >= 40
    assert evaluation["heldout_tdoa_rms_s"] < 45e-6
    assert evaluation["fitted_tdoa_rms_s"] < 45e-6
    assert evaluation["success"] == (result.status == "solved")
    np.testing.assert_array_equal(result.microphone_positions_m, frozen_mics)
    np.testing.assert_array_equal(result.source_positions_m, frozen_sources)
    ablation = calibrate_planar_tdoa(result.measurements, receiver_subset_budget=5)
    assert ablation.status in {"ambiguous", "degenerate", "weakly_identified", "failed"}


def test_myotis_timing_improves_geometry_without_promoting_incomplete_scene(monkeypatch):
    result = _calibrate_without_reference(monkeypatch, refinement="timing")
    diagnostics = result.refinement_diagnostics
    before = result.pre_refinement_calibration
    assert diagnostics is not None and diagnostics.accepted
    assert before is not None and result.status == before.status == "weakly_identified"
    assert diagnostics.arrival_offsets_s is not None
    offsets = np.asarray(diagnostics.arrival_offsets_s)
    assert offsets.shape == (12,)
    np.testing.assert_allclose(offsets.mean(), 0, atol=1e-14)

    # Check both reported residuals against the original waveform arrival differences.
    assert result.source_positions_m is not None and result.microphone_positions_m is not None
    finite = np.isfinite(result.source_positions_m).all(axis=1)
    arrivals = result.measurements.arrival_representatives_s
    assert arrivals is not None
    incidence = result.measurements.pair_incidence_matrix()
    raw = arrivals[finite] @ incidence.T
    np.testing.assert_allclose(result.tdoa_s[finite], raw, atol=1e-14)
    ranges = np.linalg.norm(
        result.source_positions_m[finite, None] - result.microphone_positions_m, axis=2
    )
    residual = ranges @ incidence.T / result.speed_of_sound_mps - raw
    assert result.tdoa_rms_s is not None and diagnostics.corrected_tdoa_rms_s is not None
    np.testing.assert_allclose(result.tdoa_rms_s, np.sqrt(np.mean(residual**2)))
    np.testing.assert_allclose(
        diagnostics.corrected_tdoa_rms_s, np.sqrt(np.mean((residual + incidence @ offsets) ** 2))
    )

    corrected = result.corrected_tdoa_s
    assert corrected is not None and not corrected.flags.writeable
    np.testing.assert_allclose(corrected, result.tdoa_s - incidence @ offsets)
    exported = calibration_result_to_dict(result)["calibration"]["refinement"]
    assert exported["applied"] and exported["mode"] == "timing"
    assert exported["fit_event_ids"] == result.measurements.event_ids[finite].tolist()
    assert exported["microphone_ids"] == list(result.measurements.microphone_ids)
    np.testing.assert_allclose(exported["arrival_offsets_s"], offsets)
    np.testing.assert_allclose(exported["corrected_tdoa_s"], corrected)

    reference = FIXTURE / "myotis_gt.json"
    baseline = evaluate_myotis_recording(replace(result, calibration=before), reference)
    evaluation = evaluate_myotis_recording(result, reference)
    assert evaluation["heldout_tdoa_rms_s"] == baseline["heldout_tdoa_rms_s"]
    assert evaluation["unresolved_event_ids"] == baseline["unresolved_event_ids"] == [41, 42]
    assert evaluation["localized_events"] == 41 and not evaluation["success"]
    assert evaluation["reference_overlap_count"] >= baseline["reference_overlap_count"]
    assert evaluation["microphone_rms_error_m"] < 0.015 < baseline["microphone_rms_error_m"]
    assert evaluation["source_rms_error_m"] < 0.08 < baseline["source_rms_error_m"]
