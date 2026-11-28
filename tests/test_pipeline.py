"""Unit tests for inference/pipeline.py's _load_calibration - pure
function, no model/checkpoint involved (same style as test_uncertainty.py's
synthetic-input tests). Covers Sprint 8's hardening: a missing, corrupt,
or malformed calibration report must degrade gracefully (temperature=1.0,
available=False) rather than raise - see the function's own docstring for
why (an optional enhancement must never be able to crash pipeline
startup, e.g. a Docker bind-mount pointed at a not-yet-generated report)."""

import json

from inference.pipeline import _load_calibration


def test_missing_file_degrades_to_unavailable(tmp_path):
    result = _load_calibration(tmp_path / "does_not_exist.json")
    assert result == {"available": False, "temperature": 1.0, "report": None}


def test_directory_instead_of_file_degrades_to_unavailable(tmp_path):
    # The classic Docker bind-mount gotcha: mounting a single file whose
    # source doesn't exist on the host creates an empty directory at that
    # path in the container instead.
    a_directory = tmp_path / "calibration_report.json"
    a_directory.mkdir()
    result = _load_calibration(a_directory)
    assert result == {"available": False, "temperature": 1.0, "report": None}


def test_malformed_json_degrades_to_unavailable(tmp_path):
    bad_file = tmp_path / "calibration_report.json"
    bad_file.write_text("{not valid json")
    result = _load_calibration(bad_file)
    assert result == {"available": False, "temperature": 1.0, "report": None}


def test_valid_json_missing_temperature_key_degrades_to_unavailable(tmp_path):
    bad_file = tmp_path / "calibration_report.json"
    bad_file.write_text(json.dumps({"method": "temperature_scaling"}))
    result = _load_calibration(bad_file)
    assert result == {"available": False, "temperature": 1.0, "report": None}


def test_valid_report_loads_successfully(tmp_path):
    good_file = tmp_path / "calibration_report.json"
    report = {"temperature": 1.13, "method": "temperature_scaling", "ece_raw": 0.068}
    good_file.write_text(json.dumps(report))

    result = _load_calibration(good_file)

    assert result["available"] is True
    assert result["temperature"] == 1.13
    assert result["report"] == report


def test_calibration_requires_matching_checkpoint_fingerprint(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text('{"temperature": 1.5, "stage2_sha256": "current"}')
    assert _load_calibration(path, "current")["available"] is True
    assert _load_calibration(path, "replaced")["available"] is False


def test_calibration_rejects_non_positive_or_non_finite_temperature(tmp_path):
    path = tmp_path / "calibration.json"
    for temperature in ("0", "-1", '"nan"', '"inf"'):
        path.write_text('{"temperature": ' + temperature + "}")
        assert _load_calibration(path)["available"] is False


def test_checkpoint_loader_reads_tensors_and_records_fingerprint(tmp_path):
    from hashlib import sha256

    import torch

    from inference.checkpoints import load_checkpoint

    path = tmp_path / "tensor-fixture.pt"
    torch.save({"model_state_dict": {"fixture": torch.tensor([1, 2])}}, path)
    checkpoint, digest = load_checkpoint(path)
    assert checkpoint["model_state_dict"]["fixture"].tolist() == [1, 2]
    assert digest == sha256(path.read_bytes()).hexdigest()
