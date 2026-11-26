"""Regression checks for first-pass hub heights without a previous export."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def map_heights(tmp_path, csv_text):
    data = tmp_path / "Data"
    catalog = data / "APC Data"
    catalog.mkdir(parents=True)
    (catalog / "10x7E-PERF.PE0").touch()
    csv_path = tmp_path / "heights.csv"
    csv_path.write_text(csv_text)
    output = tmp_path / "heights.json"
    result = subprocess.run(
        [
            sys.executable,
            str(HERE / "prepare_hub_heights.py"),
            str(csv_path),
            "--data",
            str(data),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    return result, output


def test_height_mapping_before_any_export(tmp_path):
    result, output = map_heights(
        tmp_path, "model,hub_thickness_mm\nAPC10x7E.stl,12.3\n"
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text()) == {"10x7E": 12.3}
    report = json.loads(output.with_name("heights_report.json").read_text())
    assert report["fallback_count"] == 0


def test_height_mapping_rejects_conflicting_measurements(tmp_path):
    result, output = map_heights(
        tmp_path, "model,hub_thickness_mm\n10x7E,12.3\nAPC10x7E,10.16\n"
    )
    assert result.returncode != 0
    assert "Conflicting heights" in result.stderr
    assert not output.exists()


def test_missing_dictionary_can_be_parsed_locally():
    from LFProp._vendor.apc_geometry.utils.APCParser import APCParser

    root = HERE.parents[1]
    pe0 = root / "Data/APC Data/10x7E-PERF.PE0"
    if not pe0.is_file():
        pytest.skip("Local APC catalog is not present")
    parser = APCParser(n_airfoil_points=201)
    blade = parser(pe0)
    assert parser.base_airfoil_dir == root / "Data/Base Airfoils"
    assert blade["n_blades"] == 2
    assert blade["airfoils"].shape == (len(blade["r"]), 201, 2)
