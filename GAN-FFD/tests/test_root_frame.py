"""Regression: canonical V9B geometry must be mounted before LFProp evaluation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "PropGen/src"))
from adapters import BladeGAN


@pytest.mark.parametrize("pitch", [20.0, 40.0])
def test_restore_mounting_and_exact_radial_endpoints(pitch):
    pytest.importorskip("PropGen.GAN.PropellerCamberThicknessData")
    gan = BladeGAN.__new__(BladeGAN)
    root, tip = 0.01, 0.127
    gan.reference = dict(hub_radius=root, tip_radius=tip, hub_geometry_key="unused")
    chordwise = np.linspace(0.0, 1.0, 7)
    # Reference's chord direction in LFProp's (axial, radial, motion) frame.
    theta = np.deg2rad(pitch)
    tangent = np.array([-np.sin(theta), 0.0, -np.cos(theta)])
    root_section = (chordwise[:, None] - 0.5) * tangent * 0.02
    root_section[:, 1] = root
    gan.fields = lambda blade: SimpleNamespace(
        camber=root_section[None] / tip, chordwise_grid=chordwise
    )
    captured = {}

    def convert(vertices, faces, options):
        captured["vertices"] = vertices
        return dict(r=np.array([root - 1e-9, tip + 1e-9]), tip_radius=tip + 1e-9)

    gan.convert = convert
    camber = np.zeros((1, 5, 7, 3))
    camber[0, :, :, 0] = (chordwise - 0.5)[None] * 0.2
    camber[0, :, :, 1] = np.linspace(0.0, 1.0, 5)[:, None]
    thickness = np.broadcast_to(0.01 * np.sin(np.pi * chordwise), (1, 5, 7)).copy()
    result = gan.decoded_blade(dict(camber=camber, half_thickness=thickness))
    # APC's chord must follow +motion / -axial at the reference mounting pitch.
    vertices = captured["vertices"]
    root_vertices = vertices[np.isclose(vertices[:, 1], root)]
    _, _, axes = np.linalg.svd(
        root_vertices[:, [0, 2]] - root_vertices[:, [0, 2]].mean(axis=0)
    )
    axis = axes[0]
    if axis[0] < 0:
        axis *= -1
    np.testing.assert_allclose(
        -np.rad2deg(np.arctan2(axis[1], axis[0])), pitch, atol=1e-6
    )
    assert result["r"][0] == root
    assert result["r"][-1] == result["tip_radius"] == tip
