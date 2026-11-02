"""The real GAN–FFD model works without a sibling checkout or CAD programs."""

import os
import subprocess
import sys
from pathlib import Path


def test_bundled_checkpoint_round_trip_without_propgen(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = r"""
import importlib.abc
import pickle
import sys
from pathlib import Path

class BlockExternal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'PropGen', 'cadquery', 'OCP'}:
            raise ImportError(f'External dependency attempted: {fullname}')

sys.meta_path.insert(0, BlockExternal())
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'GAN-FFD'))
import numpy as np
from adapters import BladeGAN
from LFProp.geometry import normalize_propeller_geometry
from LFProp.Optimize.deformative.ffd import FFDBox

with (root / 'Data/10x7E.pkl').open('rb') as stream:
    reference = pickle.load(stream)
gan = BladeGAN(root / 'GAN-FFD/models/v9b_apc_checkpoint.pth', reference)
latent = gan.encode(reference)
assert latent.shape == (32,) and np.isfinite(latent).all()
blade = gan.decode(latent)
normalize_propeller_geometry(blade)
assert np.all(blade['chord'] > 0)
assert np.isfinite(blade['airfoils']).all()
np.testing.assert_allclose(blade['r'][[0, -1]],
                           [reference['hub_radius'], reference['tip_radius']])
box = FFDBox(blade, control_points=[3, 3, 3], max_displacement=0.001)
normalize_propeller_geometry(box.deform(np.zeros(box.dim)))
gan.close()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        cwd=tmp_path,
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
