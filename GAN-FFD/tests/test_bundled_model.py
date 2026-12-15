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
import tomllib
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
import torch
from adapters import BladeGAN
from LFProp.geometry import normalize_propeller_geometry
from LFProp.Optimize.deformative.ffd import FFDBox

with (root / 'Data/APC Dicts/10x7E.pkl').open('rb') as stream:
    reference = pickle.load(stream)
with (root / 'GAN-FFD/config.toml').open('rb') as stream:
    config = tomllib.load(stream)
gan = BladeGAN(root / 'GAN-FFD' / config['model']['checkpoint'], reference)
assert gan.model.model_type == 'ctb_v9d' and gan.step == 100000
latent = gan.encode(reference)
assert latent.shape == (32,) and np.isfinite(latent).all()
with torch.inference_mode():
    controls = gan.model.decoder_ema(torch.as_tensor(latent[None]))
    decoded = gan.model.codec.decode_controls(controls.numpy())
    fields = gan.model.geometry(controls)
for name in ('camber', 'half_thickness', 'leading_edge', 'trailing_edge'):
    np.testing.assert_allclose(fields[name].numpy(), decoded[name], atol=3e-5, rtol=3e-5)
assert np.all((decoded['camber'][:, :, -1] - decoded['camber'][:, :, 0])[..., 2] < 0)
blade = gan.decode(latent)
normalize_propeller_geometry(blade)
assert np.all(blade['chord'] > 0)
assert np.isfinite(blade['airfoils']).all()
np.testing.assert_allclose(blade['r'][[0, -1]],
                           [reference['hub_radius'], reference['tip_radius']])
box = FFDBox(blade, control_points=[3, 3, 3], max_displacement=0.001)
normalize_propeller_geometry(box.deform(np.zeros(box.dim)))
deformed = box.deform(np.random.default_rng(42).uniform(-1e-5, 1e-5, box.dim))
normalize_propeller_geometry(deformed)
inherited = gan.encode(deformed)
assert inherited.shape == latent.shape and np.isfinite(inherited).all()
normalize_propeller_geometry(gan.decode(inherited))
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
