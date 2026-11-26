"""Inference with the installed NeuralFoil 0.3.2 weights.

Input scaling, symmetry and output decoding are adapted from NeuralFoil,
copyright (c) 2023 Peter Sharpe, MIT license: LICENSES/NeuralFoil.txt.
Only the dense network runs on the selected device; NumPy input/output
transforms and AeroSandbox's aerodynamic corrections retain their CPU path.
"""

# MIT License
#
# Copyright (c) 2023-2023 Peter Sharpe
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from contextlib import nullcontext
from functools import lru_cache
from importlib.metadata import version
from threading import Lock

import aerosandbox as asb
import aerosandbox.numpy as anp
import numpy as np
import torch
from neuralfoil import main as native

from ._stress_recovery import _CUDA_LOCK

_NETWORK_LOCK = Lock()
_MIN_EDGE_VELOCITY_RATIO = 1e-7


@lru_cache(maxsize=8)
def _lookup_version(lookup, package):
    """Reading package metadata hits the filesystem; every section cache asks."""
    return lookup(package)


def _installed_version(package):
    # ``version`` is part of the key so that replacing it takes effect.
    return _lookup_version(version, package)


def resolve_inference_device(device):
    from ._neuralfoil_service import _client

    name = str(device).lower()
    # The parent has already validated the device. Do not touch CUDA here:
    # even querying the current device would initialize a worker context.
    if _client is not None and (name in {"auto", "cuda"} or name.startswith("cuda:")):
        return "cuda:0" if name in {"auto", "cuda"} else name
    if name == "cpu":
        return name
    if name == "auto":
        if (
            not torch.cuda.is_available()
            or _installed_version("neuralfoil") != "0.3.2"
            or asb.__version__ != "4.2.9"
        ):
            return "cpu"
        return f"cuda:{torch.cuda.current_device()}"
    if name != "cuda" and not name.startswith("cuda:"):
        raise ValueError("neuralfoil_device must be auto, cpu, cuda or cuda:<index>.")
    if _installed_version("neuralfoil") != "0.3.2":
        raise RuntimeError("CUDA NeuralFoil inference requires NeuralFoil 0.3.2.")
    if asb.__version__ != "4.2.9":
        raise RuntimeError("CUDA NeuralFoil inference requires AeroSandbox 4.2.9.")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA NeuralFoil inference requested but CUDA is unavailable."
        )
    selected = torch.device(name)
    index = torch.cuda.current_device() if selected.index is None else selected.index
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable.")
    return f"cuda:{index}"


class _Network:
    def __init__(self, model_size, device):
        if _installed_version("neuralfoil") != "0.3.2":
            raise RuntimeError("Torch inference requires NeuralFoil 0.3.2.")
        if model_size not in native._nn_parameters:
            raise ValueError(f"Invalid NeuralFoil model_size={model_size!r}.")
        parameters = native._nn_parameters[model_size]
        indices = sorted({int(key.split(".")[1]) for key in parameters})
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == "cuda" else torch.float64
        self.lock = Lock()
        with _CUDA_LOCK if self.device.type == "cuda" else nullcontext():
            self.layers = [
                (
                    torch.tensor(
                        parameters[f"net.{i}.weight"],
                        device=device,
                        dtype=self.dtype,
                    ),
                    torch.tensor(
                        parameters[f"net.{i}.bias"], device=device, dtype=self.dtype
                    ),
                )
                for i in indices
            ]

    def __call__(self, inputs):
        # Own each query's output; persistent weights are shared read-only.
        # Serializing GPU calls also bounds concurrent polar-worker allocations.
        with (
            self.lock,
            _CUDA_LOCK if self.device.type == "cuda" else nullcontext(),
            torch.inference_mode(),
        ):
            x = torch.as_tensor(inputs.T.copy(), device=self.device, dtype=self.dtype)
            for index, (weight, bias) in enumerate(self.layers):
                x = torch.addmm(bias[:, None], weight, x)
                if index + 1 < len(self.layers):
                    x = torch.nn.functional.silu(x)
            return x.T.cpu().numpy().astype(np.float64)


@lru_cache(maxsize=8)
def _network(model_size, device):
    return _Network(model_size, device)


def get_aero_from_kulfan_parameters(
    *,
    kulfan_parameters,
    alpha,
    Re,
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="large",
    device="cuda:0",
):
    """Preserve all 198 raw outputs and the network's two symmetry passes."""
    rows = [
        *kulfan_parameters["upper_weights"],
        *kulfan_parameters["lower_weights"],
        kulfan_parameters["leading_edge_weight"],
        kulfan_parameters["TE_thickness"] * 50,
        anp.sind(2 * alpha),
        anp.cosd(alpha),
        1 - anp.cosd(alpha) ** 2,
        (np.log(Re) - 12.5) / 3.5,
        (n_crit - 9) / 4.5,
        xtr_upper,
        xtr_lower,
    ]
    count = max(np.size(row) for row in rows)
    x = np.stack([np.ones(count) * row for row in rows], axis=1)
    flipped = x.copy()
    flipped[:, :8] = -x[:, 8:16]
    flipped[:, 8:16] = -x[:, :8]
    flipped[:, 16] = -x[:, 16]
    flipped[:, 18] = -x[:, 18]
    flipped[:, 23] = x[:, 24]
    flipped[:, 24] = x[:, 23]
    # One transfer/network dispatch for both symmetry passes.
    from ._neuralfoil_service import remote_inference

    inputs = np.concatenate((x, flipped))
    outputs = remote_inference(model_size, str(device), inputs)
    if outputs is None:
        with _NETWORK_LOCK:
            network = _network(model_size, str(device))
        outputs = network(inputs)
    y, yf = outputs[:count], outputs[count:]
    denominator = 2 * native._scaled_input_distribution["N_inputs"]
    y[:, 0] -= native._squared_mahalanobis_distance(x) / denominator
    yf[:, 0] -= native._squared_mahalanobis_distance(flipped) / denominator
    unflipped = yf.copy()
    unflipped[:, 1] = -yf[:, 1]
    unflipped[:, 3] = -yf[:, 3]
    unflipped[:, 4] = yf[:, 5]
    unflipped[:, 5] = yf[:, 4]
    n = len(native.bl_x_points)
    unflipped[:, 6 : 6 + n * 2] = yf[:, 6 + n * 3 : 6 + n * 5]
    unflipped[:, 6 + n * 3 : 6 + n * 5] = yf[:, 6 : 6 + n * 2]
    unflipped[:, 6 + n * 2 : 6 + n * 3] = -yf[:, 6 + n * 5 : 6 + n * 6]
    unflipped[:, 6 + n * 5 : 6 + n * 6] = -yf[:, 6 + n * 2 : 6 + n * 3]
    fused = (y + unflipped) / 2
    fused[:, 0] = native._sigmoid(fused[:, 0])
    fused[:, 4:6] = np.clip(fused[:, 4:6], 0, 1)
    upper_ue = fused[:, 6 + n * 2 : 6 + n * 3]
    lower_ue = fused[:, 6 + n * 5 : 6 + n * 6]
    upper_ue_magnitude = np.maximum(np.abs(upper_ue), _MIN_EDGE_VELOCITY_RATIO)
    lower_ue_magnitude = np.maximum(np.abs(lower_ue), _MIN_EDGE_VELOCITY_RATIO)
    upper_theta = (10 ** fused[:, 6 : 6 + n] - 0.1) / (
        upper_ue_magnitude * np.reshape(Re, (-1, 1))
    )
    lower_theta = (10 ** fused[:, 6 + n * 3 : 6 + n * 4] - 0.1) / (
        lower_ue_magnitude * np.reshape(Re, (-1, 1))
    )
    upper_h = 2.6 * np.exp(fused[:, 6 + n : 6 + n * 2])
    lower_h = 2.6 * np.exp(fused[:, 6 + n * 4 : 6 + n * 5])
    return {
        "analysis_confidence": fused[:, 0],
        "CL": fused[:, 1] / 2,
        "CD": np.exp((fused[:, 2] - 2) * 2),
        "CM": fused[:, 3] / 20,
        "Top_Xtr": fused[:, 4],
        "Bot_Xtr": fused[:, 5],
        **{f"upper_bl_theta_{i}": upper_theta[:, i] for i in range(n)},
        **{f"upper_bl_H_{i}": upper_h[:, i] for i in range(n)},
        **{f"upper_bl_ue/vinf_{i}": upper_ue[:, i] for i in range(n)},
        **{f"lower_bl_theta_{i}": lower_theta[:, i] for i in range(n)},
        **{f"lower_bl_H_{i}": lower_h[:, i] for i in range(n)},
        **{f"lower_bl_ue/vinf_{i}": lower_ue[:, i] for i in range(n)},
    }
