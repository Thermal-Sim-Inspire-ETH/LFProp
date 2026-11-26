"""Inference-only rational-Bezier airfoil generator used by optimization."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_spacing(n_points: int, *, include_le: bool) -> torch.Tensor:
    indices = torch.arange(n_points, dtype=torch.float32)
    if include_le:
        theta = math.pi * indices / (n_points - 1)
    else:
        theta = math.pi * (indices + 1) / n_points
    x = 0.5 * (1.0 - torch.cos(theta))
    if include_le:
        x[0] = 0.0
    x[-1] = 1.0
    return x


def _bernstein_basis(x: torch.Tensor, degree: int) -> torch.Tensor:
    indices = torch.arange(degree + 1, dtype=x.dtype, device=x.device)
    coefficients = torch.tensor(
        [math.comb(degree, index) for index in range(degree + 1)],
        dtype=x.dtype,
        device=x.device,
    )
    return (
        coefficients
        * x.unsqueeze(-1).pow(indices)
        * (1.0 - x).unsqueeze(-1).pow(degree - indices)
    )


class _CamberThicknessDecoder(nn.Module):
    """Inference copy of PropGen's Conv1D camber/thickness decoder."""

    def __init__(
        self,
        latent_dim: int,
        bezier_degree: int,
        n_surface_points: int,
        max_abs_camber: float = 0.25,
        max_half_thickness: float = 0.25,
        min_control_half_thickness: float = 1e-6,
        thickness_parameterization: str = "bezier",
    ) -> None:
        super().__init__()
        if thickness_parameterization not in {"bezier", "cst"}:
            raise ValueError(
                "thickness_parameterization must be 'bezier' or 'cst'."
            )
        self.latent_dim = latent_dim
        self.bezier_degree = bezier_degree
        self.n_surface_points = n_surface_points
        self.max_abs_camber = max_abs_camber
        self.max_half_thickness = max_half_thickness
        self.min_control_half_thickness = min_control_half_thickness
        self.thickness_parameterization = thickness_parameterization
        self.n_controls = bezier_degree + 1
        self.depth_cpw = 32 * 8
        self.dim_cpw = math.ceil(self.n_controls / 8)

        self.dense1 = nn.Linear(latent_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024, momentum=0.9)
        self.dense2 = nn.Linear(1024, self.dim_cpw * self.depth_cpw)
        self.bn2 = nn.BatchNorm1d(self.dim_cpw * self.depth_cpw, momentum=0.9)
        self.convT1 = nn.ConvTranspose1d(
            self.depth_cpw, self.depth_cpw // 2, 4, stride=2, padding=1
        )
        self.bn3 = nn.BatchNorm1d(self.depth_cpw // 2, momentum=0.9)
        self.convT2 = nn.ConvTranspose1d(
            self.depth_cpw // 2, self.depth_cpw // 4, 4, stride=2, padding=1
        )
        self.bn4 = nn.BatchNorm1d(self.depth_cpw // 4, momentum=0.9)
        self.convT3 = nn.ConvTranspose1d(
            self.depth_cpw // 4, self.depth_cpw // 8, 4, stride=2, padding=1
        )
        self.bn5 = nn.BatchNorm1d(self.depth_cpw // 8, momentum=0.9)
        self.camber_head = nn.Conv1d(self.depth_cpw // 8, 1, kernel_size=1)
        self.thickness_head = nn.Conv1d(self.depth_cpw // 8, 1, kernel_size=1)

        x_ct = _cosine_spacing(n_surface_points, include_le=True)
        x_lower = _cosine_spacing(n_surface_points, include_le=False)
        self.register_buffer("x_ct", x_ct)
        self.register_buffer("x_lower", x_lower)
        self.register_buffer("basis_ct", _bernstein_basis(x_ct, bezier_degree))
        self.register_buffer("basis_lower", _bernstein_basis(x_lower, bezier_degree))
        cst_normalizer = 2.0 / (3.0 * math.sqrt(3.0))
        self.register_buffer(
            "class_ct",
            torch.sqrt(x_ct.clamp_min(0.0)) * (1.0 - x_ct) / cst_normalizer,
            persistent=False,
        )
        self.register_buffer(
            "class_lower",
            torch.sqrt(x_lower.clamp_min(0.0)) * (1.0 - x_lower) / cst_normalizer,
            persistent=False,
        )

    def _evaluate_half_thickness(
        self,
        controls: torch.Tensor,
        basis: torch.Tensor,
        class_function: torch.Tensor,
    ) -> torch.Tensor:
        shape = controls @ basis.T
        if self.thickness_parameterization == "cst":
            return shape * class_function
        return shape

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        cpw = F.leaky_relu(self.bn1(self.dense1(latent)), 0.2)
        cpw = F.leaky_relu(self.bn2(self.dense2(cpw)), 0.2)
        cpw = cpw.view(len(latent), self.depth_cpw, self.dim_cpw)
        cpw = F.leaky_relu(self.bn3(self.convT1(cpw)), 0.2)
        cpw = F.leaky_relu(self.bn4(self.convT2(cpw)), 0.2)
        cpw = F.leaky_relu(self.bn5(self.convT3(cpw)), 0.2)

        camber_logits = self.camber_head(cpw)
        thickness_logits = self.thickness_head(cpw)
        if camber_logits.shape[-1] != self.n_controls:
            camber_logits = F.interpolate(
                camber_logits, size=self.n_controls, mode="linear", align_corners=True
            )
            thickness_logits = F.interpolate(
                thickness_logits,
                size=self.n_controls,
                mode="linear",
                align_corners=True,
            )
        camber_interior = self.max_abs_camber * torch.tanh(camber_logits[:, 0, 1:-1])
        thickness_logits = thickness_logits[:, 0, :]
        thickness_fraction = torch.sigmoid(thickness_logits)
        thickness_values = (
            self.min_control_half_thickness
            + (self.max_half_thickness - self.min_control_half_thickness)
            * thickness_fraction
        )
        zeros = latent.new_zeros((len(latent), 1))
        camber_controls = torch.cat([zeros, camber_interior, zeros], dim=1)
        thickness_controls = (
            thickness_values
            if self.thickness_parameterization == "cst"
            else torch.cat([zeros, thickness_values[:, 1:-1], zeros], dim=1)
        )

        camber = camber_controls @ self.basis_ct.T
        half_thickness = self._evaluate_half_thickness(
            thickness_controls,
            self.basis_ct,
            self.class_ct,
        )
        upper_y = camber + half_thickness
        lower_y = camber_controls @ self.basis_lower.T - self._evaluate_half_thickness(
            thickness_controls,
            self.basis_lower,
            self.class_lower,
        )
        upper = torch.stack([self.x_ct.expand_as(upper_y), upper_y], dim=-1)
        lower = torch.stack([self.x_lower.expand_as(lower_y), lower_y], dim=-1)
        coordinates = torch.cat([torch.flip(upper, dims=[1]), lower], dim=1)
        trailing_edge = coordinates.new_tensor([1.0, 0.0]).view(1, 1, 2)
        trailing_edge = trailing_edge.expand(len(coordinates), -1, -1)
        coordinates = torch.cat(
            [trailing_edge, coordinates[:, 1:-1], trailing_edge], dim=1
        )
        return coordinates.unsqueeze(1)


class _Generator(nn.Module):
    def __init__(self, bezier_degree, latent_dim, noise_dim, n_points=192):
        super().__init__()
        if n_points < 4:
            raise ValueError("n_points must be at least 4.")
        self.bezier_degree = bezier_degree
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        self.n_points = n_points

        self.depth_cpw = 32 * 8
        self.dim_cpw = (self.bezier_degree + 1) // 8
        self.kernel_size = (4, 3)
        self.EPSILON = 1e-7

        # Dense and BatchNorm layers for control points and weights (cpw path)
        input_dim = latent_dim + noise_dim if noise_dim > 0 else latent_dim
        self.dense1 = nn.Linear(input_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024, momentum=0.9)

        self.dense2 = nn.Linear(1024, self.dim_cpw * 3 * self.depth_cpw)
        self.bn2 = nn.BatchNorm1d(self.dim_cpw * 3 * self.depth_cpw, momentum=0.9)

        self.convT1 = nn.ConvTranspose2d(
            self.depth_cpw,
            self.depth_cpw // 2,
            self.kernel_size,
            stride=(2, 1),
            padding=(1, 1),
        )
        self.bn3 = nn.BatchNorm2d(self.depth_cpw // 2, momentum=0.9)

        self.convT2 = nn.ConvTranspose2d(
            self.depth_cpw // 2,
            self.depth_cpw // 4,
            self.kernel_size,
            stride=(2, 1),
            padding=(1, 1),
        )
        self.bn4 = nn.BatchNorm2d(self.depth_cpw // 4, momentum=0.9)

        self.convT3 = nn.ConvTranspose2d(
            self.depth_cpw // 4,
            self.depth_cpw // 8,
            self.kernel_size,
            stride=(2, 1),
            padding=(1, 1),
        )
        self.bn5 = nn.BatchNorm2d(self.depth_cpw // 8, momentum=0.9)

        self.conv_cp = nn.Conv2d(
            self.depth_cpw // 8, 1, kernel_size=(1, 2), padding=0
        )  # Control points (coords)
        self.conv_w = nn.Conv2d(
            self.depth_cpw // 8, 1, kernel_size=(1, 3), padding=0
        )  # Weights

        # Dense and BatchNorm layers for data points parameters (db path)
        self.db_dense1 = nn.Linear(input_dim, 1024)
        self.db_bn1 = nn.BatchNorm1d(1024, momentum=0.9)

        self.db_dense2 = nn.Linear(1024, 256)
        self.db_bn2 = nn.BatchNorm1d(256, momentum=0.9)

        self.db_dense3 = nn.Linear(256, self.n_points - 1)

    def forward(self, c, z=None):
        # Concatenate condition vector and noise vector if noise is used
        if self.noise_dim == 0 or z is None:
            cz = c
        else:
            cz = torch.cat([c, z], dim=-1)

        # Flatten input to 2D (batch, features)
        if len(cz.shape) > 2:
            cz = cz.view(cz.size(0), -1)

        # ===== cpw pathway =====
        cpw = self.dense1(cz)
        cpw = self.bn1(cpw)
        cpw = F.leaky_relu(cpw, 0.2)

        cpw = self.dense2(cpw)
        cpw = self.bn2(cpw)
        cpw = F.leaky_relu(cpw, 0.2)

        # Reshape to (batch, channels, height, width) for ConvTranspose2d
        cpw = cpw.view(-1, self.depth_cpw, self.dim_cpw, 3)

        cpw = self.convT1(cpw)
        cpw = self.bn3(cpw)
        cpw = F.leaky_relu(cpw, 0.2)

        cpw = self.convT2(cpw)
        cpw = self.bn4(cpw)
        cpw = F.leaky_relu(cpw, 0.2)

        cpw = self.convT3(cpw)
        cpw = self.bn5(cpw)
        cpw = F.leaky_relu(cpw, 0.2)

        # Control points output: shape (batch, 1, H, W) with W=2 (coords)
        cp = self.conv_cp(cpw)
        cp = torch.tanh(cp)

        # Rearrange control points to (batch, n_control_points, 2)
        cp = cp.permute(0, 2, 3, 1).contiguous().view(cp.size(0), -1, 2)

        # Enforce a shared trailing-edge control point.
        cp_te = cp.new_tensor([[1.0, 0.0]]).unsqueeze(0).expand(cp.shape[0], -1, -1)
        cp_mid = cp[:, 1:-1, :]
        cp = torch.cat([cp_te, cp_mid, cp_te], dim=1)

        # Weights output: shape (batch, 1, H, W)
        w = self.conv_w(cpw)
        w = torch.sigmoid(w)
        w = w.permute(0, 2, 3, 1).contiguous().view(w.size(0), -1, 1)

        # ===== db pathway =====
        db = self.db_dense1(cz)
        db = self.db_bn1(db)
        db = F.leaky_relu(db, 0.2)

        db = self.db_dense2(db)
        db = self.db_bn2(db)
        db = F.leaky_relu(db, 0.2)

        db = self.db_dense3(db)
        db = F.softmax(db, dim=-1)

        # Cumulative sum for data point parameters, including exact endpoints.
        zero_pad = torch.zeros(db.size(0), 1, device=db.device)
        one_pad = torch.ones(db.size(0), 1, device=db.device)
        ub = torch.cat([zero_pad, torch.cumsum(db, dim=1)[:, :-1], one_pad], dim=1)
        ub = ub.unsqueeze(-1)

        # ===== Bezier basis computation =====
        num_cp = self.bezier_degree + 1
        lbs = ub.repeat(1, 1, num_cp)  # (batch, n_data_points, n_control_points)

        pw1 = torch.arange(0, num_cp, device=cz.device).view(1, 1, -1).float()
        pw2 = torch.flip(pw1, dims=[-1])

        lbs = pw1 * torch.log(ub + self.EPSILON) + pw2 * torch.log(
            1 - ub + self.EPSILON
        )
        lc = torch.lgamma(pw1 + 1) + torch.lgamma(pw2 + 1)
        lc = torch.lgamma(torch.tensor(float(num_cp), device=cz.device)) - lc
        lbs = lbs + lc
        lbs = torch.clamp(lbs, min=-30.0, max=30.0)  ###################

        bs = torch.exp(
            lbs
        )  # Bezier basis functions (batch, n_data_points, n_control_points)

        # Weighted control points
        cp_w = cp * w  # (batch, n_control_points, 2) * (batch, n_control_points, 1)
        dp = torch.bmm(bs, cp_w)  # (batch, n_data_points, 2)
        bs_w = torch.bmm(bs, w)  # (batch, n_data_points, 1)
        # dp = dp / bs_w                 # Normalize by weights
        dp = dp / (bs_w + self.EPSILON)

        # Normalize each sampled curve to an exact unit chord. The rational
        # Bezier construction cannot exceed x=1 because all control points
        # satisfy x<=1, but its learned leading edge may have x<0. This affine
        # normalization guarantees at least one sampled point at x=0 and keeps
        # every sampled x coordinate inside [0, 1].
        x = dp[..., 0]
        x_min = torch.amin(x[:, 1:-1], dim=1, keepdim=True)
        x = (x - x_min) / torch.clamp(1.0 - x_min, min=self.EPSILON)
        x = torch.clamp(x, min=0.0, max=1.0)
        dp = torch.stack([x, dp[..., 1]], dim=-1)

        # Return an explicitly closed point array with an exact trailing-edge
        # point at both ends, independent of endpoint evaluation tolerances.
        dp_te = dp.new_tensor([1.0, 0.0]).view(1, 1, 2).expand(dp.shape[0], -1, -1)
        dp = torch.cat([dp_te, dp[:, 1:-1, :], dp_te], dim=1)

        dp = dp.unsqueeze(-1)  # (batch, n_data_points, 2, 1) for output consistency
        dp = dp.permute(0, 3, 1, 2)
        # Outputs: dp (data points), cp (control points), w (weights), ub (u param), db (softmax outputs)
        return dp, cp, w, ub, db


class AirfoilGenerator:
    """Load a trained generator checkpoint and decode optimization variables.

    The original PropGen GAN also constructed a discriminator and both training
    optimizers. LFProp only performs inference, so this focused wrapper retains
    the checkpoint-compatible generator without the unused training machinery.
    """

    def __init__(
        self,
        latent_dim: int = 4,
        noise_dim: int = 10,
        bezier_degree: int = 31,
        n_points: int = 192,
        bounds: tuple[float, float] = (-3.0, 3.0),
        device: str | torch.device = "cuda",
    ) -> None:
        if n_points < 64:
            raise ValueError("n_points must be at least 64.")
        if n_points % 2:
            raise ValueError("n_points must be even.")

        requested_device = torch.device(device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            requested_device = torch.device("cpu")

        self.device = requested_device
        self.latent_dim = int(latent_dim)
        self.noise_dim = int(noise_dim)
        self.bezier_degree = int(bezier_degree)
        self.n_points = int(n_points)
        self.bounds = tuple(float(value) for value in bounds)
        self.generator = _Generator(
            self.bezier_degree,
            self.latent_dim,
            self.noise_dim,
            n_points=self.n_points,
        ).to(self.device)
        self._checkpoint_architecture = "rational_beziergan"

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        bounds: tuple[float, float] = (-3.0, 3.0),
        device: str | torch.device = "cuda",
        latent_dim: int | None = None,
        noise_dim: int | None = None,
        bezier_degree: int | None = None,
        n_points: int | None = None,
    ) -> AirfoilGenerator:
        """Construct a generator using architecture metadata from a checkpoint."""
        path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = cls._read_checkpoint(path)

        decoder_architecture = checkpoint.get("decoder_architecture")
        if decoder_architecture in {
            "conv1d_beziergan",
            "conv1d_cst_beziergan_v3",
        }:
            config = checkpoint.get("config", {})
            missing = {
                "latent_dim",
                "bezier_degree",
                "n_surface_points",
            }.difference(config)
            if missing:
                names = ", ".join(sorted(missing))
                raise ValueError(f"Checkpoint config is missing: {names}.")
            architecture = {
                "latent_dim": int(config["latent_dim"]),
                "noise_dim": 0,
                "bezier_degree": int(config["bezier_degree"]),
                "n_points": 2 * int(config["n_surface_points"]),
            }
        elif "generator" in checkpoint:
            config = checkpoint.get("config", {})
            architecture = {}
            overrides = {
                "latent_dim": latent_dim,
                "noise_dim": noise_dim,
                "bezier_degree": bezier_degree,
                "n_points": n_points,
            }
            for name in ("latent_dim", "noise_dim", "bezier_degree", "n_points"):
                value = checkpoint.get(name, config.get(name, overrides[name]))
                if value is None:
                    raise ValueError(
                        f"Legacy checkpoint does not record {name}; add architecture "
                        "metadata or provide an explicit override."
                    )
                architecture[name] = int(value)
        else:
            raise ValueError(
                "Unsupported airfoil checkpoint: expected a 'generator' state "
                "or a supported Conv1D decoder architecture."
            )

        instance = cls(**architecture, bounds=bounds, device=device)
        instance._load_checkpoint_data(checkpoint)
        return instance

    @staticmethod
    def _read_checkpoint(path: Path) -> dict:
        if not path.is_file():
            raise FileNotFoundError(f"Airfoil checkpoint not found: {path}")
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load generator weights from a PropGen-compatible checkpoint."""
        path = Path(checkpoint_path).expanduser().resolve()
        checkpoint = self._read_checkpoint(path)
        self._load_checkpoint_data(checkpoint)

    def _load_checkpoint_data(self, checkpoint: dict) -> None:
        """Load already-deserialized checkpoint data into this generator."""
        if "generator" in checkpoint:
            checkpoint_n_points = checkpoint.get("n_points")
            if checkpoint_n_points is not None and checkpoint_n_points != self.n_points:
                raise ValueError(
                    f"Checkpoint uses n_points={checkpoint_n_points}, but the "
                    f"generator was initialized with n_points={self.n_points}."
                )
            self.generator.load_state_dict(checkpoint["generator"])
            self._checkpoint_architecture = "rational_beziergan"
        elif checkpoint.get("decoder_architecture") in {
            "conv1d_beziergan",
            "conv1d_cst_beziergan_v3",
        }:
            if self.noise_dim != 0:
                raise ValueError(
                    "Conv1D camber/thickness checkpoints require noise_dim=0."
                )
            config = checkpoint.get("config", {})
            checkpoint_latent_dim = int(config.get("latent_dim", self.latent_dim))
            checkpoint_degree = int(config.get("bezier_degree", self.bezier_degree))
            surface_points = int(config.get("n_surface_points", self.n_points // 2))
            if checkpoint_latent_dim != self.latent_dim:
                raise ValueError(
                    f"Checkpoint uses latent_dim={checkpoint_latent_dim}, but "
                    f"the generator was initialized with latent_dim={self.latent_dim}."
                )
            if checkpoint_degree != self.bezier_degree:
                raise ValueError(
                    f"Checkpoint uses bezier_degree={checkpoint_degree}, but "
                    f"the generator was initialized with bezier_degree={self.bezier_degree}."
                )
            if 2 * surface_points != self.n_points:
                raise ValueError(
                    f"Checkpoint produces {2 * surface_points} contour points, but "
                    f"n_points={self.n_points}."
                )
            self.generator = _CamberThicknessDecoder(
                self.latent_dim,
                self.bezier_degree,
                surface_points,
                thickness_parameterization=str(
                    config.get("thickness_parameterization", "bezier")
                ),
            ).to(self.device)
            state = checkpoint.get("decoder_ema", checkpoint["decoder"])
            self.generator.load_state_dict(state)
            self._checkpoint_architecture = str(checkpoint["decoder_architecture"])
        else:
            raise ValueError(
                "Unsupported airfoil checkpoint: expected a 'generator' state "
                "or a supported Conv1D decoder architecture."
            )
        self.generator.eval()

    def get_airfoil(
        self,
        latent: np.ndarray | torch.Tensor,
        noise: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        """Decode one or more latent/noise codes into airfoil coordinates."""
        latent_tensor = torch.as_tensor(
            latent,
            dtype=torch.float32,
            device=self.device,
        )
        noise_tensor = None
        if self.noise_dim:
            if noise is None:
                raise ValueError("noise is required when noise_dim is non-zero.")
            noise_tensor = torch.as_tensor(
                noise,
                dtype=torch.float32,
                device=self.device,
            )

        self.generator.eval()
        with torch.no_grad():
            if self._checkpoint_architecture in {
                "conv1d_beziergan",
                "conv1d_cst_beziergan_v3",
            }:
                coordinates = self.generator(latent_tensor)
            else:
                coordinates, _, _, _, _ = self.generator(latent_tensor, noise_tensor)
        return coordinates.squeeze().cpu().numpy()
