"""Generate a self-contained SDSC blade-geometry dataset."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from LFProp.Optimize.common.problem import APC_CONTINUOUS_LOG_Q_BASELINE
from LFProp.Optimize.generative.airfoil_generator import AirfoilGenerator
from LFProp.Optimize.generative.thickness import (
    distribution_metadata,
    parameter_bounds,
    scale_airfoils,
    thickness_ratio,
)
from LFProp.Optimize.generative.thickness import enabled as thickness_enabled

HUB_RADIUS = 0.01016
def _section(config: dict, name: str) -> dict:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing [{name}] section in configuration.")
    return value


def _bounds(config: dict, latent_dim: int) -> np.ndarray:
    airfoils = _section(config, "airfoils")
    geometry = _section(config, "geometry")
    parameters = config.get("problem", {}).get("parametrization_kwargs", {})
    n_airfoils = int(airfoils.get("n_airfoils", 2))
    if n_airfoils != 2:
        raise ValueError("The SDSC generator requires exactly two airfoil anchors.")

    latent_bounds = tuple(config.get("gan", {}).get("bounds", (-3.0, 3.0)))
    if (
        len(latent_bounds) != 2
        or not np.all(np.isfinite(latent_bounds))
        or latent_bounds[0] >= latent_bounds[1]
    ):
        raise ValueError("[gan].bounds must contain two finite, increasing values.")
    bounds = [latent_bounds] * (n_airfoils * latent_dim)
    bounds.extend([tuple(parameters.get("chord_log_q_offset_bounds", (-2.0, 2.0)))] * 9)
    bounds.append(tuple(parameters.get("chord_root_bounds", (0.005, 0.03))))
    if parameters.get("twist_parametrization", "inverse_power") == "peak_tail":
        bounds.extend(
            (
                tuple(parameters.get("twist_peak_bounds", (10.0, 60.0))),
                tuple(parameters.get("twist_tip_bounds", (0.0, 20.0))),
                tuple(parameters.get("twist_peak_span_bounds", (0.05, 0.20))),
                tuple(parameters.get("twist_exponent_bounds", (0.5, 4.0))),
            )
        )
    else:
        bounds.extend(
            (
                tuple(parameters.get("twist_tip_bounds", (0.0, 20.0))),
                tuple(parameters.get("twist_root_tip_difference_bounds", (10.0, 50.0))),
                tuple(parameters.get("twist_exponent_bounds", (0.05, 7.66838106))),
                tuple(parameters.get("twist_offset_bounds", (0.13449954, 2.0))),
            )
        )
    if thickness_enabled(parameters):
        bounds.extend(parameter_bounds(parameters).tolist())
    bounds.append(tuple(geometry.get("r_tip_bounds", (0.075, 0.127))))
    return np.asarray(bounds, dtype=float)


def _chord_distribution(
    span: np.ndarray, coefficients: np.ndarray, root_chord: float
) -> np.ndarray:
    nodes, weights = np.polynomial.legendre.leggauss(32)
    nodes = (nodes + 1.0) / 2.0
    weights /= 2.0

    def q(points: np.ndarray) -> np.ndarray:
        basis = np.stack(
            [math.comb(8, i) * points**i * (1.0 - points) ** (8 - i) for i in range(9)],
            axis=-1,
        )
        return np.exp(basis @ coefficients)

    q_nodes = q(nodes)
    integral_q = np.sum(weights * q_nodes)
    integral_sq = np.sum(weights * nodes * q_nodes)
    mu = (integral_sq - root_chord) / integral_q
    local_nodes = span[:, None] * nodes[None, :]
    chord = root_chord + np.sum(
        span[:, None] * weights[None, :] * (mu - local_nodes) * q(local_nodes),
        axis=1,
    )
    chord[span == 1.0] = 0.0
    return chord


def _twist_distribution(
    radii: np.ndarray,
    values: np.ndarray,
    tip_radius: float,
    parametrization: str = "inverse_power",
) -> np.ndarray:
    if parametrization == "peak_tail":
        peak, tip, peak_span, exponent = values
        tip = min(tip, peak)
        span = radii / tip_radius
        u = np.clip(span / peak_span, 0.0, 1.0)
        peak_slope = -exponent * (peak - tip) / (1.0 - peak_span)
        inner = (
            (2.0 * u**3 - 3.0 * u**2 + 1.0) * 0.0
            + (-2.0 * u**3 + 3.0 * u**2) * peak
            + (u**3 - u**2) * peak_span * peak_slope
        )
        v = np.clip((span - peak_span) / (1.0 - peak_span), 0.0, 1.0)
        outer = tip + (peak - tip) * (1.0 - v) ** exponent
        return np.where(span <= peak_span, inner, outer)

    tip, difference, exponent, offset = values
    x = radii / tip_radius
    x0 = HUB_RADIUS / tip_radius
    tip_term = (1.0 + offset) ** (-exponent)
    denominator = (x0 + offset) ** (-exponent) - tip_term
    shape = ((x + offset) ** (-exponent) - tip_term) / denominator
    return tip + difference * shape


def _blade(
    design: np.ndarray,
    generator: AirfoilGenerator,
    config: dict,
    *,
    n_sections: int | None = None,
) -> dict:
    airfoil_config = _section(config, "airfoils")
    problem = config.get("problem", {})
    parameters = problem.get("parametrization_kwargs", {})
    n_airfoils = int(airfoil_config.get("n_airfoils", 2))
    if n_sections is None:
        n_sections = int(problem.get("n_sections", 30))
    if n_sections < 2:
        raise ValueError("n_sections must be at least 2.")
    n_blades = int(problem.get("n_blades", 2))
    if str(airfoil_config.get("interpolation", "coordinates")) != "coordinates":
        raise ValueError("The SDSC dataset requires coordinates interpolation.")

    n_codes = n_airfoils * generator.latent_dim
    expected = n_codes + 15 + (5 if thickness_enabled(parameters) else 0)
    if np.asarray(design).shape != (expected,):
        raise ValueError(
            f"Expected {expected} design values, got {np.asarray(design).shape}."
        )
    codes = design[:n_codes].reshape(n_airfoils, generator.latent_dim)
    geometry = design[n_codes:-1]
    coefficients = APC_CONTINUOUS_LOG_Q_BASELINE + geometry[:9]
    root_chord = float(geometry[9])
    twist_values = geometry[10:14]
    tip_radius = float(design[-1])

    radii = np.linspace(HUB_RADIUS + 0.001, tip_radius - 0.001, n_sections)
    span = (radii - HUB_RADIUS) / (tip_radius - HUB_RADIUS)
    anchors = np.asarray(generator.get_airfoil(codes), dtype=float)
    if anchors.ndim == 2:
        anchors = anchors[None, ...]
    anchor_position = span * (n_airfoils - 1)
    lower = np.floor(anchor_position).astype(int)
    upper = np.minimum(lower + 1, n_airfoils - 1)
    fraction = (anchor_position - lower)[:, None, None]
    airfoils = anchors[lower] * (1.0 - fraction) + anchors[upper] * fraction
    thickness_parameters = None
    if thickness_enabled(parameters):
        thickness_parameters = geometry[14:19]
        airfoils = scale_airfoils(
            airfoils,
            thickness_ratio(
                span,
                thickness_parameters,
                family=parameters["thickness_parametrization"],
            ),
        )

    chord = _chord_distribution(span, coefficients, root_chord)
    twist = _twist_distribution(
        radii,
        twist_values,
        tip_radius,
        parameters.get("twist_parametrization", "inverse_power"),
    )
    theta = np.radians(twist)
    blade = {
        "r": radii,
        "chord": chord,
        "twist": twist,
        "sweep": 0.5 * chord * np.cos(theta),
        "rake": 0.5 * chord * np.sin(theta),
        "n_blades": n_blades,
        "airfoils": airfoils,
        "hub_radius": HUB_RADIUS,
        "tip_radius": tip_radius,
        "hub_geometry_key": "E-PERF",
        "section_alignment": "midchord",
        "chord_over_radius": chord / tip_radius,
        "planform_area": float(np.trapezoid(chord, x=radii)),
        "hub_to_tip_ratio": HUB_RADIUS / tip_radius,
        "optimized_r_over_R_range": (
            float(radii[0] / tip_radius),
            float(radii[-1] / tip_radius),
        ),
        "design_rpm": float(problem.get("rpm", 7000.0)),
    }
    if thickness_parameters is not None:
        blade["thickness_distribution"] = distribution_metadata(
            thickness_parameters, parameters
        )
    return blade


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("optimization_config.toml"),
    )
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sections",
        type=int,
        help="Number of radial sections sampled directly from the parametrization.",
    )
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive.")

    config_path = args.config.resolve()
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    checkpoint = config_path.parent / _section(config, "gan")["checkpoint"]
    generator = AirfoilGenerator.from_checkpoint(
        checkpoint, device="cpu", bounds=tuple(config["gan"].get("bounds", (-3.0, 3.0)))
    )
    bounds = _bounds(config, generator.latent_dim)
    sampler = qmc.LatinHypercube(d=len(bounds), seed=args.seed)
    designs = qmc.scale(sampler.random(args.count), bounds[:, 0], bounds[:, 1])

    blades = []
    for index, design in enumerate(designs):
        blade = _blade(design, generator, config, n_sections=args.sections)
        blade["metadata"] = {
            "dataset": {
                "sample_index": index,
                "sampling": "latin_hypercube",
                "seed": args.seed,
                "design_vector": design.tolist(),
            }
        }
        if "thickness_distribution" in blade:
            blade["metadata"]["thickness"] = blade.pop("thickness_distribution")
        blades.append(blade)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    with (output_dir / "blades.pkl").open("wb") as handle:
        pickle.dump(blades, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {
        "schema_version": 1,
        "count": args.count,
        "seed": args.seed,
        "n_sections": args.sections
        or int(config.get("problem", {}).get("n_sections", 30)),
        "sampling": "latin_hypercube",
        "config": config_path.name,
        "checkpoint": checkpoint.name,
        "bounds": bounds.tolist(),
        "thickness_parametrization": config.get("problem", {})
        .get("parametrization_kwargs", {})
        .get("thickness_parametrization"),
        "validated_with_propeller_constructor": False,
        "file": "blades.pkl",
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(output_dir)


if __name__ == "__main__":
    main()
