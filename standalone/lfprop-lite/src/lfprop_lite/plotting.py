"""English plots for one analyzed blade or a collection of analyzed blades."""

import numpy as np


def _pyplot():
    try:
        import matplotlib.pyplot as plt
        import scienceplots  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install plotting support with uv sync --extra notebooks") from exc
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors),
        }
    )
    return plt


def _results(result):
    return result.results if hasattr(result, "results") else [result]


def plot_sections(result):
    """Compare AoA, Cl, Cd, lift/drag per span, induction, Re and confidence.

    Forces are per blade; lift and drag are in the section flow frame.
    Integrated section thrust/torque remain available in result.sections.
    """
    plt = _pyplot()
    figure, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True)
    fields = [
        ("angle_of_attack_deg", "Angle of attack [deg]"),
        ("lift_coefficient", "Lift coefficient [-]"),
        ("drag_coefficient", "Drag coefficient [-]"),
        ("lift_per_span_N_m", "Lift per span [N/m]"),
        ("drag_per_span_N_m", "Drag per span [N/m]"),
        ("inflow_angle_deg", "Inflow angle [deg]"),
        ("induced_velocity", "Induced velocity [m/s]"),
        ("reynolds_number", "Reynolds number [-]"),
        ("neuralfoil_analysis_confidence", "NeuralFoil confidence [-]"),
    ]
    for item in _results(result):
        valid = item.propeller.aerodynamic_section_mask
        sections = item.sections.loc[valid]
        radius = sections.r / item.propeller.geometry["tip_radius"]
        for axis, (column, label) in zip(axes.flat, fields, strict=True):
            axis.plot(radius, sections[column], label=item.name)
            axis.set_ylabel(label)
    for axis in axes[-1]:
        axis.set_xlabel("Relative radius r/R [-]")
    axes[0, 0].legend()
    figure.tight_layout()
    return figure, axes


def _surface(result, field, points=160):
    """Loft contours and fields with identical arc-length sampling.

    Resampling supports unequal contour sizes and preserves correspondence
    between the geometry and the pressure/stress at its boundary points.
    """
    geometry = result.propeller.geometry
    coordinates, values = [], []
    for i, profile in enumerate(geometry["airfoils"]):
        # Drop duplicate zero-length segments before arc-length interpolation.
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        keep = np.r_[True, np.diff(arc) > 1e-12]
        target = np.linspace(0, arc[-1], points)
        local = np.stack([np.interp(target, arc[keep], profile[keep, j]) for j in range(2)], axis=1)
        local *= geometry["chord"][i]
        theta = np.deg2rad(geometry["twist"][i])
        tangential = (
            -geometry["sweep"][i] + np.cos(theta) * local[:, 0] + np.sin(theta) * local[:, 1]
        )
        axial = geometry["rake"][i] - np.sin(theta) * local[:, 0] + np.cos(theta) * local[:, 1]
        coordinates.append(np.column_stack((tangential, np.full(points, geometry["r"][i]), axial)))
        values.append(np.interp(target, arc[keep], np.asarray(field[i])[keep]))
    coordinates, values = np.asarray(coordinates), np.asarray(values)
    vertices, colors = [], []
    for i in range(len(coordinates) - 1):
        # Do not interpolate a predicted field across an inactive station.
        if not np.all(np.isfinite(values[i : i + 2])):
            continue
        for j in range(points - 1):
            for indices in (
                ((i, j), (i + 1, j), (i + 1, j + 1)),
                ((i, j), (i + 1, j + 1), (i, j + 1)),
            ):
                vertices.append([coordinates[a, b] for a, b in indices])
                colors.append(np.mean([values[a, b] for a, b in indices]))
    return np.asarray(vertices), np.asarray(colors), coordinates


def _render(
    result, fields, label, cmap, full_propeller=False, view=(35, -55), limits=None, show_axes=False
):
    from matplotlib import cm, colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt = _pyplot()
    results = _results(result)
    meshes = [_surface(item, field) for item, field in zip(results, fields, strict=True)]
    all_values = np.concatenate([mesh[1] for mesh in meshes])
    if not len(all_values):
        raise ValueError("No finite surface values to render.")
    lo, hi = limits if limits is not None else (float(all_values.min()), float(all_values.max()))
    if lo == hi:
        hi = lo + 1
    norm = (
        colors.TwoSlopeNorm(vcenter=0, vmin=lo, vmax=hi)
        if cmap == "coolwarm" and lo < 0 < hi
        else colors.Normalize(lo, hi)
    )
    figure = plt.figure(figsize=(6 * len(results), 6), layout="constrained")
    axes = []
    for index, (item, mesh) in enumerate(zip(results, meshes, strict=True)):
        axis = figure.add_subplot(1, len(results), index + 1, projection="3d", proj_type="ortho")
        vertices, values, coordinates = mesh
        copies = item.propeller.n_blades if full_propeller else 1
        extent = []
        for blade in range(copies):
            angle = 2 * np.pi * blade / item.propeller.n_blades
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
            )
            rotated = vertices @ rotation.T
            axis.add_collection3d(
                Poly3DCollection(
                    rotated,
                    facecolors=plt.get_cmap(cmap)(norm(values)),
                    edgecolors="none",
                    linewidths=0,
                    rasterized=True,
                )
            )
            extent.append(coordinates.reshape(-1, 3) @ rotation.T)
        cloud = np.concatenate(extent)
        lower, upper = cloud.min(axis=0), cloud.max(axis=0)
        span = np.maximum(upper - lower, 1e-5)
        for setter, a, b, margin in zip(
            (axis.set_xlim, axis.set_ylim, axis.set_zlim),
            lower,
            upper,
            0.05 * span,
            strict=True,
        ):
            setter(a - margin, b + margin)
        axis.set_box_aspect(span)
        axis.view_init(*view)
        axis.set(xlabel="Tangential [m]", ylabel="Radial [m]", zlabel="Axial [m]")
        if not show_axes:
            axis.set_axis_off()
            axis.text2D(
                0.02,
                0.02,
                f"Tip radius: {item.propeller.geometry['tip_radius']:.3f} m",
                transform=axis.transAxes,
            )
        if len(results) > 1:
            axis.text2D(0.02, 0.95, item.name, transform=axis.transAxes)
        axes.append(axis)
    figure.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.65, label=label)
    return figure, axes


def plot_pressure(result, *, coefficient=False, **kwargs):
    """Render estimated gauge pressure (Pa), or Cp with coefficient=True.

    Shared color limits make collections comparable. Inactive hub/tip
    regions are omitted rather than assigned fictitious zero pressures.
    full_propeller=True repeats the blade around the structural axial z axis.
    """
    fields = [
        item.pressure.cp if coefficient else item.pressure.pressure_Pa for item in _results(result)
    ]
    label = "Estimated pressure coefficient [-]" if coefficient else "Estimated gauge pressure [Pa]"
    return _render(result, fields, label, "coolwarm", **kwargs)


def plot_stress(result, **kwargs):
    """Render per-contour-point von Mises stress in MPa, with shared limits."""
    fields = [item.stress.von_mises_stress / 1e6 for item in _results(result)]
    return _render(result, fields, "Von Mises stress [MPa]", "inferno", **kwargs)
