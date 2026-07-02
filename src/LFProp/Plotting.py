from typing import Any, Mapping, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from IPython.display import display
from scipy.interpolate import interp1d


def compute_COM(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute the 2D polygon centroid using the shoelace formula."""
    xi = x[:-1]
    yi = y[:-1]
    xi1 = x[1:]
    yi1 = y[1:]

    a = xi * yi1 - xi1 * yi
    area = 0.5 * np.sum(a)

    cx = (1 / (6 * area)) * np.sum((xi + xi1) * a)
    cy = (1 / (6 * area)) * np.sum((yi + yi1) * a)
    return float(cx), float(cy)


def build_blade_3d_figure(blade_dict: Mapping[str, Any]) -> go.Figure:
    """Build a plotly figure for a 3D blade surface and its airfoil sections."""
    r_list = np.asarray(blade_dict['r'], dtype=float)
    chord_list = np.asarray(blade_dict['chord'], dtype=float)
    twist_list = np.asarray(blade_dict['twist'], dtype=float)
    airfoil_sections = np.asarray(blade_dict['airfoils'], dtype=float)
    sweep_list = np.asarray(blade_dict['sweep'], dtype=float)
    rake_list = np.asarray(blade_dict['rake'], dtype=float)

    x_lines: list[np.ndarray] = []
    y_lines: list[np.ndarray] = []
    z_lines: list[np.ndarray] = []

    for r, chord, twist, sweep, rake, section in zip(
        r_list,
        chord_list,
        twist_list,
        sweep_list,
        rake_list,
        airfoil_sections,
    ):
        x = np.array(section[:, 0]) * chord
        z = np.array(section[:, 1]) * chord
        com = compute_COM(x, z)
        # Center and rotate the airfoil section around its centroid.
        x_centered = x - com[0]
        z_centered = z - com[1]
        theta = -np.radians(twist)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        x_final = cos_t * x_centered - sin_t * z_centered - sweep
        z_final = sin_t * x_centered + cos_t * z_centered + rake
        y_final = np.full_like(x_final, r)
        x_lines.append(100 * x_final)
        y_lines.append(100 * y_final)
        z_lines.append(100 * z_final)

    X_grid = np.array(
        [
            chord_list[i] * np.array(airfoil_sections[i][:, 0])
            for i in range(len(airfoil_sections))
        ]
    )
    Z_grid = np.array(
        [
            chord_list[i] * np.array(airfoil_sections[i][:, 1])
            for i in range(len(airfoil_sections))
        ]
    )

    for i in range(len(airfoil_sections)):
        com = compute_COM(X_grid[i], Z_grid[i])
        x_centered = X_grid[i] - com[0]
        z_centered = Z_grid[i] - com[1]
        theta = -np.radians(twist_list[i])
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        # Apply the same rotation/shift to the grid used for surface interpolation.
        X_grid[i] = cos_t * x_centered - sin_t * z_centered - sweep_list[i]
        Z_grid[i] = sin_t * x_centered + cos_t * z_centered + rake_list[i]

    Y_grid = np.array(r_list)
    Y_interp = np.linspace(min(r_list), max(r_list), 50)
    X_interp = interp1d(Y_grid, X_grid, kind='cubic', axis=0)(Y_interp)
    Z_interp = interp1d(Y_grid, Z_grid, kind='cubic', axis=0)(Y_interp)
    Y_surf = np.tile(Y_interp[:, None], (1, X_interp.shape[1]))

    X_plot = 100 * X_interp
    Y_plot = 100 * Y_surf
    Z_plot = 100 * Z_interp

    fig = go.Figure()

    for x, y, z in zip(x_lines, y_lines, z_lines):
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode='lines',
                line=dict(color='black', width=2),
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Surface(
            x=X_plot,
            y=Y_plot,
            z=Z_plot,
            colorscale='Greys',
            opacity=0.8,
            showscale=False,
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis_title='X [cm]',
            yaxis_title='Y [cm]',
            zaxis_title='Z [cm]',
            aspectmode='data',
            camera=dict(eye=dict(x=1, y=3, z=0.4)),
        ),
        width=1500,
        margin={'t': 100, 'b': 100, 'l': 100},
        template='plotly_white',
    )

    return fig


def plot_blade_3d(
    blade_dict: Mapping[str, Any],
    FIGPATH: Optional[str] = None,
    save: bool = False,
) -> None:
    """Plot a 3D blade surface and its airfoil sections.

    Args:
        blade_dict: New-format mapping containing r, chord, twist, sweep,
            rake, and airfoils arrays.
        FIGPATH: Optional directory path for saving the image when save=True.
        save: Whether to save the figure as an SVG.
    """
    fig = build_blade_3d_figure(blade_dict)
    display(fig)
    if save:
        fig.write_image(f'{FIGPATH}/optBlade.svg')
