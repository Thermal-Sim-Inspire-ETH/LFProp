import numpy as np
from scipy.interpolate import interp1d
import plotly.graph_objects as go
from IPython.display import display

def compute_COM(x, y):
    xi = x[:-1]
    yi = y[:-1]
    xi1 = x[1:]
    yi1 = y[1:]

    a = xi * yi1 - xi1 * yi
    A = 0.5 * np.sum(a)

    Cx = (1 / (6 * A)) * np.sum((xi + xi1) * a)
    Cy = (1 / (6 * A)) * np.sum((yi + yi1) * a)
    return Cx, Cy

def plot_blade_3d(blade_dict, FIGPATH=None, save=False):
    r_list = blade_dict['r']
    chord_list = blade_dict['chord']
    twist_list = blade_dict['twist']
    com_shift_list = blade_dict['COM_shift']
    airfoil_sections = blade_dict['airfoil']

    x_lines, y_lines, z_lines = [], [], []
    
    for r, chord, twist, com_shift, section in zip(r_list, chord_list, twist_list, com_shift_list, airfoil_sections):
        x = np.array(section[:, 0]) * chord
        z = np.array(section[:, 1]) * chord
        com = compute_COM(x, z)
        x_centered = x - com[0]
        z_centered = z - com[1]
        theta = -np.radians(twist)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        x_final = cos_t * x_centered - sin_t * z_centered - com_shift[0]
        z_final = sin_t * x_centered + cos_t * z_centered + com_shift[1]
        y_final = np.full_like(x_final, r)
        x_lines.append(100 * x_final)
        y_lines.append(100 * y_final)
        z_lines.append(100 * z_final)

    X_grid = np.array([chord_list[i] * np.array(airfoil_sections[i][:, 0]) for i in range(len(airfoil_sections))])
    Z_grid = np.array([chord_list[i] * np.array(airfoil_sections[i][:, 1]) for i in range(len(airfoil_sections))])

    for i in range(len(airfoil_sections)):
        com = compute_COM(X_grid[i], Z_grid[i])
        x_centered = X_grid[i] - com[0]
        z_centered = Z_grid[i] - com[1]
        theta = -np.radians(twist_list[i])
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        X_grid[i] = cos_t * x_centered - sin_t * z_centered - com_shift_list[i][0]
        Z_grid[i] = sin_t * x_centered + cos_t * z_centered + com_shift_list[i][1]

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
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode='lines',
            line=dict(color='black', width=2),
            showlegend=False
        ))

    fig.add_trace(go.Surface(
        x=X_plot,
        y=Y_plot,
        z=Z_plot,
        colorscale='Greys',
        opacity=0.8,
        showscale=False
    ))

    fig.update_layout(
        scene=dict(
            xaxis_title='X [cm]',
            yaxis_title='Y [cm]',
            zaxis_title='Z [cm]',
            aspectmode='data',
            camera=dict(eye=dict(x=1, y=3, z=0.4))
        ),
        width = 1500,
        margin = {'t':100, 'b':100, 'l':100},
        template='plotly_white'
    )

    # fig.show()
    display(fig)
    if save:
        fig.write_image(f'{FIGPATH}/optBlade.svg')