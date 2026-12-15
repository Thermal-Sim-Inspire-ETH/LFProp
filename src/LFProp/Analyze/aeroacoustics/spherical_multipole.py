"""Observer-independent surface multipoles, Fruncillo et al. (2026), §2."""

from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from .._structural_pressure import surface_pressure
from ._common import observer_tensor, set_weighted_levels


def _numpy(value):
    return (
        value.detach().cpu().double().numpy()
        if torch.is_tensor(value)
        else np.asarray(value)
    )


def _spherical(points):
    # Right-handed permutation: repository rotation axis x becomes spherical z.
    x, y, z = points[:, 1], points[:, 2], points[:, 0]
    r = np.linalg.norm(points, axis=1)
    theta = np.arctan2(np.hypot(x, y), z)
    phi = np.arctan2(y, x)
    return r, theta, phi


def _regular_wave(degree, m, k, points):
    """Regular spherical wave and analytic Cartesian source gradient."""
    r, theta, phi = _spherical(points)
    harmonic, derivatives = sph_harm_y(degree, m, theta, phi, diff_n=1)
    harmonic, derivatives = harmonic.conj(), derivatives.conj()
    j = spherical_jn(degree, k * r)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    er = np.column_stack((ct, st * cp, st * sp))
    et = np.column_stack((-st, ct * cp, ct * sp))
    ep = np.column_stack((np.zeros_like(st), -sp, cp))
    gradient = (k * spherical_jn(degree, k * r, derivative=True) * harmonic)[
        :, None
    ] * er
    gradient += (j / r * derivatives[:, 0])[:, None] * et
    gradient += (j / (r * st) * derivatives[:, 1])[:, None] * ep
    return j * harmonic, gradient


class SphericalMultipole:
    """Steady identical-blade tonal model using full upper/lower surface integrals.

    Implements paper Eqs. (2.11–2.13), with positive harmonics and exp(-iωt).
    Surface geometry connects active radial sections; root/tip caps and viscous
    traction are omitted. Blunt trailing edges are closed with mean side pressure.
    No translation, convection, unsteady loading, or volume quadrupoles. All source
    integration uses CPU float64; public results use the propeller tensor backend.
    Reconstruct this object after changing the geometry or operating point.

    ``n_harmonics`` counts blade-passing harmonics; ``degree_excess`` retains
    degrees m through m+degree_excess. Both require convergence checks. Pressure
    input has the same [station, upper/lower, x/c] convention as surface_pressure.
    """

    def __init__(
        self,
        propeller,
        bemt,
        *,
        rpm=None,
        v_inf=None,
        panels_per_side=40,
        n_harmonics=10,
        degree_excess=8,
        pressure=None,
        pressure_x=None,
    ):
        for name, value, minimum in (
            ("panels_per_side", panels_per_side, 2),
            ("n_harmonics", n_harmonics, 1),
            ("degree_excess", degree_excess, 0),
        ):
            if isinstance(value, bool) or int(value) != value or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if bool(getattr(bemt, "collective_deg", 0)):
            raise ValueError(
                "SphericalMultipole currently requires zero collective pitch."
            )
        self.panels_per_side = int(panels_per_side)
        self.n_harmonics = int(n_harmonics)
        self.degree_excess = int(degree_excess)
        self.propeller = propeller
        self.dtype, self.device = propeller.dtype, propeller.device
        self.rpm, self.v_inf = bemt.resolve_operating_point(rpm, v_inf)
        if not np.isfinite(self.rpm) or self.rpm <= 0:
            raise ValueError("RPM must be finite and positive.")
        self.omega = self.rpm * 2 * np.pi / 60
        self.rho, self.a_inf = (
            float(propeller.environment.rho),
            float(propeller.environment.a_inf),
        )
        self.n_blades = propeller.n_blades
        self.pressure, self.pressure_x, self.pressure_confidence = surface_pressure(
            SimpleNamespace(geometry=propeller.geometry, propeller=propeller),
            bemt,
            self.rpm,
            self.v_inf,
            pressure,
            pressure_x,
        )
        self.source_points, self.area_vectors, self.source_pressure = self._surface(
            int(panels_per_side)
        )
        if self.rotation_radius * self.omega >= self.a_inf:
            raise ValueError("SphericalMultipole requires subsonic surface motion.")
        self.harmonics = self.n_blades * np.arange(1, int(n_harmonics) + 1)
        self.degrees = self.harmonics[:, None] + np.arange(int(degree_excess) + 1)
        self.wavenumbers = self.harmonics * self.omega / self.a_inf
        velocity = np.cross([self.omega, 0, 0], self.source_points)
        vn_area = np.sum(velocity * self.area_vectors, axis=1)
        # Force ON FLUID is +p*n, opposite to aerodynamic force on blade.
        force = self.source_pressure[:, None] * self.area_vectors
        self._integrate_sources(force, vn_area)
        self.frequencies = self._tensor(self.harmonics * self.rpm / 60)

    def _integrate_sources(self, force, vn_area):
        """Cache Eq. 2.11 for integrated fluid forces and normal volume flux."""
        self.loading_coefficients = np.zeros(self.degrees.shape, complex)
        self.thickness_coefficients = np.zeros(self.degrees.shape, complex)
        for h, (m, k) in enumerate(zip(self.harmonics, self.wavenumbers, strict=True)):
            for d, degree in enumerate(self.degrees[h]):
                g, grad = _regular_wave(int(degree), int(m), k, self.source_points)
                self.loading_coefficients[h, d] = (
                    self.n_blades * 1j * k * np.sum(force * grad)
                )
                self.thickness_coefficients[h, d] = (
                    self.n_blades * k**2 * self.rho * self.a_inf * np.sum(vn_area * g)
                )
        self.coefficients = self.loading_coefficients + self.thickness_coefficients
        self.harmonic_power = self._tensor(
            2
            * np.sum(abs(self.coefficients) ** 2, axis=1)
            / (self.rho * self.a_inf * self.wavenumbers**2)
        )

    def _tensor(self, values):
        dtype = (
            (torch.complex128 if self.dtype == torch.float64 else torch.complex64)
            if np.iscomplexobj(values)
            else self.dtype
        )
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def _surface(self, count):
        import aerosandbox as asb

        p = self.propeller
        ids = np.flatnonzero(p.aerodynamic_section_mask)
        if len(ids) < 2 or np.any(np.diff(ids) != 1):
            raise ValueError(
                "Surface requires at least two contiguous active radial stations."
            )
        edges = (1 - np.cos(np.linspace(0, np.pi, count + 1))) / 2
        vertices, pressures = [], []
        for i in ids:
            foil = asb.Airfoil(coordinates=p.geometry["airfoils"][i])
            sides = []
            for coordinates in (foil.upper_coordinates(), foil.lower_coordinates()):
                coordinates = coordinates[np.argsort(coordinates[:, 0])]
                sides.append(
                    np.column_stack(
                        (
                            edges,
                            np.zeros_like(edges),
                            np.interp(edges, coordinates[:, 0], coordinates[:, 1]),
                        )
                    )
                )
            # Upper LE->TE, lower TE->LE: outward cross(chord, span).
            loop = np.concatenate((sides[0], sides[1][::-1]))
            angle = float(p.section_twist_rad[i])
            s, c = np.sin(angle), np.cos(angle)
            rotation = np.array([[-s, 0, c], [0, 1, 0], [-c, 0, -s]])
            origin = np.array(
                [
                    float(p.section_rake[i]),
                    float(p.section_radius[i]),
                    float(p.section_sweep[i]),
                ]
            )
            vertices.append(loop @ rotation.T * float(p.section_chord[i]) + origin)
            pressures.append(
                np.concatenate(
                    (
                        np.interp(edges, self.pressure_x, self.pressure[i, 0]),
                        np.interp(edges[::-1], self.pressure_x, self.pressure[i, 1]),
                    )
                )
            )
        vertices, pressures = np.asarray(vertices), np.asarray(pressures)
        self.source_radius = np.linalg.norm(vertices, axis=-1).max()
        self.rotation_radius = np.linalg.norm(vertices[..., 1:], axis=-1).max()
        points, areas, values = [], [], []
        bary = np.array(
            [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]
        )
        for i in range(len(ids) - 1):
            for j in range(vertices.shape[1]):
                jn = (j + 1) % vertices.shape[1]
                for indices in (
                    ((i, j), (i, jn), (i + 1, jn)),
                    ((i, j), (i + 1, jn), (i + 1, j)),
                ):
                    tri = np.array([vertices[a, b] for a, b in indices])
                    area = np.cross(tri[1] - tri[0], tri[2] - tri[0]) / 2
                    if np.linalg.norm(area) < 1e-20:
                        continue
                    points.extend(bary @ tri)
                    areas.extend(np.broadcast_to(area / 3, (3, 3)))
                    values.extend(
                        bary @ np.array([pressures[a, b] for a, b in indices])
                    )
        return np.asarray(points), np.asarray(areas), np.asarray(values)

    def evaluate(self, observers):
        """Return complex two-sided Fourier coefficients [observer, BPF harmonic]."""
        obs = observer_tensor(observers, dtype=torch.float64, device="cpu").numpy()
        if not np.isfinite(obs).all():
            raise ValueError("Observers must be finite.")
        r, theta, phi = _spherical(obs)
        if np.any(r <= self.source_radius):
            raise ValueError(
                "Observers must lie outside the sphere enclosing the blade."
            )
        result = np.zeros((len(obs), len(self.harmonics)), complex)
        for h, (m, k) in enumerate(zip(self.harmonics, self.wavenumbers, strict=True)):
            for d, degree in enumerate(self.degrees[h]):
                propagation = (
                    spherical_jn(degree, k * r) + 1j * spherical_yn(degree, k * r)
                ) * sph_harm_y(int(degree), int(m), theta, phi)
                result[:, h] += self.coefficients[h, d] * propagation
        return self._tensor(result)

    def run(self, observers, duration=None, *, times=None):
        """Evaluate tones and optional waveform, reusing cached source integrals.

        SPL uses exact tonal RMS (sqrt(2)*abs(p_hat)), independent of duration.
        ``p_tot`` is [observer, time], with exp(-iωt). Default duration is one
        rotor period; explicit times are seconds in the fixed observer frame.
        """
        self.harmonic_pressure = self.evaluate(observers)
        self.spl = 20 * torch.log10(
            np.sqrt(2) * self.harmonic_pressure.abs() / self.propeller.environment.p_ref
        )
        set_weighted_levels(self)
        if times is None:
            duration = 60 / self.rpm if duration is None else float(duration)
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError("duration must be finite and positive.")
            count = max(
                2 * int(self.harmonics[-1]) + 1,
                self.propeller.simulation.timesteps_per_revolution,
            )
            times = (
                np.arange(int(np.ceil(duration * self.rpm / 60 * count)))
                * 60
                / (self.rpm * count)
            )
        times = _numpy(times)
        if times.ndim != 1 or not np.isfinite(times).all():
            raise ValueError("times must be a finite one-dimensional array.")
        self.observer_time = self._tensor(times)
        self.observer_times = self.observer_time[None, :].expand(
            len(self.harmonic_pressure), -1
        )
        phase = torch.exp(
            -2j * np.pi * self.frequencies[:, None] * self.observer_time[None, :]
        )
        self.p_tot = 2 * (self.harmonic_pressure @ phase).real
        return self
