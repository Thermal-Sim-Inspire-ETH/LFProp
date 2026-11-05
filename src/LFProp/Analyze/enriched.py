"""Coupled polynomial-section Ritz beam with three-dimensional stress recovery.

The cross-section is the actual polygon, not an equivalent ellipse. Quadratic
span interpolation couples section distortion and warping between stations.
All six infinitesimal strains enter isotropic 3D elasticity. Geometry assembly
and stiffness factorization are cached; new linear load cases reuse both.
Surface stress recovery uses CUDA when available, with a CPU-only override.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from numpy.polynomial import legendre as leg
from scipy import sparse
from scipy.linalg import LinAlgError, cho_solve_banded, cholesky_banded
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from ._stress_recovery import make_stress_recovery, resolve_recovery_device
from ._stress_solve import CudaDenseFactor, resolve_solve_device


@lru_cache(maxsize=32)
def _quadrature(order):
    """Geometry-independent immutable rules shared across blade assemblies."""
    nodes, weights = leg.leggauss(order)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


@lru_cache(maxsize=8)
def _basis(order):
    powers = np.array([(i, d - i) for d in range(order + 1) for i in range(d + 1)])
    lookup = {tuple(ij): k for k, ij in enumerate(powers)}
    size = len(powers)
    coeff = np.zeros((size, size))
    dx = np.zeros_like(coeff)
    dz = np.zeros_like(coeff)
    for k, (i, j) in enumerate(powers):
        a = leg.leg2poly(np.eye(order + 1)[i])
        b = leg.leg2poly(np.eye(order + 1)[j])
        for ii, av in enumerate(a):
            for jj, bv in enumerate(b):
                coeff[k, lookup[ii, jj]] = av * bv
        for n, (ii, jj) in enumerate(powers):
            if ii:
                dx[k, lookup[ii - 1, jj]] += ii * coeff[k, n]
            if jj:
                dz[k, lookup[ii, jj - 1]] += jj * coeff[k, n]
    shifts = []
    for axis in (0, 1):
        mat = np.zeros((size, size))
        for k, ij in enumerate(powers):
            target = ij.copy()
            target[axis] += 1
            if tuple(target) in lookup:
                mat[k, lookup[tuple(target)]] = 1
        shifts.append(mat)
    for array in (powers, coeff, dx, dz, *shifts):
        array.setflags(write=False)
    return powers, coeff, dx, dz, tuple(shifts)


def _coordinate_powers(values, degree):
    """Evaluate consecutive integer powers with shared products."""
    powers = np.empty((len(values), degree + 1))
    powers[:, 0] = 1.0
    for exponent in range(1, degree + 1):
        powers[:, exponent] = powers[:, exponent - 1] * values
    return powers


def _moments(polygon, degree):
    """Exact polynomial area moments from Green's theorem and edge Gauss rules."""
    x, z = np.asarray(polygon).T
    xn, zn = np.roll(x, -1), np.roll(z, -1)
    sign = np.sign(np.sum(x * zn - xn * z))
    t, w = _quadrature((degree + 2) // 2)
    t = (t + 1) / 2
    w = w / 2
    xx = (x[:, None] * (1 - t) + xn[:, None] * t).ravel()
    zz = (z[:, None] * (1 - t) + zn[:, None] * t).ravel()
    weight = (sign * (zn - z)[:, None] * w).ravel()
    xp = _coordinate_powers(xx, degree + 1)[:, 1:]
    zp = _coordinate_powers(zz, degree)
    moment = (xp.T @ (weight[:, None] * zp)) / np.arange(1, degree + 2)[:, None]
    return moment


def _radial(t, length):
    return (
        np.array([2 * (t - 0.5) * (t - 1), 4 * t * (1 - t), 2 * t * (t - 0.5)]),
        np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / length,
    )


def _mapping(c0, c1, b0, b1, t, length):
    center = (1 - t) * c0 + t * c1
    b = (1 - t) * b0 + t * b1
    a = np.linalg.inv(b)
    change = -a @ ((b1 - b0) / length)
    drift = -a @ ((c1 - c0) / length)
    return center, b, a, change, drift


def _derivatives(coeff, dx, dz, shifts, a, change, drift):
    out = np.empty((3, *coeff.shape))
    out[0] = a[0, 0] * dx + a[1, 0] * dz
    out[2] = a[0, 1] * dx + a[1, 1] * dz
    out[1] = (
        change[0, 0] * (dx @ shifts[0])
        + change[0, 1] * (dx @ shifts[1])
        + change[1, 0] * (dz @ shifts[0])
        + change[1, 1] * (dz @ shifts[1])
        + drift[0] * dx
        + drift[1] * dz
    )
    return out


def _monomials(coords, powers):
    xp = _coordinate_powers(coords[:, 0], int(powers[:, 0].max()))
    zp = _coordinate_powers(coords[:, 1], int(powers[:, 1].max()))
    return xp[:, powers[:, 0]] * zp[:, powers[:, 1]]


class _BandedFactor:
    """Cholesky factor for the node-ordered, clamped elastic stiffness."""

    def __init__(self, matrix):
        lower = sparse.tril(matrix, format="coo")
        offsets = lower.row - lower.col
        band = np.zeros((int(offsets.max()) + 1, matrix.shape[0]), order="F")
        band[offsets, lower.col] = lower.data
        self.factor = cholesky_banded(
            band, lower=True, overwrite_ab=True, check_finite=False
        )

    def solve(self, rhs):
        return cho_solve_banded((self.factor, True), rhs, check_finite=False)


@dataclass(frozen=True, slots=True)
class EnrichedBladeStressResult:
    """Unaveraged 3D stress (Pa), positions/displacements (m), N and N m.

    Section moments use ``section_reference_points``: interpolated means of
    the contour vertices, not area centroids. Applied and stress-integrated
    resultants use the identical reference. Section results use the outboard
    element at a knot; surface output retains both neighbouring traces.
    ``displacement`` is None when surface displacement recovery is disabled.
    ``generalized_displacement`` always contains the solved coefficients.
    """

    points: np.ndarray
    stress_tensor: np.ndarray
    von_mises_stress: np.ndarray
    displacement: np.ndarray | None
    metrics: dict
    section_force: np.ndarray
    section_moment: np.ndarray
    applied_section_force: np.ndarray
    applied_section_moment: np.ndarray
    section_radius: np.ndarray
    generalized_displacement: np.ndarray
    section_reference_points: np.ndarray


class EnrichedBladeModel:
    """Geometry-specific semi-analytical elastic model; prepare once, solve often.

    ``order`` is the complete cross-section polynomial degree. Three radial
    displacement nodes per span segment resolve spanwise warping. Material
    constants and geometry are fixed at preparation; rho, RPM and every
    station's upper/lower surface pressure may change between solve calls.
    Pressure has shape (n_stations,2,len(pressure_x)) in Pa. No training on
    FEM stresses or peak scaling is used.
    recovery_device="auto" selects float64 CUDA surface recovery when available;
    use "cpu" to keep recovery on CPU, or "cuda[:index]" to require CUDA.
    Assembly and cut resultants stay on CPU. solve_device="cpu" (also "auto")
    uses the banded CPU solver; "cuda[:index]" requests dense float64 GPU
    factorization/solve, including transfer costs and quadratic matrix storage.
    """

    def __init__(
        self,
        profiles,
        twist_deg,
        pressure_x,
        youngs_modulus,
        poisson_ratio,
        *,
        order=4,
        radial_quadrature=4,
        span_subdivisions=2,
        recovery_device="auto",
        solve_device="cpu",
    ):
        start = perf_counter()
        self.recovery_device = resolve_recovery_device(recovery_device)
        self.solve_device = resolve_solve_device(solve_device)
        if not isinstance(order, int) or isinstance(order, bool) or not 2 <= order <= 8:
            raise ValueError("Cross-section order must be an integer from 2 to 8.")
        if not isinstance(radial_quadrature, int) or radial_quadrature < 3:
            raise ValueError("At least three radial quadrature points are required.")
        if not np.isfinite(youngs_modulus) or youngs_modulus <= 0:
            raise ValueError("Young modulus must be finite and positive.")
        if not np.isfinite(poisson_ratio) or not -1 < poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must be between -1 and .5.")
        if (
            not isinstance(span_subdivisions, int)
            or isinstance(span_subdivisions, bool)
            or not 1 <= span_subdivisions <= 16
        ):
            raise ValueError("Span subdivisions must be an integer from 1 to 16.")
        self.span_subdivisions = span_subdivisions
        self.profiles = np.asarray(profiles, dtype=float).copy()
        if self.profiles.ndim != 3 or self.profiles.shape[2] != 3:
            raise ValueError("Profiles must have shape (stations,points,3).")
        self.r = self.profiles[:, 0, 1]
        self.x_pressure = np.asarray(pressure_x, dtype=float).copy()
        self.twist = np.deg2rad(twist_deg)
        if (
            self.twist.shape != (len(self.r),)
            or not np.isfinite(self.twist).all()
            or self.profiles.shape[1] < 4
        ):
            raise ValueError(
                "Every profile needs a finite twist and at least four points."
            )
        if (
            len(self.r) < 2
            or np.any(np.diff(self.r) <= 0)
            or not np.isfinite(self.profiles).all()
            or not np.allclose(self.profiles[:, :, 1], self.r[:, None], atol=1e-12)
        ):
            raise ValueError("Finite profiles must lie in increasing radial planes.")
        if (
            self.x_pressure.ndim != 1
            or len(self.x_pressure) < 2
            or np.any(np.diff(self.x_pressure) <= 0)
            or not np.isfinite(self.x_pressure).all()
        ):
            raise ValueError("Pressure coordinates must be finite and increasing.")
        self.input_r = self.r.copy()
        rr = np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, span_subdivisions + 1)[:-1]
                    for a, b in zip(self.r[:-1], self.r[1:])
                ]
            ),
            self.r[-1],
        ]
        lo = np.clip(np.searchsorted(self.r, rr, side="right") - 1, 0, len(self.r) - 2)
        fraction = (rr - self.r[lo]) / (self.r[lo + 1] - self.r[lo])
        self.profiles = (1 - fraction[:, None, None]) * self.profiles[lo] + fraction[
            :, None, None
        ] * self.profiles[lo + 1]
        self.twist = np.interp(rr, self.r, self.twist)
        self.r = rr
        interp = sparse.coo_matrix(
            (
                np.r_[1 - fraction, fraction],
                (np.r_[np.arange(len(rr)), np.arange(len(rr))], np.r_[lo, lo + 1]),
            ),
            shape=(len(rr), len(self.input_r)),
        ).tocsr()
        self.input_interpolation = sparse.kron(
            interp, sparse.eye(2 * len(self.x_pressure)), format="csr"
        )
        self.E = float(youngs_modulus)
        self.nu = float(poisson_ratio)
        self.mu = self.E / (2 * (1 + self.nu))
        self.lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.order = order
        self.powers, self.coeff, self.dx, self.dz, self.shifts = _basis(order)
        self.m = len(self.powers)
        self.nrad = 2 * len(self.r) - 1
        self.ndof = self.nrad * self.m * 3
        # Mean coordinates interpolate linearly with the physical loft.
        self.centers = self.profiles[:, :, [0, 2]].mean(axis=1)
        rot = np.stack(
            [
                np.c_[np.cos(self.twist), np.sin(self.twist)],
                np.c_[-np.sin(self.twist), np.cos(self.twist)],
            ],
            axis=1,
        )
        # Columns point along local chord and local thickness directions.
        off = self.profiles[:, :, [0, 2]] - self.centers[:, None, :]
        local = np.einsum("npi,nij->npj", off, rot)
        scale = np.max(abs(local), axis=1)
        if np.any(scale <= 0):
            raise ValueError("Degenerate cross-section.")
        self.frames = rot * scale[:, None, :]
        self._assemble(radial_quadrature)
        self._surface_recovery = make_stress_recovery(
            self._recovery_derivative,
            self._recovery_phi,
            self.mu,
            self.lam,
            self.recovery_device,
        )
        self.preparation_seconds = perf_counter() - start

    def _section(self, segment, t):
        cache = getattr(self, "_assembly_sections", None)
        if cache is not None and (segment, t) in cache:
            return cache[segment, t]
        h = self.r[segment + 1] - self.r[segment]
        poly = (1 - t) * self.profiles[segment] + t * self.profiles[segment + 1]
        center, b, a, change, drift = _mapping(
            self.centers[segment],
            self.centers[segment + 1],
            self.frames[segment],
            self.frames[segment + 1],
            t,
            h,
        )
        local = (poly[:, [0, 2]] - center) @ a.T
        station = segment if t == 0 else segment + 1 if t == 1 else None
        station_cache = getattr(self, "_assembly_station_moments", {})
        if station is not None and station in station_cache:
            moments, gram = station_cache[station]
        else:
            moments = _moments(local, 2 * self.order + 2) * abs(np.linalg.det(b))
            i = self.powers[:, 0]
            j = self.powers[:, 1]
            gram = moments[i[:, None] + i, j[:, None] + j]
            if cache is not None and station is not None:
                station_cache[station] = (moments, gram)
        derivative = _derivatives(
            self.coeff, self.dx, self.dz, self.shifts, a, change, drift
        )
        result = poly, center, b, a, moments, gram, derivative
        if cache is not None and station is not None:
            cache[segment, t] = result
        return result

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def _assemble(self, radial_quadrature):
        m = self.m
        nr = len(self.r)
        nc = len(self.x_pressure)
        rows = []
        cols = []
        values = []
        prows = []
        pcols = []
        pvalues = []
        self.segment_body = []
        self.segment_pressure = []
        self.rigid_energy_errors = []
        self.body_load = np.zeros(self.ndof)
        self.recovery = []
        self._assembly_sections = {}
        self._assembly_station_moments = {}
        gauss, weights = _quadrature(radial_quadrature)
        edge_t, edge_w = _quadrature(self.order + 2)
        edge_t = (edge_t + 1) / 2
        edge_w = edge_w / 2
        for seg, h in enumerate(np.diff(self.r)):
            dof = np.arange(2 * seg * m * 3, (2 * seg + 3) * m * 3)
            stiff = np.zeros((3 * m * 3, 3 * m * 3))
            pressure_map = np.zeros((3 * m * 3, 4 * nc))
            body = np.zeros((3, m, 3))
            for raw, weight in zip(gauss, weights):
                t = (raw + 1) / 2
                weight *= h / 2
                n, dn = _radial(t, h)
                poly, center, b, a, moments, gram, derivative = self._section(seg, t)
                d = (
                    n[:, None, None, None]
                    * derivative.transpose(1, 0, 2)[None, :, :, :]
                )
                d[:, :, 1, :] += dn[:, None, None] * self.coeff[None, :, :]
                d = d.reshape(3 * m, 3, m)
                flat_d = d.reshape(9 * m, m)
                g = ((flat_d @ gram) @ flat_d.T).reshape(3 * m, 3, 3 * m, 3)
                k = self.lam * g + self.mu * g.swapaxes(1, 3)
                trace = np.einsum("aibi->ab", g)
                for axis in range(3):
                    k[:, axis, :, axis] += self.mu * trace
                stiff += weight * k.reshape(len(dof), len(dof))
                integ = self.coeff @ moments[self.powers[:, 0], self.powers[:, 1]]
                ix = self.coeff @ moments[self.powers[:, 0] + 1, self.powers[:, 1]]
                iz = self.coeff @ moments[self.powers[:, 0], self.powers[:, 1] + 1]
                body[:, :, 0] += (
                    weight
                    * n[:, None]
                    * (center[0] * integ + b[0, 0] * ix + b[0, 1] * iz)
                )
                body[:, :, 1] += weight * n[:, None] * (self.r[seg] + t * h) * integ
                pressure_map += weight * self._pressure_section(
                    seg, t, poly, a, center, n, edge_t, edge_w
                )
            rigid = self._rigid_modes(seg)
            scaled_stiff = stiff / max(abs(stiff).max(), 1e-30)
            rigid_scale = np.maximum(np.linalg.norm(rigid, axis=0), 1e-30)
            normalized = rigid / rigid_scale
            self.rigid_energy_errors.append(
                float(np.linalg.norm(normalized.T @ scaled_stiff @ normalized))
            )
            self.segment_body.append(rigid.T @ body.ravel())
            self.segment_pressure.append(rigid.T @ pressure_map)
            self.body_load[dof] += body.ravel()
            rows.append(np.repeat(dof, len(dof)))
            cols.append(np.tile(dof, len(dof)))
            values.append(stiff.ravel())
            pressure_columns = np.arange(seg * 2 * nc, (seg + 2) * 2 * nc)
            prows.append(np.repeat(dof, len(pressure_columns)))
            pcols.append(np.tile(pressure_columns, len(dof)))
            pvalues.append(pressure_map.ravel())
            for t in (0.0, 0.5, 1.0):
                poly, center, b, a, moments, _, derivative = self._section(seg, t)
                n, dn = _radial(t, h)
                mon = _monomials((poly[:, [0, 2]] - center) @ a.T, self.powers)
                self.recovery.append(
                    (
                        seg,
                        t,
                        poly,
                        mon @ self.coeff.T,
                        np.einsum("pk,amk->pam", mon, derivative),
                        n,
                        dn,
                        center,
                        b,
                        moments,
                        derivative,
                    )
                )
        k = sparse.coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.ndof, self.ndof),
        ).tocsc()
        self.fixed = self.m * 3
        self.k = k[self.fixed :, self.fixed :]
        diag = self.k.diagonal()
        if np.any(diag <= 0):
            raise ValueError("Nonpositive Ritz stiffness diagonal.")
        self.scaling = 1 / np.sqrt(diag)
        # self.k is CSC: scale rows/columns directly, avoiding two sparse
        # matrix products and their temporary graph allocations.
        scaled = self.k.copy()
        scaled.data *= self.scaling[scaled.indices]
        scaled.data *= np.repeat(self.scaling, np.diff(scaled.indptr))
        if self.solve_device != "cpu":
            self.factor = CudaDenseFactor(scaled, self.solve_device)
        else:
            try:
                self.factor = _BandedFactor(scaled)
            except LinAlgError:
                # Retain pivoted LU if numerical conditioning prevents Cholesky.
                self.factor = splu(scaled.tocsc())
        self.pressure_map = sparse.coo_matrix(
            (np.concatenate(pvalues), (np.concatenate(prows), np.concatenate(pcols))),
            shape=(self.ndof, nr * 2 * nc),
        ).tocsr()
        self.pressure_map = self.pressure_map @ self.input_interpolation
        self.segment_body = np.asarray(self.segment_body)
        self.segment_pressure = np.asarray(self.segment_pressure)
        self.section_torsion_constant = self._torsion_constants()
        del self._assembly_sections, self._assembly_station_moments
        self._recovery_segment = np.array([v[0] for v in self.recovery])
        self._recovery_points = np.array([v[2] for v in self.recovery])
        self._recovery_points.flags.writeable = False
        self._recovery_phi = np.array([v[3] for v in self.recovery])
        self._recovery_derivative = np.array([v[4] for v in self.recovery])
        self._recovery_n = np.array([v[5] for v in self.recovery])
        self._recovery_dn = np.array([v[6] for v in self.recovery])
        selected = self.recovery[::3] + [self.recovery[-1]]
        self.cut_centers = np.array([v[7] for v in selected])
        self.cut_frames = np.array([v[8] for v in selected])
        self.cut_derivatives = np.array([v[10] for v in selected])
        ii, jj = self.powers.T
        self.cut_integrals = np.array([v[9][ii, jj] for v in selected])
        self.cut_integrals_x = np.array(
            [
                v[8][0, 0] * v[9][ii + 1, jj] + v[8][0, 1] * v[9][ii, jj + 1]
                for v in selected
            ]
        )
        self.cut_integrals_z = np.array(
            [
                v[8][1, 0] * v[9][ii + 1, jj] + v[8][1, 1] * v[9][ii, jj + 1]
                for v in selected
            ]
        )
        self.recovery = None

    def _rigid_modes(self, seg):
        out = np.zeros((3, self.m, 3, 6))
        ix = int(np.flatnonzero(np.all(self.powers == [1, 0], axis=1))[0])
        iz = int(np.flatnonzero(np.all(self.powers == [0, 1], axis=1))[0])
        t = np.array([0.0, 0.5, 1.0])[:, None]
        centers = (1 - t) * self.centers[seg] + t * self.centers[seg + 1]
        frames = (1 - t[:, :, None]) * self.frames[seg] + t[:, :, None] * self.frames[
            seg + 1
        ]
        radius = (1 - t[:, 0]) * self.r[seg] + t[:, 0] * self.r[seg + 1]
        zeros = np.zeros(3)
        vectors = np.stack(
            (
                np.column_stack((centers[:, 0], radius, centers[:, 1])),
                np.column_stack((frames[:, 0, 0], zeros, frames[:, 1, 0])),
                np.column_stack((frames[:, 0, 1], zeros, frames[:, 1, 1])),
            ),
            axis=1,
        )
        # Columns are e_x × v, e_y × v and e_z × v, for every node
        # and both cross-section basis directions at once.
        rotations = np.zeros((3, 3, 3, 3))
        rotations[..., 0, 1] = vectors[..., 2]
        rotations[..., 0, 2] = -vectors[..., 1]
        rotations[..., 1, 0] = -vectors[..., 2]
        rotations[..., 1, 2] = vectors[..., 0]
        rotations[..., 2, 0] = vectors[..., 1]
        rotations[..., 2, 1] = -vectors[..., 0]
        out[:, 0, :, :3] = np.eye(3)
        out[:, [0, ix, iz], :, 3:] = rotations
        return out.reshape(-1, 6)

    def _pressure_section(self, seg, t, poly, a, center, n, et, ew):
        # Material-edge quadrature on the true loft skin. Pressure is linearly
        # interpolated in local x/c and between supplied radial stations.
        h = self.r[seg + 1] - self.r[seg]
        nc = len(self.x_pressure)
        start = poly
        end = np.roll(poly, -1, axis=0)
        sample = (
            start[:, None, :] * (1 - et)[None, :, None]
            + end[:, None, :] * et[None, :, None]
        ).reshape(-1, 3)
        ds = np.repeat(end - start, len(et), axis=0)
        v0 = self.profiles[seg]
        v1 = self.profiles[seg + 1]
        dy0 = (v1 - v0) / h
        dy1 = np.roll(dy0, -1, axis=0)
        dy = (
            dy0[:, None, :] * (1 - et)[None, :, None]
            + dy1[:, None, :] * et[None, :, None]
        ).reshape(-1, 3)
        sign = np.sign(np.sum(start[:, 0] * end[:, 2] - end[:, 0] * start[:, 2]))
        area_vector = sign * np.cross(dy, ds) * np.tile(ew, len(start))[:, None]
        mon = _monomials((sample[:, [0, 2]] - center) @ a.T, self.powers)
        phi = mon @ self.coeff.T
        # The structural frame is inferred from physical profile endpoints;
        # edge index distinguishes faces, preserving a common material trace.
        theta = (1 - t) * self.twist[seg] + t * self.twist[seg + 1]
        direction = np.array([np.cos(theta), -np.sin(theta)])
        projected = poly[:, [0, 2]] @ direction
        leading = int(np.argmin(projected))
        trailing = float(projected[0])
        chord = trailing - float(projected[leading])
        if chord <= 0:
            raise ValueError("Airfoil must start at trailing edge.")
        xc = (sample[:, [0, 2]] @ direction - projected[leading]) / chord
        side = np.repeat((np.arange(len(poly)) >= leading).astype(int), len(et))
        hi = np.clip(np.searchsorted(self.x_pressure, xc, side="right"), 1, nc - 1)
        lo = hi - 1
        fraction = np.clip(
            (xc - self.x_pressure[lo]) / (self.x_pressure[hi] - self.x_pressure[lo]),
            0,
            1,
        )
        # Each sample interpolates exactly two adjacent chordwise stations.
        # Build CSR directly instead of sorting a temporary COO matrix.
        indices = np.column_stack((side * nc + lo, side * nc + hi)).ravel()
        data = np.column_stack((1 - fraction, fraction)).ravel()
        indptr = np.arange(0, 2 * len(sample) + 1, 2)
        interp = sparse.csr_matrix((data, indices, indptr), shape=(len(sample), 2 * nc))
        weighted = -phi.T[:, None, :] * area_vector.T[None, :, :]
        force = np.asarray(weighted.reshape(self.m * 3, -1) @ interp).reshape(
            self.m, 3, 2 * nc
        )
        local = np.einsum("r,aic->raic", n, force).reshape(3 * self.m * 3, 2 * nc)
        return np.c_[(1 - t) * local, t * local]

    def _torsion_constants(self):
        result = []
        for station in range(len(self.r)):
            seg = min(station, len(self.r) - 2)
            t = 0.0 if station == seg else 1.0
            _, center, b, _, moments, gram, derivative = self._section(seg, t)
            dx = derivative[0]
            dz = derivative[2]
            # Unit radial twist: gamma_xy=w_x+z, gamma_yz=w_z-x.
            rhs = dz @ (
                b[0, 0] * moments[self.powers[:, 0] + 1, self.powers[:, 1]]
                + b[0, 1] * moments[self.powers[:, 0], self.powers[:, 1] + 1]
            )
            rhs -= dx @ (
                b[1, 0] * moments[self.powers[:, 0] + 1, self.powers[:, 1]]
                + b[1, 1] * moments[self.powers[:, 0], self.powers[:, 1] + 1]
            )
            k = dx @ gram @ dx.T + dz @ gram @ dz.T
            polar = (
                (b[0, 0] ** 2 + b[1, 0] ** 2) * moments[2, 0]
                + 2 * (b[0, 0] * b[0, 1] + b[1, 0] * b[1, 1]) * moments[1, 1]
                + (b[0, 1] ** 2 + b[1, 1] ** 2) * moments[0, 2]
            )
            value = polar - rhs[1:] @ np.linalg.solve(k[1:, 1:], rhs[1:])
            result.append(value)
        return np.array(result)

    def solve(self, material_density, rpm, pressure, *, recover_displacement=True):
        """Evaluate one case; optionally omit surface displacement recovery."""
        return self.solve_batch(
            material_density,
            [rpm],
            np.asarray(pressure)[None],
            recover_displacement=recover_displacement,
        )[0]

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def solve_batch(
        self,
        material_density,
        rpms,
        pressures,
        *,
        batch_size=4,
        recover_displacement=True,
    ):
        """Solve multiple advance ratios with one cached factorization.

        Pressures have shape [case, original station, 2, chordwise point].
        RPM and density may be scalar or one value per case. One matrix RHS
        solve is used per chunk; batch_size bounds temporary solve workspace.
        Full field results still require memory proportional to case count.
        Set recover_displacement=False to omit the surface displacement field.
        The generalized displacements are still solved to compute stress.
        """
        start = perf_counter()
        if not isinstance(recover_displacement, bool):
            raise ValueError("recover_displacement must be a boolean.")
        pressures = np.asarray(pressures, dtype=float)
        if (
            pressures.ndim != 4
            or pressures.shape[1:] != (len(self.input_r), 2, len(self.x_pressure))
            or len(pressures) == 0
            or not np.isfinite(pressures).all()
        ):
            raise ValueError(
                "Pressures must be finite [case,station,2,chordwise point]."
            )
        count = len(pressures)
        try:
            rpms = np.broadcast_to(np.asarray(rpms, dtype=float), (count,))
            densities = np.broadcast_to(
                np.asarray(material_density, dtype=float), (count,)
            )
        except ValueError as exc:
            raise ValueError(
                "Provide scalar RPM/density or one value per case."
            ) from exc
        if (
            not np.isfinite(rpms).all()
            or not np.isfinite(densities).all()
            or np.any(densities <= 0)
        ):
            raise ValueError("RPM/density must be finite and density positive.")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size < 1
        ):
            raise ValueError("Batch size must be a positive integer.")
        coefficients = densities * (rpms * 2 * np.pi / 60) ** 2
        results = []
        solve_count = 0
        for offset in range(0, count, batch_size):
            end = min(offset + batch_size, count)
            force = self.body_load[:, None] * coefficients[None, offset:end]
            force += (
                self.pressure_map @ pressures[offset:end].reshape(end - offset, -1).T
            )
            u = np.zeros((self.ndof, end - offset))
            u[self.fixed :] = self.scaling[:, None] * self.factor.solve(
                self.scaling[:, None] * force[self.fixed :]
            )
            solve_count += 1
            residual = np.linalg.norm(
                self.k @ u[self.fixed :] - force[self.fixed :], axis=0
            )
            residual /= np.maximum(np.linalg.norm(force[self.fixed :], axis=0), 1e-30)
            if not np.isfinite(u).all() or np.any(residual > 1e-5):
                raise RuntimeError(f"Enriched batch linear solve failed: {residual}")
            for column, i in enumerate(range(offset, end)):
                results.append(
                    self._recover_result(
                        u[:, column],
                        pressures[i],
                        densities[i],
                        rpms[i],
                        residual[column],
                        perf_counter(),
                        recover_displacement=recover_displacement,
                    )
                )
        elapsed = perf_counter() - start
        for result in results:
            result.metrics["recovery_seconds"] = result.metrics["evaluation_seconds"]
            result.metrics["evaluation_seconds"] = elapsed / count
            result.metrics["batch_total_seconds"] = elapsed
            result.metrics["batch_case_count"] = count
            result.metrics["batch_linear_solves"] = solve_count
        return results

    def _recover_result(
        self,
        u,
        pressure,
        material_density,
        rpm,
        residual,
        start,
        *,
        recover_displacement=True,
    ):
        nodal = u.reshape(self.nrad, self.m, 3)
        local = nodal[2 * self._recovery_segment[:, None] + np.arange(3)]
        modal = np.einsum("rs,rsmi->rmi", self._recovery_n, local)
        modal_d = np.einsum("rs,rsmi->rmi", self._recovery_dn, local)
        stress, vm = self._surface_recovery.recover(modal, modal_d)
        displacement = (
            (self._recovery_phi @ modal).reshape(-1, 3)
            if recover_displacement
            else None
        )
        points = self._recovery_points.reshape(-1, 3)
        # Integrate the computed tensor through cuts independently of the
        # outboard applied-load integration. Never average stress at knots.
        cut_modal = np.concatenate((modal[::3], modal[-1:]))
        cut_modal_d = np.concatenate((modal_d[::3], modal_d[-1:]))
        gc = np.einsum("rmi,ramk->riak", cut_modal, self.cut_derivatives)
        gc[:, :, 1, :] += np.einsum("rmi,mk->rik", cut_modal_d, self.coeff)
        sc = self.mu * (gc + gc.swapaxes(1, 2))
        tr = np.trace(gc, axis1=1, axis2=2)
        for axis in range(3):
            sc[:, axis, axis, :] += self.lam * tr
        section_force = np.einsum("rik,rk->ri", sc[:, :, 1, :], self.cut_integrals)
        section_moment = np.stack(
            (
                -np.einsum("rk,rk->r", sc[:, 1, 1, :], self.cut_integrals_z),
                np.einsum("rk,rk->r", sc[:, 0, 1, :], self.cut_integrals_z)
                - np.einsum("rk,rk->r", sc[:, 2, 1, :], self.cut_integrals_x),
                np.einsum("rk,rk->r", sc[:, 1, 1, :], self.cut_integrals_x),
            ),
            axis=1,
        )
        interpolated = (self.input_interpolation @ pressure.ravel()).reshape(
            len(self.r), -1
        )
        pressure_segments = np.concatenate(
            (interpolated[:-1], interpolated[1:]), axis=1
        )
        applied = self.segment_body * (material_density * (rpm * 2 * np.pi / 60) ** 2)
        applied += np.einsum("sij,sj->si", self.segment_pressure, pressure_segments)
        outboard = np.vstack((np.cumsum(applied[::-1], axis=0)[::-1], np.zeros(6)))
        applied_force = outboard[:, :3]
        xyz = np.c_[self.cut_centers[:, 0], self.r, self.cut_centers[:, 1]]
        applied_moment = outboard[:, 3:] - np.cross(xyz, applied_force)
        elapsed = perf_counter() - start
        metrics = dict(
            order=self.order,
            span_subdivisions=self.span_subdivisions,
            dofs=self.ndof,
            preparation_seconds=self.preparation_seconds,
            evaluation_seconds=elapsed,
            relative_residual=float(residual),
            rigid_mode_energy_error=max(self.rigid_energy_errors),
            peak_surface_MPa=float(vm.max() / 1e6),
            peak_r_m=float(points[np.argmax(vm), 1]),
            peak_converged=False,
            displacement_recovered=recover_displacement,
            stress_recovery_device=self.recovery_device,
            stress_solve_device=self.solve_device,
            body_force_N=(
                self.segment_body[:, :3].sum(axis=0)
                * (material_density * (rpm * 2 * np.pi / 60) ** 2)
            ).tolist(),
            pressure_force_N=(
                applied[:, :3].sum(axis=0)
                - self.segment_body[:, :3].sum(axis=0)
                * (material_density * (rpm * 2 * np.pi / 60) ** 2)
            ).tolist(),
        )
        return EnrichedBladeStressResult(
            points,
            stress,
            vm,
            displacement,
            metrics,
            section_force,
            section_moment,
            applied_force,
            applied_moment,
            self.r.copy(),
            nodal,
            xyz,
        )

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def recover_stress(self, points, generalized_displacement):
        """Recover the tensor at arbitrary points within the radial domain.

        At a span knot use the outboard element (inboard at the free tip).
        Points need not coincide with the built-in surface sampling. The
        caller must supply coefficients from this model, and points inside
        its physical blade; this method does not perform polygon containment.
        """
        points = np.asarray(points, dtype=float)
        nodal = np.asarray(generalized_displacement, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or nodal.shape != (self.nrad, self.m, 3)
        ):
            raise ValueError("Invalid points or generalized displacement shape.")
        if np.any(points[:, 1] < self.r[0] - 1e-12) or np.any(
            points[:, 1] > self.r[-1] + 1e-12
        ):
            raise ValueError("Recovery points lie outside the blade radial domain.")
        recovered = []
        for start in range(0, len(points), 4096):
            q = points[start : start + 4096]
            seg = np.clip(
                np.searchsorted(self.r, q[:, 1], side="right") - 1, 0, len(self.r) - 2
            )
            h = self.r[seg + 1] - self.r[seg]
            t = np.clip((q[:, 1] - self.r[seg]) / h, 0, 1)
            center = (1 - t[:, None]) * self.centers[seg] + t[:, None] * self.centers[
                seg + 1
            ]
            b = (1 - t[:, None, None]) * self.frames[seg] + t[
                :, None, None
            ] * self.frames[seg + 1]
            a = np.linalg.inv(b)
            coords = np.einsum("nij,nj->ni", a, q[:, [0, 2]] - center)
            change = -np.einsum(
                "nij,njk->nik",
                a,
                (self.frames[seg + 1] - self.frames[seg]) / h[:, None, None],
            )
            drift = -np.einsum(
                "nij,nj->ni",
                a,
                (self.centers[seg + 1] - self.centers[seg]) / h[:, None],
            )
            velocity = np.einsum("nij,nj->ni", change, coords) + drift
            mon = _monomials(coords, self.powers)
            phi = mon @ self.coeff.T
            dx = mon @ self.dx.T
            dz = mon @ self.dz.T
            derivative = np.stack(
                (
                    a[:, 0, 0, None] * dx + a[:, 1, 0, None] * dz,
                    velocity[:, 0, None] * dx + velocity[:, 1, None] * dz,
                    a[:, 0, 1, None] * dx + a[:, 1, 1, None] * dz,
                ),
                axis=1,
            )
            n = np.c_[2 * (t - 0.5) * (t - 1), 4 * t * (1 - t), 2 * t * (t - 0.5)]
            dn = np.c_[4 * t - 3, 4 - 8 * t, 4 * t - 1] / h[:, None]
            local = nodal[2 * seg[:, None] + np.arange(3)]
            modal = np.einsum("nr,nrmi->nmi", n, local)
            modal_d = np.einsum("nr,nrmi->nmi", dn, local)
            grad = np.einsum("nam,nmi->nia", derivative, modal)
            grad[:, :, 1] += np.einsum("nm,nmi->ni", phi, modal_d)
            stress = self.mu * (grad + grad.swapaxes(1, 2))
            trace = np.trace(grad, axis1=1, axis2=2)
            for axis in range(3):
                stress[:, axis, axis] += self.lam * trace
            recovered.append(stress)
        return np.concatenate(recovered) if recovered else np.empty((0, 3, 3))


def prepare_enriched_model(
    calculator,
    youngs_modulus,
    poisson_ratio,
    *,
    pressure_x=None,
    order=4,
    span_subdivisions=2,
    radial_quadrature=4,
    recovery_device="auto",
    solve_device="cpu",
):
    """Prepare/cache a geometry-specific Ritz model; invalidate on geometry edits.

    At most one prepared model is retained per calculator. Pass pressure_x
    when supplying a pressure grid other than NeuralFoil's native stations.
    Resolved recovery and solve devices are included in the preparation key.
    """
    import hashlib

    recovery_device = resolve_recovery_device(recovery_device)
    solve_device = resolve_solve_device(solve_device)

    if pressure_x is None:
        import neuralfoil as nf

        pressure_x = nf.bl_x_points
    profiles = np.array(
        [calculator._physical_profile(i) for i in range(len(calculator.geometry["r"]))]
    )
    twist = np.asarray(calculator.geometry["twist"])
    pressure_x = np.asarray(pressure_x, dtype=float)
    digest = hashlib.sha256()
    for array in (profiles, twist, pressure_x):
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    key = (
        digest.digest(),
        float(youngs_modulus),
        float(poisson_ratio),
        order,
        span_subdivisions,
        radial_quadrature,
        recovery_device,
        solve_device,
    )
    cached = getattr(calculator, "_enriched_model_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    model = EnrichedBladeModel(
        profiles,
        twist,
        pressure_x,
        youngs_modulus,
        poisson_ratio,
        order=order,
        span_subdivisions=span_subdivisions,
        radial_quadrature=radial_quadrature,
        recovery_device=recovery_device,
        solve_device=solve_device,
    )
    calculator._enriched_model_cache = (key, model)
    return model


def solve_enriched_stress(
    calculator,
    material_density,
    bemt,
    youngs_modulus,
    poisson_ratio,
    *,
    rpm=None,
    v_inf=None,
    pressure=None,
    pressure_x=None,
    **options,
):
    """Scalar convenience wrapper; see solve_enriched_stress_batch."""
    point = bemt.resolve_operating_point(rpm, v_inf)
    batch_pressure = None if pressure is None else np.asarray(pressure)[None]
    return solve_enriched_stress_batch(
        calculator,
        material_density,
        bemt,
        youngs_modulus,
        poisson_ratio,
        operating_points=[point],
        pressure=batch_pressure,
        pressure_x=pressure_x,
        **options,
    )[0]


def solve_enriched_stress_batch(
    calculator,
    material_density,
    bemt,
    youngs_modulus,
    poisson_ratio,
    *,
    operating_points=None,
    pressure=None,
    pressure_x=None,
    order=4,
    span_subdivisions=2,
    radial_quadrature=4,
    batch_size=4,
    recover_displacement=True,
    recovery_device="auto",
    solve_device="cpu",
):
    """Prepare one propeller and evaluate all its advance-ratio load cases.

    BEMT may contain multiple operating points or be a list of scalar BEMTs.
    Frozen pressure has a leading case axis. Otherwise pressure is queried in
    vector form per section across the cases. Geometry fingerprinting,
    stiffness assembly and factorization happen once for the entire batch.
    Set recover_displacement=False to omit surface deformation output while
    retaining the internal displacement solution required for stress.
    recovery_device="auto" uses CPU banded solves with CUDA surface stress
    recovery when available. Explicit "cpu" and "cuda[:index]" are supported.
    solve_device="cuda[:index]" additionally requests GPU factorization/solving;
    its default "cpu" retains the sparse banded CPU solve.
    """
    from ._structural_pressure import operating_cases, surface_pressure_batch

    if (
        not np.isfinite(material_density)
        or material_density <= 0
        or not np.isfinite(youngs_modulus)
        or youngs_modulus <= 0
        or not np.isfinite(poisson_ratio)
        or not -1 < poisson_ratio < 0.5
    ):
        raise ValueError("Require positive finite density/E and -1 < nu < .5.")
    start = perf_counter()
    cases = operating_cases(calculator, bemt, operating_points)
    if any(bool(getattr(source, "collective_deg", 0)) for source, _, _ in cases):
        raise ValueError("Enriched stress currently requires zero collective pitch.")
    pressure, pressure_x, confidence = surface_pressure_batch(
        calculator, cases, pressure, pressure_x
    )
    cached = getattr(calculator, "_enriched_model_cache", None)
    model = prepare_enriched_model(
        calculator,
        youngs_modulus,
        poisson_ratio,
        pressure_x=pressure_x,
        order=order,
        span_subdivisions=span_subdivisions,
        radial_quadrature=radial_quadrature,
        recovery_device=recovery_device,
        solve_device=solve_device,
    )
    results = model.solve_batch(
        material_density,
        [rpm for _, rpm, _ in cases],
        pressure,
        batch_size=batch_size,
        recover_displacement=recover_displacement,
    )
    elapsed = perf_counter() - start
    for i, (result, (_, rpm, speed)) in enumerate(zip(results, cases, strict=True)):
        result.metrics["preparation_reused"] = cached is not None and cached[1] is model
        result.metrics["total_call_seconds"] = elapsed / len(cases)
        result.metrics["batch_total_call_seconds"] = elapsed
        result.metrics["rpm"] = rpm
        result.metrics["v_inf"] = speed
        result.metrics["minimum_pressure_confidence"] = (
            float(np.nanmin(confidence[i]))
            if np.isfinite(confidence[i]).any()
            else None
        )
    return results
