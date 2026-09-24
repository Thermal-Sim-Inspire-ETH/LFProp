"""Time-marched axisymmetric BEMT for axial propeller operation.

The model marches the uniform Pitt--Peters inflow state and an optional
Oye separation state while allowing collective pitch to vary in time.
The blade remains axisymmetric at each instant; this path does not represent
cyclic pitch, edgewise flight, or azimuthal disk harmonics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import scipy.optimize

from .aerodynamics import BEMT
from .section import NeuralFoilConfig, SectionCorrectionConfig


@dataclass(frozen=True, slots=True)
class TransientResult:
    """Time histories returned by :class:`DynamicBEMT`."""

    performance: pd.DataFrame
    sections: pd.DataFrame


class DynamicBEMT:
    """March propeller loads through time at fixed RPM and axial advance ratio.

    ``collective_deg`` is the commanded collective schedule. A changing
    collective produces time-varying section incidence and dynamic-stall
    memory. RPM and ``J`` (or ``v_inf``) are held fixed for one run.

    Pitt--Peters is reduced to its uniform state for this axisymmetric path.
    It scales the current quasi-steady radial induction shape by the marched
    uniform state, avoiding an artificial initial jump while retaining the
    local blade-element solution. The state uses an exact exponential step of
    the frozen linear ODE. Radial inflow uses the vectorized Picard path by
    default, with LFProp's scalar root selector as fallback for sections that
    do not converge.

    Øye separation is marched per section with its exponential first-order
    update. Dynamic-stall loads affect reported loads but are not fed back into
    Pitt--Peters forcing; that forcing uses quasi-steady BEMT thrust.
    Dynamic boundary-layer quantities are left NaN because this path does not
    query NeuralFoil's boundary-layer model at every time sample.
    """

    def __init__(
        self,
        propeller,
        rpm: float,
        *,
        J: float | None = None,
        v_inf: float | None = None,
        neuralfoil_config: NeuralFoilConfig | None = None,
        correction_config: SectionCorrectionConfig | None = None,
        fast_root: bool = True,
        vectorized_root: bool = True,
        radial_velocity: float | Sequence[float] | np.ndarray = 0.0,
    ) -> None:
        if (J is None) == (v_inf is None):
            raise ValueError("Provide exactly one of J and v_inf.")
        if not np.isfinite(rpm) or rpm <= 0.0:
            raise ValueError("rpm must be finite and greater than zero.")
        self.propeller = propeller
        self.rpm = float(rpm)
        self.J = float(J) if J is not None else None
        self.v_inf = (
            float(J) * self.rpm / 60.0 * 2.0 * float(propeller.geometry["tip_radius"])
            if J is not None
            else float(v_inf)
        )
        if not np.isfinite(self.v_inf) or self.v_inf < 0.0:
            raise ValueError(
                "Axial freestream velocity must be finite and nonnegative."
            )
        self.neuralfoil_config = neuralfoil_config
        self.correction_config = correction_config or SectionCorrectionConfig()
        self.fast_root = bool(fast_root)
        self.vectorized_root = bool(vectorized_root)
        self.radial_velocity = radial_velocity

    def run(
        self,
        time_s: Sequence[float] | np.ndarray,
        collective_deg: float | Sequence[float] | np.ndarray,
        *,
        dynamic_inflow: Literal["pitt_peters", "quasi_steady"] | bool = "pitt_peters",
        dynamic_stall: bool = True,
        initial_state: Literal["equilibrium", "zero"] = "equilibrium",
    ) -> TransientResult:
        """Run the transient simulation and return performance/section histories."""
        times = np.asarray(time_s, dtype=float)
        if times.ndim != 1 or times.size < 1:
            raise ValueError("time_s must be a nonempty one-dimensional sequence.")
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            if times.size > 1 or not np.all(np.isfinite(times)):
                raise ValueError(
                    "time_s must contain finite, strictly increasing values."
                )
        collective = np.asarray(collective_deg, dtype=float)
        if collective.ndim == 0:
            collective = np.full(times.shape, float(collective))
        if collective.shape != times.shape or not np.all(np.isfinite(collective)):
            raise ValueError(
                "collective_deg must be finite and scalar or match time_s."
            )
        if initial_state not in ("equilibrium", "zero"):
            raise ValueError("initial_state must be 'equilibrium' or 'zero'.")
        if isinstance(dynamic_inflow, bool):
            dynamic_inflow = "pitt_peters" if dynamic_inflow else "quasi_steady"
        if dynamic_inflow not in ("pitt_peters", "quasi_steady"):
            raise ValueError("dynamic_inflow must be 'pitt_peters' or 'quasi_steady'.")
        march_inflow = dynamic_inflow == "pitt_peters"

        analysis = BEMT(
            self.propeller,
            rpm=self.rpm,
            v_inf=self.v_inf,
            neuralfoil_config=self.neuralfoil_config,
            correction_config=self.correction_config,
            collective_deg=float(collective[0]),
            fast_root=self.fast_root,
            vectorized_root=self.vectorized_root,
            radial_velocity=self.radial_velocity,
        )
        sections = analysis._build_sections(self.rpm)
        baseline_twist = np.radians(
            np.asarray(self.propeller.geometry["twist"], dtype=float)
        )
        active = [(idx, section) for idx, section in sections]
        radius = float(self.propeller.geometry["tip_radius"])
        omega = 2.0 * np.pi * self.rpm / 60.0
        mu = self.v_inf / (omega * radius)

        induced_state: float | None = None
        separation_state: np.ndarray | None = (
            None
            if initial_state == "equilibrium"
            else np.zeros(self.propeller.n_sections)
        )
        performance_rows: list[dict[str, float]] = []
        section_frames: list[pd.DataFrame] = []
        previous_phi: float | None = None

        for step, (time, pitch) in enumerate(zip(times, collective, strict=True)):
            for index, section in active:
                section.theta = float(baseline_twist[index] + np.radians(pitch))
            steady = analysis._solve_operating_point(
                active,
                self.v_inf,
                previous_phi,
                calculate_boundary_layer=False,
            )
            finite = steady["inflow_angle_deg"].notna().to_numpy()
            if not finite.any():
                raise RuntimeError(
                    f"No radial sections converged at t={float(time):g} s."
                )
            previous_phi = float(
                np.radians(steady.loc[finite, "inflow_angle_deg"].iloc[-1])
            )

            dt = 0.0 if step == 0 else float(time - times[step - 1])
            static_thrust = float(steady["section_thrust"].sum())
            diameter = 2.0 * radius
            rho = float(self.propeller.environment.rho)
            n = self.rpm / 60.0
            ct_target = static_thrust / (rho * np.pi * omega**2 * radius**4)
            target_vi = self._momentum_induced_velocity(ct_target, mu, omega * radius)
            viable_induction = np.asarray(
                steady.loc[finite, "induced_velocity"], dtype=float
            )
            mean_quasi_steady_vi = float(np.mean(viable_induction))
            if induced_state is None:
                induced_state = (
                    mean_quasi_steady_vi
                    if initial_state == "equilibrium" or not march_inflow
                    else 0.0
                )
            elif march_inflow and dt > 0.0:
                tau = 0.271 * radius / max(np.hypot(self.v_inf, induced_state), 1e-6)
                induced_state = target_vi + (induced_state - target_vi) * np.exp(
                    -dt / tau
                )
            elif not march_inflow:
                induced_state = target_vi

            frame = steady.copy()
            for index, section in active:
                if not finite[index]:
                    continue
                row = steady.iloc[index]
                vi_qs = float(row["induced_velocity"])
                if march_inflow:
                    vi = (
                        vi_qs * induced_state / mean_quasi_steady_vi
                        if abs(mean_quasi_steady_vi) > 1e-9
                        else induced_state
                    )
                else:
                    vi = vi_qs
                tangential_speed = (
                    section.omega
                    * section.r
                    * (1.0 - float(row["tangential_induction_factor"]))
                )
                axial_speed = self.v_inf + vi
                phi = float(np.arctan2(axial_speed, tangential_speed))
                alpha = float(np.degrees(section.theta - phi))
                speed = float(np.hypot(axial_speed, tangential_speed))
                re = rho * speed * section.chord / float(self.propeller.environment.mu)
                mach = speed / float(self.propeller.environment.a_inf)
                section.re = re
                section.ma = mach
                cl, cd, cm = section.airfoil_coefficients(alpha, re, mach)
                cl, cd = section.apply_coefficient_corrections(
                    alpha,
                    cl,
                    cd,
                    normal_speed=speed,
                )

                if dynamic_stall:
                    cl_dyn, cd_dyn, f_next = self._oye_step(
                        section,
                        alpha,
                        cl,
                        cd,
                        speed,
                        dt,
                        None if separation_state is None else separation_state[index],
                        initialize=(step == 0 and initial_state == "equilibrium"),
                    )
                    if separation_state is None:
                        separation_state = np.zeros(self.propeller.n_sections)
                    separation_state[index] = f_next
                    cl, cd = cl_dyn, cd_dyn

                cos_phi, sin_phi = np.cos(phi), np.sin(phi)
                cn = cl * cos_phi - cd * sin_phi
                ct = cl * sin_phi + cd * cos_phi
                d_thrust = (
                    0.5
                    * self.propeller.n_blades
                    * rho
                    * speed**2
                    * section.chord
                    * section.dr
                    * cn
                )
                d_torque = (
                    0.5
                    * self.propeller.n_blades
                    * rho
                    * speed**2
                    * section.chord
                    * section.dr
                    * section.r
                    * ct
                )
                updates = {
                    "inflow_angle_deg": np.degrees(phi),
                    "angle_of_attack_deg": alpha,
                    "lift_coefficient": cl,
                    "drag_coefficient": cd,
                    "normal_force_coefficient": cn,
                    "tangential_force_coefficient": ct,
                    "induced_velocity": vi,
                    "relative_velocity": speed,
                    "reynolds_number": re,
                    "mach_number": mach,
                    "section_thrust": d_thrust,
                    "section_torque": d_torque,
                    "pitching_moment_coefficient": cm,
                    "section_pitching_moment": (
                        0.5
                        * self.propeller.n_blades
                        * rho
                        * speed**2
                        * section.chord**2
                        * cm
                        * section.dr
                    ),
                }
                for column, value in updates.items():
                    frame.at[index, column] = value

            # The steady NeuralFoil boundary-layer query is not part of this
            # low-cost transient path; avoid presenting its stale values as
            # if they corresponded to the marched incidence.
            frame.loc[:, "upper_displacement_thickness":"lower_transition_x_over_c"] = (
                np.nan
            )

            thrust = float(frame["section_thrust"].sum())
            torque = float(frame["section_torque"].sum())
            ct = thrust / (rho * n**2 * diameter**4)
            cq = torque / (rho * n**2 * diameter**5)
            cp = 2.0 * np.pi * cq
            fm = (
                np.sqrt(2.0 / np.pi) * ct**1.5 / cp if ct > 0.0 and cp > 0.0 else np.nan
            )
            performance_rows.append(
                {
                    "time_s": float(time),
                    "collective_deg": float(pitch),
                    "thrust": thrust,
                    "torque": torque,
                    "thrust_coefficient": ct,
                    "torque_coefficient": cq,
                    "power_coefficient": cp,
                    "figure_of_merit": fm,
                    "induced_velocity_state": float(induced_state),
                }
            )
            frame["time_s"] = float(time)
            frame["collective_deg"] = float(pitch)
            section_frames.append(frame)

        perf = pd.DataFrame(performance_rows).set_index("time_s")
        section_history = pd.concat(
            section_frames,
            keys=times,
            names=["time_s", "section"],
        )
        return TransientResult(performance=perf, sections=section_history)

    @staticmethod
    def _momentum_induced_velocity(ct: float, mu: float, omega_radius: float) -> float:
        """Return the positive uniform actuator-disk inflow matching CT."""
        if not np.isfinite(ct) or ct <= 0.0:
            return 0.0

        def residual(lam: float) -> float:
            return 2.0 * lam * np.hypot(mu, lam) - ct

        lam = scipy.optimize.brentq(residual, 0.0, max(1.0, np.sqrt(ct) + 1.0))
        return float(lam * omega_radius)

    @staticmethod
    def _oye_step(
        section, alpha_deg, cl_static, cd_static, speed, dt, f_previous, *, initialize
    ):
        """March the Oye separation fraction with an exact first-order step."""
        table = section._coefficient_table(section.re, section.ma)
        alpha0 = float(table.alpha[np.argmin(np.abs(table.lift_coefficient))])
        alpha0_rad = np.radians(alpha0)
        cl_alpha = (
            np.interp(alpha0 + 1.0, table.alpha, table.lift_coefficient)
            - np.interp(alpha0 - 1.0, table.alpha, table.lift_coefficient)
        ) / np.radians(2.0)
        cl_attached = cl_alpha * (np.radians(alpha_deg) - alpha0_rad)
        if abs(cl_attached) < 1e-6:
            f_static = 1.0
        else:
            ratio = cl_static / cl_attached
            f_static = (
                0.0 if ratio < 0.25 else (2.0 * np.sqrt(max(ratio, 0.0)) - 1.0) ** 2
            )
            f_static = float(np.clip(f_static, 0.0, 1.0))
        if initialize or f_previous is None:
            f = f_static
        else:
            tau = 8.0 * section.chord / (2.0 * max(speed, 1e-3))
            f = f_static + (f_previous - f_static) * np.exp(-max(dt, 0.0) / tau)
        f_reg = 1e-3
        if 1.0 - f_static < f_reg:
            cl_separated = cl_attached
        else:
            cl_separated = (cl_static - f_static * cl_attached) / (1.0 - f_static)
        cl_dynamic = f * cl_attached + (1.0 - f) * cl_separated
        cd0 = float(np.interp(0.0, table.alpha, table.drag_coefficient))
        cd_dynamic = cd_static + (cd_static - cd0) * (
            0.5 * (np.sqrt(f_static) - np.sqrt(f)) - 0.25 * (f - f_static)
        )
        abs_alpha = abs(alpha_deg)
        if abs_alpha > 40.0:
            blend = float(np.clip((50.0 - abs_alpha) / 10.0, 0.0, 1.0))
            cl_dynamic = cl_static + blend * (cl_dynamic - cl_static)
            cd_dynamic = cd_static + blend * (cd_dynamic - cd_static)
        return (
            float(cl_dynamic),
            float(max(cd_dynamic, 0.0)),
            float(np.clip(f, 0.0, 1.0)),
        )
