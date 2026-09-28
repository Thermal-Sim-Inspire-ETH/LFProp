"""Tensor kernels for the Roger--Moreau trailing-edge noise model.

The functions in this private module operate only on PyTorch tensors.  They
support ``float32``/``complex64`` production calculations and
``float64``/``complex128`` reference calculations on both CPU and CUDA.
SciPy is deliberately not used at runtime.
"""

from __future__ import annotations

import math

import torch

# Coefficients from the Cephes ``fresnl`` implementation.  The original
# approximation is due to Stephen L. Moshier and is distributed with Cephes.
_SN = (
    -2.99181919401019853726e3,
    7.08840045257738576863e5,
    -6.29741486205862506537e7,
    2.54890880573376359104e9,
    -4.42979518059697779103e10,
    3.18016297876567817986e11,
)
_SD = (
    2.81376268889994315696e2,
    4.55847810806532581675e4,
    5.17343888770096400730e6,
    4.19320245898111231129e8,
    2.24411795645340920940e10,
    6.07366389490084639049e11,
)
_CN = (
    -4.98843114573573548651e-8,
    9.50428062829859605134e-6,
    -6.45191435683965050962e-4,
    1.88843319396703850064e-2,
    -2.05525900955013891793e-1,
    9.99999999999999998822e-1,
)
_CD = (
    3.99982968972495980367e-12,
    9.15439215774657478799e-10,
    1.25001862479598821474e-7,
    1.22262789024179030997e-5,
    8.68029542941784300606e-4,
    4.12142090722199792936e-2,
    1.00000000000000000118,
)
_FN = (
    4.21543555043677546506e-1,
    1.43407919780758885261e-1,
    1.15220955073585758835e-2,
    3.45017939782574027900e-4,
    4.63613749287867322088e-6,
    3.05568983790257605827e-8,
    1.02304514164907233465e-10,
    1.72010743268161828879e-13,
    1.34283276233062758925e-16,
    3.76329711269987889006e-20,
)
_FD = (
    7.51586398353378947175e-1,
    1.16888925859191382142e-1,
    6.44051526508858611005e-3,
    1.55934409164153020873e-4,
    1.84627567348930545870e-6,
    1.12699224763999035261e-8,
    3.60140029589371370404e-11,
    5.88754533621578410010e-14,
    4.52001434074129701496e-17,
    1.25443237090011264384e-20,
)
_GN = (
    5.04442073643383265887e-1,
    1.97102833525523411709e-1,
    1.87648584092575249293e-2,
    6.84079380915393090172e-4,
    1.15138826111884280931e-5,
    9.82852443688422223854e-8,
    4.45344415861750144738e-10,
    1.08268041139020870318e-12,
    1.37555460633261799868e-15,
    8.36354435630677421531e-19,
    1.86958710162783235106e-22,
)
_GD = (
    1.47495759925128324529,
    3.37748989120019970451e-1,
    2.53603741420338795122e-2,
    8.14679107184306179049e-4,
    1.27545075667729118702e-5,
    1.04314589657571990585e-7,
    4.60680728146520428211e-10,
    1.10273215066240270757e-12,
    1.38796531259578871258e-15,
    8.39158816283118707363e-19,
    1.86958710162783236342e-22,
)

_FRESNEL_SMALL_SQUARED = 2.5625
_FRESNEL_ASYMPTOTIC_LIMIT = 36974.0
_SUPPORTED_REAL_DTYPES = (torch.float32, torch.float64)


def _polevl(
    value: torch.Tensor,
    coefficients: tuple[float, ...],
) -> torch.Tensor:
    """Evaluate a polynomial whose coefficients are ordered by descending power."""
    result = torch.full_like(value, coefficients[0])
    for coefficient in coefficients[1:]:
        result = result * value + coefficient
    return result


def _p1evl(
    value: torch.Tensor,
    coefficients: tuple[float, ...],
) -> torch.Tensor:
    """Evaluate a monic polynomial with omitted leading coefficient one."""
    result = value + coefficients[0]
    for coefficient in coefficients[1:]:
        result = result * value + coefficient
    return result


def _validate_real_tensors(
    *named_tensors: tuple[str, torch.Tensor],
) -> None:
    """Validate the common dtype/device contract used by the tensor kernels."""
    if not named_tensors:
        return

    reference_name, reference = named_tensors[0]
    if not isinstance(reference, torch.Tensor):
        raise TypeError(f"{reference_name} must be a torch.Tensor.")
    if reference.dtype not in _SUPPORTED_REAL_DTYPES:
        raise TypeError(
            f"{reference_name} must have dtype torch.float32 or torch.float64."
        )

    for name, tensor in named_tensors[1:]:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if tensor.dtype != reference.dtype:
            raise TypeError(
                f"{name} must have the same dtype as {reference_name} "
                f"({reference.dtype})."
            )
        if tensor.device != reference.device:
            raise ValueError(
                f"{name} must be on the same device as {reference_name} "
                f"({reference.device})."
            )


def _broadcast_real_tensors(
    *named_tensors: tuple[str, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Validate and broadcast a collection of real tensors."""
    _validate_real_tensors(*named_tensors)
    try:
        return torch.broadcast_tensors(*(tensor for _, tensor in named_tensors))
    except RuntimeError as error:
        names = ", ".join(name for name, _ in named_tensors)
        raise ValueError(f"{names} must have broadcast-compatible shapes.") from error


def _require_finite(name: str, value: torch.Tensor) -> None:
    """Raise when a tensor contains a non-finite value."""
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise ValueError(f"{name} must contain only finite values.")


def _require_positive(name: str, value: torch.Tensor) -> None:
    """Raise when a tensor contains a non-positive value."""
    if not bool(torch.all(value > 0.0).item()):
        raise ValueError(f"{name} must be strictly positive.")


def _require_nonnegative(name: str, value: torch.Tensor) -> None:
    """Raise when a tensor contains a negative value."""
    if not bool(torch.all(value >= 0.0).item()):
        raise ValueError(f"{name} must be non-negative.")


def _fresnel_cs_unchecked(
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate real Fresnel ``S`` and ``C`` after dtype validation."""
    magnitude = torch.abs(value)
    magnitude_squared = magnitude.square()
    small = magnitude_squared < _FRESNEL_SMALL_SQUARED
    asymptotic = magnitude > _FRESNEL_ASYMPTOTIC_LIMIT

    # Avoid overflow in the inactive small-argument rational approximation.
    safe_small_magnitude = torch.where(small, magnitude, torch.zeros_like(magnitude))
    safe_small_squared = safe_small_magnitude.square()
    small_argument = safe_small_squared.square()
    fresnel_s_small = (
        safe_small_magnitude
        * safe_small_squared
        * _polevl(small_argument, _SN)
        / _p1evl(small_argument, _SD)
    )
    fresnel_c_small = (
        safe_small_magnitude
        * _polevl(small_argument, _CN)
        / _polevl(small_argument, _CD)
    )

    # Keep inactive branches finite: torch.where evaluates both expressions.
    safe_magnitude = torch.where(
        small | asymptotic,
        torch.ones_like(magnitude),
        magnitude,
    )
    safe_squared = safe_magnitude.square()
    pi_x_squared = math.pi * safe_squared
    inverse_pi_x_squared = torch.reciprocal(pi_x_squared)
    auxiliary_argument = inverse_pi_x_squared.square()

    auxiliary_f = 1.0 - (
        auxiliary_argument
        * _polevl(auxiliary_argument, _FN)
        / _p1evl(auxiliary_argument, _FD)
    )
    auxiliary_g = (
        inverse_pi_x_squared
        * _polevl(auxiliary_argument, _GN)
        / _p1evl(auxiliary_argument, _GD)
    )

    phase = 0.5 * math.pi * safe_squared
    cosine = torch.cos(phase)
    sine = torch.sin(phase)
    denominator = math.pi * safe_magnitude
    fresnel_c_large = 0.5 + (auxiliary_f * sine - auxiliary_g * cosine) / denominator
    fresnel_s_large = 0.5 - (auxiliary_f * cosine + auxiliary_g * sine) / denominator

    fresnel_c = torch.where(small, fresnel_c_small, fresnel_c_large)
    fresnel_s = torch.where(small, fresnel_s_small, fresnel_s_large)
    half = torch.full_like(value, 0.5)
    fresnel_c = torch.where(asymptotic, half, fresnel_c)
    fresnel_s = torch.where(asymptotic, half, fresnel_s)
    return (
        torch.copysign(fresnel_s, value),
        torch.copysign(fresnel_c, value),
    )


def fresnel_cs(
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the real Fresnel integrals ``(S(value), C(value))``.

    Args:
        value: Arbitrarily shaped real ``float32`` or ``float64`` tensor.

    Returns:
        Two tensors with the same shape, dtype, and device as ``value``.

    Raises:
        TypeError: If ``value`` is not a supported real tensor.
        ValueError: If ``value`` contains a non-finite value.
    """
    _validate_real_tensors(("value", value))
    _require_finite("value", value)
    return _fresnel_cs_unchecked(value)


def _normalized_fresnel_integral(value: torch.Tensor) -> torch.Tensor:
    """Return ``integral_0^1 exp(-2j * value * t^2) dt`` stably."""
    magnitude = torch.abs(value)
    q_squared = (4.0 / math.pi) * magnitude
    q = torch.sqrt(q_squared)
    small = q_squared < _FRESNEL_SMALL_SQUARED
    safe_small_q_squared = torch.where(
        small,
        q_squared,
        torch.zeros_like(q_squared),
    )
    polynomial_argument = safe_small_q_squared.square()

    c_over_q_small = _polevl(polynomial_argument, _CN) / _polevl(
        polynomial_argument,
        _CD,
    )
    s_over_q_small = (
        safe_small_q_squared
        * _polevl(polynomial_argument, _SN)
        / _p1evl(polynomial_argument, _SD)
    )

    safe_q = torch.where(small, torch.ones_like(q), q)
    fresnel_s, fresnel_c = _fresnel_cs_unchecked(safe_q)
    c_over_q = torch.where(small, c_over_q_small, fresnel_c / safe_q)
    s_over_q = torch.where(small, s_over_q_small, fresnel_s / safe_q)
    return torch.complex(c_over_q, -torch.sign(value) * s_over_q)


def _e_star(value: torch.Tensor) -> torch.Tensor:
    r"""Return Roger--Moreau's complex Fresnel function ``E*(value)``."""
    root = torch.sqrt(2.0 * torch.clamp(value, min=0.0) / math.pi)
    return root * _normalized_fresnel_integral(0.5 * value)


def _corrected_imaginary(value: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    """Apply the Roger--Moreau imaginary-part correction ``{.}^c``."""
    return torch.complex(value.real, epsilon * value.imag)


def roger_moreau_l_te(
    streamwise_gust_parameter: torch.Tensor,
    acoustic_flow_parameter: torch.Tensor,
    mean_flow_parameter: torch.Tensor,
    mach_number: torch.Tensor,
    observer_streamwise_ratio: torch.Tensor,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Evaluate the full Roger--Moreau ``I = I1 + I2`` response for ``K2=0``.

    ``I1`` is the main trailing-edge scattering term (Part I, Eq. 13), and
    ``I2`` is the leading-edge back-scattering correction (Eqs. 14 and B.9).
    LFProp uses the infinite-span reduction, so its zero spanwise aerodynamic
    wavenumber is always supercritical and no subcritical branch is required.

    Args:
        streamwise_gust_parameter: ``K1*b = omega*b/Uc``.
        acoustic_flow_parameter: ``K*b = omega*b/U``.
        mean_flow_parameter: ``mu = omega*b/(c0*beta**2)``.
        mach_number: Local chordwise Mach number.
        observer_streamwise_ratio: Convected observer coordinate ``x1/S0``.
        validate: Perform synchronous finite-value and physical-domain checks.
            The default is ``False`` so repeated CUDA frequency chunks do not
            incur device synchronization.  Callers must otherwise satisfy the
            documented non-negative/strictly-positive input contract.

    Returns:
        Complex response with the broadcast input shape.  Float32 inputs yield
        ``complex64`` and float64 inputs yield ``complex128``.

    Raises:
        TypeError: If inputs are not same-device real float32/float64 tensors.
        ValueError: If shapes are incompatible or physical inputs are invalid.
    """
    k_1, k_bar, mu, mach, x_over_sigma = _broadcast_real_tensors(
        ("streamwise_gust_parameter", streamwise_gust_parameter),
        ("acoustic_flow_parameter", acoustic_flow_parameter),
        ("mean_flow_parameter", mean_flow_parameter),
        ("mach_number", mach_number),
        ("observer_streamwise_ratio", observer_streamwise_ratio),
    )
    if validate:
        for name, value in (
            ("streamwise_gust_parameter", k_1),
            ("acoustic_flow_parameter", k_bar),
            ("mean_flow_parameter", mu),
            ("mach_number", mach),
            ("observer_streamwise_ratio", x_over_sigma),
        ):
            _require_finite(name, value)
        _require_positive("streamwise_gust_parameter", k_1)
        _require_positive("acoustic_flow_parameter", k_bar)
        _require_positive("mean_flow_parameter", mu)

    kappa = mu
    theta_a = k_1 + mach * mu + kappa
    theta_b_phase = k_1 + mu * (mach - x_over_sigma)
    theta_difference = theta_a - theta_b_phase
    normalized_difference = _normalized_fresnel_integral(theta_difference)
    normalized_theta_a = _normalized_fresnel_integral(theta_a)

    # For theta_a >= 0:
    # 2/sqrt(pi) * sqrt(2j*theta_a)
    #     == 2*sqrt(theta_a/pi) * (1 + 1j).
    root_scale = 2.0 * torch.sqrt(theta_a / math.pi)
    scaled_root = torch.complex(root_scale, root_scale)

    double_phase = 2.0 * theta_b_phase
    positive_phase = torch.complex(
        torch.cos(double_phase),
        torch.sin(double_phase),
    )
    negative_phase = torch.conj(positive_phase)
    bracket = (
        negative_phase * scaled_root * normalized_difference
        - scaled_root * normalized_theta_a
        + torch.ones_like(scaled_root)
    )
    imaginary_denominator = torch.complex(
        torch.zeros_like(theta_b_phase), theta_b_phase
    )
    i_1 = positive_phase * bracket / imaginary_denominator

    epsilon = torch.rsqrt(1.0 + 0.25 / mu)
    d_parameter = kappa - mu * x_over_sigma
    phase_4k = torch.exp(torch.complex(torch.zeros_like(kappa), 4.0 * kappa))
    phase_2d = torch.exp(
        torch.complex(torch.zeros_like(d_parameter), 2.0 * d_parameter)
    )
    e_4k = _e_star(4.0 * kappa)
    d_minus = d_parameter - 2.0 * kappa
    d_plus = d_parameter + 2.0 * kappa
    tiny = torch.finfo(d_minus.dtype).eps
    safe_minus = torch.where(
        torch.abs(d_minus) > tiny,
        d_minus,
        torch.where(d_minus >= 0.0, tiny, -tiny),
    )
    safe_plus = torch.where(
        torch.abs(d_plus) > tiny,
        d_plus,
        torch.where(d_plus >= 0.0, tiny, -tiny),
    )
    sinc_minus = torch.sinc(d_minus / math.pi)
    sinc_plus = torch.sinc(d_plus / math.pi)
    g_value = (
        (1.0 + epsilon)
        * torch.exp(
            torch.complex(torch.zeros_like(d_parameter), 2.0 * kappa + d_parameter)
        )
        * sinc_minus
        + (1.0 - epsilon)
        * torch.exp(
            torch.complex(torch.zeros_like(d_parameter), -2.0 * kappa + d_parameter)
        )
        * sinc_plus
        + (1.0 + epsilon) * (1.0 - 1.0j) * phase_4k * e_4k / (2.0 * safe_minus)
        - (1.0 - epsilon)
        * (1.0 + 1.0j)
        * torch.conj(phase_4k)
        * torch.conj(e_4k)
        / (2.0 * safe_plus)
        + phase_2d
        * torch.sqrt(8.0 * kappa / math.pi)
        * _normalized_fresnel_integral(d_parameter)
        * (
            (1.0 + 1.0j) * (1.0 - epsilon) / safe_plus
            - (1.0 - 1.0j) * (1.0 + epsilon) / safe_minus
        )
        / 2.0
    )

    phase_term = phase_4k * (1.0 - (1.0 + 1.0j) * e_4k)
    corrected_phase_term = _corrected_imaginary(phase_term, epsilon)
    convection_ratio = k_1 / k_bar
    theta_squared = theta_a / (k_bar + mach * mu + kappa)
    h_factor = (
        (1.0 + 1.0j)
        * torch.conj(phase_4k)
        * (1.0 - theta_squared)
        / (
            2.0
            * math.sqrt(math.pi)
            * (convection_ratio - 1.0)
            * k_bar
            * torch.sqrt(theta_a)
        )
    )
    i_2 = h_factor * (
        corrected_phase_term
        - phase_2d
        + 1.0j * (d_parameter + k_bar + mach * mu - kappa) * g_value
    )
    # The closed form is singular on the streamwise axis, where the dipole
    # radiation factor is exactly zero. Avoid propagating NaNs from that
    # removable observer-direction limit.
    i_2 = torch.where(
        torch.abs(1.0 - torch.abs(x_over_sigma)) > 32.0 * tiny,
        i_2,
        torch.zeros_like(i_2),
    )
    return i_1 + i_2


def chase_howe_wall_pressure_psd(
    angular_frequency: torch.Tensor,
    displacement_thickness: torch.Tensor,
    wall_shear_stress: torch.Tensor,
    chordwise_velocity: torch.Tensor,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Evaluate the Chase--Howe wall-pressure spectrum ``Phi_pp``.

    The normalized wall-pressure-spectrum numerator is
    ``2 * omega_bar**2 * tau_w**2 * delta_star``.

    Args:
        angular_frequency: Hydrodynamic/source angular frequency in ``rad/s``.
        displacement_thickness: Boundary-layer displacement thickness in m.
        wall_shear_stress: Wall shear stress in Pa.
        chordwise_velocity: Positive boundary-layer edge velocity in ``m/s``.
            Inputs may have different, broadcast-compatible shapes.
        validate: Perform synchronous finite-value and physical-domain checks.
            Callers must satisfy the documented input contract when ``False``.

    Returns:
        Native angular-frequency wall-pressure PSD in ``Pa^2 s/rad`` with the
        broadcast input shape and input floating dtype.
    """
    (
        angular_frequency,
        displacement_thickness,
        wall_shear_stress,
        chordwise_velocity,
    ) = _broadcast_real_tensors(
        ("angular_frequency", angular_frequency),
        ("displacement_thickness", displacement_thickness),
        ("wall_shear_stress", wall_shear_stress),
        ("chordwise_velocity", chordwise_velocity),
    )
    if validate:
        for name, value in (
            ("angular_frequency", angular_frequency),
            ("displacement_thickness", displacement_thickness),
            ("wall_shear_stress", wall_shear_stress),
            ("chordwise_velocity", chordwise_velocity),
        ):
            _require_finite(name, value)
        _require_nonnegative("displacement_thickness", displacement_thickness)
        _require_nonnegative("wall_shear_stress", wall_shear_stress)
        _require_positive("chordwise_velocity", chordwise_velocity)

    reduced_frequency = (
        torch.abs(angular_frequency) * displacement_thickness / chordwise_velocity
    )
    reduced_frequency_squared = reduced_frequency.square()
    return (
        2.0
        * reduced_frequency_squared
        * wall_shear_stress.square()
        * displacement_thickness
        / (chordwise_velocity * (reduced_frequency_squared + 0.0144).pow(1.5))
    )


def spanwise_pressure_spectrum(
    phi_pp: torch.Tensor,
    angular_frequency: torch.Tensor,
    convection_velocity: torch.Tensor,
    correlation_decay: float | torch.Tensor = 1.6,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Return the zero-spanwise-wavenumber surface spectrum ``S_qq``.

    This uses ``l_r = correlation_decay * U_c / abs(omega)`` and
    ``S_qq = l_r * Phi_pp / pi``.

    Args:
        phi_pp: Non-negative Chase--Howe wall-pressure PSD.
        angular_frequency: Non-zero hydrodynamic/source angular frequency.
        convection_velocity: Positive convection velocity ``U_c`` in ``m/s``.
        correlation_decay: Positive Corcos decay constant, conventionally 1.6.
            Tensor inputs may have different, broadcast-compatible shapes.
        validate: Perform synchronous finite-value and physical-domain checks.
            Callers must satisfy the documented input contract when ``False``.

    Returns:
        Native spanwise pressure cross-spectrum with broadcast input shape.
    """
    _validate_real_tensors(
        ("phi_pp", phi_pp),
        ("angular_frequency", angular_frequency),
        ("convection_velocity", convection_velocity),
    )
    if isinstance(correlation_decay, torch.Tensor):
        decay = correlation_decay
    else:
        decay = phi_pp.new_tensor(correlation_decay)
    phi_pp, angular_frequency, convection_velocity, decay = _broadcast_real_tensors(
        ("phi_pp", phi_pp),
        ("angular_frequency", angular_frequency),
        ("convection_velocity", convection_velocity),
        ("correlation_decay", decay),
    )
    if validate:
        for name, value in (
            ("phi_pp", phi_pp),
            ("angular_frequency", angular_frequency),
            ("convection_velocity", convection_velocity),
            ("correlation_decay", decay),
        ):
            _require_finite(name, value)
        _require_nonnegative("phi_pp", phi_pp)
        _require_positive("abs(angular_frequency)", torch.abs(angular_frequency))
        _require_positive("convection_velocity", convection_velocity)
        _require_positive("correlation_decay", decay)

    correlation_length = decay * convection_velocity / torch.abs(angular_frequency)
    return correlation_length * phi_pp / math.pi


def corrected_strip_pressure_psd(
    angular_frequency: torch.Tensor,
    chord: torch.Tensor,
    normal_distance: torch.Tensor,
    sound_speed: torch.Tensor,
    sigma_squared: torch.Tensor,
    strip_width: torch.Tensor,
    l_te_abs_squared: torch.Tensor,
    sqq: torch.Tensor,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Evaluate the Amiet strip-radiation equation for one translating strip.

    The returned ``S_BB`` preserves Eq. 4's native ``1 / (8*pi)``
    normalization:

    ``S_BB = (1/(8*pi)) * (omega*c*N/(2*c0*sigma^2))^2
    * dr * |L_TE|^2 * S_qq``.

    The Roger--Moreau factor four is intentionally *not* applied here.  A
    physical band variance is ``4 * S_BB * delta_omega``, and the equivalent
    one-sided per-Hz PSD is ``8*pi*S_BB``.

    Args:
        angular_frequency: Translating-strip/source angular frequency.
        chord: Positive local full chord in m.
        normal_distance: Signed observer component normal to the strip in m.
        sound_speed: Positive sound speed in ``m/s``.
        sigma_squared: Positive convected squared observer distance in ``m^2``.
        strip_width: Positive radial strip width in m.
        l_te_abs_squared: Non-negative ``abs(L_TE)**2``.
        sqq: Non-negative native spanwise pressure cross-spectrum.
            Inputs may have different, broadcast-compatible shapes.
        validate: Perform synchronous finite-value and physical-domain checks.
            Callers must satisfy the documented input contract when ``False``.

    Returns:
        Native Eq. 4 far-field pressure PSD with the broadcast input shape.
    """
    (
        angular_frequency,
        chord,
        normal_distance,
        sound_speed,
        sigma_squared,
        strip_width,
        l_te_abs_squared,
        sqq,
    ) = _broadcast_real_tensors(
        ("angular_frequency", angular_frequency),
        ("chord", chord),
        ("normal_distance", normal_distance),
        ("sound_speed", sound_speed),
        ("sigma_squared", sigma_squared),
        ("strip_width", strip_width),
        ("l_te_abs_squared", l_te_abs_squared),
        ("sqq", sqq),
    )
    if validate:
        for name, value in (
            ("angular_frequency", angular_frequency),
            ("chord", chord),
            ("normal_distance", normal_distance),
            ("sound_speed", sound_speed),
            ("sigma_squared", sigma_squared),
            ("strip_width", strip_width),
            ("l_te_abs_squared", l_te_abs_squared),
            ("sqq", sqq),
        ):
            _require_finite(name, value)
        _require_positive("chord", chord)
        _require_positive("sound_speed", sound_speed)
        _require_positive("sigma_squared", sigma_squared)
        _require_positive("strip_width", strip_width)
        _require_nonnegative("l_te_abs_squared", l_te_abs_squared)
        _require_nonnegative("sqq", sqq)

    radiation_factor = (
        angular_frequency
        * chord
        * normal_distance
        / (2.0 * sound_speed * sigma_squared)
    )
    return (
        radiation_factor.square()
        * strip_width
        * l_te_abs_squared
        * sqq
        / (8.0 * math.pi)
    )


def native_sbb_band_power(
    sbb: torch.Tensor,
    angular_bandwidth: torch.Tensor,
) -> torch.Tensor:
    """Convert native ``S_BB`` to mean-square pressure in an angular bin.

    The conversion is ``p_rms^2 = 4 * S_BB * delta_omega``.
    """
    sbb, angular_bandwidth = _broadcast_real_tensors(
        ("sbb", sbb),
        ("angular_bandwidth", angular_bandwidth),
    )
    _require_finite("sbb", sbb)
    _require_finite("angular_bandwidth", angular_bandwidth)
    _require_nonnegative("sbb", sbb)
    _require_positive("angular_bandwidth", angular_bandwidth)
    return 4.0 * sbb * angular_bandwidth


def native_sbb_to_one_sided_psd_hz(sbb: torch.Tensor) -> torch.Tensor:
    """Convert native Eq. 4 ``S_BB`` to a one-sided per-Hz pressure PSD."""
    _validate_real_tensors(("sbb", sbb))
    _require_finite("sbb", sbb)
    _require_nonnegative("sbb", sbb)
    return 8.0 * math.pi * sbb
