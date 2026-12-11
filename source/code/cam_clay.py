"""Local Cam–Clay response and the exact compliant-apparatus solver (SI units)."""
from dataclasses import dataclass
import math
import warnings

import numpy as np
import torch
from numba import njit
from scipy.integrate import odeint
from scipy.integrate._odepack_py import ODEintWarning
from scipy.optimize import brentq


@dataclass(frozen=True)
class Conditions:
    v_ref: float = 8e-6
    f_ref: float = .61
    normal_pa: float = 20e6
    thickness_m: float = .002
    eps0_s: float = 1e-5
    pc_ratio: float = 2.0  # absolute quasi-static preconsolidation pressure / effective normal stress

    def __post_init__(self):
        values = list(vars(self).values())
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Reference velocity, strength, stress, thickness and rate scales must be positive.")


def validate_bounds(native_bounds, conditions, model):
    bounds = np.asarray(native_bounds, dtype=np.float64)
    if model != "cam_clay" or bounds.shape != (3, 2) or not np.isfinite(bounds).all():
        raise ValueError("Expected three finite Cam-Clay prior intervals.")
    if (bounds[:, 0] <= 0).any() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ValueError("Log-prior bounds must be positive and ordered.")
    return bounds


def encode(parameters, conditions=Conditions(), model='cam_clay', native_bounds=None):
    limits = np.log(validate_bounds(native_bounds, conditions, model))
    return 2*(np.log(np.asarray(parameters))-limits[:, 0])/(limits[:, 1]-limits[:, 0])-1


def decode(x, conditions=Conditions(), model='cam_clay', native_bounds=None):
    """Scaled log coordinates to native parameters under a local prior envelope."""
    bounds = validate_bounds(native_bounds, conditions, model)
    limits = torch.as_tensor(np.log(bounds), dtype=x.dtype, device=x.device)
    return torch.exp(limits[:, 0] + (x + 1) * (limits[:, 1]-limits[:, 0]) / 2)


def reference_map(parameters, q=Conditions(), model="cam_clay"):
    """Return a, b, Dc and admissibility diagnostics, with autograd support.

    Write x=log(h/h_s), u=log(V/V0), xdot=f(x,u), mu=m(x,u).
    At steady sliding: a=m_u, b=m_x*f_u/f_x, Dc=-V0/f_x.
    These identities follow by eliminating x from the scalar linear response.
    """
    eta1, eta2, theta = parameters.unbind(-1)
    z = q.v_ref / (math.sqrt(3.) * q.thickness_m * q.eps0_s)
    if model == "cam_clay":
        s = math.hypot(1., z)
        visc = eta1 * math.asinh(z)
        cons = 2 * eta2 * (math.asinh(z) - z / (1 + s))
        dvisc = eta1 * z / s
        dcons = 2 * eta2 * z / (1 + s)
    elif model == "cam_clay_linear":
        visc, cons = eta1 * z, eta2 * z
        dvisc, dcons = visc, cons
    else:
        raise ValueError("Only the two Agajanian rate potentials are supported.")
    p0 = -1 / (1 + cons)
    factor = -p0 + q.pc_ratio * visc
    alpha = math.sqrt(3.) * q.f_ref / factor
    # Differentiate normal balance g=1+p0*(1+cons)+l*factor=0 at l=0.
    lu = -p0 * dcons / factor
    lx = -(1 / theta - p0 * dcons) / factor
    rate = q.v_ref / (math.sqrt(3.) * q.thickness_m)
    fu, fx = alpha * rate * lu, alpha * rate * lx
    a = alpha / math.sqrt(3.) * (q.pc_ratio * dvisc + p0 * dcons * lu)
    mx = alpha / math.sqrt(3.) * (p0 / theta - q.pc_ratio * dvisc + p0 * dcons * lx)
    b = mx * fu / fx
    dc = -q.v_ref / fx
    determinant = q.pc_ratio * dvisc * factor - (p0 * dcons) ** 2
    return torch.stack((a, b, dc), -1), dict(alpha_tilde=alpha,
        normal_residual=1 + p0 * (1 + cons), hessian_determinant=determinant,
        state_decay_per_s=fx, direct_state_sensitivity=mx)


def physics_features(parameters, q=Conditions(), model="cam_clay"):
    """Smooth response coordinates for the denoising consistency loss."""
    y, diagnostics = reference_map(parameters, q, model)
    features = torch.stack((torch.asinh(y[..., 0] / .01),
                            torch.asinh(y[..., 1] / .01),
                            torch.log(y[..., 2] / 46e-6)), -1)
    return features, diagnostics


def admissible(parameters, q=Conditions(), model="cam_clay"):
    y, d = reference_map(parameters, q, model)
    return (torch.isfinite(y).all(-1) & (y > 0).all(-1)
            & (d["alpha_tilde"] < 1.5) & (d["alpha_tilde"] > 0)
            & (d["hessian_determinant"] > 0) & (d["state_decay_per_s"] < 0))


def physical_penalty(parameters, q, model):
    _, diagnostics = reference_map(parameters, q, model)
    return (torch.relu(-diagnostics["hessian_determinant"]).square().mean()
            + torch.relu(diagnostics["alpha_tilde"] - 1.5).square().mean())


@njit(cache=True)
def _rate_functions(rate, eps0, eta1, eta2, linear=False):
    z = rate/eps0
    if linear:
        return eta1*z, eta2*z, eta2*z
    s = np.hypot(1., z)
    # Eq. 78, Case 2: phi', phi_tilde, rate*phi_tilde'.
    asinh = np.arcsinh(z)
    ratio = z/(1+s)
    return eta1*asinh, 2*eta2*(asinh-ratio), 2*eta2*ratio


@njit(cache=True)
def _cam_values(l, shear, alpha, p0, ratio, eps0, eta1, eta2, linear):
    cosine = np.sqrt(1-l*l)
    rate = shear/(np.sqrt(3.)*cosine)
    visc, cons, dcons = _rate_functions(rate,eps0,eta1,eta2,linear)
    # p0 is signed mean consolidation stress / normal stress. l = theta_dot/(alpha_tilde*rate).
    factor = -p0 + ratio*visc + p0*l*dcons
    return 1+p0*(1+cons)+l*factor, rate, alpha*cosine*factor/np.sqrt(3.)


@njit(cache=True)
def _cam(state,t,v,p):
    h, alpha, ratio, eps0, eta1, eta2, theta_ref, p0ref, linear = p
    x = state[0]  # ln(h/h_steady_ref); theta^p differs from x by a fixed reference offset.
    shear = v/(h*np.exp(x))
    p0 = p0ref*np.exp(-x/theta_ref)
    args = (shear,alpha,p0,ratio,eps0,eta1,eta2,linear)
    residual, rate, mu = _cam_values(0., *args)
    l = 0.
    if abs(residual) > 2e-14:
        # Track the normal-balance root continuous with steady sliding, on the local convex branch.
        sign = -1. if residual > 0 else 1.
        limit = .04
        for _ in range(10):
            r1 = _cam_values(sign*limit,*args)[0]
            if r1*residual <= 0:
                break
            if limit >= .9999:
                raise ValueError("Cam-Clay normal balance has no admissible root.")
            limit = min(.9999, 2*limit)
        a, b = min(0.,sign*limit), max(0.,sign*limit)
        for _ in range(43):
            l = .5*(a+b)
            r1,rate,mu = _cam_values(l,*args)
            if abs(r1) < 2e-14:
                break
            if r1 > 0:
                b = l
            else:
                a = l
    # Positive curvature of the dissipation potential in the direct-shear plane.
    # In normalized radial/tangential rate coordinates the radial entry gives Eq. A.5;
    # the mixed entry matters after eliminating normal velocity at fixed normal traction.
    z = rate/eps0
    visc, _, dcons = _rate_functions(rate,eps0,eta1,eta2,linear)
    rate_dvisc = eta1*z if linear else eta1*z/np.hypot(1.,z)
    radial = (ratio + 2*p0*l*eta2/eta1)*rate_dvisc
    tangent = -p0 + ratio*visc + p0*l*dcons
    cross = p0*dcons*np.sqrt(1-l*l)
    if min(radial,tangent)<=0 or radial*tangent <= cross*cross:
        raise ValueError("Cam-Clay rate potential loses local convexity in direct shear.")
    return np.array([alpha*rate*l]), mu


@njit(cache=True)
def _cam_response_derivatives(x, log_velocity, p):
    """Native friction, exact log-V/state derivatives, and native state rate.

    Normal balance and branch checks are evaluated by the original solver.
    The derivative eliminates its normal-flow direction implicitly.
    """
    v = math.exp(log_velocity)
    try:
        rate, mu = _cam(x, 0., v, p)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan
    h, alpha, ratio, eps0, eta1, eta2, theta_ref, p0ref, linear = p
    q = v / (math.sqrt(3.) * h * math.exp(x[0]))
    orientation_ratio = rate[0] / (alpha * q)
    l = orientation_ratio / math.sqrt(1. + orientation_ratio**2)
    c2 = 1. - l*l
    if c2 <= 0:
        return np.nan, np.nan, np.nan, np.nan
    equivalent = q / math.sqrt(c2)
    z = equivalent/eps0
    visc, cons, d = _rate_functions(equivalent, eps0, eta1, eta2, bool(linear))
    if linear:
        dv, dd = visc, d
    else:
        s = math.hypot(1., z)
        dv, dd = eta1*z/s, d/s
    pressure = p0ref*math.exp(-x[0]/theta_ref)
    factor = -pressure+ratio*visc+pressure*l*d
    factor_u = ratio*dv+pressure*l*dd
    g_u = pressure*d+l*factor_u
    g_l = factor+pressure*l*d+l*g_u/c2
    mu_u = alpha/math.sqrt(3.)*math.sqrt(c2)*factor_u
    mu_l = alpha/math.sqrt(3.)*(-l/math.sqrt(c2)*factor
                               +math.sqrt(c2)*(pressure*d+factor_u*l/c2))
    tangent = mu_u-mu_l*g_u/g_l
    pressure_x = -pressure/theta_ref
    g_x = pressure_x*(1+cons-l+l*l*d)-g_u
    factor_x = pressure_x*(-1+l*d)-factor_u
    state_tangent = alpha/math.sqrt(3.)*math.sqrt(c2)*factor_x-mu_l*g_x/g_l
    if not np.isfinite(tangent) or tangent <= 0:
        return np.nan, np.nan, np.nan, np.nan
    return mu, tangent, state_tangent, rate[0]


@njit(cache=True)
def _cam_mu_derivative(x, log_velocity, p):
    mu, derivative, _, rate = _cam_response_derivatives(x, log_velocity, p)
    return mu, derivative, rate


@njit(cache=True)
def _cam_inverse(mu_target, x, p, v_ref):
    """Deterministic bracketed log-velocity root on the native convex branch."""
    centre = math.log(v_ref)
    mu0, d0, f0 = _cam_mu_derivative(x, centre, p)
    # Rare shifted states may lack a valid normal-balance root at V_ref.
    if not np.isfinite(mu0):
        found = False
        for j in range(1, 49):
            distance = .5*j
            for sign in (-1., 1.):
                trial = centre+sign*distance
                mt, dt, ft = _cam_mu_derivative(x, trial, p)
                if np.isfinite(mt):
                    centre, mu0, d0, f0 = trial, mt, dt, ft
                    found = True
                    break
            if found:
                break
        if not found:
            raise ValueError('RSCC has no valid normal-balance branch near the prepared state.')
    tolerance = 3e-13
    if abs(mu0-mu_target) <= tolerance:
        return math.exp(centre), f0
    direction = 1. if mu0 < mu_target else -1.
    previous, previous_mu = centre, mu0
    distance = min(2., max(.025, abs(mu_target-mu0)/d0))
    bracketed = False
    endpoint, endpoint_mu = centre, mu0
    for j in range(40):
        trial = centre+direction*distance
        if abs(trial-math.log(v_ref)) > 45:
            raise ValueError('RSCC positive-velocity root lies outside the resolved range.')
        mt, _, _ = _cam_mu_derivative(x, trial, p)
        if not np.isfinite(mt):
            # Approach a physical branch boundary from its valid side. Do not
            # clip the constitutive friction or extend a nonconvex branch.
            valid, invalid = previous, trial
            for _ in range(42):
                middle = .5*(valid+invalid)
                mm, _, _ = _cam_mu_derivative(x, middle, p)
                if np.isfinite(mm):
                    valid = middle
                    if (mm-mu_target)*direction >= 0:
                        endpoint, endpoint_mu = middle, mm
                        bracketed = True
                        break
                else:
                    invalid = middle
            if not bracketed:
                raise ValueError('Imposed spring traction lies outside the RSCC convex sliding branch.')
            break
        if (mt-mu_target)*direction >= 0:
            endpoint, endpoint_mu = trial, mt
            bracketed = True
            break
        previous, previous_mu = trial, mt
        distance *= 1.7
    if not bracketed:
        raise ValueError('Could not bracket a positive RSCC sliding velocity.')
    if direction > 0:
        lower, upper = previous, endpoint
        ml, mu = previous_mu, endpoint_mu
    else:
        lower, upper = endpoint, previous
        ml, mu = endpoint_mu, previous_mu
    current = lower+(upper-lower)*(mu_target-ml)/(mu-ml)
    for _ in range(55):
        value, derivative, state_rate = _cam_mu_derivative(x, current, p)
        if not np.isfinite(value):
            raise ValueError('RSCC root bracket crossed an inadmissible constitutive branch.')
        error = value-mu_target
        if abs(error) <= tolerance:
            return math.exp(current), state_rate
        if error < 0:
            lower = current
        else:
            upper = current
        proposed = current-error/derivative
        if not lower < proposed < upper:
            proposed = .5*(lower+upper)
        current = proposed
    raise ValueError('RSCC log-velocity root did not converge.')


@njit(cache=True)
def _cam_log_velocity_rate(state, v_load, p, v_ref, kappa, hardening):
    v = v_ref*math.exp(state[0])
    _, direct, state_tangent, dx = _cam_response_derivatives(state[1:-1], math.log(v), p)
    if not np.isfinite(direct):
        raise ValueError('RSCC log-velocity trajectory left its physical branch.')
    du = (kappa*(v_load-v)-state_tangent*dx-hardening*v)/direct
    return np.array([du, dx, v])


@njit(cache=True)
def _cam_log_velocity_array_rhs(state, t, p, v_ref, kappa, hardening, times, velocities, hold):
    if hold:
        index = max(0, min(len(times)-1, np.searchsorted(times, t, side='right')-1))
        vl = velocities[index]
    else:
        vl = np.interp(t, times, velocities)
    return _cam_log_velocity_rate(state, vl, p, v_ref, kappa, hardening)


def exact_curve(controls, saved):
    """Total friction at requested times for the recorded forcing and steady preparation."""
    q = Conditions(**saved["conditions"])
    protocol = saved["metadata"]["protocol"]
    sample = np.asarray(saved["time_s"])
    full_time = np.asarray(protocol["forcing_time_s"])
    time = np.union1d(full_time[full_time <= sample[-1]], sample)
    speed = np.interp(time, full_time, protocol["forcing_velocity_m_s"])
    eta1, eta2, theta = controls
    visc, cons, _ = _rate_functions(q.v_ref/(np.sqrt(3)*q.thickness_m), q.eps0_s, eta1, eta2, False)
    p0 = -1./(1+cons)
    alpha = np.sqrt(3)*q.f_ref/(-p0+q.pc_ratio*visc)
    if not 0 < alpha < 1.5:
        raise ValueError("Reference state lies outside the Cam-Clay friction-angle range.")
    constants = np.array([q.thickness_m, alpha, q.pc_ratio, q.eps0_s, eta1, eta2, theta, p0, 0.0])
    velocity = protocol["prepare_at_velocity_m_s"]
    span = abs(math.log(velocity/q.v_ref)) + 1.
    cons_ref = -1/p0 - 1
    def normal_balance(x):
        rate = velocity/(math.sqrt(3)*q.thickness_m*math.exp(x))
        _, cons_at_speed, _ = _rate_functions(rate, q.eps0_s, eta1, eta2, False)
        return x-theta*(math.log1p(cons_at_speed)-math.log1p(cons_ref))
    x = brentq(normal_balance, -span, span, xtol=2e-14, rtol=2e-14)
    state = np.array([x])
    _, mu = _cam(state, 0., velocity, constants)
    start_speed, _ = _cam_inverse(mu, state, constants, q.v_ref)
    initial = np.array([math.log(start_speed/q.v_ref), x, 0.])
    slope = protocol["hardening_slope_per_m"]
    kappa = protocol["kappa_per_m"]
    def rhs(y, t):
        return _cam_log_velocity_array_rhs(y, t, constants, q.v_ref, kappa, slope, time, speed, False)
    settings = protocol["solver"]
    for attempt in range(2):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ODEintWarning)
                states, info = odeint(rhs, initial, time, rtol=settings["rtol"] * (0.1**attempt),
                                      atol=settings["atol"] * (0.1**attempt), mxstep=5000,
                                      hmax=settings["max_step"] * (0.25**attempt), full_output=True)
            if info["message"] != "Integration successful." or not np.isfinite(states).all():
                raise ValueError("Cam-Clay trajectory did not integrate successfully.")
            velocity_history = q.v_ref * np.exp(states[:, 0])
            friction = np.empty(len(time))
            for i, row in enumerate(states):
                _, shear_strength = _cam(row[1:-1], time[i], velocity_history[i], constants)
                friction[i] = shear_strength + slope * row[-1]
            return friction[np.searchsorted(time, sample)]
        except (ODEintWarning, ValueError, RuntimeError, ArithmeticError):
            if attempt:
                raise
