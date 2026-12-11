"""Infer Cam–Clay parameters for a laboratory RSF history."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from cam_clay import Conditions, admissible, decode, exact_curve, validate_bounds
from dataset import observation_grid
from network import ProtocolDiT, diffusion, encode_context

FORMAT = "finite_protocol_dit_v1"


def validate_curve_covariance(covariance, length=None):
    value = np.array(covariance, dtype=np.float64, copy=True)
    if (value.ndim != 2 or value.shape[0] != value.shape[1]
            or (length is not None and value.shape != (length, length))
            or not np.isfinite(value).all()
            or not np.allclose(value, value.T, rtol=1e-10, atol=1e-15)):
        raise ValueError('Expected a finite symmetric full friction-curve covariance.')
    value = (value+value.T)/2
    try:
        np.linalg.cholesky(value)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Curve covariance must be positive definite; no noise floor is added.') from exc
    return value


def load(checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('format') != FORMAT:
        raise ValueError('Expected a finite-protocol Transformer checkpoint.')
    network = ProtocolDiT(**saved['settings'])
    network.load_state_dict(saved['state'])
    network.eval()
    return network, saved


def _paired_targets(target, count, length):
    target = np.asarray(target, dtype=float)
    if target.shape == (length,):
        target = np.broadcast_to(target, (count, length)).copy()
    elif target.shape == (1, length):
        target = np.repeat(target, count, axis=0)
    if target.shape != (count, length) or not np.isfinite(target).all():
        raise ValueError('Provide one finite target curve, or one curve for each requested draw.')
    return target


@torch.no_grad()
def draw(network, saved, target_curve, *, count=512, seed=914, sample_steps=100):
    """Draw native scaled-log parameters; target may differ for each latent draw."""
    if count < 1 or not 2 <= sample_steps <= saved['diffusion_steps']:
        raise ValueError('Invalid sampling count or number of DDIM nodes.')
    target = _paired_targets(target_curve, count, len(saved['time_s']))
    tokens = encode_context(torch.tensor(target, dtype=torch.float32), saved['time_s'],
                            saved['loadpoint_velocity_m_s'], saved['centre'], saved['scale'])
    process = diffusion(saved['diffusion_steps'])
    schedule = np.unique(np.round(np.linspace(0, math.sqrt(process.num_timesteps-1),
                                             sample_steps)**2).astype(int))[::-1]
    # The history encoder is independent of denoising time and can be evaluated once.
    condition = network.condition_embed(tokens)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.randn(count, 3)
        for i, step in enumerate(schedule):
            times = torch.full((count,), int(step), dtype=torch.long)
            parameter_tokens = network.parameter_embed(x.unsqueeze(-1))+network.parameter_identity
            cond = network.t_embedder(times)+condition
            for block in network.blocks:
                parameter_tokens = block(parameter_tokens, cond)
            eps = network.final_layer(parameter_tokens, cond).squeeze(-1)
            alpha = process.alphas_cumprod[step]
            estimate = ((x-math.sqrt(1-alpha)*eps)/math.sqrt(alpha)).clamp(-1, 1)
            eps = (x-math.sqrt(alpha)*estimate)/math.sqrt(1-alpha)
            previous = process.alphas_cumprod[schedule[i+1]] if i+1 < len(schedule) else 1.
            x = math.sqrt(previous)*estimate+math.sqrt(1-previous)*eps
    return x.numpy()


def decode_samples(samples, saved):
    return decode(torch.as_tensor(samples, dtype=torch.float64),
        Conditions(**saved['conditions']), saved['material'], saved['native_prior_bounds']).numpy()


class _CurveTarget:
    """Cached exact evaluations shared by correction and independent reference."""
    def __init__(self, saved, forward=None):
        self.saved = saved
        self.q = Conditions(**saved['conditions'])
        self.bounds = validate_bounds(saved['native_prior_bounds'], self.q, saved['material'])
        self.factor = np.linalg.cholesky(validate_curve_covariance(
            saved['observation_covariance'], len(saved['time_s'])))
        self.forward = (lambda p: exact_curve(p, saved)) if forward is None else forward
        self.cache, self.failed, self.calls, self.failure_count = {}, [], 0, 0
        self.reduced_difference_columns = self.unresolved_difference_columns = 0

    def curve(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all() or (abs(z) > 1).any():
            return None
        key = tuple(z)
        if key in self.cache:
            return self.cache[key]
        p = decode(torch.tensor(z[None], dtype=torch.float64), self.q,
                   self.saved['material'], self.bounds)
        if not bool(admissible(p, self.q, self.saved['material'])[0]):
            self.cache[key] = None
            return None
        self.calls += 1
        try:
            curve = np.asarray(self.forward(p[0].numpy()), dtype=float)
            if curve.shape != (len(self.factor),) or not np.isfinite(curve).all():
                raise ValueError('Exact native curve has wrong shape or nonfinite values.')
        except (ValueError, RuntimeError, ArithmeticError, Warning) as exc:
            self.failure_count += 1
            if len(self.failed) < 20:
                self.failed.append(dict(scaled_parameters=z.tolist(), error=repr(exc)))
            curve = None
        self.cache[key] = curve
        return curve

    def residual(self, z, observed):
        curve = self.curve(z)
        if curve is None:
            return None
        return solve_triangular(self.factor, curve-observed, lower=True)

    def value(self, z, observed):
        residual = self.residual(z, observed)
        return -np.inf if residual is None else -.5*float(residual @ residual)

    def gradient(self, z, observed, epsilon):
        base = self.value(z, observed)
        gradient = np.zeros(3)
        if not np.isfinite(base):
            return gradient
        for j in range(3):
            plus, minus = z.copy(), z.copy()
            plus[j] += epsilon
            minus[j] -= epsilon
            a, b = self.value(plus, observed), self.value(minus, observed)
            if np.isfinite(a) and np.isfinite(b):
                gradient[j] = (a-b)/(2*epsilon)
            elif np.isfinite(a):
                gradient[j] = (a-base)/epsilon
            elif np.isfinite(b):
                gradient[j] = (base-b)/epsilon
        return gradient

    def jacobian(self, z, epsilon, allow_unresolved=False):
        base = self.curve(z)
        if base is None:
            raise ValueError('Cannot construct a finite-difference metric at an unsupported centre.')
        jac = np.empty((len(base), 3))
        for j in range(3):
            for reduction in (1., .1, .01):
                delta = epsilon*reduction
                plus, minus = z.copy(), z.copy()
                plus[j] += delta
                minus[j] -= delta
                a, b = self.curve(plus), self.curve(minus)
                if a is not None or b is not None:
                    if reduction < 1:
                        self.reduced_difference_columns += 1
                    break
            if a is not None and b is not None:
                jac[:, j] = (a-b)/(2*delta)
            elif a is not None:
                jac[:, j] = (a-base)/delta
            elif b is not None:
                jac[:, j] = (base-b)/delta
            elif allow_unresolved:
                # A deterministic zero derivative leaves a random-walk
                # direction rather than excluding an otherwise supported state.
                jac[:, j] = 0.
                self.unresolved_difference_columns += 1
            else:
                raise ValueError('No supported finite-difference perturbation at metric centre.')
        return solve_triangular(self.factor, jac, lower=True)

    def metric(self, z, epsilon):
        white = self.jacobian(z, epsilon)
        return np.linalg.inv(white.T @ white+1e-4*np.eye(3))


def _local_geometry(target, z, observed, difference_step, metric_ridge,
                    variance_floor, variance_cap):
    residual = target.residual(z, observed)
    if residual is None:
        return None
    jacobian = target.jacobian(z, difference_step, allow_unresolved=True)
    gradient = -jacobian.T @ residual
    precision_values, vectors = np.linalg.eigh(jacobian.T @ jacobian+metric_ridge*np.eye(3))
    precision_values = np.maximum(precision_values, metric_ridge)
    variance = np.clip(1/precision_values, variance_floor, variance_cap)
    metric = (vectors*variance) @ vectors.T
    precision = (vectors/variance) @ vectors.T
    return dict(value=-.5*float(residual @ residual), gradient=gradient,
        metric=metric, precision=precision, factor=np.linalg.cholesky(metric),
        logdet=float(np.log(variance).sum()))


def _local_proposal_mean(z, geometry, scale, drift_limit):
    drift=.5*scale**2*(geometry['metric'] @ geometry['gradient'])
    length=np.linalg.norm(drift)
    if drift_limit is not None and length > drift_limit:
        drift=drift*(drift_limit/length)
    return z+drift


def _local_log_proposal(destination, source, geometry, scale, drift_limit):
    delta=destination-_local_proposal_mean(source, geometry, scale, drift_limit)
    return -.5*float(delta @ geometry['precision'] @ delta)/scale**2-.5*geometry['logdet']


def _state_dependent_correct(samples, saved, observations, *, forward, steps,
        proposal_scale, seed, difference_step, metric_ridge,
        variance_floor, variance_cap, drift_limit, snapshot_steps=()):
    """State-dependent Gaussian MH with exact forward/reverse covariance terms.

    The drift uses a native finite-difference Gauss--Newton direction. No
    diffusion-limit claim is needed: the complete MH ratio makes each supported
    transition target the declared exact-curve compatibility density.
    """
    if (metric_ridge <= 0 or not 0 < variance_floor <= variance_cap
            or (drift_limit is not None and drift_limit <= 0)):
        raise ValueError('Require positive metric regularization, variance bounds and drift limit.')
    x=np.asarray(samples, dtype=float).copy()
    target=_CurveTarget(saved, forward)
    arguments=(difference_step, metric_ridge, variance_floor, variance_cap)
    geometries=[_local_geometry(target,z,obs,*arguments) for z,obs in zip(x,observations)]
    initial_valid=np.array([g is not None for g in geometries])
    initial_log_likelihood=[g['value'] if g is not None else -np.inf for g in geometries]
    # Unsupported starts use an explicitly recorded fixed recovery proposal.
    recovery_geometry=dict(value=-np.inf,gradient=np.zeros(3),metric=variance_cap*np.eye(3),
        precision=np.eye(3)/variance_cap,factor=math.sqrt(variance_cap)*np.eye(3),
        logdet=3*math.log(variance_cap))
    rng=np.random.default_rng(seed)
    accepted=valid_attempts=valid_accepts=recovery=0
    accepted_per_chain=np.zeros(len(x), dtype=int)
    acceptance_history=[]
    snapshots={}
    for transition in range(steps):
        step_accept=0
        for i,(z,obs) in enumerate(zip(x,observations)):
            supported=geometries[i] is not None
            old=geometries[i] if supported else recovery_geometry
            mean=_local_proposal_mean(z,old,proposal_scale,drift_limit)
            proposal=mean+proposal_scale*(old['factor'] @ rng.normal(size=3))
            new=_local_geometry(target,proposal,obs,*arguments)
            valid_attempts+=int(supported)
            log_ratio=-np.inf
            if new is not None:
                if supported:
                    log_ratio=new['value']-old['value']
                    log_ratio+=_local_log_proposal(z,proposal,new,proposal_scale,drift_limit)
                    log_ratio-=_local_log_proposal(proposal,z,old,proposal_scale,drift_limit)
                else:
                    log_ratio=np.inf
            if math.log(rng.random()) < log_ratio:
                x[i]=proposal
                geometries[i]=new
                accepted+=1;step_accept+=1
                accepted_per_chain[i]+=1
                valid_accepts+=int(supported)
                recovery+=int(not supported)
        acceptance_history.append(step_accept/len(x))
        if transition+1 in snapshot_steps:
            snapshots[str(transition+1)]=dict(scaled_parameters=x.tolist(),
                log_likelihood=[g['value'] if g is not None else -np.inf for g in geometries],
                accepted_moves_per_chain=accepted_per_chain.tolist())
    final=np.array([g is not None for g in geometries])
    return x,dict(method='local_mala',steps=steps,proposal_scale=proposal_scale,
        difference_step=difference_step,metric_ridge=metric_ridge,
        proposal_variance_eigenvalue_bounds=[variance_floor,variance_cap],
        drift_euclidean_limit=drift_limit,
        acceptance=accepted/(steps*len(x)) if steps else None,
        acceptance_by_transition=acceptance_history,
        snapshots=snapshots,
        accepted_moves_per_chain=accepted_per_chain.tolist(),
        initial_log_likelihood=initial_log_likelihood,
        acceptance_from_supported_states=valid_accepts/valid_attempts if valid_attempts else None,
        initial_valid=initial_valid.tolist(),final_valid=final.tolist(),
        recovery_moves_outside_support=recovery,native_forward_calls=target.calls,
        native_forward_failures=target.failure_count,native_failure_examples=target.failed,
        finite_difference_reduction_factors=[1.,.1,.01],
        reduced_difference_columns=target.reduced_difference_columns,
        unresolved_difference_columns=target.unresolved_difference_columns,
        final_log_likelihood=[g['value'] if g is not None else -np.inf for g in geometries],
        target='Log-uniform native prior times one full finite-curve Gaussian compatibility likelihood',
        proposal='State-dependent native Gauss--Newton Gaussian; full forward/reverse precision and log determinant in MH',
        interpretation='Finite correction initialized from generative draws; no independent reference mode or sample used',
        per_draw_conditioning=bool(not np.all(observations == observations[0])))


def physics_correct(samples, saved, target_curve, *, forward=None, steps=20,
                    proposal_scale=.7, seed=241, method='mala', metric=None,
                    difference_step=1e-4, metric_ridge=1e-4,
                    variance_floor=1e-10, variance_cap=.25, drift_limit=.35,
                    snapshot_steps=()):
    """Exact-curve finite MALA or symmetric random-walk Metropolis correction.

    ``forward`` optionally supplies an exact physical-parameter -> friction-curve
    callable. A frozen SPD proposal metric may be supplied; otherwise native
    finite differences at a supported generated centre determine it. All failed
    solves are unsupported, retained in diagnostics, and never clipped to fit.
    A target curve per row defines a mixture of separate conditional chains.
    """
    x = np.asarray(samples, dtype=float).copy()
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or not len(x):
        raise ValueError('Expected finite scaled native parameter rows.')
    if steps < 0 or proposal_scale <= 0 or difference_step <= 0 or method not in ('mala', 'random_walk','local_mala'):
        raise ValueError('Invalid correction settings.')
    observations = _paired_targets(target_curve, len(x), len(saved['time_s']))
    if method == 'local_mala':
        if metric is not None:
            raise ValueError('The local_mala metric is recomputed at both endpoints; do not supply a fixed metric.')
        return _state_dependent_correct(x,saved,observations,forward=forward,steps=steps,
            proposal_scale=proposal_scale,seed=seed,difference_step=difference_step,
            metric_ridge=metric_ridge,variance_floor=variance_floor,
            variance_cap=variance_cap,drift_limit=drift_limit,snapshot_steps=snapshot_steps)
    target = _CurveTarget(saved, forward)
    old = np.array([target.value(z, obs) for z, obs in zip(x, observations)])
    initial_valid = np.isfinite(old)
    fallback = None
    if metric is None:
        centre = np.median(x, axis=0)
        if target.curve(centre) is None:
            valid = np.flatnonzero(initial_valid)
            if not len(valid):
                raise ValueError('No supported initial native curve; correction cannot initialize a metric.')
            centre = x[valid[len(valid)//2]].copy()
            fallback = 'Supported generated draw replaces unsupported componentwise median'
        metric = target.metric(centre, difference_step)
    metric = validate_curve_covariance(metric, 3)
    precision = np.linalg.inv(metric)
    factor = np.linalg.cholesky(metric)
    rng = np.random.default_rng(seed)
    gradient = (np.array([target.gradient(z, obs, difference_step) for z, obs in zip(x, observations)])
                if method == 'mala' else np.zeros_like(x))
    accepted = valid_attempts = valid_accepts = recovery = 0
    for _ in range(steps):
        forward_mean = x+.5*proposal_scale**2*(gradient @ metric)
        proposal = forward_mean+proposal_scale*(rng.normal(size=x.shape) @ factor.T)
        new = np.array([target.value(z, obs) for z, obs in zip(proposal, observations)])
        next_gradient = (np.array([target.gradient(z, obs, difference_step)
            for z, obs in zip(proposal, observations)]) if method == 'mala' else np.zeros_like(x))
        reverse_mean = proposal+.5*proposal_scale**2*(next_gradient @ metric)
        df, dr = proposal-forward_mean, x-reverse_mean
        lf = -.5*np.sum((df @ precision)*df, axis=1)/proposal_scale**2
        lr = -.5*np.sum((dr @ precision)*dr, axis=1)/proposal_scale**2
        supported, next_supported = np.isfinite(old), np.isfinite(new)
        log_ratio = np.full(len(x), -np.inf)
        both = supported & next_supported
        log_ratio[both] = new[both]-old[both]+lr[both]-lf[both]
        log_ratio[~supported & next_supported] = np.inf
        accept = np.log(rng.random(len(x))) < log_ratio
        valid_attempts += int(supported.sum())
        valid_accepts += int((accept & supported).sum())
        recovery += int((accept & ~supported).sum())
        accepted += int(accept.sum())
        x[accept], old[accept], gradient[accept] = proposal[accept], new[accept], next_gradient[accept]
    return x, dict(method=method, steps=steps, proposal_scale=proposal_scale,
        difference_step=difference_step, frozen_proposal_metric=metric.tolist(), metric_fallback=fallback,
        acceptance=accepted/(steps*len(x)) if steps else None,
        acceptance_from_supported_states=valid_accepts/valid_attempts if valid_attempts else None,
        initial_valid=initial_valid.tolist(), final_valid=np.isfinite(old).tolist(),
        recovery_moves_outside_support=recovery, native_forward_calls=target.calls,
        native_forward_failures=target.failure_count,
        native_failure_examples=target.failed, final_log_likelihood=old.tolist(),
        target='Log-uniform native prior times one full finite-curve Gaussian compatibility likelihood',
        interpretation='Finite correction initialized from generative draws; independent density checks remain necessary',
        per_draw_conditioning=bool(not np.all(observations == observations[0])))


def independence_correct(samples, saved, target_curve, *, forward=None, steps=20,
                         seed=7241, gaussian_fraction=.95, covariance_inflation=2.,
                         difference_step=1e-4, variance_floor=1e-10,
                         variance_cap=1., snapshot_steps=(), components=1):
    """Frozen ensemble-centred independence MH with a known full mixture density.

    Every input chain is retained. A single proposal centre is the coordinatewise
    median of the complete starting ensemble. With multiple components, principal-
    axis rank groups of all chains give group medians and equal Gaussian
    component weights. With one component per chain each point is a centre.
    Each covariance comes from the native Jacobian at its
    centre. No reference fit, reference draw, or
    likelihood-based selection defines the proposal. Its uniform-box component
    supplies heavy tails over the entire declared prior. Estimation is frozen
    before transitions; finite-stage validation remains necessary.
    """
    x=np.asarray(samples,dtype=float).copy()
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite scaled native-parameter rows.')
    if (steps<0 or not 0<gaussian_fraction<1 or covariance_inflation<=0
            or not 0<variance_floor<=variance_cap):
        raise ValueError('Invalid independence-mixture settings.')
    if not isinstance(components,(int,np.integer)) or not 1<=components<=len(x):
        raise ValueError('Use between one and the number of source chains Gaussian components.')
    observations=_paired_targets(target_curve,len(x),len(saved['time_s']))
    if not np.all(observations==observations[0]):
        raise ValueError('Freeze one independence proposal per conditional target, not across different curves.')
    observed=observations[0]
    source_hash=hashlib.sha256(np.ascontiguousarray(x,dtype=np.float64).tobytes()).hexdigest()
    target=_CurveTarget(saved,forward)
    old=np.array([target.value(z,observed) for z in x])
    initial_valid=np.isfinite(old)
    initial_ll=old.copy()
    axis=None
    groups=[np.arange(len(x))]
    if components>1:
        centered=x-x.mean(0)
        _,vectors=np.linalg.eigh(centered.T@centered)
        axis=vectors[:,-1]
        if axis[np.argmax(abs(axis))]<0:
            axis=-axis
        groups=np.array_split(np.argsort(centered@axis,kind='stable'),components)
    centres=[];covariances=[];normals=[];fallbacks=[]
    supported=np.flatnonzero(initial_valid)
    if not len(supported):
        raise ValueError('A supported ensemble point is needed to define the native independence proposal.')
    for group in groups:
        centre=np.median(x[group],axis=0)
        fallback=None
        if target.curve(centre) is None:
            group_supported=group[initial_valid[group]]
            candidates=group_supported if len(group_supported) else supported
            centre=x[candidates[np.argmin(np.sum((x[candidates]-centre)**2,axis=1))]].copy()
            fallback='Closest supported parameter-space point to group median; no likelihood ranking'
        jac=target.jacobian(centre,difference_step,allow_unresolved=True)
        values,vectors=np.linalg.eigh(jac.T@jac+1e-4*np.eye(3))
        variances=np.clip(covariance_inflation/np.maximum(values,1e-4),variance_floor,variance_cap)
        covariance=(vectors*variances)@vectors.T
        centres.append(centre);covariances.append(covariance)
        normals.append(multivariate_normal(centre,covariance));fallbacks.append(fallback)
    def log_proposal(z):
        inside=(np.abs(z)<=1).all(axis=-1)
        gaussian=(normals[0].logpdf(z) if components==1 else
            logsumexp(np.stack([normal.logpdf(z) for normal in normals]),axis=0)-math.log(components))
        return np.logaddexp(math.log(gaussian_fraction)+gaussian,
            np.where(inside,math.log((1-gaussian_fraction)/8),-np.inf))
    old_logq=log_proposal(x)
    rng=np.random.default_rng(seed)
    accepted_per_chain=np.zeros(len(x),dtype=int)
    recovery=valid_attempts=valid_accepts=0
    snapshots={}
    for step in range(steps):
        proposal=rng.uniform(-1,1,size=x.shape)
        local=rng.random(len(x))<gaussian_fraction
        if local.any():
            if components==1:
                proposal[local]=normals[0].rvs(size=int(local.sum()),random_state=rng)
            else:
                indices=np.flatnonzero(local)
                chosen=rng.integers(0,components,size=len(indices))
                for j,normal in enumerate(normals):
                    selected=indices[chosen==j]
                    if len(selected):
                        proposal[selected]=normal.rvs(size=len(selected),random_state=rng)
        new=np.array([target.value(z,observed) for z in proposal])
        new_logq=log_proposal(proposal)
        supported,next_supported=np.isfinite(old),np.isfinite(new)
        ratio=np.full(len(x),-np.inf)
        both=supported&next_supported
        ratio[both]=new[both]-old[both]+old_logq[both]-new_logq[both]
        ratio[~supported&next_supported]=np.inf
        accept=np.log(rng.random(len(x)))<ratio
        accepted_per_chain+=accept
        valid_attempts+=int(supported.sum());valid_accepts+=int((accept&supported).sum())
        recovery+=int((accept&~supported).sum())
        x[accept],old[accept],old_logq[accept]=proposal[accept],new[accept],new_logq[accept]
        if step+1 in snapshot_steps:
            snapshots[str(step+1)]=dict(scaled_parameters=x.tolist(),log_likelihood=old.tolist())
    return x,dict(method='frozen_independence_mh',steps=steps,seed=seed,
        source_ensemble_sha256=source_hash,
        gaussian_fraction=gaussian_fraction,covariance_inflation=covariance_inflation,
        gaussian_components=components,
        proposal_centre_scaled=centres[0].tolist() if components==1 else None,
        proposal_covariance=covariances[0].tolist() if components==1 else None,
        proposal_centres_scaled=[c.tolist() for c in centres],
        proposal_covariances=[c.tolist() for c in covariances],
        component_weights=[gaussian_fraction/components]*components,
        population_projection_axis=None if axis is None else axis.tolist(),
        population_component_indices=[group.tolist() for group in groups],
        proposal_variance_eigenvalue_bounds=[variance_floor,variance_cap],metric_ridge=1e-4,
        difference_step=difference_step,centre_fallback=fallbacks[0] if components==1 else fallbacks,
        proposal_source=('Coordinatewise median of ALL starting chains and the native Jacobian there; no reference input'
            if components==1 else 'Principal-axis rank groups of ALL starting chains; group medians and native Jacobians; equal Gaussian weights; no reference input'),
        acceptance=float(accepted_per_chain.sum()/(steps*len(x))) if steps else None,
        accepted_moves_per_chain=accepted_per_chain.tolist(),
        acceptance_from_supported_states=valid_accepts/valid_attempts if valid_attempts else None,
        initial_valid=initial_valid.tolist(),final_valid=np.isfinite(old).tolist(),
        initial_log_likelihood=initial_ll.tolist(),final_log_likelihood=old.tolist(),
        recovery_moves_outside_support=recovery,native_forward_calls=target.calls,
        native_forward_failures=target.failure_count,native_failure_examples=target.failed,
        snapshots=snapshots,
        target='Same declared native prior times one full finite-curve Gaussian compatibility likelihood',
        interpretation='Finite frozen-mixture MH continuation; no chains discarded and no reference samples injected')


def infer(checkpoint, law, output, raw_only=False):
    """Generate proposals and, by default, correct them on the full first-step record."""
    torch.set_num_threads(1)
    network, saved = load(checkpoint)
    case = saved["metadata"]["dataset"]
    grid = observation_grid(Path(__file__).resolve().parent / (case + "_protocol.csv"))
    selected = grid["encoder_point"] == 1
    t = grid["time_s"]
    target = grid["rsf_" + law + "_mu"]
    np.testing.assert_array_equal(t[selected], saved["time_s"])
    np.testing.assert_array_equal(grid["loadpoint_velocity_m_s"][selected], saved["loadpoint_velocity_m_s"])
    law_offset = 10 if law == "slip" else 0
    seed = saved["seed"] + 1000 + law_offset
    samples = draw(network, saved, target[selected], count=64, seed=seed, sample_steps=100)
    if not raw_only:
        samples, _ = physics_correct(samples, saved, target[selected], steps=40, method="local_mala", seed=seed+1)
        noise = saved["metadata"]["observation_model"]
        rho = noise["correlated_fraction"]
        covariance = noise["sigma_mu"]**2 * (rho * np.exp(-np.abs(t[:, None]-t[None, :]) /
                                                noise["correlation_time_s"]) + (1-rho)*np.eye(len(t)))
        full = dict(saved, time_s=t.tolist(), loadpoint_velocity_m_s=grid["loadpoint_velocity_m_s"].tolist(),
                    observation_covariance=covariance)
        final_seed = 20741 + law_offset
        samples, _ = physics_correct(samples, full, target, steps=20, method="local_mala", seed=final_seed-1000)
        extended = case == "wet" and law == "aging"
        samples, _ = independence_correct(samples, full, target, steps=120 if extended else 40, seed=final_seed)
        if extended:
            for components, extra_seed in [(4, 40741), (64, 41741)]:
                samples, _ = independence_correct(samples, full, target, steps=80, components=components, seed=extra_seed)
    np.savetxt(str(output), decode_samples(samples, saved), delimiter=",", fmt="%.17g",
               header="eta1,eta2,theta_ref", comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("law", choices=("aging", "slip"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-only", action="store_true", help="Stop after the diffusion proposals, before constitutive correction.")
    args = parser.parse_args()
    infer(args.checkpoint, args.law, args.output, args.raw_only)
