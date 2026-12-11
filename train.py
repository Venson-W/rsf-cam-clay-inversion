"""Train one record-specific network from the archived simulation rows."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cam_clay import Conditions, decode, physical_penalty, physics_features
from dataset import load_dataset
from network import ProtocolDiT, diffusion, encode_context

FORMAT = "finite_protocol_dit_v1"


def train(dataset_path, checkpoint, *, validation_path=None, updates=6000, seed=741,
          width=64, depth=3, heads=4, condition_depth=2, batch_size=128,
          physics_weight=.2, diffusion_steps=1000):
    """Train only on native finite histories, with optional independent validation CSV."""
    if updates < 1 or batch_size < 1 or physics_weight < 0:
        raise ValueError('Positive training sizes and a nonnegative physics weight are required.')
    dataset = load_dataset(dataset_path)
    metadata = dataset['metadata']
    q = Conditions(**metadata['conditions'])
    bounds = metadata['native_prior_bounds']
    validation = None if validation_path is None else load_dataset(validation_path)
    if validation is not None:
        for key in ('time_s', 'loadpoint_velocity_m_s', 'observation_covariance'):
            if not np.array_equal(validation[key], dataset[key]):
                raise ValueError('Independent validation must use the identical protocol and covariance.')
        for key in ('conditions', 'native_prior_bounds', 'protocol', 'material'):
            if validation['metadata'][key] != metadata[key]:
                raise ValueError('Independent validation metadata differs: '+key)
        training_rows = {tuple(row) for row in dataset['native_parameters']}
        if any(tuple(row) in training_rows for row in validation['native_parameters']):
            raise ValueError('Independent validation contains training parameter rows.')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started = time.perf_counter()
    out = Path(checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    curves = torch.as_tensor(dataset['friction'], dtype=torch.float32)
    clean = torch.as_tensor(dataset['scaled_parameters'], dtype=torch.float32)
    centre = curves.mean(0)
    # Standardize by the variance of noisy training curves. This protects a
    # deterministic prepared initial value without changing the noise model.
    covariance64 = dataset['observation_covariance']
    scale = torch.sqrt(curves.var(0, unbiased=False)
                       +torch.tensor(np.diag(covariance64).copy(), dtype=torch.float32))
    factor = torch.tensor(np.linalg.cholesky(covariance64), dtype=torch.float32)
    physics_labels = physics_features(decode(clean, q, 'cam_clay', bounds), q, 'cam_clay')[0]
    network = ProtocolDiT(width, depth, heads, condition_depth=condition_depth)
    ema = copy.deepcopy(network).eval()
    optimizer = torch.optim.AdamW(network.parameters(), lr=8e-4, weight_decay=1e-5)
    process = diffusion(diffusion_steps)
    abar = torch.tensor(process.alphas_cumprod, dtype=torch.float32)
    traces = []
    for iteration in range(1, updates+1):
        index = torch.randint(len(clean), (batch_size,))
        observation = curves[index]+torch.randn(batch_size, len(centre)) @ factor.T
        cond = encode_context(observation, dataset['time_s'],
            dataset['loadpoint_velocity_m_s'], centre, scale)
        step = torch.randint(process.num_timesteps, (batch_size,))
        noise = torch.randn_like(clean[index])
        latent = process.q_sample(clean[index], step, noise=noise)
        predicted = network(latent, step, cond)
        denoising = (predicted-noise).square().mean()
        alpha = abar[step, None]
        denoised = (latent-torch.sqrt(1-alpha)*predicted)/torch.sqrt(alpha)
        selected = step < process.num_timesteps//3
        if selected.any():
            raw = denoised[selected]
            parameters = decode(raw.clamp(-1, 1), q, 'cam_clay', bounds)
            features = physics_features(parameters, q, 'cam_clay')[0]
            response = (features-physics_labels[index[selected]]).square().mean()
            boundary = (raw-raw.clamp(-1, 1)).square().mean()
            physical = response+boundary+physical_penalty(parameters, q, 'cam_clay')
        else:
            physical = denoising*0
        loss = denoising+physics_weight*physical
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite finite-protocol denoising loss.')
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2.)
        optimizer.step()
        decay = min(.995, (1+iteration)/(10+iteration))
        with torch.no_grad():
            for old, new in zip(ema.parameters(), network.parameters()):
                old.mul_(decay).add_(new, alpha=1-decay)
        if iteration % 250 == 0 or iteration == updates:
            row = dict(update=iteration, denoising=float(denoising.detach()),
                native_tangent_regularization=float(physical.detach()), seconds=time.perf_counter()-started)
            traces.append(row)
            print(json.dumps(row), flush=True)
        for group in optimizer.param_groups:
            group['lr'] = 8e-4*(.15+.85*.5*(1+math.cos(math.pi*iteration/updates)))
    saved = dict(format=FORMAT, version=1, state=ema.state_dict(), settings=network.settings,
        metadata=metadata, conditions=metadata['conditions'], material='cam_clay',
        native_prior_bounds=bounds, native_prior='Log-uniform bounds restricted to native admissibility and successful protocol solution',
        time_s=dataset['time_s'].tolist(), loadpoint_velocity_m_s=dataset['loadpoint_velocity_m_s'].tolist(),
        observation_covariance=dataset['observation_covariance'].tolist(),
        centre=centre.tolist(), scale=scale.tolist(),
        normalization='Per-coordinate sqrt(clean training variance + declared observation variance)',
        covariance_convention='Total friction coefficient, full fixed temporal covariance; no extra noise floor',
        training_dataset=dict(path=dataset['path'], sha256=dataset['sha256'], examples=len(clean)),
        validation_dataset=None if validation is None else dict(path=validation['path'],
            sha256=validation['sha256'], examples=len(validation['friction'])),
        seed=seed, updates=updates, batch_size=batch_size, physics_weight=physics_weight,
        diffusion_steps=diffusion_steps, training_seconds=time.perf_counter()-started,
        source='SURGIN/Feng parameter DiT with temporal Transformer conditioning and exact native training histories',
        scope='Fixed-protocol conditional compatibility distribution under the declared Gaussian curve discrepancy; no tangent matching of RSF target',
        physical_loss='Denoised native tangent features against clean native labels, plus bounds and admissibility; no learned forward surrogate')
    if validation is not None:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+730)
            idx = np.linspace(0, len(validation['friction'])-1,
                              min(256, len(validation['friction']))).round().astype(int)
            vx = torch.tensor(validation['scaled_parameters'][idx], dtype=torch.float32)
            vc = torch.tensor(validation['friction'][idx], dtype=torch.float32)
            vc += torch.randn_like(vc) @ factor.T
            context = encode_context(vc, saved['time_s'], saved['loadpoint_velocity_m_s'], centre, scale)
            ts = torch.randint(diffusion_steps, (len(idx),))
            eps = torch.randn_like(vx)
            pred = ema(process.q_sample(vx, ts, noise=eps), ts, context)
            saved['validation_denoising_mse'] = float((pred-eps).square().mean())
    torch.save(saved, out)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("dry", "wet", "kaolinite"))
    parser.add_argument("--updates", type=int, help="Default: 2000 for quartz and 6000 for kaolinite.")
    parser.add_argument("--output", type=Path, help="Output PyTorch checkpoint.")
    args = parser.parse_args()
    data = Path(__file__).resolve().parent
    updates = (6000 if args.case == "kaolinite" else 2000) if args.updates is None else args.updates
    train(data / (args.case + "_train.csv"), args.output or Path(args.case + ".pt"),
          validation_path=data / (args.case + "_validation.csv"), updates=updates, seed=741, batch_size=64)
