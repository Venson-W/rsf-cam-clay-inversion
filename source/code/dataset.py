"""Read paired parameter/friction rows and their shared experimental protocol."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from cam_clay import Conditions, admissible, encode, validate_bounds

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def observation_grid(path):
    return np.genfromtxt(str(path), names=True, delimiter=",", dtype=np.float64)


def load_dataset(path):
    path = Path(path)
    case, split = path.stem.rsplit("_", 1)
    if split not in ("train", "validation"):
        raise ValueError("Select a train or validation CSV.")
    folder = path.parent
    with (folder / (case + "_settings.csv")).open() as stream:
        settings = {row["parameter"]: float(row["value"]) for row in csv.DictReader(stream)}
    conditions = {k: settings[k] for k in Conditions.__dataclass_fields__}
    q = Conditions(**conditions)
    bounds = validate_bounds([[settings[k + "_min"], settings[k + "_max"]]
                              for k in ("eta1", "eta2", "theta_ref")], q, "cam_clay")
    grid = observation_grid(folder / (case + "_protocol.csv"))
    selected = grid["encoder_point"] == 1
    time = grid["time_s"][selected]
    speed = grid["loadpoint_velocity_m_s"][selected]
    if not (np.diff(grid["time_s"]) > 0).all() or not (grid["loadpoint_velocity_m_s"] > 0).all():
        raise ValueError("Loading times must increase and velocities must be positive.")
    covariance = np.loadtxt(str(folder / (case + "_covariance.csv")), delimiter=",", skiprows=1)
    names = ["mu_%03d" % i for i in range(len(time))]
    with path.open() as stream:
        if next(csv.reader(stream)) != ["eta1", "eta2", "theta_ref"] + names:
            raise ValueError("Unexpected parameter or friction columns in " + path.name)
    matrix = np.loadtxt(str(path), delimiter=",", skiprows=1, ndmin=2)
    parameters, curves = matrix[:, :3], matrix[:, 3:]
    if curves.shape[1] != len(time) or not np.isfinite(matrix).all():
        raise ValueError("Each parameter vector requires one complete finite friction history.")
    if (parameters < bounds[:, 0]).any() or (parameters > bounds[:, 1]).any():
        raise ValueError("Material parameters outside the specified prior.")
    if not bool(admissible(torch.as_tensor(parameters), q, "cam_clay").all()):
        raise ValueError("Inadmissible material in the dataset.")
    if covariance.shape != (len(time), len(time)) or not np.allclose(covariance, covariance.T):
        raise ValueError("The covariance must align with the encoder times.")
    np.linalg.cholesky(covariance)
    protocol = {k: settings[k] for k in ("kappa_per_m", "hardening_slope_per_m", "prepare_at_velocity_m_s")}
    protocol.update(forcing_time_s=grid["time_s"].tolist(),
                    forcing_velocity_m_s=grid["loadpoint_velocity_m_s"].tolist(),
                    solver={k: settings[k] for k in ("rtol", "atol", "max_step")})
    metadata = dict(dataset=case, material="cam_clay", conditions=conditions,
                    native_prior_bounds=bounds.tolist(), protocol=protocol,
                    observation_model={k: settings[k] for k in ("sigma_mu", "correlated_fraction", "correlation_time_s")})
    return dict(metadata=metadata, native_parameters=parameters, friction=curves, time_s=time,
                loadpoint_velocity_m_s=speed, observation_covariance=covariance,
                scaled_parameters=encode(parameters, q, "cam_clay", bounds),
                path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
