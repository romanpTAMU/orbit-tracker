"""
CSV export utilities for orbit estimation results, measurements, and parameters.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def save_orbit_params_csv(
    filename: str | Path,
    x0_batch: NDArray[np.float64],  # (N, 6) or (N_seeds, 6)
    t0: float | None = None,
    labels: list[str] | None = None,
) -> None:
    """
    Save orbit parameters (initial states) to CSV.

    Parameters
    ----------
    filename : str or Path
        Output CSV filename.
    x0_batch : (N, 6) array
        Initial states [rx, ry, rz, vx, vy, vz] for each orbit.
    t0 : float or None
        Optional epoch time (if provided, added as first column).
    labels : list[str] or None
        Optional labels for each orbit (e.g., seed indices).
    """
    N = x0_batch.shape[0]
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        header = []
        if t0 is not None:
            header.append("t0")
        if labels is not None:
            header.append("label")
        header.extend(["rx", "ry", "rz", "vx", "vy", "vz"])
        writer.writerow(header)

        for i in range(N):
            row = []
            if t0 is not None:
                row.append(float(t0))
            if labels is not None:
                row.append(str(labels[i]))
            row.extend([float(x0_batch[i, j]) for j in range(6)])
            writer.writerow(row)


def save_camera_ephemeris_csv(
    filename: str | Path,
    t: NDArray[np.float64],  # (N,)
    r_obs: NDArray[np.float64],  # (N, 3)
    v_obs: NDArray[np.float64] | None = None,  # (N, 3) or None
) -> None:
    """
    Save camera (observer) ephemeris to CSV.

    Parameters
    ----------
    filename : str or Path
        Output CSV filename.
    t : (N,) array
        Time stamps.
    r_obs : (N, 3) array
        Observer positions.
    v_obs : (N, 3) array or None
        Observer velocities (optional).
    """
    N = len(t)
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        header.extend(["r_obs_x", "r_obs_y", "r_obs_z"])
        if v_obs is not None:
            header.extend(["v_obs_x", "v_obs_y", "v_obs_z"])
        writer.writerow(header)

        for i in range(N):
            row = [float(t[i])]
            row.extend([float(r_obs[i, j]) for j in range(3)])
            if v_obs is not None:
                row.extend([float(v_obs[i, j]) for j in range(3)])
            writer.writerow(row)


def save_los_and_range_csv(
    filename: str | Path,
    t: NDArray[np.float64],  # (N,)
    u_obs: NDArray[np.float64],  # (N, 3) or (N_seeds, N, 3)
    rho_obs: NDArray[np.float64] | None = None,  # (N,) or (N_seeds, N) or None
    u_pred: NDArray[np.float64] | None = None,  # (N, 3) or (N_seeds, N, 3) or None
    rho_pred: NDArray[np.float64] | None = None,  # (N,) or (N_seeds, N) or None
    seed_idx: int | None = None,
) -> None:
    """
    Save LOS vectors and ranges (observed and/or predicted) to CSV.

    Parameters
    ----------
    filename : str or Path
        Output CSV filename.
    t : (N,) array
        Time stamps.
    u_obs : (N, 3) or (N_seeds, N, 3) array
        Observed LOS unit vectors.
    rho_obs : (N,) or (N_seeds, N) array or None
        Observed ranges (optional).
    u_pred : (N, 3) or (N_seeds, N, 3) array or None
        Predicted LOS unit vectors (optional).
    rho_pred : (N,) or (N_seeds, N) array or None
        Predicted ranges (optional).
    seed_idx : int or None
        If u_obs/u_pred are batched (N_seeds, N, 3), select this seed index.
    """
    # Handle batched arrays
    if u_obs.ndim == 3:
        if seed_idx is None:
            raise ValueError("seed_idx must be provided when u_obs is batched")
        u_obs = u_obs[seed_idx]
        if u_pred is not None:
            u_pred = u_pred[seed_idx]
    if rho_obs is not None and rho_obs.ndim == 2:
        if seed_idx is None:
            raise ValueError("seed_idx must be provided when rho_obs is batched")
        rho_obs = rho_obs[seed_idx]
    if rho_pred is not None and rho_pred.ndim == 2:
        if seed_idx is None:
            raise ValueError("seed_idx must be provided when rho_pred is batched")
        rho_pred = rho_pred[seed_idx]

    N = len(t)
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["t"]
        header.extend(["u_obs_x", "u_obs_y", "u_obs_z"])
        if rho_obs is not None:
            header.append("rho_obs")
        if u_pred is not None:
            header.extend(["u_pred_x", "u_pred_y", "u_pred_z"])
        if rho_pred is not None:
            header.append("rho_pred")
        writer.writerow(header)

        for i in range(N):
            row = [float(t[i])]
            row.extend([float(u_obs[i, j]) for j in range(3)])
            if rho_obs is not None:
                row.append(float(rho_obs[i]))
            if u_pred is not None:
                row.extend([float(u_pred[i, j]) for j in range(3)])
            if rho_pred is not None:
                row.append(float(rho_pred[i]))
            writer.writerow(row)


def save_estimation_results_csv(
    filename: str | Path,
    result: dict[str, Any],
    scene: dict[str, Any] | None = None,
) -> None:
    """
    Save comprehensive estimation results to CSV.

    Parameters
    ----------
    filename : str or Path
        Output CSV filename.
    result : dict
        Result dictionary from estimate_orbit_from_spaceborne_images.
    scene : dict or None
        Optional scene dictionary with truth data for comparison.
    """
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Value", "Unit"])

        # Epoch and basic info
        writer.writerow(["t0", result["t0"], "s"])
        writer.writerow(["best_cost", result["best_cost"], ""])
        writer.writerow(["used_obs_count", result["used_obs_count"], ""])

        # Estimated state at epoch
        x0 = result["x0_hat"]
        writer.writerow(["rx0", x0[0], "m"])
        writer.writerow(["ry0", x0[1], "m"])
        writer.writerow(["rz0", x0[2], "m"])
        writer.writerow(["vx0", x0[3], "m/s"])
        writer.writerow(["vy0", x0[4], "m/s"])
        writer.writerow(["vz0", x0[5], "m/s"])

        # Keplerian elements
        elts = result["elements"]
        writer.writerow(["a", elts["a_m"], "m"])
        writer.writerow(["e", elts["e"], ""])
        writer.writerow(["inc", elts["inc_rad"], "rad"])
        writer.writerow(["raan", elts["raan_rad"], "rad"])
        writer.writerow(["argp", elts["argp_rad"], "rad"])
        writer.writerow(["ta", elts["ta_rad"], "rad"])
        writer.writerow(["energy", elts["energy_J_per_kg"], "J/kg"])

        # Diagnostics
        diag = result.get("diagnostics", {})
        for k, v in diag.items():
            writer.writerow([f"diag_{k}", v, ""])

        # Truth comparison (if available)
        if scene is not None:
            # Propagate truth to estimator epoch for comparison
            from orbit_propagator import propagate_two_body_j2

            t0_est = result["t0"]
            x0_tgt_true = np.hstack([scene["r_tgt"][0], scene["v_tgt"][0]])
            t0_scene = scene["t"][0]
            _, r_true, v_true = propagate_two_body_j2(x0_tgt_true, t0_scene, t0_est, 1.0)
            x_true = np.hstack([r_true[-1], v_true[-1]])

            dr = x0[0:3] - x_true[0:3]
            dv = x0[3:6] - x_true[3:6]
            writer.writerow(["truth_pos_error", np.linalg.norm(dr), "m"])
            writer.writerow(["truth_vel_error", np.linalg.norm(dv), "m/s"])


def save_track_csv(
    filename: str | Path,
    track: list[NDArray[np.float64]],  # list of (6,) arrays
    t: NDArray[np.float64],  # (N,)
    covariances: list[dict[str, Any]] | None = None,
) -> None:
    """
    Save propagated track (ephemeris) to CSV.

    Parameters
    ----------
    filename : str or Path
        Output CSV filename.
    track : list of (6,) arrays
        State vectors [r(3), v(3)] at each time.
    t : (N,) array
        Time stamps.
    covariances : list of dicts or None
        Optional covariance information at each time.
    """
    N = len(t)
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["t", "rx", "ry", "rz", "vx", "vy", "vz"]
        if covariances is not None:
            header.extend([
                "sig_rx", "sig_ry", "sig_rz",
                "sig_vx", "sig_vy", "sig_vz",
                "sig_r_R", "sig_r_T", "sig_r_N",
                "sig_v_R", "sig_v_T", "sig_v_N",
            ])
        writer.writerow(header)

        for i in range(N):
            x = track[i]
            row = [float(t[i])]
            row.extend([float(x[j]) for j in range(6)])

            if covariances is not None:
                cov = covariances[i]
                bounds = cov.get("bounds", {})
                sig_r_eci = bounds.get("sig_r_eci_m", np.zeros(3))
                sig_v_eci = bounds.get("sig_v_eci_mps", np.zeros(3))
                sig_r_rtn = bounds.get("sig_r_rtn_m", np.zeros(3))
                sig_v_rtn = bounds.get("sig_v_rtn_mps", np.zeros(3))
                row.extend([float(sig_r_eci[j]) for j in range(3)])
                row.extend([float(sig_v_eci[j]) for j in range(3)])
                row.extend([float(sig_r_rtn[j]) for j in range(3)])
                row.extend([float(sig_v_rtn[j]) for j in range(3)])

            writer.writerow(row)
