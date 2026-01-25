"""
Pure CuPy GPU-accelerated orbit propagation (no Numba, avoids compute capability issues).

Uses CuPy arrays with Python loops - slower than kernels but works reliably on all GPUs.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Add CUDA DLL directories to Python's DLL search path (Windows)
if os.name == 'nt':  # Windows
    cuda_bin = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin'
    if os.path.exists(cuda_bin):
        os.add_dll_directory(cuda_bin)
        # Also add to PATH for CuPy's nvrtc loader
        cuda_path = os.environ.get('PATH', '')
        if cuda_bin not in cuda_path:
            os.environ['PATH'] = cuda_bin + os.pathsep + cuda_path

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

from orbit_dynamics import MU_EARTH, R_EARTH, J2_EARTH


def check_gpu_available() -> bool:
    """Check if GPU is available and configured."""
    if not GPU_AVAILABLE:
        return False
    try:
        _ = cp.array([1.0])
        return True
    except Exception:
        return False


def _gravity_accel_cupy(r: cp.ndarray) -> cp.ndarray:
    """Compute gravity acceleration on GPU using CuPy."""
    r_mag = cp.linalg.norm(r, axis=-1, keepdims=True)
    r3 = r_mag ** 3
    factor = -MU_EARTH / r3
    return factor * r


def _j2_accel_cupy(r: cp.ndarray) -> cp.ndarray:
    """Compute J2 acceleration on GPU using CuPy."""
    r_mag = cp.linalg.norm(r, axis=-1, keepdims=True)
    r2 = r_mag ** 2
    z = r[..., 2:3]  # z component
    z2 = z ** 2
    factor = (1.5 * J2_EARTH * MU_EARTH * R_EARTH ** 2) / (r_mag * r2 ** 2)
    ax = factor * r[..., 0:1] * (5.0 * z2 / r2 - 1.0)
    ay = factor * r[..., 1:2] * (5.0 * z2 / r2 - 1.0)
    az = factor * z * (5.0 * z2 / r2 - 3.0)
    return cp.concatenate([ax, ay, az], axis=-1)


def _rk4_step_cupy(r: cp.ndarray, v: cp.ndarray, dt: float, use_j2: bool) -> tuple[cp.ndarray, cp.ndarray]:
    """Single RK4 step on GPU using CuPy arrays."""
    # k1
    a1 = _gravity_accel_cupy(r)
    if use_j2:
        a1 += _j2_accel_cupy(r)
    k1r = v
    k1v = a1
    
    # k2
    r2 = r + 0.5 * dt * k1r
    v2 = v + 0.5 * dt * k1v
    a2 = _gravity_accel_cupy(r2)
    if use_j2:
        a2 += _j2_accel_cupy(r2)
    k2r = v2
    k2v = a2
    
    # k3
    r3 = r + 0.5 * dt * k2r
    v3 = v + 0.5 * dt * k2v
    a3 = _gravity_accel_cupy(r3)
    if use_j2:
        a3 += _j2_accel_cupy(r3)
    k3r = v3
    k3v = a3
    
    # k4
    r4 = r + dt * k3r
    v4 = v + dt * k3v
    a4 = _gravity_accel_cupy(r4)
    if use_j2:
        a4 += _j2_accel_cupy(r4)
    k4r = v4
    k4v = a4
    
    # Combine
    r_new = r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
    v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    
    return r_new, v_new


def propagate_batch_gpu(
    x0_batch: NDArray[np.float64],  # (N_seeds, 6)
    t0: float,
    t_meas: NDArray[np.float64],  # (N_times,)
    dt: float,
    use_j2: bool = True,
) -> NDArray[np.float64]:
    """
    Propagate a batch of orbits on GPU using RK4 with fixed step size (pure CuPy version).
    
    This uses CuPy arrays with Python loops - slower than kernels but works reliably.
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available; install cupy with CUDA support")

    N_seeds = x0_batch.shape[0]
    N_times = t_meas.shape[0]

    # Transfer to GPU
    x0_gpu = cp.asarray(x0_batch, dtype=cp.float64)  # (N_seeds, 6)
    t_meas_gpu = cp.asarray(t_meas, dtype=cp.float64)  # (N_times,)
    
    # Extract initial positions and velocities
    r0_gpu = x0_gpu[:, :3]  # (N_seeds, 3)
    v0_gpu = x0_gpu[:, 3:]  # (N_seeds, 3)
    
    # Output array
    r_out_gpu = cp.zeros((N_seeds, N_times, 3), dtype=cp.float64)
    
    # Propagate each seed
    for seed_idx in range(N_seeds):
        r = r0_gpu[seed_idx:seed_idx+1, :]  # (1, 3) - keep 2D for broadcasting
        v = v0_gpu[seed_idx:seed_idx+1, :]  # (1, 3)
        t_curr = cp.float64(t0)
        
        # Propagate through each measurement time
        for time_idx in range(N_times):
            t_target = t_meas_gpu[time_idx]
            
            # Integrate from t_curr to t_target
            while cp.abs(t_target - t_curr) > 1e-6:
                dt_step = cp.minimum(dt, t_target - t_curr)
                r, v = _rk4_step_cupy(r, v, float(dt_step), use_j2)
                t_curr += dt_step
            
            # Store position
            r_out_gpu[seed_idx, time_idx, :] = r[0, :]
    
    # Transfer back to CPU
    return cp.asnumpy(r_out_gpu)


def compute_los_and_cost_gpu(
    r_tgt_batch: NDArray[np.float64],  # (N_seeds, N_times, 3)
    r_obs: NDArray[np.float64],  # (N_times, 3)
    u_obs: NDArray[np.float64],  # (N_times, 3)
    rho_obs: NDArray[np.float64] | None,  # (N_times,) or None
    w_ang: float,
    w_rho: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute LOS residuals and costs for a batch of propagated orbits (CuPy version).
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available; install cupy with CUDA support")

    N_seeds, N_times, _ = r_tgt_batch.shape

    # Transfer to GPU
    r_tgt_gpu = cp.asarray(r_tgt_batch, dtype=cp.float64)
    r_obs_gpu = cp.asarray(r_obs, dtype=cp.float64)
    u_obs_gpu = cp.asarray(u_obs, dtype=cp.float64)

    # Compute LOS vectors: dr = r_tgt - r_obs
    dr_gpu = r_tgt_gpu - r_obs_gpu[None, :, :]  # (N_seeds, N_times, 3)

    # Compute ranges
    rho_pred_gpu = cp.linalg.norm(dr_gpu, axis=2)  # (N_seeds, N_times)

    # Normalize to get predicted LOS
    u_pred_gpu = dr_gpu / (rho_pred_gpu[:, :, None] + 1e-12)  # (N_seeds, N_times, 3)

    # Angular residuals: cross product magnitude (approximate angular error)
    u_obs_expanded = u_obs_gpu[None, :, :]  # (1, N_times, 3)
    cross_prod = cp.cross(u_obs_expanded, u_pred_gpu, axis=2)  # (N_seeds, N_times, 3)
    ang_residuals = cp.linalg.norm(cross_prod, axis=2)  # (N_seeds, N_times)

    # Angular cost component
    cost_ang = w_ang * cp.sum(ang_residuals**2, axis=1)  # (N_seeds,)

    # Range cost component (if available)
    if rho_obs is not None and w_rho is not None:
        rho_obs_gpu = cp.asarray(rho_obs, dtype=cp.float64)
        rho_residuals = rho_obs_gpu[None, :] - rho_pred_gpu  # (N_seeds, N_times)
        cost_rho = w_rho * cp.sum(rho_residuals**2, axis=1)  # (N_seeds,)
        costs_gpu = cost_ang + cost_rho
    else:
        costs_gpu = cost_ang

    # Transfer back to CPU
    costs = cp.asnumpy(costs_gpu)
    u_pred = cp.asnumpy(u_pred_gpu)
    rho_pred = cp.asnumpy(rho_pred_gpu)

    return costs, u_pred, rho_pred


def stage1_costs_gpu(
    x0_batch: NDArray[np.float64],  # (N_seeds, 6)
    t0: float,
    t_meas: NDArray[np.float64],  # (N_times,)
    r_obs: NDArray[np.float64],  # (N_times, 3)
    u_obs: NDArray[np.float64],  # (N_times, 3)
    rho_obs: NDArray[np.float64] | None,  # (N_times,) or None
    w_ang: float,
    w_rho: float | None,
    dt: float = 10.0,
    use_j2: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    GPU-accelerated stage-1 cost evaluation using pure CuPy (avoids Numba compute capability issues).
    """
    # Propagate batch
    r_tgt_batch = propagate_batch_gpu(x0_batch, t0, t_meas, dt, use_j2)

    # Compute costs
    costs, u_pred, rho_pred = compute_los_and_cost_gpu(
        r_tgt_batch, r_obs, u_obs, rho_obs, w_ang, w_rho
    )

    return costs, u_pred, rho_pred
