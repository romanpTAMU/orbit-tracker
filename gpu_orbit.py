"""
GPU-accelerated orbit propagation and cost evaluation for multistart optimization.

Uses Numba CUDA kernels for batched RK4 integration with two-body + J2 dynamics,
and CuPy for array operations and cost computation.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import NDArray
import os
# Add CUDA DLL directories to Python's DLL search path (Windows)
if os.name == 'nt':  # Windows
    cuda_nvvm_bin = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\nvvm\bin'
    cuda_bin = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin'
    if os.path.exists(cuda_nvvm_bin):
        os.add_dll_directory(cuda_nvvm_bin)
    if os.path.exists(cuda_bin):
        os.add_dll_directory(cuda_bin)
    # Set compute capability for RTX 3080Ti (8.6) if not already set
    # Format: "86" means compute capability 8.6
    if 'NUMBA_CUDA_ARCH' not in os.environ:
        os.environ['NUMBA_CUDA_ARCH'] = '86'  # 8.6 = 86
try:
    import cupy as cp
    from numba import cuda
    from numba.cuda import jit as cuda_jit

    GPU_AVAILABLE = True
    # Set compute capability explicitly for RTX 3080Ti (8.6) if needed
    if cuda.is_available():
        try:
            # Try to get device compute capability
            device = cuda.get_current_device()
            cc = device.compute_capability
            # Force Numba to recognize compute capability 8.6
            if cc[0] >= 8:
                # Set target architecture for compilation
                cuda.select_device(0)
        except Exception:
            pass
except ImportError:
    GPU_AVAILABLE = False
    # Dummy classes for type hints when GPU not available
    cp = None
    cuda = None
    cuda_jit = None

from orbit_dynamics import MU_EARTH, R_EARTH, J2_EARTH


def check_gpu_available() -> bool:
    """Check if GPU is available and configured."""
    if not GPU_AVAILABLE:
        return False
    try:
        # Try to allocate a small array to verify GPU is working
        _ = cp.array([1.0])
        return True
    except Exception:
        return False


# CUDA constants (must be compile-time constants for kernels)
_MU_EARTH = float(MU_EARTH)
_R_EARTH = float(R_EARTH)
_J2_EARTH = float(J2_EARTH)


@cuda_jit(device=True)
def _gravity_accel_device(rx: float, ry: float, rz: float) -> tuple[float, float, float]:
    """Two-body gravity acceleration (device function)."""
    r2 = rx * rx + ry * ry + rz * rz
    r = cuda.libdevice.sqrt(r2)
    r3 = r2 * r
    factor = -_MU_EARTH / r3
    return factor * rx, factor * ry, factor * rz


@cuda_jit(device=True)
def _j2_accel_device(rx: float, ry: float, rz: float) -> tuple[float, float, float]:
    """J2 perturbation acceleration (device function)."""
    r2 = rx * rx + ry * ry + rz * rz
    r = cuda.libdevice.sqrt(r2)
    z2 = rz * rz
    factor = (1.5 * _J2_EARTH * _MU_EARTH * _R_EARTH * _R_EARTH) / (r * r2 * r2)
    ax = factor * rx * (5.0 * z2 / r2 - 1.0)
    ay = factor * ry * (5.0 * z2 / r2 - 1.0)
    az = factor * rz * (5.0 * z2 / r2 - 3.0)
    return ax, ay, az


@cuda_jit(device=True)
def _accel_total_device(rx: float, ry: float, rz: float, use_j2: bool) -> tuple[float, float, float]:
    """Total acceleration: two-body + optional J2."""
    ax, ay, az = _gravity_accel_device(rx, ry, rz)
    if use_j2:
        aj2x, aj2y, aj2z = _j2_accel_device(rx, ry, rz)
        ax += aj2x
        ay += aj2y
        az += aj2z
    return ax, ay, az


@cuda_jit(device=True)
def _rk4_step_device(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    dt: float,
    use_j2: bool,
) -> tuple[float, float, float, float, float, float]:
    """Single RK4 step for orbital dynamics."""
    # k1
    ax1, ay1, az1 = _accel_total_device(rx, ry, rz, use_j2)
    k1r = (vx, vy, vz)
    k1v = (ax1, ay1, az1)

    # k2
    rx2 = rx + 0.5 * dt * k1r[0]
    ry2 = ry + 0.5 * dt * k1r[1]
    rz2 = rz + 0.5 * dt * k1r[2]
    vx2 = vx + 0.5 * dt * k1v[0]
    vy2 = vy + 0.5 * dt * k1v[1]
    vz2 = vz + 0.5 * dt * k1v[2]
    ax2, ay2, az2 = _accel_total_device(rx2, ry2, rz2, use_j2)
    k2r = (vx2, vy2, vz2)
    k2v = (ax2, ay2, az2)

    # k3
    rx3 = rx + 0.5 * dt * k2r[0]
    ry3 = ry + 0.5 * dt * k2r[1]
    rz3 = rz + 0.5 * dt * k2r[2]
    vx3 = vx + 0.5 * dt * k2v[0]
    vy3 = vy + 0.5 * dt * k2v[1]
    vz3 = vz + 0.5 * dt * k2v[2]
    ax3, ay3, az3 = _accel_total_device(rx3, ry3, rz3, use_j2)
    k3r = (vx3, vy3, vz3)
    k3v = (ax3, ay3, az3)

    # k4
    rx4 = rx + dt * k3r[0]
    ry4 = ry + dt * k3r[1]
    rz4 = rz + dt * k3r[2]
    vx4 = vx + dt * k3v[0]
    vy4 = vy + dt * k3v[1]
    vz4 = vz + dt * k3v[2]
    ax4, ay4, az4 = _accel_total_device(rx4, ry4, rz4, use_j2)
    k4r = (vx4, vy4, vz4)
    k4v = (ax4, ay4, az4)

    # Combine
    rx_new = rx + (dt / 6.0) * (k1r[0] + 2.0 * k2r[0] + 2.0 * k3r[0] + k4r[0])
    ry_new = ry + (dt / 6.0) * (k1r[1] + 2.0 * k2r[1] + 2.0 * k3r[1] + k4r[1])
    rz_new = rz + (dt / 6.0) * (k1r[2] + 2.0 * k2r[2] + 2.0 * k3r[2] + k4r[2])
    vx_new = vx + (dt / 6.0) * (k1v[0] + 2.0 * k2v[0] + 2.0 * k3v[0] + k4v[0])
    vy_new = vy + (dt / 6.0) * (k1v[1] + 2.0 * k2v[1] + 2.0 * k3v[1] + k4v[1])
    vz_new = vz + (dt / 6.0) * (k1v[2] + 2.0 * k2v[2] + 2.0 * k3v[2] + k4v[2])

    return rx_new, ry_new, rz_new, vx_new, vy_new, vz_new


@cuda_jit
def _propagate_batch_kernel(
    x0_batch: cuda.device_array,  # (N_seeds, 6)
    t0: float,
    t_meas: cuda.device_array,  # (N_times,)
    dt: float,
    use_j2: bool,
    r_out: cuda.device_array,  # (N_seeds, N_times, 3)
):
    """
    CUDA kernel to propagate a batch of orbits to measurement times.

    Each thread handles one seed, propagating it through all measurement times.
    """
    seed_idx = cuda.grid(1)
    N_seeds = x0_batch.shape[0]
    N_times = t_meas.shape[0]

    if seed_idx >= N_seeds:
        return

    # Load initial state for this seed
    rx = x0_batch[seed_idx, 0]
    ry = x0_batch[seed_idx, 1]
    rz = x0_batch[seed_idx, 2]
    vx = x0_batch[seed_idx, 3]
    vy = x0_batch[seed_idx, 4]
    vz = x0_batch[seed_idx, 5]

    # Current time
    t_curr = t0

    # Propagate through each measurement time
    for time_idx in range(N_times):
        t_target = t_meas[time_idx]

        # Integrate from t_curr to t_target using fixed steps
        while abs(t_target - t_curr) > 1e-6:
            dt_step = dt if abs(t_target - t_curr) >= dt else (t_target - t_curr)
            rx, ry, rz, vx, vy, vz = _rk4_step_device(rx, ry, rz, vx, vy, vz, dt_step, use_j2)
            t_curr += dt_step

        # Store position at this measurement time
        r_out[seed_idx, time_idx, 0] = rx
        r_out[seed_idx, time_idx, 1] = ry
        r_out[seed_idx, time_idx, 2] = rz


def propagate_batch_gpu(
    x0_batch: NDArray[np.float64],  # (N_seeds, 6)
    t0: float,
    t_meas: NDArray[np.float64],  # (N_times,)
    dt: float,
    use_j2: bool = True,
) -> NDArray[np.float64]:
    """
    Propagate a batch of orbits on GPU using RK4 with fixed step size.

    Parameters
    ----------
    x0_batch : (N_seeds, 6) array
        Initial states [r(3), v(3)] for each seed.
    t0 : float
        Initial time.
    t_meas : (N_times,) array
        Measurement times to propagate to.
    dt : float
        Fixed integration step size.
    use_j2 : bool
        Whether to include J2 perturbation.

    Returns
    -------
    r_out : (N_seeds, N_times, 3) array
        Positions at each measurement time for each seed.
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available; install cupy and numba with CUDA support")

    N_seeds = x0_batch.shape[0]
    N_times = t_meas.shape[0]

    # Transfer to GPU
    x0_gpu = cp.asarray(x0_batch, dtype=cp.float64)
    t_meas_gpu = cp.asarray(t_meas, dtype=cp.float64)
    r_out_gpu = cp.zeros((N_seeds, N_times, 3), dtype=cp.float64)

    # Configure kernel launch
    threads_per_block = 256
    blocks_per_grid = (N_seeds + threads_per_block - 1) // threads_per_block

    # Launch kernel
    _propagate_batch_kernel[blocks_per_grid, threads_per_block](
        x0_gpu,
        float(t0),
        t_meas_gpu,
        float(dt),
        bool(use_j2),
        r_out_gpu,
    )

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
    Compute LOS residuals and costs for a batch of propagated orbits.

    Parameters
    ----------
    r_tgt_batch : (N_seeds, N_times, 3) array
        Target positions at each measurement time for each seed.
    r_obs : (N_times, 3) array
        Observer positions at each measurement time.
    u_obs : (N_times, 3) array
        Observed LOS unit vectors.
    rho_obs : (N_times,) array or None
        Observed ranges (optional).
    w_ang : float
        Angular measurement weight (1 / sigma_theta^2).
    w_rho : float or None
        Range measurement weight (1 / sigma_rho^2) or None.

    Returns
    -------
    costs : (N_seeds,) array
        Total cost for each seed.
    u_pred_batch : (N_seeds, N_times, 3) array
        Predicted LOS vectors for each seed/time.
    rho_pred_batch : (N_seeds, N_times) array
        Predicted ranges for each seed/time.
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available; install cupy and numba with CUDA support")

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
    GPU-accelerated stage-1 cost evaluation for multistart optimization.

    This propagates a batch of candidate orbits and computes their costs
    without running full LM optimization. Used to filter seeds before
    expensive CPU-based LM refinement.

    Parameters
    ----------
    x0_batch : (N_seeds, 6) array
        Initial states for candidate seeds.
    t0 : float
        Epoch time.
    t_meas : (N_times,) array
        Measurement times.
    r_obs : (N_times, 3) array
        Observer positions at measurement times.
    u_obs : (N_times, 3) array
        Observed LOS unit vectors.
    rho_obs : (N_times,) array or None
        Observed ranges (optional).
    w_ang : float
        Angular measurement weight.
    w_rho : float or None
        Range measurement weight (if range data available).
    dt : float
        Fixed integration step size for RK4.
    use_j2 : bool
        Whether to include J2 perturbation.

    Returns
    -------
    costs : (N_seeds,) array
        Total cost for each seed.
    u_pred_batch : (N_seeds, N_times, 3) array
        Predicted LOS vectors.
    rho_pred_batch : (N_seeds, N_times) array
        Predicted ranges.
    """
    # Propagate batch
    r_tgt_batch = propagate_batch_gpu(x0_batch, t0, t_meas, dt, use_j2)

    # Compute costs
    costs, u_pred, rho_pred = compute_los_and_cost_gpu(
        r_tgt_batch, r_obs, u_obs, rho_obs, w_ang, w_rho
    )

    return costs, u_pred, rho_pred
