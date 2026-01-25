"""
GPU-accelerated orbit propagation using CuPy RawKernel (avoids Numba compute capability issues).

This is a fallback implementation that uses CuPy's RawKernel instead of Numba CUDA
to avoid compute capability detection problems on Windows with CUDA 12.x.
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

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

from orbit_dynamics import MU_EARTH, R_EARTH, J2_EARTH

# CUDA kernel source code for RK4 propagation
_CUDA_KERNEL_SOURCE = """
#include <cupy/cupy_complex.h>
#include <cupy/math_constants.h>

extern "C" __global__
void propagate_batch(
    const double* x0_batch,  // (N_seeds, 6) - initial states
    const double t0,
    const double* t_meas,    // (N_times,)
    const double dt,
    const bool use_j2,
    double* r_out            // (N_seeds, N_times, 3) - output positions
) {
    const int seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N_seeds = gridDim.x * blockDim.x;
    const int N_times = gridDim.y;
    
    if (seed_idx >= N_seeds) return;
    
    // Constants
    const double MU = 3.986004418e14;
    const double R_EARTH = 6378137.0;
    const double J2 = 1.08262668e-3;
    
    // Load initial state
    double rx = x0_batch[seed_idx * 6 + 0];
    double ry = x0_batch[seed_idx * 6 + 1];
    double rz = x0_batch[seed_idx * 6 + 2];
    double vx = x0_batch[seed_idx * 6 + 3];
    double vy = x0_batch[seed_idx * 6 + 4];
    double vz = x0_batch[seed_idx * 6 + 5];
    
    double t_curr = t0;
    
    // Helper function: gravity acceleration
    auto gravity_accel = [MU](double rx, double ry, double rz, double& ax, double& ay, double& az) {
        double r2 = rx*rx + ry*ry + rz*rz;
        double r = sqrt(r2);
        double r3 = r2 * r;
        double factor = -MU / r3;
        ax = factor * rx;
        ay = factor * ry;
        az = factor * rz;
    };
    
    // Helper function: J2 acceleration
    auto j2_accel = [MU, R_EARTH, J2](double rx, double ry, double rz, double& ax, double& ay, double& az) {
        double r2 = rx*rx + ry*ry + rz*rz;
        double r = sqrt(r2);
        double z2 = rz*rz;
        double factor = (1.5 * J2 * MU * R_EARTH * R_EARTH) / (r * r2 * r2);
        ax = factor * rx * (5.0 * z2 / r2 - 1.0);
        ay = factor * ry * (5.0 * z2 / r2 - 1.0);
        az = factor * rz * (5.0 * z2 / r2 - 3.0);
    };
    
    // Helper function: total acceleration
    auto accel_total = [&](double rx, double ry, double rz, double& ax, double& ay, double& az) {
        gravity_accel(rx, ry, rz, ax, ay, az);
        if (use_j2) {
            double aj2x, aj2y, aj2z;
            j2_accel(rx, ry, rz, aj2x, aj2y, aj2z);
            ax += aj2x;
            ay += aj2y;
            az += aj2z;
        }
    };
    
    // RK4 step helper
    auto rk4_step = [&](double& rx, double& ry, double& rz, double& vx, double& vy, double& vz, double dt_step) {
        double ax1, ay1, az1;
        accel_total(rx, ry, rz, ax1, ay1, az1);
        double k1rx = vx, k1ry = vy, k1rz = vz;
        double k1vx = ax1, k1vy = ay1, k1vz = az1;
        
        double rx2 = rx + 0.5 * dt_step * k1rx;
        double ry2 = ry + 0.5 * dt_step * k1ry;
        double rz2 = rz + 0.5 * dt_step * k1rz;
        double vx2 = vx + 0.5 * dt_step * k1vx;
        double vy2 = vy + 0.5 * dt_step * k1vy;
        double vz2 = vz + 0.5 * dt_step * k1vz;
        double ax2, ay2, az2;
        accel_total(rx2, ry2, rz2, ax2, ay2, az2);
        double k2rx = vx2, k2ry = vy2, k2rz = vz2;
        double k2vx = ax2, k2vy = ay2, k2vz = az2;
        
        double rx3 = rx + 0.5 * dt_step * k2rx;
        double ry3 = ry + 0.5 * dt_step * k2ry;
        double rz3 = rz + 0.5 * dt_step * k2rz;
        double vx3 = vx + 0.5 * dt_step * k2vx;
        double vy3 = vy + 0.5 * dt_step * k2vy;
        double vz3 = vz + 0.5 * dt_step * k2vz;
        double ax3, ay3, az3;
        accel_total(rx3, ry3, rz3, ax3, ay3, az3);
        double k3rx = vx3, k3ry = vy3, k3rz = vz3;
        double k3vx = ax3, k3vy = ay3, k3vz = az3;
        
        double rx4 = rx + dt_step * k3rx;
        double ry4 = ry + dt_step * k3ry;
        double rz4 = rz + dt_step * k3rz;
        double vx4 = vx + dt_step * k3vx;
        double vy4 = vy + dt_step * k3vy;
        double vz4 = vz + dt_step * k3vz;
        double ax4, ay4, az4;
        accel_total(rx4, ry4, rz4, ax4, ay4, az4);
        double k4rx = vx4, k4ry = vy4, k4rz = vz4;
        double k4vx = ax4, k4vy = ay4, k4vz = az4;
        
        rx += (dt_step / 6.0) * (k1rx + 2.0*k2rx + 2.0*k3rx + k4rx);
        ry += (dt_step / 6.0) * (k1ry + 2.0*k2ry + 2.0*k3ry + k4ry);
        rz += (dt_step / 6.0) * (k1rz + 2.0*k2rz + 2.0*k3rz + k4rz);
        vx += (dt_step / 6.0) * (k1vx + 2.0*k2vx + 2.0*k3vx + k4vx);
        vy += (dt_step / 6.0) * (k1vy + 2.0*k2vy + 2.0*k3vy + k4vy);
        vz += (dt_step / 6.0) * (k1vz + 2.0*k2vz + 2.0*k3vz + k4vz);
    };
    
    // Propagate through each measurement time
    for (int time_idx = 0; time_idx < N_times; time_idx++) {
        double t_target = t_meas[time_idx];
        
        // Integrate from t_curr to t_target
        while (fabs(t_target - t_curr) > 1e-6) {
            double dt_step = (fabs(t_target - t_curr) >= dt) ? dt : (t_target - t_curr);
            rk4_step(rx, ry, rz, vx, vy, vz, dt_step);
            t_curr += dt_step;
        }
        
        // Store position
        r_out[seed_idx * N_times * 3 + time_idx * 3 + 0] = rx;
        r_out[seed_idx * N_times * 3 + time_idx * 3 + 1] = ry;
        r_out[seed_idx * N_times * 3 + time_idx * 3 + 2] = rz;
    }
}
"""

# Compile kernel once at module load
_propagate_kernel = None
if GPU_AVAILABLE:
    try:
        _propagate_kernel = cp.RawKernel(_CUDA_KERNEL_SOURCE, 'propagate_batch')
    except Exception as e:
        warnings.warn(f"Failed to compile CuPy RawKernel: {e}. GPU propagation will be unavailable.")


def check_gpu_available() -> bool:
    """Check if GPU is available and configured."""
    if not GPU_AVAILABLE:
        return False
    if _propagate_kernel is None:
        return False
    try:
        _ = cp.array([1.0])
        return True
    except Exception:
        return False


def propagate_batch_gpu(
    x0_batch: NDArray[np.float64],  # (N_seeds, 6)
    t0: float,
    t_meas: NDArray[np.float64],  # (N_times,)
    dt: float,
    use_j2: bool = True,
) -> NDArray[np.float64]:
    """
    Propagate a batch of orbits on GPU using RK4 with fixed step size (CuPy RawKernel version).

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
    if not GPU_AVAILABLE or _propagate_kernel is None:
        raise RuntimeError("GPU not available; install cupy with CUDA support")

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
    _propagate_kernel(
        (blocks_per_grid,),
        (threads_per_block,),
        (
            x0_gpu,
            cp.float64(t0),
            t_meas_gpu,
            cp.float64(dt),
            cp.bool_(use_j2),
            r_out_gpu,
        ),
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
    Compute LOS residuals and costs for a batch of propagated orbits (CuPy version).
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
    GPU-accelerated stage-1 cost evaluation using CuPy RawKernel (avoids Numba compute capability issues).
    """
    # Propagate batch
    r_tgt_batch = propagate_batch_gpu(x0_batch, t0, t_meas, dt, use_j2)

    # Compute costs
    costs, u_pred, rho_pred = compute_los_and_cost_gpu(
        r_tgt_batch, r_obs, u_obs, rho_obs, w_ang, w_rho
    )

    return costs, u_pred, rho_pred
