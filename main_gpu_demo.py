"""
Demo script comparing CPU vs GPU orbit estimation with CSV export.

This script runs the same estimation problem on both CPU and GPU (if available)
and saves comprehensive CSV outputs including orbit parameters, camera ephemeris,
LOS/range measurements, and estimation results.
"""

import time
from pathlib import Path

import numpy as np

from csv_export import (
    save_camera_ephemeris_csv,
    save_estimation_results_csv,
    save_los_and_range_csv,
    save_orbit_params_csv,
    save_track_csv,
)
from measurement_model import generate_measurements
from orbit_dynamics import MU_EARTH
from orbit_estimator import EstimatorConfig, estimate_orbit_from_spaceborne_images
from synthetic_scene import simulate_scene


def run_comparison_demo():
    """Run CPU vs GPU comparison demo."""
    # --- Scene setup ---
    t0 = 0.0
    t_final = 2.0 * 5400.0  # ~2 orbits
    dt = 10.0

    sigma_theta = np.deg2rad(0.01)
    sigma_rho = 10.0

    print("=" * 70)
    print("GPU vs CPU Orbit Estimation Comparison Demo")
    print("=" * 70)

    print("\n[1] Simulating observer/target scene...")
    scene = simulate_scene(t0=t0, t_final=t_final, dt=dt, mode="leo")
    print(f"    Generated {len(scene['t'])} time points")

    print("\n[2] Generating noisy LOS (+range) measurements...")
    meas = generate_measurements(scene, sigma_theta=sigma_theta, sigma_rho=sigma_rho, with_range=True, seed=42)
    print(f"    Generated {len(meas['t'])} measurements")

    # Create output directory
    output_dir = Path("gpu_demo_outputs")
    output_dir.mkdir(exist_ok=True)

    # Save scene data
    print("\n[3] Saving scene data to CSV...")
    save_camera_ephemeris_csv(
        output_dir / "camera_ephemeris.csv",
        scene["t"],
        scene["r_obs"],
        scene["v_obs"],
    )
    save_los_and_range_csv(
        output_dir / "measurements.csv",
        meas["t"],
        meas["u_obs"],
        meas["rho_obs"],
    )
    print(f"    Saved to {output_dir}/")

    # --- CPU estimation ---
    print("\n[4] Running CPU-only estimation...")
    cfg_cpu = EstimatorConfig(
        use_j2=True,
        rel_tol=1e-10,
        abs_tol=1e-12,
        sig_theta_rad=sigma_theta,
        sig_rho=sigma_rho,
        rho_min=1e5,
        rho_max=2e8,
        rho_samples=24,
        v_dir_samples=32,
        v_mag_samples=6,
        max_seeds=800,
        parallel_workers=1,
        topk_stage2=20,
        output_times=scene["t"],
        use_gpu_stage1=False,  # CPU only
    )

    select_n_obs = 9
    t_start_cpu = time.time()
    result_cpu = estimate_orbit_from_spaceborne_images(meas, cfg_cpu, select_n_obs=select_n_obs)
    t_cpu = time.time() - t_start_cpu
    print(f"    CPU time: {t_cpu:.2f} s")

    # Save CPU results
    print("\n[5] Saving CPU estimation results...")
    save_estimation_results_csv(output_dir / "cpu_results.csv", result_cpu, scene)
    save_track_csv(
        output_dir / "cpu_track.csv",
        result_cpu["track"],
        scene["t"],
        result_cpu["covariances"],
    )
    print(f"    Saved to {output_dir}/")

    # --- GPU estimation (if available) ---
    try:
        from gpu_orbit import check_gpu_available

        if check_gpu_available():
            print("\n[6] Running GPU-accelerated estimation...")
            cfg_gpu = EstimatorConfig(
                use_j2=True,
                rel_tol=1e-10,
                abs_tol=1e-12,
                sig_theta_rad=sigma_theta,
                sig_rho=sigma_rho,
                rho_min=1e5,
                rho_max=2e8,
                rho_samples=24,
                v_dir_samples=32,
                v_mag_samples=6,
                max_seeds=800,
                parallel_workers=1,
                topk_stage2=20,
                output_times=scene["t"],
                use_gpu_stage1=True,  # Enable GPU
                gpu_dt=10.0,
                gpu_topk_filter=200,
            )

            t_start_gpu = time.time()
            result_gpu = estimate_orbit_from_spaceborne_images(meas, cfg_gpu, select_n_obs=select_n_obs)
            t_gpu = time.time() - t_start_gpu
            print(f"    GPU time: {t_gpu:.2f} s")
            print(f"    Speedup: {t_cpu / t_gpu:.2f}x")

            # Save GPU results
            print("\n[7] Saving GPU estimation results...")
            save_estimation_results_csv(output_dir / "gpu_results.csv", result_gpu, scene)
            save_track_csv(
                output_dir / "gpu_track.csv",
                result_gpu["track"],
                scene["t"],
                result_gpu["covariances"],
            )
            print(f"    Saved to {output_dir}/")

            # Compare results
            print("\n[8] Comparing CPU vs GPU results...")
            x_cpu = result_cpu["x0_hat"]
            x_gpu = result_gpu["x0_hat"]
            dx = x_cpu - x_gpu
            print(f"    Position difference: {np.linalg.norm(dx[0:3]):.6f} m")
            print(f"    Velocity difference: {np.linalg.norm(dx[3:6]):.6f} m/s")
            print(f"    Cost difference: {abs(result_cpu['best_cost'] - result_gpu['best_cost']):.6e}")

            # Save comparison
            with open(output_dir / "comparison.txt", "w") as f:
                f.write("CPU vs GPU Comparison\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"CPU time: {t_cpu:.2f} s\n")
                f.write(f"GPU time: {t_gpu:.2f} s\n")
                f.write(f"Speedup: {t_cpu / t_gpu:.2f}x\n\n")
                f.write(f"Position difference: {np.linalg.norm(dx[0:3]):.6f} m\n")
                f.write(f"Velocity difference: {np.linalg.norm(dx[3:6]):.6f} m/s\n")
                f.write(f"Cost difference: {abs(result_cpu['best_cost'] - result_gpu['best_cost']):.6e}\n")

        else:
            print("\n[6] GPU not available; skipping GPU estimation")
    except ImportError:
        print("\n[6] GPU modules not installed; skipping GPU estimation")
        print("    Install cupy and numba with CUDA support to enable GPU acceleration")

    print("\n" + "=" * 70)
    print("Demo complete! Check outputs in:", output_dir)
    print("=" * 70)


if __name__ == "__main__":
    run_comparison_demo()
