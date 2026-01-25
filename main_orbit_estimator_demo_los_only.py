"""
Demo script for LOS-only orbit estimation (angles-only orbit determination).

This demonstrates orbit estimation using only line-of-sight (LOS) measurements
without range information. This is a classic angles-only problem that requires
multiple observations with good geometry.
"""

import numpy as np
import matplotlib.pyplot as plt

from orbit_dynamics import MU_EARTH
from synthetic_scene import simulate_scene
from measurement_model import generate_measurements
from orbit_estimator import EstimatorConfig, estimate_orbit_from_spaceborne_images
from io_and_plots import plot_orbits_3d


def run_leo_los_only_test():
    """Run LEO observer / LEO target test with LOS-only measurements."""
    # --- Scene / measurement setup ---
    t0 = 0.0
    t_final = 3600.0  # 1 hour
    dt = 10.0  # 10 second steps

    sigma_theta = np.deg2rad(0.01)  # 0.01 deg angular noise
    # No range measurements
    sigma_rho = None

    print("[demo] Simulating LEO observer / LEO target scene")
    scene = simulate_scene(t0=t0, t_final=t_final, dt=dt, mode="leo")
    print("[demo] Generating noisy LOS-only measurements (no range)")
    meas = generate_measurements(
        scene, sigma_theta=sigma_theta, sigma_rho=sigma_rho, with_range=False, seed=42
    )

    # --- Estimator configuration ---
    # For LOS-only, we need a wider rho search since we don't have range hints
    cfg = EstimatorConfig(
        use_j2=True,
        rel_tol=1e-10,
        abs_tol=1e-12,
        sig_theta_rad=sigma_theta,
        sig_rho=None,  # No range measurements
        # Wider rho search for LOS-only (no range hints)
        rho_min=1e5,  # 100 km minimum
        rho_max=2e8,  # 200,000 km maximum (covers LEO to GEO)
        rho_samples=40,  # More samples to cover wider range
        v_dir_samples=40,
        v_mag_samples=8,
        max_seeds=1200,  # More seeds for LOS-only
        parallel_workers=8,
        topk_stage2=30,
        lm_max_iters_stage1=20,
        lm_max_iters_stage2=60,
        output_times=scene["t"],
        stm_use_fd_for_accel_partials=True,
        fd_eps_r=1.0,
        # GPU acceleration
        use_gpu_stage1=True,
        gpu_dt=10.0,
        gpu_topk_filter=200,
    )

    # Use more observations for LOS-only (need good geometry)
    select_n_obs = 15  # More observations help with LOS-only
    print(f"[demo] Running LOS-only estimator with {select_n_obs} observations")
    print("[demo] Note: LOS-only estimation requires good observation geometry")
    
    result = estimate_orbit_from_spaceborne_images(
        meas, cfg, select_n_obs=select_n_obs, selection_mode="uniform"
    )

    # --- Results ---
    print("\n" + "=" * 60)
    print("LOS-ONLY ESTIMATION RESULTS")
    print("=" * 60)
    print(f"Best cost: {result['cost']:.6e}")
    if "diag" in result:
        print(f"Angular RMS: {np.rad2deg(result['diag']['rms_weighted_ang']):.4f} deg")
    
    # Compare with truth
    x_true = np.concatenate([scene["r_tgt"][0], scene["v_tgt"][0]])
    x_est = result["x"]
    dr = x_est[:3] - x_true[:3]
    dv = x_est[3:] - x_true[3:]
    print(f"\nPosition error: {np.linalg.norm(dr)/1000:.2f} km")
    print(f"Velocity error: {np.linalg.norm(dv):.4f} m/s")
    
    # --- Visualization ---
    print("\n[demo] Generating plots...")
    
    # 3D orbit plot
    fig1 = plt.figure(figsize=(12, 8))
    ax1 = fig1.add_subplot(111, projection="3d")
    plot_orbits_3d(
        scene["t"],
        scene["r_obs"],
        scene["r_tgt"],
        ax=ax1,
        title="LOS-Only Orbit Estimation: True vs Estimated",
    )
    # Plot estimated orbit
    from orbit_propagator import propagate_orbit
    r_est = propagate_orbit(
        x_est, t0, scene["t"], use_j2=True, rel_tol=1e-10, abs_tol=1e-12
    )
    ax1.plot(r_est[:, 0] / 1000, r_est[:, 1] / 1000, r_est[:, 2] / 1000, "g--", label="Estimated", linewidth=2)
    ax1.legend()
    plt.tight_layout()
    plt.savefig("los_only_orbits_3d.png", dpi=150)
    print("[demo] Saved: los_only_orbits_3d.png")
    
    # Residuals plot (if available)
    if "E" in result:
        E = result["E"]
        fig2, axes = plt.subplots(2, 1, figsize=(10, 6))
        t_obs = meas["t"][:select_n_obs]
        
        # Angular residuals
        ang_residuals = np.linalg.norm(E[:, :3], axis=1)
        axes[0].plot(t_obs / 3600, np.rad2deg(ang_residuals), 'o-')
        axes[0].set_xlabel('Time [hours]')
        axes[0].set_ylabel('Angular residual [deg]')
        axes[0].set_title('LOS-Only: Angular Residuals')
        axes[0].grid(True)
        
        # No range residuals for LOS-only
        axes[1].text(0.5, 0.5, 'No range measurements (LOS-only)', 
                     ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_xlabel('Time [hours]')
        axes[1].set_ylabel('Range residual [m]')
        axes[1].set_title('Range Residuals (N/A)')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig("los_only_residuals.png", dpi=150)
        print("[demo] Saved: los_only_residuals.png")
    
    plt.show()


def run_meo_molniya_los_only_test():
    """Run MEO observer / Molniya target test with LOS-only measurements."""
    # --- Scene / measurement setup ---
    t0 = 0.0
    T_mol = 2.0 * np.pi * np.sqrt((26600e3) ** 3 / MU_EARTH)
    t_final = 1.5 * T_mol
    dt = 60.0  # 1 minute steps

    sigma_theta = np.deg2rad(0.01)
    # No range measurements
    sigma_rho = None

    # MEO observer: roughly GPS-like (~20,200 km altitude)
    obs_elts = {
        "a": 6378137.0 + 20200e3,
        "e": 0.01,
        "inc": np.deg2rad(55.0),
        "raan": np.deg2rad(0.0),
        "argp": np.deg2rad(0.0),
        "ta": np.deg2rad(0.0),
    }

    # Molniya target
    tgt_elts = {
        "a": 26600e3,
        "e": 0.74,
        "inc": np.deg2rad(63.4),
        "raan": np.deg2rad(90.0),
        "argp": np.deg2rad(270.0),
        "ta": np.deg2rad(0.0),
    }

    print("[demo] Simulating MEO observer / Molniya target scene")
    print(f"[demo] Molniya period ~{T_mol/3600:.2f} hours, simulating {t_final/3600:.2f} hours")
    scene = simulate_scene(
        t0=t0,
        t_final=t_final,
        dt=dt,
        mode="kepler",
        obs_elts=obs_elts,
        tgt_elts=tgt_elts,
    )
    print("[demo] Generating noisy LOS-only measurements (no range)")
    meas = generate_measurements(
        scene, sigma_theta=sigma_theta, sigma_rho=sigma_rho, with_range=False, seed=42
    )

    # --- Estimator configuration ---
    # Much wider rho search for MEO/Molniya LOS-only
    cfg = EstimatorConfig(
        use_j2=True,
        rel_tol=1e-10,
        abs_tol=1e-12,
        sig_theta_rad=sigma_theta,
        sig_rho=None,  # No range measurements
        # Very wide rho search for LOS-only MEO/Molniya
        rho_min=1e6,  # 1000 km minimum
        rho_max=2e9,  # 2 million km maximum
        rho_samples=50,  # More samples for wider range
        v_dir_samples=50,
        v_mag_samples=10,
        max_seeds=2000,  # More seeds for harder LOS-only problem
        parallel_workers=8,
        topk_stage2=30,
        lm_max_iters_stage1=20,
        lm_max_iters_stage2=60,
        output_times=scene["t"],
        stm_use_fd_for_accel_partials=True,
        fd_eps_r=10.0,
        # GPU acceleration
        use_gpu_stage1=True,
        gpu_dt=60.0,
        gpu_topk_filter=200,
    )

    # Use more observations for LOS-only with longer arc
    select_n_obs = 20
    print(f"[demo] Running LOS-only estimator with {select_n_obs} observations")
    print("[demo] Note: LOS-only estimation is more challenging for longer arcs")
    
    result = estimate_orbit_from_spaceborne_images(
        meas, cfg, select_n_obs=select_n_obs, selection_mode="uniform"
    )

    # --- Results ---
    print("\n" + "=" * 60)
    print("LOS-ONLY ESTIMATION RESULTS (MEO/Molniya)")
    print("=" * 60)
    print(f"Best cost: {result['cost']:.6e}")
    if "diag" in result:
        print(f"Angular RMS: {np.rad2deg(result['diag']['rms_weighted_ang']):.4f} deg")
    
    # Compare with truth
    x_true = np.concatenate([scene["r_tgt"][0], scene["v_tgt"][0]])
    x_est = result["x"]
    dr = x_est[:3] - x_true[:3]
    dv = x_est[3:] - x_true[3:]
    print(f"\nPosition error: {np.linalg.norm(dr)/1000:.2f} km")
    print(f"Velocity error: {np.linalg.norm(dv):.4f} m/s")
    
    print("\n[demo] LOS-only estimation complete!")


def main():
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "meo":
        run_meo_molniya_los_only_test()
    else:
        run_leo_los_only_test()


if __name__ == "__main__":
    main()
