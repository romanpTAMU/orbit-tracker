import numpy as np
import matplotlib.pyplot as plt

from measurement_model import generate_measurements
from orbit_dynamics import MU_EARTH
from orbit_estimator import EstimatorConfig, estimate_orbit_from_spaceborne_images
from orbit_propagator import propagate_two_body_j2
from synthetic_scene import simulate_scene


def main():
    """Run LEO test."""
    run_leo_test()


def run_leo_test():
    # --- Scene / measurement setup ---
    t0 = 0.0
    t_final = 2.0 * 5400.0
    dt = 10.0

    sigma_theta = np.deg2rad(0.01)
    sigma_rho = 10.0

    print("[demo] Simulating observer/target scene")
    scene = simulate_scene(t0=t0, t_final=t_final, dt=dt, mode="leo")
    print("[demo] Generating noisy LOS (+range) measurements")
    meas = generate_measurements(scene, sigma_theta=sigma_theta, sigma_rho=sigma_rho, with_range=True, seed=42)

    # --- Estimator configuration ---
    cfg = EstimatorConfig(
        use_j2=True,
        rel_tol=1e-10,
        abs_tol=1e-12,
        sig_theta_rad=sigma_theta,
        sig_rho=sigma_rho,
        # DEV: faster seed search (tune up later on DGX)
        rho_min=1e5,
        rho_max=2e8,
        rho_samples=24,     # was 70
        v_dir_samples=32,   # was 90
        v_mag_samples=6,    # was 10
        max_seeds=800,      # hard cap on seeds
        parallel_workers=8,  # Use multiple CPU cores for LM parallelization
        topk_stage2=20,     # refine only best 20
        # output time grid
        output_times=scene["t"],
        # STM partials: finite-diff full acceleration partials (includes J2 effects)
        stm_use_fd_for_accel_partials=True,
        fd_eps_r=1.0,
        # GPU acceleration
        use_gpu_stage1=True,  # Enable GPU for stage-1 filtering
        gpu_dt=10.0,  # Fixed step for GPU RK4
        gpu_topk_filter=150,  # Keep top 150 from GPU before CPU LM
    )

    # Use only a few observations near closest approach
    select_n_obs = 9
    print(f"[demo] Running estimator with {select_n_obs} near-closest-approach observations")
    result = estimate_orbit_from_spaceborne_images(meas, cfg, select_n_obs=select_n_obs)

    # --- Compare against truth at estimator epoch ---
    # Truth target state at t0_est by propagating from scene's initial target
    t0_est = result["t0"]
    x0_tgt_true = np.hstack([scene["r_tgt"][0], scene["v_tgt"][0]])
    x_true_t0, _ = _prop_to_epoch(x0_tgt_true, scene["t"][0], t0_est)

    x_hat = result["x0_hat"]
    dr0 = x_hat[0:3] - x_true_t0[0:3]
    dv0 = x_hat[3:6] - x_true_t0[3:6]

    print("=== Spaceborne LOS Orbit Estimator Demo ===")
    print(f"Used observations: {result['used_obs_count']}")
    print(f"t0_est [s]: {t0_est:.3f}")
    print(f"Best cost: {result['best_cost']:.6e}")
    print(f"Position error at t0_est [m]: {np.linalg.norm(dr0):.3f}")
    print(f"Velocity error at t0_est [m/s]: {np.linalg.norm(dv0):.6f}")
    print("Estimated elements @t0_est:")
    for k, v in result["elements"].items():
        print(f"  {k}: {v}")
    print("Diagnostics:")
    for k, v in result["diagnostics"].items():
        print(f"  {k}: {v}")

    # --- Quick trajectory consistency check over full time grid ---
    # Use the estimator's propagated track (already computed at output_times = scene["t"])
    print("[demo] Comparing estimated track to truth")
    t_grid = scene["t"]
    track = result["track"]  # list of Vec6 states at output_times
    x_est = np.array([x for x in track])  # shape (N, 6)
    r_est = x_est[:, 0:3]
    r_true = scene["r_tgt"]
    err = np.linalg.norm(r_est - r_true, axis=1)
    print(f"RMS position error over grid [m]: {np.sqrt(np.mean(err**2)):.3f}")
    print(f"Max position error over grid [m]: {np.max(err):.3f}")

    _plot_tracks(scene, t0_est, x_est)
    _plot_position_error(scene["t"], err)


def _prop_to_epoch(x0: np.ndarray, t0: float, t1: float):
    # Reuse existing propagator for convenience (dt only used for t_eval grid in that helper).
    # Here we just want state at t1, so set dt = |t1-t0| and take the last.
    dt = max(1.0, abs(t1 - t0))
    t, r, v = propagate_two_body_j2(x0, t0, t1, dt)
    x = np.hstack([r[-1], v[-1]])
    return x, t[-1]


def _propagate_on_grid(x0: np.ndarray, t0: float, t_grid: np.ndarray) -> np.ndarray:
    # Integrate forward/backward to cover grid; simplest: integrate from min to max, then sample.
    t_start = float(np.min(t_grid))
    t_end = float(np.max(t_grid))
    dt = float(np.median(np.diff(t_grid))) if t_grid.size > 1 else 1.0
    t, r, v = propagate_two_body_j2(x0, t0, t_end, dt if t_end >= t0 else -dt)
    # If t0 != t_start, we accept mismatch; this is a demo utility.
    x = np.hstack([r, v])
    # Interpolate onto requested grid.
    x_interp = np.empty((t_grid.size, 6), dtype=np.float64)
    for j in range(6):
        x_interp[:, j] = np.interp(t_grid, t, x[:, j])
    return x_interp


def _plot_tracks(scene: dict, t0_est: float, x_est_grid: np.ndarray) -> None:
    r_obs = scene["r_obs"]
    r_true = scene["r_tgt"]
    r_est = x_est_grid[:, 0:3]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(r_obs[:, 0], r_obs[:, 1], r_obs[:, 2], alpha=0.6, label="Observer")
    ax.plot(r_true[:, 0], r_true[:, 1], r_true[:, 2], alpha=0.8, label="Target (truth)")
    ax.plot(r_est[:, 0], r_est[:, 1], r_est[:, 2], alpha=0.8, label="Target (estimated)")
    ax.set_title(f"Truth vs Estimated Target Track (t0_est={t0_est:.1f}s)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    plt.tight_layout()
    plt.show()


def _plot_position_error(t: np.ndarray, err_m: np.ndarray) -> None:
    plt.figure(figsize=(8, 3))
    plt.plot(t, err_m)
    plt.grid(True)
    plt.xlabel("t [s]")
    plt.ylabel("||r_est - r_true|| [m]")
    plt.title("Position Error vs Time")
    plt.tight_layout()
    plt.show()


def run_meo_molniya_test():
    """Run MEO observer / Molniya target test."""
    # --- Scene / measurement setup ---
    t0 = 0.0
    # Molniya period ~12 hours; simulate 1.5 periods
    T_mol = 2.0 * np.pi * np.sqrt((26600e3) ** 3 / MU_EARTH)
    t_final = 1.5 * T_mol
    dt = 60.0  # 1 minute steps for longer arc

    sigma_theta = np.deg2rad(0.01)
    sigma_rho = 100.0  # Larger range noise for longer distances

    # MEO observer: roughly GPS-like (~20,200 km altitude)
    obs_elts = {
        "a": 6378137.0 + 20200e3,  # ~20,200 km altitude
        "e": 0.01,
        "inc": np.deg2rad(55.0),
        "raan": np.deg2rad(0.0),
        "argp": np.deg2rad(0.0),
        "ta": np.deg2rad(0.0),
    }

    # Molniya target: a ~ 26,600 km, e ~ 0.74, i ~ 63.4 deg, argp ~ 270 deg
    tgt_elts = {
        "a": 26600e3,
        "e": 0.74,
        "inc": np.deg2rad(63.4),
        "raan": np.deg2rad(90.0),  # arbitrary RAAN for separation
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
    print("[demo] Generating noisy LOS (+range) measurements")
    meas = generate_measurements(scene, sigma_theta=sigma_theta, sigma_rho=sigma_rho, with_range=True, seed=42)

    # --- Estimator configuration ---
    cfg = EstimatorConfig(
        use_j2=True,
        rel_tol=1e-10,
        abs_tol=1e-12,
        sig_theta_rad=sigma_theta,
        sig_rho=sigma_rho,
        # MEO/Molniya: wider rho search (ranges are much larger)
        rho_min=1e6,  # 1000 km minimum
        rho_max=1e9,  # 1 million km maximum
        rho_samples=30,
        v_dir_samples=40,
        v_mag_samples=8,
        max_seeds=1000,  # Reduced from 1200 for speed
        parallel_workers=8,  # Use multiple CPU cores for LM parallelization
        topk_stage2=25,  # Reduced from 30
        # LM: fewer iterations for stage-1 to speed up (stage-2 still thorough)
        lm_max_iters_stage1=15,  # Reduced from 20
        lm_max_iters_stage2=60,  # Keep stage-2 thorough
        # output time grid
        output_times=scene["t"],
        # STM partials: finite-diff full acceleration partials (includes J2 effects)
        stm_use_fd_for_accel_partials=True,
        fd_eps_r=10.0,  # Larger FD step for larger distances
        # GPU acceleration
        use_gpu_stage1=True,  # Enable GPU for stage-1 filtering
        gpu_dt=60.0,  # 1-minute step for longer Molniya arc
        gpu_topk_filter=150,  # More aggressive filtering: keep only top 150 from GPU before CPU LM
    )

    # Use fewer observations for speed (still enough geometry for Molniya)
    select_n_obs = 11  # Reduced from 15
    print(f"[demo] Running estimator with {select_n_obs} near-closest-approach observations")
    result = estimate_orbit_from_spaceborne_images(meas, cfg, select_n_obs=select_n_obs)

    # --- Compare against truth at estimator epoch ---
    t0_est = result["t0"]
    x0_tgt_true = np.hstack([scene["r_tgt"][0], scene["v_tgt"][0]])
    x_true_t0, _ = _prop_to_epoch(x0_tgt_true, scene["t"][0], t0_est)

    x_hat = result["x0_hat"]
    dr0 = x_hat[0:3] - x_true_t0[0:3]
    dv0 = x_hat[3:6] - x_true_t0[3:6]

    print("=== MEO/Molniya Orbit Estimator Demo ===")
    print(f"Used observations: {result['used_obs_count']}")
    print(f"t0_est [s]: {t0_est:.3f}")
    print(f"Best cost: {result['best_cost']:.6e}")
    print(f"Position error at t0_est [m]: {np.linalg.norm(dr0):.3f}")
    print(f"Velocity error at t0_est [m/s]: {np.linalg.norm(dv0):.6f}")
    print("Estimated elements @t0_est:")
    for k, v in result["elements"].items():
        print(f"  {k}: {v}")
    print("Diagnostics:")
    for k, v in result["diagnostics"].items():
        print(f"  {k}: {v}")

    # --- Quick trajectory consistency check over full time grid ---
    print("[demo] Comparing estimated track to truth")
    t_grid = scene["t"]
    track = result["track"]
    x_est = np.array([x for x in track])
    r_est = x_est[:, 0:3]
    r_true = scene["r_tgt"]
    err = np.linalg.norm(r_est - r_true, axis=1)
    print(f"RMS position error over grid [m]: {np.sqrt(np.mean(err**2)):.3f}")
    print(f"Max position error over grid [m]: {np.max(err):.3f}")

    _plot_tracks(scene, t0_est, x_est)
    _plot_position_error(scene["t"], err)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "meo":
        run_meo_molniya_test()
    else:
        main()

