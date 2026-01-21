import numpy as np

from synthetic_scene import simulate_scene
from measurement_model import generate_measurements
from io_and_plots import (
    save_ephemeris_csv,
    save_measurements_csv,
    plot_orbits_3d,
    plot_los_over_time,
)


def main():
    # Simulation parameters
    t0 = 0.0               # [s]
    t_final = 2.0 * 5400.0  # ~2 orbits at ~90 min each
    dt = 10.0              # [s]

    # Measurement noise
    sigma_theta = np.deg2rad(0.01)  # 0.01 deg angular noise
    sigma_rho = 10.0                # 10 m range noise

    # 1) Propagate observer and target
    scene = simulate_scene(t0=t0, t_final=t_final, dt=dt)

    # 2) Generate measurements (with range)
    meas = generate_measurements(
        scene,
        sigma_theta=sigma_theta,
        sigma_rho=sigma_rho,
        with_range=True,
        seed=42,
    )

    # 3) Save CSVs
    save_ephemeris_csv("observer_ephemeris.csv", scene["t"], scene["r_obs"], scene["v_obs"])
    save_ephemeris_csv("target_ephemeris.csv", scene["t"], scene["r_tgt"], scene["v_tgt"])
    save_measurements_csv("measurements.csv", meas)

    # 4) Plots
    plot_orbits_3d(scene)
    plot_los_over_time(meas)


if __name__ == "__main__":
    main()