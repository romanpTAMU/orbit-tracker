from __future__ import annotations

import numpy as np
import csv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)
from matplotlib import animation

from orbit_dynamics import R_EARTH


def _draw_earth_sphere(ax, radius=R_EARTH, color="0.7", alpha=0.3) -> None:
    """Draw a simple Earth sphere centered at origin."""
    u = np.linspace(0.0, 2.0 * np.pi, 60)
    v = np.linspace(0.0, np.pi, 30)

    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(
        x,
        y,
        z,
        rstride=1,
        cstride=1,
        color=color,
        alpha=alpha,
        linewidth=0.0,
        shade=True,
    )


def save_ephemeris_csv(filename: str, t: np.ndarray, r: np.ndarray, v: np.ndarray) -> None:
    """
    Save ephemeris to CSV with columns:
    t, rx, ry, rz, vx, vy, vz
    """
    data = np.hstack((t[:, None], r, v))
    header = "t,rx,ry,rz,vx,vy,vz"
    np.savetxt(filename, data, delimiter=",", header=header, comments="")


def save_measurements_csv(filename: str, measurements: dict) -> None:
    """
    Save measurements to CSV with columns:
    t, r_obs_x, r_obs_y, r_obs_z, v_obs_x, v_obs_y, v_obs_z,
    u_x, u_y, u_z, rho (if available)
    """
    t = measurements["t"]
    r_obs = measurements["r_obs"]
    v_obs = measurements["v_obs"]
    u_obs = measurements["u_obs"]
    rho_obs = measurements["rho_obs"]

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        if rho_obs is not None:
            writer.writerow([
                "t",
                "r_obs_x", "r_obs_y", "r_obs_z",
                "v_obs_x", "v_obs_y", "v_obs_z",
                "u_x", "u_y", "u_z",
                "rho",
            ])
            for i in range(len(t)):
                writer.writerow([
                    float(t[i]),
                    float(r_obs[i, 0]), float(r_obs[i, 1]), float(r_obs[i, 2]),
                    float(v_obs[i, 0]), float(v_obs[i, 1]), float(v_obs[i, 2]),
                    float(u_obs[i, 0]), float(u_obs[i, 1]), float(u_obs[i, 2]),
                    float(rho_obs[i]),
                ])
        else:
            writer.writerow([
                "t",
                "r_obs_x", "r_obs_y", "r_obs_z",
                "v_obs_x", "v_obs_y", "v_obs_z",
                "u_x", "u_y", "u_z",
            ])
            for i in range(len(t)):
                writer.writerow([
                    float(t[i]),
                    float(r_obs[i, 0]), float(r_obs[i, 1]), float(r_obs[i, 2]),
                    float(v_obs[i, 0]), float(v_obs[i, 1]), float(v_obs[i, 2]),
                    float(u_obs[i, 0]), float(u_obs[i, 1]), float(u_obs[i, 2]),
                ])


def plot_orbits_3d(scene: dict) -> None:
    """
    Simple 3D plot of observer and target orbits.
    """
    r_obs = scene["r_obs"]
    r_tgt = scene["r_tgt"]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    _draw_earth_sphere(ax)

    ax.plot(r_obs[:, 0], r_obs[:, 1], r_obs[:, 2], label="Observer")
    ax.plot(r_tgt[:, 0], r_tgt[:, 1], r_tgt[:, 2], label="Target")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.legend()
    ax.set_title("Observer and Target Orbits (ECI)")

    # Equal aspect ratio
    max_range = max(
        r_obs[:, 0].ptp(), r_obs[:, 1].ptp(), r_obs[:, 2].ptp(),
        r_tgt[:, 0].ptp(), r_tgt[:, 1].ptp(), r_tgt[:, 2].ptp(),
    ) / 2.0
    mid_x = (r_obs[:, 0].min() + r_obs[:, 0].max()) * 0.5
    mid_y = (r_obs[:, 1].min() + r_obs[:, 1].max()) * 0.5
    mid_z = (r_obs[:, 2].min() + r_obs[:, 2].max()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()
    plt.show()


def plot_los_over_time(measurements: dict) -> None:
    """
    Plot LOS components and range vs time.
    """
    t = measurements["t"]
    u = measurements["u_obs"]
    rho = measurements["rho_obs"]

    fig, axs = plt.subplots(4 if rho is not None else 3, 1, sharex=True, figsize=(8, 8))

    axs[0].plot(t, u[:, 0], label="u_x")
    axs[0].set_ylabel("u_x")
    axs[1].plot(t, u[:, 1], label="u_y")
    axs[1].set_ylabel("u_y")
    axs[2].plot(t, u[:, 2], label="u_z")
    axs[2].set_ylabel("u_z")

    if rho is not None:
        axs[3].plot(t, rho, label="rho")
        axs[3].set_ylabel("rho [m]")

    axs[-1].set_xlabel("t [s]")
    for ax in axs:
        ax.grid(True)

    fig.suptitle("LOS Components and Range vs Time")
    plt.tight_layout()
    plt.show()


def animate_orbits_with_measurements(
    scene: dict,
    measurements: dict,
    step: int = 1,
    interval_ms: int = 50,
    save_path: str | None = None,
) -> animation.FuncAnimation:
    """
    Create a 3D animation of observer and target orbits, drawing a line-of-sight
    segment between them at each measurement time.

    Parameters
    ----------
    scene : dict
        Dictionary with keys \"r_obs\" and \"r_tgt\" (each (N,3)) and \"t\" (N,).
    measurements : dict
        Dictionary with at least key \"t\"; assumed to be aligned with scene[\"t\"].
    step : int
        Use every `step`-th sample to speed up the animation (default: 1 => all).
    interval_ms : int
        Delay between frames in milliseconds.
    save_path : str or None
        If provided, save the animation to this path (e.g. \"orbits.mp4\").

    Returns
    -------
    anim : matplotlib.animation.FuncAnimation
        The created animation object.
    """
    r_obs = scene["r_obs"]
    r_tgt = scene["r_tgt"]
    t = scene["t"]

    # Subsample for speed if requested
    idx = np.arange(0, len(t), step)
    r_obs_s = r_obs[idx]
    r_tgt_s = r_tgt[idx]
    t_s = t[idx]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    _draw_earth_sphere(ax)

    # Pre-plot static full orbits in light colors for context
    ax.plot(r_obs[:, 0], r_obs[:, 1], r_obs[:, 2], color="C0", alpha=0.2)
    ax.plot(r_tgt[:, 0], r_tgt[:, 1], r_tgt[:, 2], color="C1", alpha=0.2)

    # Dynamic lines and markers
    obs_track_line, = ax.plot([], [], [], color="C0", lw=2, label="Observer")
    tgt_track_line, = ax.plot([], [], [], color="C1", lw=2, label="Target")
    obs_point = ax.scatter([], [], [], color="C0", s=20)
    tgt_point = ax.scatter([], [], [], color="C1", s=20)
    los_line, = ax.plot([], [], [], color="k", lw=1, linestyle="--", label="LOS")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Observer / Target Orbits with LOS")
    ax.legend(loc="upper right")

    # Set equal aspect ratio based on full trajectories
    all_r = np.vstack((r_obs, r_tgt))
    max_range = 0.5 * np.max(all_r.ptp(axis=0))
    center = all_r.mean(axis=0)
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)

    def init():
        obs_track_line.set_data([], [])
        obs_track_line.set_3d_properties([])
        tgt_track_line.set_data([], [])
        tgt_track_line.set_3d_properties([])
        los_line.set_data([], [])
        los_line.set_3d_properties([])
        return obs_track_line, tgt_track_line, los_line, obs_point, tgt_point

    def update(frame_idx: int):
        i = idx[frame_idx]
        # Tracks up to current frame
        obs_track_line.set_data(r_obs_s[: frame_idx + 1, 0], r_obs_s[: frame_idx + 1, 1])
        obs_track_line.set_3d_properties(r_obs_s[: frame_idx + 1, 2])

        tgt_track_line.set_data(r_tgt_s[: frame_idx + 1, 0], r_tgt_s[: frame_idx + 1, 1])
        tgt_track_line.set_3d_properties(r_tgt_s[: frame_idx + 1, 2])

        # Current points (1D arrays expected by _offsets3d)
        obs_point._offsets3d = (
            np.array([r_obs_s[frame_idx, 0]]),
            np.array([r_obs_s[frame_idx, 1]]),
            np.array([r_obs_s[frame_idx, 2]]),
        )
        tgt_point._offsets3d = (
            np.array([r_tgt_s[frame_idx, 0]]),
            np.array([r_tgt_s[frame_idx, 1]]),
            np.array([r_tgt_s[frame_idx, 2]]),
        )

        # LOS line between current observer and target positions
        los_x = [r_obs_s[frame_idx, 0], r_tgt_s[frame_idx, 0]]
        los_y = [r_obs_s[frame_idx, 1], r_tgt_s[frame_idx, 1]]
        los_z = [r_obs_s[frame_idx, 2], r_tgt_s[frame_idx, 2]]
        los_line.set_data(los_x, los_y)
        los_line.set_3d_properties(los_z)

        ax.set_title(f"Observer / Target Orbits with LOS (t = {t_s[frame_idx]:.1f} s)")

        return obs_track_line, tgt_track_line, los_line, obs_point, tgt_point

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(idx),
        interval=interval_ms,
        blit=False,
    )

    if save_path is not None:
        # Writer configuration depends on system; this tries ffmpeg if available.
        try:
            anim.save(save_path, writer="ffmpeg")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not save animation to {save_path}: {exc}")

    return anim