from __future__ import annotations

import numpy as np


def compute_los_and_range(r_obs: np.ndarray, r_tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute line-of-sight unit vectors and ranges from observer to target.
    r_obs, r_tgt: (N,3) arrays in ECI [m]
    returns: u (N,3) unit vectors, rho (N,) ranges [m]
    """
    dr = r_tgt - r_obs
    rho = np.linalg.norm(dr, axis=1)
    u = dr / rho[:, None]
    return u, rho


def _add_angular_noise(u: np.ndarray, sigma_theta: float, rng: np.random.Generator) -> np.ndarray:
    """
    Add small-angle Gaussian noise to unit vectors u.
    sigma_theta: std-dev of angular error in radians.
    """
    u_noisy = np.empty_like(u)

    for i, ui in enumerate(u):
        # Build a local orthonormal basis (e1, e2, ui)
        if abs(ui[2]) < 0.9:
            ref = np.array([0.0, 0.0, 1.0])
        else:
            ref = np.array([1.0, 0.0, 0.0])

        e1 = np.cross(ui, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ui, e1)

        # Small random rotation in the tangent plane
        alpha = rng.normal(0.0, sigma_theta)
        phi = rng.uniform(0.0, 2.0 * np.pi)
        d_vec = alpha * (np.cos(phi) * e1 + np.sin(phi) * e2)

        u_perturbed = ui + d_vec
        u_perturbed /= np.linalg.norm(u_perturbed)
        u_noisy[i] = u_perturbed

    return u_noisy


def add_noise(
    u: np.ndarray,
    rho: np.ndarray,
    sigma_theta: float,
    sigma_rho: float | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Add angular noise to LOS and optional range noise.
    u: (N,3) unit LOS vectors
    rho: (N,) ranges [m]
    sigma_theta: angle noise std-dev [rad]
    sigma_rho: range noise std-dev [m] or None
    returns: u_obs (N,3), rho_obs (N,) or None
    """
    rng = np.random.default_rng(seed)

    u_obs = _add_angular_noise(u, sigma_theta, rng)

    if sigma_rho is not None:
        rho_obs = rho + rng.normal(0.0, sigma_rho, size=rho.shape)
    else:
        rho_obs = None

    return u_obs, rho_obs


def generate_measurements(
    scene: dict,
    sigma_theta: float,
    sigma_rho: float | None = None,
    with_range: bool = True,
    seed: int | None = None,
) -> dict:
    """
    From a propagated scene, generate noisy LOS (and optional range) measurements.
    scene: dict with {t, r_obs, v_obs, r_tgt, v_tgt}
    returns: dict {t, r_obs, v_obs, u_obs, rho_obs}
    """
    t = scene["t"]
    r_obs = scene["r_obs"]
    v_obs = scene["v_obs"]
    r_tgt = scene["r_tgt"]

    u_true, rho_true = compute_los_and_range(r_obs, r_tgt)

    if with_range:
        u_obs, rho_obs = add_noise(u_true, rho_true, sigma_theta, sigma_rho, seed=seed)
    else:
        u_obs, _ = add_noise(u_true, rho_true, sigma_theta, sigma_rho=None, seed=seed)
        rho_obs = None

    return {
        "t": t,
        "r_obs": r_obs,
        "v_obs": v_obs,
        "u_obs": u_obs,
        "rho_obs": rho_obs,
    }