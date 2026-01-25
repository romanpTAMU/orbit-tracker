from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from orbit_dynamics import MU_EARTH, R_EARTH, dynamics

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None


Vec3 = NDArray[np.float64]
Vec6 = NDArray[np.float64]
Mat66 = NDArray[np.float64]


@dataclass(frozen=True)
class EstimatorConfig:
    # Dynamics / integrator
    use_j2: bool = True
    integrator: str = "DOP853"
    rel_tol: float = 1e-10
    abs_tol: float = 1e-12

    # Multistart
    rho_grid_mode: str = "log"  # "log" or "linear"
    rho_min: float = 1e5
    rho_max: float = 1e8
    rho_samples: int = 60
    v_dir_samples: int = 80
    v_mag_samples: int = 10
    max_seeds: int = 8000
    parallel_workers: int = 1
    topk_stage2: int = 50

    # GPU acceleration
    use_gpu_stage1: bool = False  # Use GPU for stage-1 cost evaluation
    gpu_dt: float = 10.0  # Fixed step size for GPU RK4 propagation
    gpu_topk_filter: int = 200  # Keep top-K seeds from GPU filtering before CPU LM

    # GPU acceleration
    use_gpu_stage1: bool = False  # Use GPU for stage-1 cost evaluation
    gpu_dt: float = 10.0  # Fixed step size for GPU RK4 propagation
    gpu_topk_filter: int = 200  # Keep top-K seeds from GPU filtering before CPU LM

    # LM
    lm_max_iters_stage1: int = 20
    lm_max_iters_stage2: int = 60
    lm_lambda_init: float = 1e-2
    lm_lambda_up: float = 10.0
    lm_lambda_down: float = 0.3
    lm_step_tol: float = 1e-10
    lm_cost_tol: float = 1e-12

    # Noise / weights
    sig_theta_rad: float = np.deg2rad(0.01)
    sig_rho: float | None = 10.0

    # Robustification / gating
    outlier_gating: bool = True
    gating_chi2: float = 9.0
    huber_delta: float | None = None

    # Sanity constraints
    require_bound_orbit: bool = True
    altitude_min_m: float = 120e3
    altitude_max_m: float = 1.2 * 42164e3  # ~GEO radius * 1.2

    # Outputs
    output_times: NDArray[np.float64] | None = None

    # Jacobian/STM options
    stm_use_fd_for_accel_partials: bool = True
    fd_eps_r: float = 1.0  # meters


def _norm(v: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(v))


def skew(a: Vec3) -> NDArray[np.float64]:
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    return np.array(
        [
            [0.0, -az, ay],
            [az, 0.0, -ax],
            [-ay, ax, 0.0],
        ],
        dtype=np.float64,
    )


def fibonacci_sphere_directions(m: int) -> NDArray[np.float64]:
    # Deterministic, approximately uniform.
    if m <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    if m == 1:
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    k = np.arange(m, dtype=np.float64)
    phi = (np.sqrt(5.0) - 1.0) / 2.0  # golden ratio conjugate
    theta = 2.0 * np.pi * (k * phi % 1.0)
    z = 1.0 - 2.0 * (k + 0.5) / m
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float64)


def orthonormal_basis_perp(a: Vec3) -> tuple[Vec3, Vec3]:
    a = np.asarray(a, dtype=np.float64)
    an = _norm(a)
    if an == 0.0:
        raise ValueError("Cannot build basis perpendicular to zero vector.")
    u = a / an
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t1 = np.cross(u, ref)
    t1n = _norm(t1)
    if t1n == 0.0:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        t1 = np.cross(u, ref)
        t1n = _norm(t1)
    t1 = t1 / t1n
    t2 = np.cross(u, t1)
    return t1, t2


def rv_to_kepler(r: Vec3, v: Vec3, mu: float = MU_EARTH) -> dict[str, float]:
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    R = _norm(r)
    V = _norm(v)
    h = np.cross(r, v)
    hnorm = _norm(h)
    k = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n = np.cross(k, h)
    nnorm = _norm(n)

    e_vec = (np.cross(v, h) / mu) - (r / R)
    e = _norm(e_vec)

    eps = 0.5 * V * V - mu / R
    a = -mu / (2.0 * eps) if abs(eps) > 0 else np.inf

    inc = np.arccos(np.clip(h[2] / hnorm, -1.0, 1.0))

    if nnorm > 0:
        raan = np.arctan2(n[1], n[0]) % (2.0 * np.pi)
    else:
        raan = 0.0

    if nnorm > 0 and e > 0:
        argp = np.arctan2(np.dot(np.cross(n, e_vec), h) / hnorm, np.dot(n, e_vec)) % (2.0 * np.pi)
    else:
        argp = 0.0

    if e > 0:
        ta = np.arctan2(np.dot(np.cross(e_vec, r), h) / hnorm, np.dot(e_vec, r)) % (2.0 * np.pi)
    else:
        if nnorm > 0:
            ta = np.arctan2(np.dot(np.cross(n, r), h) / hnorm, np.dot(n, r)) % (2.0 * np.pi)
        else:
            ta = 0.0

    return {
        "a_m": float(a),
        "e": float(e),
        "inc_rad": float(inc),
        "raan_rad": float(raan),
        "argp_rad": float(argp),
        "ta_rad": float(ta),
        "energy_J_per_kg": float(eps),
        "h_m2_per_s": float(hnorm),
    }


def _accel_from_dynamics(t: float, x: Vec6) -> Vec3:
    dx = dynamics(t, x)
    return np.asarray(dx[3:6], dtype=np.float64)


def _A_rr_two_body(r: Vec3, mu: float = MU_EARTH) -> NDArray[np.float64]:
    r = np.asarray(r, dtype=np.float64)
    rn = _norm(r)
    I3 = np.eye(3, dtype=np.float64)
    return mu * (3.0 * np.outer(r, r) / (rn**5) - I3 / (rn**3))


def _A_rr_fd_total(t: float, x: Vec6, eps: float) -> NDArray[np.float64]:
    # Central finite-difference of total acceleration w.r.t. position.
    r = np.asarray(x[0:3], dtype=np.float64)
    v = np.asarray(x[3:6], dtype=np.float64)
    A = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        dr = np.zeros(3, dtype=np.float64)
        dr[j] = eps
        x_p = np.hstack([r + dr, v])
        x_m = np.hstack([r - dr, v])
        a_p = _accel_from_dynamics(t, x_p)
        a_m = _accel_from_dynamics(t, x_m)
        A[:, j] = (a_p - a_m) / (2.0 * eps)
    return A


def dynamics_with_stm_factory(cfg: EstimatorConfig):
    I3 = np.eye(3, dtype=np.float64)

    def dynamics_with_stm(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        x = y[0:6]
        Phi = y[6:42].reshape(6, 6)

        xdot = dynamics(t, x)

        r = np.asarray(x[0:3], dtype=np.float64)

        A = np.zeros((6, 6), dtype=np.float64)
        A[0:3, 3:6] = I3

        if cfg.stm_use_fd_for_accel_partials:
            A_rr = _A_rr_fd_total(t, np.asarray(x, dtype=np.float64), cfg.fd_eps_r)
        else:
            A_rr = _A_rr_two_body(r, MU_EARTH)
        A[3:6, 0:3] = A_rr
        # A[3:6, 3:6] = 0 for gravity-only model

        Phidot = A @ Phi
        return np.hstack([xdot, Phidot.reshape(-1)])

    return dynamics_with_stm


def propagate_state(x0: Vec6, t0: float, t1: float, cfg: EstimatorConfig) -> Vec6:
    if t1 == t0:
        return np.asarray(x0, dtype=np.float64).copy()
    sol = solve_ivp(
        fun=dynamics,
        t_span=(t0, t1),
        y0=np.asarray(x0, dtype=np.float64),
        method=cfg.integrator,
        rtol=cfg.rel_tol,
        atol=cfg.abs_tol,
        t_eval=[t1],
    )
    if not sol.success:
        raise RuntimeError(f"propagate_state failed: {sol.message}")
    return np.asarray(sol.y[:, -1], dtype=np.float64)


def propagate_state_and_stm(x0: Vec6, t0: float, t1: float, cfg: EstimatorConfig) -> tuple[Vec6, Mat66]:
    if t1 == t0:
        return np.asarray(x0, dtype=np.float64).copy(), np.eye(6, dtype=np.float64)
    Phi0 = np.eye(6, dtype=np.float64).reshape(-1)
    y0 = np.hstack([np.asarray(x0, dtype=np.float64), Phi0])
    sol = solve_ivp(
        fun=dynamics_with_stm_factory(cfg),
        t_span=(t0, t1),
        y0=y0,
        method=cfg.integrator,
        rtol=cfg.rel_tol,
        atol=cfg.abs_tol,
        t_eval=[t1],
    )
    if not sol.success:
        raise RuntimeError(f"propagate_state_and_stm failed: {sol.message}")
    y1 = np.asarray(sol.y[:, -1], dtype=np.float64)
    x1 = y1[0:6]
    Phi = y1[6:42].reshape(6, 6)
    return x1, Phi


def predict_los(x0: Vec6, t0: float, tk: float, r_c_tk: Vec3, cfg: EstimatorConfig) -> tuple[Vec3, Vec3, Vec6]:
    xk = propagate_state(x0, t0, tk, cfg)
    r_t = np.asarray(xk[0:3], dtype=np.float64)
    dr = r_t - np.asarray(r_c_tk, dtype=np.float64)
    rho = _norm(dr)
    u_pred = dr / rho
    return u_pred, dr, xk


def predict_los_with_stm(
    x0: Vec6,
    t0: float,
    tk: float,
    r_c_tk: Vec3,
    cfg: EstimatorConfig,
) -> tuple[Vec3, Vec3, Vec6, Mat66]:
    xk, Phi = propagate_state_and_stm(x0, t0, tk, cfg)
    r_t = np.asarray(xk[0:3], dtype=np.float64)
    dr = r_t - np.asarray(r_c_tk, dtype=np.float64)
    rho = _norm(dr)
    u_pred = dr / rho
    return u_pred, dr, xk, Phi


def kepler_sanity(x0: Vec6, cfg: EstimatorConfig) -> bool:
    r0 = np.asarray(x0[0:3], dtype=np.float64)
    v0 = np.asarray(x0[3:6], dtype=np.float64)
    rmag = _norm(r0)
    v2 = float(np.dot(v0, v0))
    eps = 0.5 * v2 - MU_EARTH / rmag
    if cfg.require_bound_orbit and eps >= 0.0:
        return False
    alt = rmag - R_EARTH
    if alt < cfg.altitude_min_m or alt > cfg.altitude_max_m:
        return False
    return True


def huber_loss_sum(e: NDArray[np.float64], delta: float) -> float:
    a = np.abs(e)
    quad = a <= delta
    out = np.empty_like(a)
    out[quad] = 0.5 * a[quad] ** 2
    out[~quad] = delta * (a[~quad] - 0.5 * delta)
    return float(np.sum(out))


def compute_cost(E: NDArray[np.float64], cfg: EstimatorConfig) -> float:
    if cfg.huber_delta is None:
        return float(E @ E)
    return huber_loss_sum(E, float(cfg.huber_delta))


def residual_and_jacobian(
    x0: Vec6,
    t0: float,
    obs_list: list[dict[str, Any]],
    cfg: EstimatorConfig,
    use_stm: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    E_parts: list[NDArray[np.float64]] = []
    H_parts: list[NDArray[np.float64]] = []

    I3 = np.eye(3, dtype=np.float64)

    for obs in obs_list:
        tk = float(obs["t"])
        u_obs = np.asarray(obs["u_obs"], dtype=np.float64)
        r_c = np.asarray(obs["r_c"], dtype=np.float64)
        w_ang = float(obs.get("w_ang", 1.0))
        sqrt_wang = np.sqrt(w_ang)

        if use_stm:
            u_pred, dr, _, Phi = predict_los_with_stm(x0, t0, tk, r_c, cfg)
            DrDx0 = Phi[0:3, 0:6]
        else:
            u_pred, dr, _ = predict_los(x0, t0, tk, r_c, cfg)
            DrDx0 = None

        e_ang = np.cross(u_obs, u_pred)  # 3,
        E_parts.append(sqrt_wang * e_ang)

        if use_stm:
            rho = _norm(dr)
            A = (I3 - np.outer(u_pred, u_pred)) / rho  # du/dr_t
            DuDx0 = A @ DrDx0
            DeDx0 = skew(u_obs) @ DuDx0
            H_parts.append(sqrt_wang * DeDx0)

        if obs.get("has_range", False):
            rho_obs = float(obs["rho_obs"])
            w_rho = float(obs.get("w_rho", 1.0))
            sqrt_wrho = np.sqrt(w_rho)
            rho_pred = _norm(dr)
            e_rho = rho_obs - rho_pred
            E_parts.append(np.array([sqrt_wrho * e_rho], dtype=np.float64))

            if use_stm:
                d_rho_dr = (dr / rho_pred).reshape(1, 3)
                d_rho_dx0 = d_rho_dr @ DrDx0
                H_parts.append(sqrt_wrho * (-d_rho_dx0))

    E = np.concatenate([p.reshape(-1) for p in E_parts], axis=0).astype(np.float64)
    H = np.vstack(H_parts).astype(np.float64) if use_stm else np.zeros((E.size, 6), dtype=np.float64)
    return E, H


def gate_outliers(obs_list: list[dict[str, Any]], x0: Vec6, t0: float, cfg: EstimatorConfig) -> list[dict[str, Any]]:
    if not cfg.outlier_gating:
        return obs_list
    gated: list[dict[str, Any]] = []
    sig = float(cfg.sig_theta_rad)
    for obs in obs_list:
        u_pred, _, _ = predict_los(x0, t0, float(obs["t"]), np.asarray(obs["r_c"], dtype=np.float64), cfg)
        u_obs = np.asarray(obs["u_obs"], dtype=np.float64)
        ang_err = _norm(np.cross(u_obs, u_pred))  # ~sin(theta) ~ theta for small
        test = (ang_err * ang_err) / (sig * sig)
        if test < cfg.gating_chi2:
            gated.append(obs)
        else:
            obs2 = dict(obs)
            obs2["w_ang"] = float(obs2.get("w_ang", 1.0)) * 0.1
            gated.append(obs2)
    return gated


def LM_solve(
    x0_seed: Vec6,
    t0: float,
    obs_list: list[dict[str, Any]],
    cfg: EstimatorConfig,
    stage: int,
) -> tuple[Vec6, float, NDArray[np.float64], NDArray[np.float64]]:
    max_iters = cfg.lm_max_iters_stage1 if stage == 1 else cfg.lm_max_iters_stage2
    x = np.asarray(x0_seed, dtype=np.float64).copy()
    lamb = float(cfg.lm_lambda_init)

    for _ in range(max_iters):
        obs_eff = gate_outliers(obs_list, x, t0, cfg)
        E, H = residual_and_jacobian(x, t0, obs_eff, cfg, use_stm=True)
        cost0 = compute_cost(E, cfg)

        A = H.T @ H
        g = H.T @ E
        try:
            dx = np.linalg.solve(A + lamb * np.eye(6, dtype=np.float64), -g)
        except np.linalg.LinAlgError:
            dx = -np.linalg.pinv(A + lamb * np.eye(6, dtype=np.float64)) @ g

        if _norm(dx) < cfg.lm_step_tol:
            break

        x_trial = x + dx
        if not kepler_sanity(x_trial, cfg):
            lamb *= cfg.lm_lambda_up
            continue

        E_trial, _ = residual_and_jacobian(x_trial, t0, obs_eff, cfg, use_stm=True)
        cost1 = compute_cost(E_trial, cfg)
        if cost1 < cost0:
            x = x_trial
            lamb *= cfg.lm_lambda_down
            if abs(cost0 - cost1) < cfg.lm_cost_tol:
                break
        else:
            lamb *= cfg.lm_lambda_up

    E_final, H_final = residual_and_jacobian(x, t0, obs_list, cfg, use_stm=True)
    return x, compute_cost(E_final, cfg), H_final, E_final


def build_rho_grid(cfg: EstimatorConfig) -> NDArray[np.float64]:
    if cfg.rho_grid_mode.lower() == "log":
        return np.logspace(np.log10(cfg.rho_min), np.log10(cfg.rho_max), cfg.rho_samples).astype(np.float64)
    return np.linspace(cfg.rho_min, cfg.rho_max, cfg.rho_samples).astype(np.float64)


def build_vmag_grid(r_mag: float, cfg: EstimatorConfig) -> NDArray[np.float64]:
    v_circ = np.sqrt(MU_EARTH / r_mag)
    v_esc = np.sqrt(2.0 * MU_EARTH / r_mag)
    vmin = 0.3 * v_circ
    vmax = 0.95 * v_esc
    return np.linspace(vmin, vmax, cfg.v_mag_samples).astype(np.float64)


def generate_seeds(t0: float, r_c0: Vec3, u0: Vec3, cfg: EstimatorConfig) -> list[Vec6]:
    rho_grid = build_rho_grid(cfg)
    v_dirs = fibonacci_sphere_directions(cfg.v_dir_samples)
    seeds: list[Vec6] = []

    for rho in rho_grid:
        r0 = np.asarray(r_c0, dtype=np.float64) + float(rho) * np.asarray(u0, dtype=np.float64)
        r_mag = _norm(r0)
        t1, t2 = orthonormal_basis_perp(r0)
        vmag_grid = build_vmag_grid(r_mag, cfg)

        for vmag in vmag_grid:
            for i, d in enumerate(v_dirs):
                if (i % 2) == 0:
                    vhat = d / _norm(d)
                else:
                    ang = 2.0 * np.pi * (i / max(1, len(v_dirs)))
                    vhat = np.cos(ang) * t1 + np.sin(ang) * t2
                    vhat = vhat / _norm(vhat)
                v0 = float(vmag) * vhat
                x0 = np.hstack([r0, v0]).astype(np.float64)
                if kepler_sanity(x0, cfg):
                    seeds.append(x0)
                if len(seeds) >= cfg.max_seeds:
                    return seeds
    return seeds


def choose_epoch(obs_list: list[dict[str, Any]]) -> float:
    # Default: midpoint time for conditioning.
    ts = np.array([float(o["t"]) for o in obs_list], dtype=np.float64)
    return float(0.5 * (ts.min() + ts.max()))


def _nearest_obs(obs_list: list[dict[str, Any]], t0: float) -> dict[str, Any]:
    idx = int(np.argmin([abs(float(o["t"]) - t0) for o in obs_list]))
    return obs_list[idx]


def _diagnostics(E: NDArray[np.float64], obs_list: list[dict[str, Any]]) -> dict[str, float]:
    # E is weighted. Provide both weighted rms and approximate angular RMS in radians.
    ang_rows = 0
    rho_rows = 0
    for obs in obs_list:
        ang_rows += 3
        if obs.get("has_range", False):
            rho_rows += 1

    E_ang = E[:ang_rows]
    E_rho = E[ang_rows : ang_rows + rho_rows] if rho_rows > 0 else np.array([], dtype=np.float64)

    rms_w_ang = float(np.sqrt(np.mean(E_ang**2))) if E_ang.size else 0.0
    rms_w_rho = float(np.sqrt(np.mean(E_rho**2))) if E_rho.size else 0.0
    return {"rms_weighted_ang": rms_w_ang, "rms_weighted_rho": rms_w_rho}


def _stage1_worker(args: tuple[Vec6, float, list[dict[str, Any]], EstimatorConfig]) -> dict[str, Any]:
    x0_seed, t0, obs_list, cfg = args
    x1, cost1, _, _ = LM_solve(x0_seed, t0, obs_list, cfg, stage=1)
    return {"x": x1, "cost": float(cost1)}


def _stage2_worker(args: tuple[Vec6, float, list[dict[str, Any]], EstimatorConfig]) -> dict[str, Any]:
    x_start, t0, obs_list, cfg = args
    x2, cost2, H2, E2 = LM_solve(x_start, t0, obs_list, cfg, stage=2)
    diag = _diagnostics(E2, obs_list)
    return {"x": x2, "cost": float(cost2), "H": H2, "E": E2, "diag": diag}


def solve_with_multistart(obs_list: list[dict[str, Any]], cfg: EstimatorConfig) -> tuple[dict[str, Any], float]:
    t0 = choose_epoch(obs_list)
    obs0 = _nearest_obs(obs_list, t0)
    r_c0 = np.asarray(obs0["r_c"], dtype=np.float64)
    u0 = np.asarray(obs0["u_obs"], dtype=np.float64)

    # If we have a precise range measurement at t0, narrow the rho search band
    # around that value instead of using a huge global [rho_min, rho_max].
    cfg_run = cfg
    if obs0.get("has_range", False) and cfg.sig_rho is not None:
        rho0 = float(obs0["rho_obs"])
        # Use a band of +/- max(1 km, 10 * sigma_rho) around the observed range.
        drho = max(1_000.0, 10.0 * float(cfg.sig_rho))
        rho_min = max(1_000.0, rho0 - drho)
        rho_max = rho0 + drho
        cfg_run = replace(cfg, rho_min=rho_min, rho_max=rho_max)
        print(
            f"[estimator] Using range-informed rho band: "
            f"[{rho_min:.1f}, {rho_max:.1f}] m around rho_obs={rho0:.1f} m"
        )

    print(f"[estimator] Choosing epoch t0 = {t0:.3f} s")
    seeds = generate_seeds(t0, r_c0, u0, cfg_run)
    print(f"[estimator] Generated {len(seeds)} candidate seeds")
    if len(seeds) == 0:
        raise RuntimeError("No valid seeds generated; check rho/v grids and sanity constraints.")

    # Stage 1: GPU filtering or CPU LM
    use_gpu = False
    if cfg_run.use_gpu_stage1:
        try:
            from gpu_orbit import check_gpu_available, stage1_costs_gpu

            if not check_gpu_available():
                print("[estimator] GPU requested but not available; falling back to CPU")
            else:
                use_gpu = True
        except ImportError:
            print("[estimator] GPU modules not available; falling back to CPU")

    if use_gpu:
        print("[estimator] Using GPU for stage-1 cost evaluation")
        # Prepare measurement data
        t_meas = np.array([float(o["t"]) for o in obs_list], dtype=np.float64)
        r_obs = np.array([o["r_c"] for o in obs_list], dtype=np.float64)
        u_obs = np.array([o["u_obs"] for o in obs_list], dtype=np.float64)
        rho_obs = None
        if obs_list[0].get("has_range", False) and cfg_run.sig_rho is not None:
            rho_obs = np.array([float(o["rho_obs"]) for o in obs_list], dtype=np.float64)

        w_ang = float(obs_list[0].get("w_ang", 1.0 / (cfg_run.sig_theta_rad**2)))
        w_rho = None
        if rho_obs is not None:
            w_rho = float(obs_list[0].get("w_rho", 1.0 / (cfg_run.sig_rho**2)))

        # Convert seeds to batch array
        x0_batch = np.array(seeds, dtype=np.float64)  # (N_seeds, 6)

        # GPU cost evaluation - try multiple GPU backends
        costs_gpu = None
        gpu_backend = None
        
        # Try 1: Pure CuPy (most reliable, no Numba needed)
        try:
            from gpu_orbit_cupy_pure import stage1_costs_gpu as stage1_costs_gpu_cupy
            costs_gpu, _, _ = stage1_costs_gpu_cupy(
                x0_batch,
                t0,
                t_meas,
                r_obs,
                u_obs,
                rho_obs,
                w_ang,
                w_rho,
                dt=cfg_run.gpu_dt,
                use_j2=cfg_run.use_j2,
            )
            gpu_backend = "CuPy (pure)"
        except Exception as e1:
            # Try 2: Numba CUDA (faster but may fail on Windows/CUDA 12.x)
            try:
                from gpu_orbit import stage1_costs_gpu
                costs_gpu, _, _ = stage1_costs_gpu(
                    x0_batch,
                    t0,
                    t_meas,
                    r_obs,
                    u_obs,
                    rho_obs,
                    w_ang,
                    w_rho,
                    dt=cfg_run.gpu_dt,
                    use_j2=cfg_run.use_j2,
                )
                gpu_backend = "Numba CUDA"
            except Exception as e2:
                # GPU failed - fall back to CPU
                print(f"[estimator] GPU evaluation failed (CuPy: {type(e1).__name__}, Numba: {type(e2).__name__}), falling back to CPU")
                print(f"[estimator] CPU parallelization with {cfg_run.parallel_workers} workers should still be fast")
                use_gpu = False
                costs_gpu = None
        
        if gpu_backend:
            print(f"[estimator] Using GPU backend: {gpu_backend}")

        if use_gpu and costs_gpu is not None:
            # Sort by cost and take top-K
            sorted_indices = np.argsort(costs_gpu)
            topk_indices = sorted_indices[: min(cfg_run.gpu_topk_filter, len(seeds))]
            topk_seeds = [seeds[i] for i in topk_indices]
            topk_costs = costs_gpu[topk_indices]

            print(
                f"[estimator] GPU stage-1 complete; best cost = {topk_costs[0]:.3e}, "
                f"taking {len(topk_seeds)} to CPU LM stage-1"
            )
        else:
            # No GPU filtering - use all seeds
            topk_seeds = seeds

        # Run CPU LM on filtered seeds
        if cfg_run.parallel_workers and cfg_run.parallel_workers > 1:
            import os
            from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
            
            # Use ThreadPoolExecutor on Windows to avoid multiprocessing import issues
            # ThreadPoolExecutor works fine for NumPy operations (releases GIL)
            if os.name == 'nt':  # Windows
                with ThreadPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                    results = list(ex.map(_stage1_worker, [(s, t0, obs_list, cfg_run) for s in topk_seeds]))
            else:
                with ProcessPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                    results = list(ex.map(_stage1_worker, [(s, t0, obs_list, cfg_run) for s in topk_seeds]))
        else:
            loop = topk_seeds
            if tqdm is not None:
                loop = tqdm(topk_seeds, desc="Stage1 LM (CPU)", unit="seed")
            results = []
            for s in loop:
                results.append(_stage1_worker((s, t0, obs_list, cfg_run)))

        results.sort(key=lambda d: d["cost"])
        topk = results[: min(cfg.topk_stage2, len(results))]
        print(f"[estimator] CPU stage-1 LM complete; best cost = {topk[0]['cost']:.3e}, taking {len(topk)} to stage-2")
    else:
        # Original CPU-only path
        print("[estimator] Starting stage-1 LM over seeds (CPU)")
        if cfg_run.parallel_workers and cfg_run.parallel_workers > 1:
            import os
            from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
            
            # Use ThreadPoolExecutor on Windows to avoid multiprocessing import issues
            if os.name == 'nt':  # Windows
                with ThreadPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                    results = list(ex.map(_stage1_worker, [(s, t0, obs_list, cfg_run) for s in seeds]))
            else:
                with ProcessPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                    results = list(ex.map(_stage1_worker, [(s, t0, obs_list, cfg_run) for s in seeds]))
        else:
            loop = seeds
            if tqdm is not None:
                loop = tqdm(seeds, desc="Stage1 LM", unit="seed")
            results = []
            for s in loop:
                results.append(_stage1_worker((s, t0, obs_list, cfg_run)))

        results.sort(key=lambda d: d["cost"])
        topk = results[: min(cfg.topk_stage2, len(results))]
        print(f"[estimator] Stage-1 complete; best cost = {topk[0]['cost']:.3e}, taking {len(topk)} to stage-2")

    # Stage 2
    print("[estimator] Starting stage-2 refinement")
    if cfg_run.parallel_workers and cfg_run.parallel_workers > 1:
        import os
        from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
        
        # Use ThreadPoolExecutor on Windows to avoid multiprocessing import issues
        if os.name == 'nt':  # Windows
            with ThreadPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                results2 = list(ex.map(_stage2_worker, [(item["x"], t0, obs_list, cfg_run) for item in topk]))
        else:
            with ProcessPoolExecutor(max_workers=int(cfg_run.parallel_workers)) as ex:
                results2 = list(ex.map(_stage2_worker, [(item["x"], t0, obs_list, cfg_run) for item in topk]))
    else:
        loop2 = topk
        if tqdm is not None:
            loop2 = tqdm(topk, desc="Stage2 LM", unit="cand")
        results2 = []
        for item in loop2:
            results2.append(_stage2_worker((item["x"], t0, obs_list, cfg_run)))

    best = min(results2, key=lambda d: d["cost"])
    print(f"[estimator] Stage-2 complete; best cost = {best['cost']:.3e}")
    return best, t0


def compute_covariance_epoch(best: dict[str, Any]) -> Mat66:
    H = np.asarray(best["H"], dtype=np.float64)
    N = H.T @ H
    try:
        P0 = np.linalg.inv(N)
    except np.linalg.LinAlgError:
        P0 = np.linalg.pinv(N)
    return np.asarray(P0, dtype=np.float64)


def eci_to_rtn_rotation(r: Vec3, v: Vec3) -> NDArray[np.float64]:
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rhat = r / _norm(r)
    h = np.cross(r, v)
    nhat = h / _norm(h)
    that = np.cross(nhat, rhat)
    # RTN axes as rows to map ECI vector into RTN: x_rtn = C * x_eci
    return np.stack([rhat, that, nhat], axis=0).astype(np.float64)


def cov_to_bounds(P: Mat66, x: Vec6) -> dict[str, Any]:
    P = np.asarray(P, dtype=np.float64)
    r = np.asarray(x[0:3], dtype=np.float64)
    v = np.asarray(x[3:6], dtype=np.float64)
    C = eci_to_rtn_rotation(r, v)

    P_rr = P[0:3, 0:3]
    P_vv = P[3:6, 3:6]
    P_rr_rtn = C @ P_rr @ C.T
    P_vv_rtn = C @ P_vv @ C.T

    sig_r_eci = np.sqrt(np.clip(np.diag(P_rr), 0.0, np.inf))
    sig_v_eci = np.sqrt(np.clip(np.diag(P_vv), 0.0, np.inf))
    sig_r_rtn = np.sqrt(np.clip(np.diag(P_rr_rtn), 0.0, np.inf))
    sig_v_rtn = np.sqrt(np.clip(np.diag(P_vv_rtn), 0.0, np.inf))

    return {
        "sig_r_eci_m": sig_r_eci,
        "sig_v_eci_mps": sig_v_eci,
        "sig_r_rtn_m": sig_r_rtn,
        "sig_v_rtn_mps": sig_v_rtn,
        "sig95_factor": 1.96,
    }


def propagate_track_and_bounds(
    x0_hat: Vec6,
    P0_hat: Mat66,
    t0: float,
    output_times: NDArray[np.float64],
    cfg: EstimatorConfig,
) -> tuple[list[Vec6], list[dict[str, Any]]]:
    track: list[Vec6] = []
    covs: list[dict[str, Any]] = []
    for t in output_times:
        x_t, Phi = propagate_state_and_stm(x0_hat, t0, float(t), cfg)
        P_t = Phi @ P0_hat @ Phi.T
        covs.append({"t": float(t), "P": P_t, "bounds": cov_to_bounds(P_t, x_t)})
        track.append(x_t)
    return track, covs


def preprocess_measurements(
    meas: dict[str, Any],
    cfg: EstimatorConfig,
    select_n: int | None = None,
    selection_mode: str = "closest_range",
) -> list[dict[str, Any]]:
    t = np.asarray(meas["t"], dtype=np.float64)
    r_obs = np.asarray(meas["r_obs"], dtype=np.float64)
    u_obs = np.asarray(meas["u_obs"], dtype=np.float64)
    rho_obs = meas.get("rho_obs", None)
    has_range = rho_obs is not None
    if has_range:
        rho_obs = np.asarray(rho_obs, dtype=np.float64)

    # normalize LOS
    u_norm = np.linalg.norm(u_obs, axis=1)
    u_obs = u_obs / u_norm[:, None]

    idx = np.arange(t.size)
    if select_n is not None and select_n < t.size:
        if selection_mode == "closest_range" and has_range:
            center = int(np.argmin(rho_obs))
            half = select_n // 2
            i0 = max(0, center - half)
            i1 = min(t.size, i0 + select_n)
            idx = np.arange(i0, i1)
        else:
            # fallback: take evenly spaced subset
            idx = np.linspace(0, t.size - 1, select_n).round().astype(int)

    w_ang = 1.0 / (float(cfg.sig_theta_rad) ** 2)
    obs_list: list[dict[str, Any]] = []
    for i in idx:
        o: dict[str, Any] = {
            "t": float(t[i]),
            "r_c": r_obs[i].astype(np.float64),
            "u_obs": u_obs[i].astype(np.float64),
            "w_ang": float(w_ang),
        }
        if has_range and cfg.sig_rho is not None:
            o["has_range"] = True
            o["rho_obs"] = float(rho_obs[i])
            o["w_rho"] = 1.0 / (float(cfg.sig_rho) ** 2)
        else:
            o["has_range"] = False
        obs_list.append(o)
    return obs_list


def estimate_orbit_from_spaceborne_images(
    meas: dict[str, Any],
    cfg: EstimatorConfig,
    select_n_obs: int = 9,
    selection_mode: str = "closest_range",
) -> dict[str, Any]:
    """
    Estimate orbit from spaceborne LOS (and optional range) measurements.
    
    Parameters
    ----------
    meas : dict
        Measurement dictionary with keys: t, r_obs, u_obs, (optional) rho_obs
    cfg : EstimatorConfig
        Estimator configuration
    select_n_obs : int, optional
        Number of observations to use (default: 9)
    selection_mode : str, optional
        How to select observations:
        - "closest_range": Select observations near closest approach (requires range)
        - "uniform": Select evenly spaced observations (works for LOS-only)
        Default: "closest_range"
    """
    obs_list = preprocess_measurements(meas, cfg, select_n=select_n_obs, selection_mode=selection_mode)
    best, t0 = solve_with_multistart(obs_list, cfg)

    x0_hat = np.asarray(best["x"], dtype=np.float64)
    P0_hat = compute_covariance_epoch(best)

    if cfg.output_times is None:
        t_all = np.asarray(meas["t"], dtype=np.float64)
        out_times = t_all
    else:
        out_times = np.asarray(cfg.output_times, dtype=np.float64)

    track, covs = propagate_track_and_bounds(x0_hat, P0_hat, t0, out_times, cfg)
    elements = rv_to_kepler(x0_hat[0:3], x0_hat[3:6], MU_EARTH)

    return {
        "t0": float(t0),
        "x0_hat": x0_hat,
        "P0_hat": P0_hat,
        "elements": elements,
        "track": track,
        "covariances": covs,
        "diagnostics": best.get("diag", {}),
        "best_cost": float(best["cost"]),
        "used_obs_count": len(obs_list),
    }

