import numpy as np
from scipy.integrate import solve_ivp

from orbit_dynamics import dynamics


def propagate_orbit(
    x0: np.ndarray,
    t_span: tuple[float, float],
    dt: float,
    dynamics_fn=dynamics,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Propagate a single orbit using solve_ivp (Dormand–Prince).
    x0: initial state [r0(3), v0(3)] in SI.
    t_span: (t0, tf)
    dt: output step [s]
    returns: t_grid (N,), r (N,3), v (N,3)
    """
    t0, tf = t_span
    # Build t_eval so that all values lie within [t0, tf] to satisfy solve_ivp.
    n_steps = int(np.floor((tf - t0) / dt))
    t_eval = t0 + np.arange(n_steps + 1) * dt

    sol = solve_ivp(
        fun=dynamics_fn,
        t_span=(t0, tf),
        y0=x0,
        t_eval=t_eval,
        method="DOP853",  # or "RK45"; both are Dormand–Prince family
        rtol=rtol,
        atol=atol,
    )

    if not sol.success:
        raise RuntimeError(f"Orbit propagation failed: {sol.message}")

    x = sol.y.T  # shape (N, 6)
    r = x[:, 0:3]
    v = x[:, 3:6]
    return sol.t, r, v


def propagate_two_body_j2(
    x0: np.ndarray, t0: float, t_final: float, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience wrapper with default dynamics (two-body + J2).
    """
    return propagate_orbit(x0, (t0, t_final), dt, dynamics_fn=dynamics)