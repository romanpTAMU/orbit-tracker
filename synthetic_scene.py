from __future__ import annotations

import numpy as np

from orbit_dynamics import MU_EARTH, R_EARTH, rv_from_kepler
from orbit_propagator import propagate_two_body_j2


def circular_orbit_rv(
    altitude_m: float,
    inclination_rad: float,
    raan_rad: float,
    ta_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct a simple circular orbit state vector in ECI given
    altitude, inclination, RAAN, and true anomaly, assuming e=0.
    """
    a = R_EARTH + altitude_m
    r_pf = np.array([a * np.cos(ta_rad), a * np.sin(ta_rad), 0.0])
    v_circ = np.sqrt(MU_EARTH / a)
    v_pf = np.array([-v_circ * np.sin(ta_rad), v_circ * np.cos(ta_rad), 0.0])

    # Rotation from perifocal to ECI: R = R3(RAAN) * R1(inc)
    cos_O, sin_O = np.cos(raan_rad), np.sin(raan_rad)
    cos_i, sin_i = np.cos(inclination_rad), np.sin(inclination_rad)

    R3_O = np.array([
        [cos_O, -sin_O, 0.0],
        [sin_O,  cos_O, 0.0],
        [0.0,    0.0,   1.0],
    ])

    R1_i = np.array([
        [1.0, 0.0,    0.0],
        [0.0, cos_i, -sin_i],
        [0.0, sin_i,  cos_i],
    ])

    R_pf_to_eci = R3_O @ R1_i

    r_eci = R_pf_to_eci @ r_pf
    v_eci = R_pf_to_eci @ v_pf
    return r_eci, v_eci


def define_initial_orbits_leo() -> dict:
    """
    Define a simple pair of near-circular LEO orbits for observer and target.
    Returns a dict with x0_obs and x0_tgt (each 6D state).
    """
    alt_obs = 700e3  # 700 km
    alt_tgt = 750e3  # 750 km

    inc = np.deg2rad(98.0)  # sun-synchronous-like inclination
    raan_obs = np.deg2rad(0.0)
    raan_tgt = np.deg2rad(5.0)  # small RAAN offset
    ta_obs = np.deg2rad(0.0)
    ta_tgt = np.deg2rad(30.0)  # phase difference

    r_obs0, v_obs0 = circular_orbit_rv(alt_obs, inc, raan_obs, ta_obs)
    r_tgt0, v_tgt0 = circular_orbit_rv(alt_tgt, inc, raan_tgt, ta_tgt)

    x0_obs = np.hstack((r_obs0, v_obs0))
    x0_tgt = np.hstack((r_tgt0, v_tgt0))

    return {
        "x0_obs": x0_obs,
        "x0_tgt": x0_tgt,
    }


def define_initial_orbits_kepler(
    obs_elts: dict,
    tgt_elts: dict,
) -> dict:
    """
    Define initial orbits from arbitrary Keplerian elements for observer and target.

    obs_elts / tgt_elts dicts should contain:
        a    : semi-major axis [m]
        e    : eccentricity
        inc  : inclination [rad]
        raan : right ascension of ascending node [rad]
        argp : argument of perigee [rad]
        ta   : true anomaly [rad]
    """
    def _rv_from_dict(elts: dict) -> tuple[np.ndarray, np.ndarray]:
        return rv_from_kepler(
            a=elts["a"],
            e=elts["e"],
            inc=elts["inc"],
            raan=elts["raan"],
            argp=elts["argp"],
            ta=elts["ta"],
        )

    r_obs0, v_obs0 = _rv_from_dict(obs_elts)
    r_tgt0, v_tgt0 = _rv_from_dict(tgt_elts)

    x0_obs = np.hstack((r_obs0, v_obs0))
    x0_tgt = np.hstack((r_tgt0, v_tgt0))

    return {
        "x0_obs": x0_obs,
        "x0_tgt": x0_tgt,
    }


def simulate_scene(
    t0: float,
    t_final: float,
    dt: float,
    mode: str = "leo",
    obs_elts: dict | None = None,
    tgt_elts: dict | None = None,
) -> dict:
    """
    Propagate observer and target over a common time grid.
    Returns: dict with {t, r_obs, v_obs, r_tgt, v_tgt}.
    """
    if mode == "leo":
        orbits = define_initial_orbits_leo()
    elif mode == "kepler":
        if obs_elts is None or tgt_elts is None:
            raise ValueError("obs_elts and tgt_elts must be provided when mode='kepler'")
        orbits = define_initial_orbits_kepler(obs_elts, tgt_elts)
    else:
        raise ValueError(f"Unknown simulate_scene mode: {mode}")
    x0_obs = orbits["x0_obs"]
    x0_tgt = orbits["x0_tgt"]

    t_obs, r_obs, v_obs = propagate_two_body_j2(x0_obs, t0, t_final, dt)
    t_tgt, r_tgt, v_tgt = propagate_two_body_j2(x0_tgt, t0, t_final, dt)

    if not np.allclose(t_obs, t_tgt):
        raise RuntimeError("Observer and target time grids differ; adjust propagation.")

    return {
        "t": t_obs,
        "r_obs": r_obs,
        "v_obs": v_obs,
        "r_tgt": r_tgt,
        "v_tgt": v_tgt,
    }