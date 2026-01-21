import numpy as np

# Earth constants (SI units)
MU_EARTH = 3.986004418e14        # m^3 / s^2
R_EARTH = 6378137.0              # m
J2_EARTH = 1.08262668e-3         # dimensionless


def gravity_accel(r: np.ndarray) -> np.ndarray:
    """
    Two-body gravitational acceleration.
    r: (..., 3) position in ECI [m]
    returns: (..., 3) acceleration [m/s^2]
    """
    r = np.asarray(r)
    r_norm = np.linalg.norm(r, axis=-1, keepdims=True)
    return -MU_EARTH * r / (r_norm ** 3)


def j2_accel(r: np.ndarray) -> np.ndarray:
    """
    J2 perturbation acceleration in ECI (z-axis aligned with Earth's rotation).
    r: (..., 3) position in ECI [m]
    returns: (..., 3) acceleration [m/s^2]
    """
    r = np.asarray(r)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    r2 = x**2 + y**2 + z**2
    r_norm = np.sqrt(r2)
    z2 = z**2

    factor = (1.5 * J2_EARTH * MU_EARTH * R_EARTH**2) / (r_norm**5)
    ax = factor * x * (5.0 * z2 / r2 - 1.0)
    ay = factor * y * (5.0 * z2 / r2 - 1.0)
    az = factor * z * (5.0 * z2 / r2 - 3.0)
    return np.stack((ax, ay, az), axis=-1)


def accel_total(r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    """
    Total acceleration: two-body + J2.
    (v and t are unused for now, included for API compatibility.)
    """
    return gravity_accel(r) + j2_accel(r)


def dynamics(t: float, x: np.ndarray) -> np.ndarray:
    """
    6D state derivative for use with ODE integrators.
    x: [r(3), v(3)] in ECI, SI units.
    returns: dxdt (6,)
    """
    r = x[0:3]
    v = x[3:6]
    a = accel_total(r, v, t)
    return np.hstack((v, a))


def rv_from_kepler(
    a: float,
    e: float,
    inc: float,
    raan: float,
    argp: float,
    ta: float,
    mu: float = MU_EARTH,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert classical Keplerian elements to Cartesian state (ECI).

    a    : semi-major axis [m]
    e    : eccentricity
    inc  : inclination [rad]
    raan : right ascension of ascending node [rad]
    argp : argument of perigee [rad]
    ta   : true anomaly [rad]
    mu   : gravitational parameter [m^3/s^2]

    Returns
    -------
    r_eci, v_eci : np.ndarray
        Position and velocity in ECI, shape (3,).
    """
    # Perifocal coordinates
    p = a * (1.0 - e**2)
    r_pf = np.array([
        p * np.cos(ta) / (1.0 + e * np.cos(ta)),
        p * np.sin(ta) / (1.0 + e * np.cos(ta)),
        0.0,
    ])
    v_pf = np.array([
        -np.sqrt(mu / p) * np.sin(ta),
        np.sqrt(mu / p) * (e + np.cos(ta)),
        0.0,
    ])

    # Rotation matrices
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)

    R3_O = np.array([
        [cO, -sO, 0.0],
        [sO,  cO, 0.0],
        [0.0, 0.0, 1.0],
    ])
    R1_i = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  ci, -si],
        [0.0,  si,  ci],
    ])
    R3_w = np.array([
        [cw, -sw, 0.0],
        [sw,  cw, 0.0],
        [0.0, 0.0, 1.0],
    ])

    R_pf_to_eci = R3_O @ R1_i @ R3_w

    r_eci = R_pf_to_eci @ r_pf
    v_eci = R_pf_to_eci @ v_pf
    return r_eci, v_eci