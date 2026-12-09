import math
import numpy as np
from scipy.optimize import least_squares
from f16_tables import F16Tables as P
from fighter6dof import Fighter6DOF
from frames import quat_normalize, quat_to_dcm, euler_from_quat

G = 9.80665
FT_TO_M = 0.3048
KT_TO_MPS = 0.514444

def trim_f16(alt_ft=30000.0, mach=0.9):
    """
    Solve for a steady, level trim at:
      - altitude: alt_ft
      - speed: Mach
    Returns dict with trimmed state and controls.
    """

    alt_m = alt_ft * FT_TO_M
    a = P.speed_of_sound(alt_m)
    V_target = mach * a

    fighter = Fighter6DOF()

    # Unknowns:
    # x = [alpha(rad), elevator(rad), throttle, theta(rad)]
    # We assume level flight, beta=0, p=q=r=0
    def residual(x):
        alpha, de, throttle, theta = x

        # Construct a body-frame state aligned with the assumed pitch angle.
        # u,w from V and alpha; v=0.
        u = V_target * math.cos(alpha)
        w = V_target * math.sin(alpha)
        v = 0.0
        p = q = r = 0.0

        # Position at altitude (NED z positive down => altitude = -zD)
        xN = yE = 0.0
        zD = -alt_m

        # Quaternion for pitch theta only
        # body-to-NED: pitch positive nose-up
        q0 = math.cos(theta / 2.0)
        q1 = 0.0
        q2 = math.sin(theta / 2.0)
        q3 = 0.0
        qv = quat_normalize(np.array([q0, q1, q2, q3], dtype=float))

        state = np.array([u, v, w, p, q, r, xN, yE, zD, *qv], dtype=float)
        controls = np.array([de, 0.0, 0.0, throttle], dtype=float)

        F_b, M_b, info = fighter.forces_moments(state, controls)

        # In steady level trim:
        # 1) body-z acceleration ~ 0  -> Fz ≈ 0 in body when accounted in dynamics
        # 2) body-x acceleration balanced -> du ≈ 0
        # 3) pitch moment = 0
        # 4) flight path level -> theta approximately consistent with alpha
        FX, FY, FZ = F_b
        Lm, Mm, Nm = M_b

        mass = P.mass_kg

        # residuals:
        # - x force balance (throttle vs drag)
        # - z force balance (lift vs weight component)
        # - pitch moment balance
        # - level-flight consistency (theta - alpha) -> small gamma
        res_fx = FX / mass
        res_fz = FZ / mass
        res_m = Mm / P.Iy
        res_geom = theta - alpha

        return np.array([res_fx, res_fz, res_m, res_geom], dtype=float)

    # Initial guess tuned for M0.9 / 30kft
    x0 = np.array([
        math.radians(3.0),   # alpha
        math.radians(-1.0),  # elevator
        0.75,                # throttle
        math.radians(3.0),   # theta
    ], dtype=float)

    lb = np.array([
        math.radians(-5.0),
        math.radians(-25.0),
        0.0,
        math.radians(-10.0),
    ], dtype=float)

    ub = np.array([
        math.radians(15.0),
        math.radians(25.0),
        1.0,
        math.radians(20.0),
    ], dtype=float)

    sol = least_squares(residual, x0, bounds=(lb, ub), xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)

    alpha, de, throttle, theta = sol.x

    # Build trimmed state
    u = V_target * math.cos(alpha)
    w = V_target * math.sin(alpha)
    v = 0.0
    p = q = r = 0.0
    xN = yE = 0.0
    zD = -alt_m

    q0 = math.cos(theta / 2.0)
    q1 = 0.0
    q2 = math.sin(theta / 2.0)
    q3 = 0.0
    qv = quat_normalize(np.array([q0, q1, q2, q3], dtype=float))

    state = np.array([u, v, w, p, q, r, xN, yE, zD, *qv], dtype=float)
    controls = np.array([de, 0.0, 0.0, throttle], dtype=float)

    return {
        "success": sol.success,
        "message": sol.message,
        "alt_ft": alt_ft,
        "mach": mach,
        "V_target_mps": V_target,
        "alpha_rad": alpha,
        "elevator_rad": de,
        "throttle": throttle,
        "theta_rad": theta,
        "state": state,
        "controls": controls,
        "residual_norm": float(np.linalg.norm(sol.fun)),
    }