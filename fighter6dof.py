import numpy as np
from f16_tables import F16Tables as P
from frames import quat_to_dcm, quat_kinematics

G = 9.80665

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

class Fighter6DOF:
    def forces_moments(self, state, controls):
        u, v, w, p, q, r, xN, yE, zD, q0, q1, q2, q3 = state

        # Hard safety clamps to prevent numeric blow-up
        u = clamp(u, -1200.0, 1200.0)
        v = clamp(v, -500.0, 500.0)
        w = clamp(w, -500.0, 500.0)
        p = clamp(p, -5.0, 5.0)
        q = clamp(q, -5.0, 5.0)
        r = clamp(r, -5.0, 5.0)

        de, da, dr, throttle = controls
        throttle = clamp(throttle, 0.0, 1.0)
        de = clamp(de, np.radians(-25.0), np.radians(25.0))
        da = clamp(da, np.radians(-25.0), np.radians(25.0))
        dr = clamp(dr, np.radians(-25.0), np.radians(25.0))

        V2 = u*u + v*v + w*w
        V = np.sqrt(min(V2, 1.0e8)) + 1e-9

        alt_m = -zD
        rho = P.rho(alt_m)
        qbar = 0.5 * rho * V * V
        qbar = min(qbar, 200000.0)  # clamp dynamic pressure

        mach = P.mach(V, alt_m)

        alpha = np.arctan2(w, u)
        beta = np.arcsin(np.clip(v / V, -1.0, 1.0))

        cl = P.cl(alpha, mach)
        cd = P.cd(cl, mach)

        FX_aero = -qbar * P.S * cd
        CY = -0.8 * beta - 0.15 * dr
        FY_aero = qbar * P.S * CY
        FZ_aero = -qbar * P.S * cl

        FX_thrust = throttle * P.max_thrust_n
        FY_thrust = 0.0
        FZ_thrust = 0.0

        Cbn = quat_to_dcm([q0, q1, q2, q3])
        Cnb = Cbn.T
        g_ned = np.array([0.0, 0.0, G])
        Fg = P.mass_kg * (Cnb @ g_ned)

        FX = FX_aero + FX_thrust + Fg[0]
        FY = FY_aero + FY_thrust + Fg[1]
        FZ = FZ_aero + FZ_thrust + Fg[2]

        Clm = P.cl_moment(beta, da, p)
        Cmm = P.cm(alpha, de) - 0.15 * q
        Cnm = P.cn_moment(beta, dr, r)

        Lm = qbar * P.S * P.b * Clm
        Mm = qbar * P.S * P.cbar * Cmm
        Nm = qbar * P.S * P.b * Cnm

        return np.array([FX, FY, FZ]), np.array([Lm, Mm, Nm]), dict(
            V=V, mach=mach, alpha=alpha, beta=beta, qbar=qbar, cl=cl, cd=cd
        )

    def derivatives(self, t, state, controls):
        u, v, w, p, q, r, xN, yE, zD, q0, q1, q2, q3 = state
        F_b, M_b, _ = self.forces_moments(state, controls)
        FX, FY, FZ = F_b
        Lm, Mm, Nm = M_b

        m = P.mass_kg
        udot = r * v - q * w + FX / m
        vdot = p * w - r * u + FY / m
        wdot = q * u - p * v + FZ / m

        pdot = (Lm + (P.Iy - P.Iz) * q * r) / P.Ix
        qdot = (Mm + (P.Iz - P.Ix) * p * r) / P.Iy
        rdot = (Nm + (P.Ix - P.Iy) * p * q) / P.Iz

        q_vec = np.array([q0, q1, q2, q3], dtype=float)
        qdot_vec = quat_kinematics(q_vec, np.array([p, q, r]))

        vel_ned = quat_to_dcm(q_vec) @ np.array([u, v, w])
        return np.array([
            udot, vdot, wdot,
            pdot, qdot, rdot,
            vel_ned[0], vel_ned[1], vel_ned[2],
            qdot_vec[0], qdot_vec[1], qdot_vec[2], qdot_vec[3],
        ], dtype=float)