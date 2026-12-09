import math

class F16Tables:
    mass_kg = 12000.0
    S = 27.87
    b = 9.45
    cbar = 3.32

    Ix = 8000.0
    Iy = 20000.0
    Iz = 25000.0

    max_thrust_n = 129000.0
    # Illustrative constant dry/MIL thrust, not a certified F-16 engine deck.
    # The existing throttle scale reaches maximum afterburner at 1.0.
    mil_thrust_n = 76000.0
    mil_throttle = mil_thrust_n / max_thrust_n

    # Illustrative fuel-flow assumptions, not an F100 engine deck.
    idle_fuel_flow_lb_per_hr = 500.0
    dry_tsfc_lb_per_lbf_hr = 0.8
    afterburner_increment_tsfc_lb_per_lbf_hr = 1.8
    newtons_per_lbf = 4.4482216152605

    max_g = 9.0
    max_aoa_deg = 26.0
    stall_aoa_deg = 30.0
    max_roll_rate_dps = 300.0
    max_pitch_rate_dps = 180.0

    corner_speed_kt = 440.0
    sustained_turn_rate_dps = 20.0

    @classmethod
    def fuel_flow_lb_per_s(cls, throttle):
        if not math.isfinite(throttle):
            raise ValueError("Throttle must be finite")
        thrust_n = max(0.0, min(1.0, throttle)) * cls.max_thrust_n
        dry_thrust_n = min(thrust_n, cls.mil_thrust_n)
        afterburner_thrust_n = max(0.0, thrust_n - cls.mil_thrust_n)
        return (cls.idle_fuel_flow_lb_per_hr +
                (dry_thrust_n * cls.dry_tsfc_lb_per_lbf_hr +
                 afterburner_thrust_n * cls.afterburner_increment_tsfc_lb_per_lbf_hr)
                / cls.newtons_per_lbf) / 3600.0

    @staticmethod
    def rho(alt_m):
        rho0 = 1.225
        H = 8500.0
        return rho0 * math.exp(-max(alt_m, 0.0) / H)

    @staticmethod
    def speed_of_sound(alt_m):
        # Simple ISA approximation around troposphere/stratosphere boundary
        # Good enough for Mach 0.9 trim initialization.
        T0 = 288.15
        lapse = 0.0065
        if alt_m < 11000.0:
            T = T0 - lapse * alt_m
        else:
            T = 216.65
        gamma = 1.4
        R = 287.05
        return math.sqrt(gamma * R * T)

    @staticmethod
    def mach(speed_mps, alt_m):
        return speed_mps / max(F16Tables.speed_of_sound(alt_m), 1e-6)

    @classmethod
    def cl(cls, alpha_rad, mach):
        alpha_deg = math.degrees(alpha_rad)
        cl0 = 0.2
        cla = 0.095
        cl = cl0 + cla * alpha_deg

        if mach > 0.8:
            cl *= max(0.75, 1.0 - 0.25 * (mach - 0.8) / 0.4)

        if alpha_deg > cls.stall_aoa_deg:
            cl *= max(0.4, 1.0 - 0.03 * (alpha_deg - cls.stall_aoa_deg))

        return max(-0.8, min(1.6, cl))

    @classmethod
    def cd(cls, cl, mach):
        cd0 = 0.020
        k = 0.080
        cd = cd0 + k * cl * cl
        if mach > 0.8:
            cd += 0.010 * (mach - 0.8) / 0.4
        return cd

    @classmethod
    def cm(cls, alpha_rad, elevator_rad):
        alpha_deg = math.degrees(alpha_rad)
        de_deg = math.degrees(elevator_rad)
        cm0 = -0.05
        cma = -0.006
        cmede = -0.020
        return cm0 + cma * alpha_deg + cmede * de_deg

    @classmethod
    def cl_moment(cls, beta_rad, aileron_rad, p_rad_s):
        return -0.08 * beta_rad + 0.08 * aileron_rad - 0.10 * p_rad_s

    @classmethod
    def cn_moment(cls, beta_rad, rudder_rad, r_rad_s):
        return 0.12 * beta_rad - 0.06 * rudder_rad - 0.08 * r_rad_s