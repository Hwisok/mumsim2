"""Confirmed allocation factors in paper units and full guidance weight."""

import math


def target_distance_score(distance_km):
    """Return Gt(d) for a finite nonnegative fighter-target distance in km.

    The discontinuity at 40 km follows the provided piecewise equation exactly.
    """
    if not math.isfinite(distance_km) or distance_km < 0:
        raise ValueError("Target distance must be finite and nonnegative, in km")
    if distance_km < 20.0:
        return 0.1
    if distance_km < 40.0:
        return 1.0 - 0.9 * math.exp(-0.2 * (distance_km - 20.0))
    if distance_km <= 60.0:
        return 1.0
    return 1.0 + 0.7 * math.log1p((distance_km - 60.0) / 60.0)


def target_yaw_angle_score(yawangle_degree):
    """Return the target-allocation yaw factor for an angle in degrees."""
    _validate_nonnegative(yawangle_degree, "Yaw angle in degrees")
    if yawangle_degree > 180:
        raise ValueError("Yaw angle in degrees must not exceed 180")
    if yawangle_degree <= 30:
        return 1.0
    return 1.0 + 0.5 * math.log1p((yawangle_degree - 30) / 150)


def target_fuel_score(fuel_lb):
    """Return the target-allocation fuel factor for fuel in pounds."""
    _validate_nonnegative(fuel_lb, "Fuel in lb")
    if fuel_lb < 1500:
        return 2.0
    if fuel_lb <= 3000:
        return 1.5 + 0.5 * math.exp(-(fuel_lb - 1500) / 1500)
    return 1.0


def target_status_score(state):
    """Return the supplied s2/s3 factor; other simulator states are neutral."""
    if not isinstance(state, str):
        return 1.0
    normalized = state.upper()
    if normalized in ("S3", "DEFENSIVE_ATTACK"):
        return 1.2
    return 1.0


def target_radar_score(detected):
    """Return the target-allocation factor for current FCR detection."""
    _validate_boolean(detected, "detected")
    return 1.0 if detected else 1.2


def target_stability_score(target, target_last):
    """Penalize changing a previously assigned target."""
    return 1.5 if target_last is not None and target != target_last else 1.0


def target_allocation_weight(distance_km, yawangle_degree, fuel_lb, state,
                             detected, target, target_last=None):
    """Return the product of the six supplied target-assignment factors."""
    return (target_distance_score(distance_km)
            * target_yaw_angle_score(yawangle_degree)
            * (target_fuel_score(fuel_lb) if fuel_lb is not None else 1.0)
            * target_status_score(state)
            * target_radar_score(detected)
            * target_stability_score(target, target_last))


def _validate_nonnegative(value, name):
    try:
        valid = math.isfinite(value) and value >= 0
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and nonnegative")


def _validate_boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")


def yaw_angle_score(yawangle_degree):
    """Return the yaw factor for a finite angle in degrees in [0, 180].

    The supplied jump immediately above 60 degrees is retained.
    """
    _validate_nonnegative(yawangle_degree, "Yaw angle in degrees")
    if yawangle_degree > 180:
        raise ValueError("Yaw angle in degrees must not exceed 180")
    if yawangle_degree <= 45:
        return 1.0
    if yawangle_degree <= 60:
        return 1.2 - 0.2 * math.exp(-0.1 * (yawangle_degree - 45))
    if yawangle_degree <= 120:
        return 1.2 + 0.8 * (yawangle_degree - 60) / 60
    return 2.0


def fuel_score(fuel_lb):
    """Return the fuel factor for finite nonnegative fuel in pounds.

    Exactly 3000 lb belongs to the constant-one branch; its jump is retained.
    """
    _validate_nonnegative(fuel_lb, "Fuel in lb")
    if fuel_lb < 1500:
        return 2.0
    if fuel_lb < 3000:
        return 1.5 + 0.5 * math.exp(-(fuel_lb - 1500) / 1500)
    return 1.0


def status_score(state, guiding=False, consistent=True):
    """Return the state factor, with active guidance overriding any state.

    State names and s2/s3/s4/s8 aliases are case-insensitive. GUIDANCE/s8
    inherently activates guidance. Both guidance flags must be booleans.
    """
    _validate_boolean(guiding, "guiding")
    _validate_boolean(consistent, "consistent")
    if guiding:
        return 0.9 if consistent else 1.5
    if not isinstance(state, str):
        raise ValueError("Unknown state")
    normalized = state.upper()
    if normalized in ("GUIDANCE", "S8"):
        return 0.9 if consistent else 1.5
    factors = {
        "ATTACK": 1.0, "S2": 1.0,
        "DEFENSIVE_ATTACK": 1.2, "S3": 1.2,
        "AUXILIARY": 0.2, "S4": 0.2,
    }
    if normalized not in factors:
        raise ValueError(f"Unknown state: {state!r}")
    return factors[normalized]


def radar_score(detected):
    """Return the radar factor; detected must be a boolean."""
    _validate_boolean(detected, "detected")
    return 1.0 if detected else 1.2


def fighter_missile_distance_score(missile_km):
    """Return the factor for finite nonnegative fighter-missile range in km.

    Exactly 300 km uses the exponential branch; the jump above it is retained.
    """
    _validate_nonnegative(missile_km, "Fighter-missile distance in km")
    if missile_km < 50:
        return 1.0
    if missile_km <= 300:
        return 1.5 - 0.5 * math.exp(-0.01 * (missile_km - 50))
    return 2.0


def guidance_component_cost(yaw_deg, fuel_lb, state, detected,
                            missile_distance_km, *, guiding=False,
                            consistent=True):
    """Multiply the five supplied guidance factors into a partial cost.

    Angles are in degrees, fuel in lb, and fighter-missile distance in km.
    This compatibility helper excludes Gg(target-range); use guidance_weight for Wg.
    """
    return (yaw_angle_score(yaw_deg) * fuel_score(fuel_lb)
            * status_score(state, guiding=guiding, consistent=consistent)
            * radar_score(detected)
            * fighter_missile_distance_score(missile_distance_km))


def guidance_fighter_target_distance_score(distance_km):
    """Return Gg(d), preserving the supplied discontinuity above 100 km."""
    _validate_nonnegative(distance_km, "Fighter-target distance in km")
    if distance_km < 40:
        return 1.5 - 0.5 * math.exp(-0.1 * (40 - distance_km))
    if distance_km <= 90:
        return 1.0
    if distance_km <= 100:
        return 1.5 - 0.5 * math.exp(-0.1 * (distance_km - 90))
    return 2.0


def guidance_weight(target_distance_km, yaw_deg, fuel_lb, state, detected,
                   missile_distance_km, *, guiding=False, consistent=True,
                   guidance_available=True):
    """Full Wg in km, degrees and lb; lower is preferable."""
    _validate_boolean(guidance_available, "guidance_available")
    if not guidance_available:
        return math.inf
    return guidance_fighter_target_distance_score(target_distance_km) * guidance_component_cost(
        yaw_deg, fuel_lb, state, detected, missile_distance_km,
        guiding=guiding, consistent=consistent)
