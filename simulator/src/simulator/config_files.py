"""Layouts and semantic checks of the vehicle model, sensor, plausibility and stream configuration
files.

The parameter sets below are the complete list of constants the vehicle model, the brake ECU logic,
the sensor layer, the invariant checks and the telemetry transport may use; a constant used in code
must appear here and in the matching YAML file with its rationale.
"""

import datetime
import re
from functools import cache
from itertools import pairwise
from pathlib import Path

from simulator.constants import AGGREGATION_WINDOW, PHYSICS_DT
from simulator.params import Config, ConfigError, Layout, config_path, load_config

DRIVE_AXLES = ("front", "rear")

VAN_MODEL_LAYOUT = Layout(
    structural={("model", "id"): str, ("model", "name"): str, ("drive_axle",): str},
    parameters=frozenset(
        {
            # mass
            "mass_empty",
            "payload_max",
            "unladen_rear_axle_share",
            "payload_rear_axle_share",
            # geometry
            "wheelbase",
            "track_width",
            "tyre_rolling_radius",
            # steering
            "steering_ratio",
            "steering_wheel_lock",
            "steering_wheel_rate_max",
            "driver_torque_gain_rate",
            "driver_torque_gain_lat",
            "driver_torque_gain_park",
            "eps_assist_ratio_standstill",
            "eps_assist_ratio_high_speed",
            "eps_assist_fade_speed",
            # longitudinal and lateral
            "accel_max",
            "decel_service_max",
            "speed_tracking_gain",
            "drag_area",
            "rolling_resistance",
            "engine_braking_decel",
            "accel_lat_max",
            # powertrain
            "engine_power_max",
            "pedal_mapping_min_speed",
            "gear_overall_ratios",
            "upshift_speed",
            "downshift_speed",
            "shift_margin",
            "idle_speed",
            "engine_speed_max",
            # brakes
            "front_brake_share",
            "brake_pressure_gain",
            "brake_reference_mass",
            "brake_switch_pressure",
            "brake_energy_to_disc",
            "disc_heat_capacity_front",
            "disc_heat_capacity_rear",
            "disc_cooling_tau_standstill",
            "disc_cooling_tau_reference",
            "disc_cooling_reference_speed",
            # brake ECU logic
            "tyre_slip_stiffness",
            "abs_slip_threshold",
            "tcs_slip_threshold",
            "esc_yaw_error_threshold",
            "ecu_reference_speed_min",
            "ecu_slip_speed_min",
            # tyres
            "tyre_pressure_nominal",
            "tyre_pressure_reference_temp",
            "tyre_warmup_rise",
            "tyre_warmup_reference_speed",
            "tyre_thermal_tau",
            # engine
            "coolant_thermostat_temp",
            "coolant_load_rise",
            "coolant_warmup_tau",
            "coolant_cooldown_tau",
            # per-vehicle and per-wheel variation
            "tyre_radius_spread",
            "disc_heat_capacity_vehicle_spread",
            "disc_heat_capacity_wheel_spread",
            "tyre_pressure_wheel_spread",
        }
    ),
)

# Numeric catalogue signals that get measurement noise (sigma in sensors.yaml). The others are
# noise-free, for the reason given in NOISE_FREE.
NOISY_SIGNALS = {
    "wheel_speed": ("wheel_speed_fl", "wheel_speed_fr", "wheel_speed_rl", "wheel_speed_rr"),
    "accel_long": ("accel_long",),
    "accel_lat": ("accel_lat",),
    "yaw_rate": ("yaw_rate",),
    "steering_wheel_angle": ("steering_wheel_angle",),
    "steering_wheel_rate": ("steering_wheel_rate",),
    "driver_torque": ("driver_torque",),
    "eps_assist_torque": ("eps_assist_torque",),
    "master_cyl_pressure": ("master_cyl_pressure",),
    "tyre_pressure": (
        "tyre_pressure_fl",
        "tyre_pressure_fr",
        "tyre_pressure_rl",
        "tyre_pressure_rr",
    ),
    "tyre_temp": ("tyre_temp_fl", "tyre_temp_fr", "tyre_temp_rl", "tyre_temp_rr"),
    "coolant_temp": ("coolant_temp",),
    "accel_pedal_position": ("accel_pedal_position",),
}
NOISE_FREE = {
    "vehicle_ref_speed": "estimated by the brake ECU from the (noisy) wheel speeds",
    "brake_disc_temp_est_fl": "estimate computed by the brake ECU from braking energy",
    "brake_disc_temp_est_fr": "estimate computed by the brake ECU from braking energy",
    "brake_disc_temp_est_rl": "estimate computed by the brake ECU from braking energy",
    "brake_disc_temp_est_rr": "estimate computed by the brake ECU from braking energy",
    "engine_speed": "crankshaft position sensor; quantisation dominates",
    "odometer": "integrated distance kept by the instrument cluster",
    "ambient_temp": "fixed for the simulated day (spec section 3)",
    "eps_temperature": "nominal in v1.0 (spec section 3): the day's ambient, no EPS thermal model",
}

SENSORS_LAYOUT = Layout(
    structural={},
    parameters=frozenset({"noise_clip_sigma", "noise_block_duration", *NOISY_SIGNALS}),
)

PLAUSIBILITY_LAYOUT = Layout(
    structural={},
    parameters=frozenset(
        {
            "disc_lr_spread_rel_max",
            "disc_lr_spread_abs_max",
            "disc_front_rear_ratio_min",
            "disc_front_rear_ratio_max",
            "disc_ratio_window",
            "disc_ratio_min_rear_rise",
            "coolant_rate_max",
            "coolant_band_max",
            "approach_decel_tolerance",
        }
    ),
)

# Delivery defects injected by the transport (FR-17), as probabilities per message; the simulated
# start date (structure: an ISO date as text).
TRANSPORT_RATES = ("gap_rate", "duplicate_rate", "reorder_rate")
STREAM_LAYOUT = Layout(structural={("start_date",): str}, parameters=frozenset(TRANSPORT_RATES))


DIAGNOSTICS_LAYOUT = Layout(structural={}, parameters=frozenset({"confirmation_cycles"}))


@cache
def van_model() -> Config:
    """The repository's vehicle model, loaded and validated on first use (never at import)."""
    return load_van_model()


@cache
def sensors() -> Config:
    return load_sensors()


@cache
def plausibility() -> Config:
    return load_plausibility()


@cache
def diagnostics() -> Config:
    return load_diagnostics()


@cache
def stream_config() -> Config:
    return load_stream_config()


def load_van_model(path: Path | None = None) -> Config:
    config = load_config(path or config_path("van_model.yaml"), VAN_MODEL_LAYOUT)
    _check_drive_axle(config)
    _check_gear_schedule(config)
    _check_brakes(config)
    _check_disc_cooling(config)
    _check_tyres(config)
    _check_coolant(config)
    _check_ecu(config)
    return config


def load_sensors(path: Path | None = None) -> Config:
    config = load_config(path or config_path("sensors.yaml"), SENSORS_LAYOUT)
    _check_noise(config)
    return config


def load_diagnostics(path: Path | None = None) -> Config:
    """diagnostics.yaml; confirmation_cycles a whole number of trips, at least 1."""
    config = load_config(path or config_path("diagnostics.yaml"), DIAGNOSTICS_LAYOUT)
    cycles = config.value("confirmation_cycles")
    if not (isinstance(cycles, int) and cycles >= 1):
        raise ConfigError("diagnostics.yaml: confirmation_cycles must be a whole number >= 1")
    return config


def load_plausibility(path: Path | None = None) -> Config:
    config = load_config(path or config_path("plausibility.yaml"), PLAUSIBILITY_LAYOUT)
    if not config.value("disc_front_rear_ratio_min") < config.value("disc_front_rear_ratio_max"):
        raise ConfigError("plausibility.yaml: disc_front_rear_ratio_min must be below the maximum")
    windows = config.si("disc_ratio_window") / AGGREGATION_WINDOW
    if not (windows >= 1 and windows == round(windows)):
        raise ConfigError(
            "plausibility.yaml: disc_ratio_window must be a whole number of "
            f"{AGGREGATION_WINDOW} s telemetry windows (the stream check averages whole windows)"
        )
    return config


def load_stream_config(path: Path | None = None) -> Config:
    """stream.yaml; every transport rate a probability in [0, 1]; the start date YYYY-MM-DD."""
    config = load_config(path or config_path("stream.yaml"), STREAM_LAYOUT)
    for name in TRANSPORT_RATES:
        if not 0 <= config.value(name) <= 1:
            raise ConfigError(f"stream.yaml: {name} must lie between 0 and 1")
    start_date(config)
    return config


def parse_date(text: str) -> datetime.date:
    """A YYYY-MM-DD calendar date (the extended ISO 8601 form only: date.fromisoformat alone also
    takes 20260105); ValueError otherwise. Shared by stream.yaml and the command line."""
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        raise ValueError(f"must be YYYY-MM-DD, got {text!r}")
    try:
        return datetime.date.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"{text!r} is not a date") from error


def start_date(config: Config) -> datetime.date:
    """The simulated start date of stream.yaml, a YYYY-MM-DD date."""
    try:
        return parse_date(config.structure[("start_date",)])
    except ValueError as error:
        raise ConfigError(f"stream.yaml: start_date {error}") from error


def _check_noise(config: Config) -> None:
    """A positive clip and sigmas; the noise block a positive whole number of physics steps."""
    for name in ("noise_clip_sigma", *NOISY_SIGNALS):
        if not config.value(name) > 0:
            raise ConfigError(f"sensors.yaml: {name} must be positive")
    steps = config.si("noise_block_duration") / PHYSICS_DT
    if not (steps >= 1 and abs(steps - round(steps)) <= 1e-9):
        raise ConfigError(
            "sensors.yaml: noise_block_duration must be a positive whole number of physics steps"
        )


def _check_drive_axle(config: Config) -> None:
    axle = config.structure[("drive_axle",)]
    if axle not in DRIVE_AXLES:
        raise ConfigError(f"van_model.yaml: drive_axle must be one of {DRIVE_AXLES}, got {axle!r}")


def _check_brakes(config: Config) -> None:
    """Pressure = gain * F_brake / reference mass is non-negative for a non-negative force."""
    for name in ("brake_pressure_gain", "brake_reference_mass"):
        if not config.value(name) > 0:
            raise ConfigError(f"van_model.yaml: {name} must be positive")


def _check_disc_cooling(config: Config) -> None:
    """Heat capacities positive; 1/tau = (1/tau_standstill) * (1 + v / v_c) needs
    0 < tau_reference < tau_standstill and a positive reference speed, so that v_c > 0."""
    for name in ("disc_heat_capacity_front", "disc_heat_capacity_rear"):
        if not config.value(name) > 0:
            raise ConfigError(f"van_model.yaml: {name} must be positive")
    if not config.value("disc_cooling_reference_speed") > 0:
        raise ConfigError("van_model.yaml: disc_cooling_reference_speed must be positive")
    reference = config.value("disc_cooling_tau_reference")
    if not 0 < reference < config.value("disc_cooling_tau_standstill"):
        raise ConfigError(
            "van_model.yaml: expected 0 < disc_cooling_tau_reference "
            "< disc_cooling_tau_standstill (discs cool faster when moving)"
        )


def _check_tyres(config: Config) -> None:
    """Target T_a + rise * min(1, v / reference speed) and the first-order step need a positive
    time constant and reference speed and a non-negative rise; every drawn cold pressure must be
    positive."""
    for name in ("tyre_thermal_tau", "tyre_warmup_reference_speed"):
        if not config.value(name) > 0:
            raise ConfigError(f"van_model.yaml: {name} must be positive")
    if not config.value("tyre_warmup_rise") >= 0:
        raise ConfigError("van_model.yaml: tyre_warmup_rise must not be negative")
    if not config.value("tyre_pressure_nominal") - config.value("tyre_pressure_wheel_spread") > 0:
        raise ConfigError(
            "van_model.yaml: tyre_pressure_nominal minus tyre_pressure_wheel_spread must be "
            "positive (every drawn cold pressure)"
        )


def _check_coolant(config: Config) -> None:
    """Target thermostat + load_rise * pedal / 100 and the first-order step need a positive time
    constant and a non-negative load rise; the engine-off cooling a positive time constant."""
    for name in ("coolant_warmup_tau", "coolant_cooldown_tau"):
        if not config.value(name) > 0:
            raise ConfigError(f"van_model.yaml: {name} must be positive")
    if not config.value("coolant_load_rise") >= 0:
        raise ConfigError("van_model.yaml: coolant_load_rise must not be negative")


def _check_ecu(config: Config) -> None:
    """Slip ratios in (0, 1); yaw error threshold and the two speed guards positive (the slip
    ratio divides by max(reference speed, ecu_reference_speed_min))."""
    for name in ("abs_slip_threshold", "tcs_slip_threshold"):
        if not 0 < config.value(name) < 1:
            raise ConfigError(f"van_model.yaml: {name} must lie between 0 and 1")
    for name in ("esc_yaw_error_threshold", "ecu_reference_speed_min", "ecu_slip_speed_min"):
        if not config.value(name) > 0:
            raise ConfigError(f"van_model.yaml: {name} must be positive")


def _check_gear_schedule(config: Config) -> None:
    """Ratios strictly decreasing; an upshift never lands below the downshift speed (no hunting)."""
    ratios = config.value("gear_overall_ratios")
    if not isinstance(ratios, list) or len(ratios) < 2:
        raise ConfigError("van_model.yaml: gear_overall_ratios must list at least two gears")
    if any(ratio <= 0 for ratio in ratios) or any(b >= a for a, b in pairwise(ratios)):
        raise ConfigError("van_model.yaml: gear_overall_ratios must be positive and decreasing")
    upshift = config.value("upshift_speed")
    downshift = config.value("downshift_speed")
    idle = config.value("idle_speed")
    smallest_step = min(b / a for a, b in pairwise(ratios))
    after_upshift = upshift * smallest_step
    if downshift > after_upshift - config.value("shift_margin"):
        raise ConfigError(
            f"van_model.yaml: downshift_speed {downshift} rpm is not at least shift_margin below "
            f"the engine speed after the largest upshift step ({after_upshift:.0f} rpm): "
            "the gear schedule would hunt"
        )
    if not idle < downshift < upshift < config.value("engine_speed_max"):
        raise ConfigError(
            "van_model.yaml: expected idle_speed < downshift_speed < upshift_speed "
            "< engine_speed_max"
        )
