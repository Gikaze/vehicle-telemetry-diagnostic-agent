# Fleet simulator — specification

The simulator plays the role of a fleet of connected Nordwind vans. Its job is to exercise the pipeline and the
agent with data that is **physically plausible and internally consistent**, so that anomaly rules, diagnostic
reasoning and fleet statistics are tested against something that behaves like real vehicles.

Requirements covered: FR-01, FR-02, FR-03, FR-16, FR-17, FR-18, NFR-15.

## 1. Fidelity principle

**Faithful for what we test, simple for everything else.** The simulator focuses on chassis signals (braking,
vehicle dynamics, steering, tyres) with simplified powertrain signals. Every model is low-order (kinematics,
single-track "bicycle" model, first-order thermal models). Values are **plausible, not calibrated**: they rely on
general public knowledge and are documented as assumptions (section 8). No real manufacturer data is used.

Out of scope for v1.0: multibody dynamics, detailed tyre models (e.g. Pacejka), load transfer, suspension,
parking brake, gearbox, lighting, body, battery, GNSS.

## 2. Architecture

```text
 drive profile ──► vehicle model (10 Hz) ──► sensor layer ──► fault overlay ──► aggregator ──► transport
 (segments,         speed, accel, yaw,       noise,            scenario          10 s windows    sequence,
  seeded RNG)       thermal states            quantisation      faults            + events        gaps, dups
```

- **Drive profile:** a trip is a sequence of segments (urban, rural, downhill, stop), each with a target speed and
  duration drawn from random streams derived from one root seed: each vehicle has its own streams, keyed
  by its ID, so the same seed gives the same trip and adding a vehicle does not change the other
  vehicles' trips (FR-02).
- **Vehicle model:** true physical states updated every 0.1 s, carried by the fleet loop across trips and days
  (section 4, Sampling).
- **Sensor layer:** converts true states into measured signals in catalogue units: Gaussian noise clipped at
  `noise_clip_sigma` for the noisy signals (`simulator/config/sensors.yaml`), then quantisation to the catalogue
  resolution and saturation to its range. Noise comes from each vehicle's own stream per day and trip, drawn in
  blocks.
- **Fault overlay:** modifies states or signals when a scenario is active.
- **Aggregator:** summarises each 10 s window and emits immediate event messages.
- **Transport:** adds sequence numbers and realistic delivery defects, then publishes (Kinesis locally,
  IoT Core in the demo).

## 3. Signal catalogue (FR-16)

The catalogue lives in `simulator/catalogue.yaml` and is the **single source of truth**: the telemetry JSON
schema is generated from it, and tests check every emitted value against it. Each entry defines: name, unit,
physical range, resolution, source ECU, invalid value, and whether it is modelled dynamically in v1.0; a boolean
may also be marked `event`, so that its rising edge is sent at once as an event message (section 5).

| Group (source ECU) | Signals | v1.0 behaviour |
| --- | --- | --- |
| Braking (ABS/ESC) | `wheel_speed_{fl,fr,rl,rr}`, `vehicle_ref_speed`, `brake_pedal_pressed`, `master_cyl_pressure`, `abs_active`, `esc_active`, `tcs_active`, `brake_disc_temp_est_{fl,fr,rl,rr}` | Dynamic |
| | `brake_pad_wear_warning`, `brake_fluid_level_warning` | Static unless a scenario sets them |
| Vehicle dynamics (ESC sensor cluster) | `accel_long`, `accel_lat`, `yaw_rate` | Dynamic |
| Steering (angle sensor, EPS) | `steering_wheel_angle`, `steering_wheel_rate`, `driver_torque`, `eps_assist_torque` | Dynamic |
| | `eps_temperature`, `eps_derating_active`, `sas_calibrated` | Nominal in v1.0 (reserved for future scenarios) |
| Tyres (TPMS) | `tyre_pressure_{fl,fr,rl,rr}`, `tyre_temp_{fl,fr,rl,rr}` | Dynamic |
| Powertrain (simplified) | `engine_speed`, `coolant_temp`, `accel_pedal_position` | Dynamic |
| Context | `odometer` | Dynamic |
| | `ambient_temp` | Fixed per simulated day |
| Diagnostics | `dtcs[]` per ECU: code + status bits (`test_failed`, `pending`, `confirmed`, `warning_indicator`) | Set by fault overlay, with debounce (section 6) |

Disc temperature is an **estimate** computed by the braking ECU from braking energy, as in real vehicles —
not a direct measurement. Powertrain fault codes use the public, standardised OBD-II P-codes (e.g. P0117);
chassis codes are manufacturer-specific in practice, so the simulator uses **fictional Nordwind codes**.

## 4. Vehicle model and couplings

Updated every `DT = 0.1 s`. Parameters (wheelbase, track, steering ratio, thermal constants) live in a per-model
configuration, with small per-vehicle variation so no two vans are identical.

**Sampling.** The fleet loop (`simulator/src/simulator/fleet_state.py`) emits one sample per step `k` of each
vehicle with a trip in progress, describing `t_k`, the start of the step. Instantaneous states are their values
at `t_k`: speed, wheel speeds, yaw rate, lateral acceleration, steering angle, temperatures, pressures,
odometer. Quantities over the step are held over `[t_k, t_k + DT)`: the longitudinal acceleration (the actual
`(v_(k+1) − v_k) / DT`), steering rate and torques, master cylinder pressure and brake switch, accelerator pedal,
gear and engine speed (the gear selected from `v_k` with step `k`'s rear slip). The thermal laws give end-of-step
values; the sample takes the value at `t_k`, and the value after a trip's last step goes into the parked state
(ignition off, not emitted). A trip starts on the step grid at `floor(shift_start / DT)`, each later one at the
step after the previous ignition off plus `floor(break / DT)`, so never later than the continuous day plan.

**Speed planning** (`simulator/src/simulator/profile/speed_plan.py`, parameters in `drive_profile.yaml`). The
driver plans a reference speed along the road: `v_ref(s)` is the lowest of the segment target speed, the curve
speed inside a curve, `sqrt(v_c² + 2 · approach_decel · (s_c − s))` for each constraint ahead, and the pull-away
ramp `sqrt(v_0² + 2 · pull_away_accel · (s − s_0))`. Constraints are curve starts (curve speed), stops (0) and
segment boundaries towards a lower speed. The ramp restarts from the current speed when a curve ends or a segment
begins, and from 0 when a stop is released. On an approach (an envelope is the lowest term) the command is the
constant deceleration that meets the constraint from the current state, `−(v² − v_c²) / (2 · (s_c − s))`, so stops
are met at their position. Otherwise it is `a_ref + speed_tracking_gain · (v_ref − v)` (gain 0.5 1/s), with
`a_ref = pull_away_accel · min(v / v_ref, 1)` on the ramp and 0 on a constant limit. The active term is chosen one
step ahead. The command is clipped to `[−decel_service_max, min(accel_max, engine power limit)]`; the brakes or
the engine supply what gravity, rolling resistance, drag and engine drag do not.

**Reference point:** the centre of the rear axle. The speed `v`, the road curvature `κ` and the curve speed law
`v_c = sqrt(a_lat,curve · R)` are taken there; the kinematic single-track model then gives the road-wheel angle
`δ = atan(L · κ)` (no tyre slip angles at low lateral acceleration).

| Signal | Law | Coupled to |
| --- | --- | --- |
| Speed `v` | Tracks the planned reference speed (Speed planning, above) with bounded acceleration and deceleration; `v ≥ 0` | Drive profile |
| Longitudinal accel | Derivative of `v` | Speed |
| Brake pressure, pedal | Non-zero when deceleration exceeds what drag and engine braking provide | Longitudinal accel |
| Steering wheel angle and rate | Angle `i_s · δ` (`i_s` steering ratio); rate = angle change over the step / `DT`, like the longitudinal acceleration | Road curvature |
| Yaw rate | Single-track model: `v · tan(δ) / L = v · κ` at low lateral acceleration (`δ` road-wheel angle, `L` wheelbase) | Speed, steering angle |
| Lateral accel | `v · yaw_rate`, sensor at the reference point (section 8) | Speed, yaw rate |
| Wheel speeds | Kinematic single track: rear wheels `v ∓ yaw_rate · track / 2`, front wheels `sqrt((v ∓ yaw_rate · track / 2)² + (yaw_rate · L)²)` (outer wheels faster, front axle on a wider radius); times `1 + slip`, with a linear slip per axle `F_x / (C · F_z)` (static axle loads from the payload; braking split by `front_brake_share`, traction and engine drag on the rear axle); read by the ECU with the nominal tyre radius (a van's tyre radius bias shows in every reading); plus sensor noise | Speed, yaw rate, brake and engine forces, payload |
| Odometer | Distance read from the two rear wheels (their mean speed is `v` in a curve), with the rear slip and the tyre radius bias; starts from a per-vehicle reading | Speed, slip |
| Reference speed | **Estimated from measured wheel speeds** (not copied from true `v`), as an ESC does: each wheel brought to the rear axle centre (front wheels × `cos δ`, `δ` from the measured steering angle, then `± yaw_rate · track / 2` from the measured yaw rate); the fastest corrected wheel while the brake pedal is pressed, the front (non-driven) mean otherwise | Wheel speeds, yaw rate, steering angle, brake switch |
| ABS, TCS, ESC flags | Computed by the brake ECU from the measured signals: ABS (pedal pressed) when a wheel is below the reference speed, TCS (pedal released) when a rear wheel is above it, both by more than `ecu_slip_speed_min` **and** a slip ratio over `max(v_ref, ecu_reference_speed_min)` above its threshold; ESC when `|yaw_rate − v_ref · tan δ / L|` exceeds `esc_yaw_error_threshold` above `ecu_reference_speed_min` | Reference speed, wheel speeds, yaw rate, steering angle |
| Disc temperature (×4) | First-order: heats in proportion to braking energy shared per axle (none on a step at rest), cools exponentially towards ambient with `1/τ` affine in the step's mean speed, the same `τ` on the four discs; exact update over each step with power and `τ` held | Brake force, speed, ambient |
| Tyre temperature and pressure (×4) | Temperature: first-order towards `T_a + rise · min(1, v / v_ref)` (`v` the step's mean speed), exact update over each step, one temperature for the four tyres. Pressure: ideal gas at constant volume on absolute pressure, from each wheel's cold pressure set at 20 °C | Speed, ambient |
| Coolant temperature | First-order towards the regulated temperature `thermostat + load_rise · pedal / 100` (90 to 94 °C), one time constant for warm-up and tracking in the band, exact update over each step; the engine runs for the whole trip | Engine running time, load (pedal) |
| Engine speed | Rear wheel rotation (speed, rear slip, the vehicle's tyre radius) times the overall ratio of the gear; the schedule selects first gear at rest and shifts at most once per step, up above `upshift_speed`, down below `downshift_speed`; idle at rest, never below idle (clutch slipping when pulling away) | Speed, slip, gear |
| Accelerator pedal | Traction power over the rated power, `F_trac · max(v, v_min) / P_max`, 0 with the engine dragging | Traction force, speed |
| Steering torques | Driver torque and assist torque grow with steering rate and lateral acceleration | Steering, lateral accel |

## 5. Telemetry format and transmission (FR-01, FR-17)

**Edge aggregation.** Physics runs at 10 Hz; sending raw samples to the cloud would be costly and unrealistic.
Every 10 seconds the simulator emits one **periodic message** per vehicle with, per signal, `mean`, `min`, `max`
and `last` (counters such as ABS activations for brief events). Urgent changes — an ESC intervention, a new
DTC — are sent immediately as **event messages**.

Windows follow each trip (`simulator/src/simulator/aggregator.py`): the first starts at the trip's first step,
each later one 10 s (100 steps) after the previous one, and the last window of a trip holds the remaining 0.1
to 10 s, its length given by `window_s`. Nothing is sent while a vehicle is parked. Statistics are taken on the
emitted (measured) samples:

- numeric signals: `min`, `max` and `last` are samples of the window; `mean` is the mean of the samples' grid
  indices (`(value − offset) / resolution`) rounded half to even, so every statistic lies on the catalogue grid
  and within its range. A sample at the signal's invalid value stays out of `mean`, `min` and `max`; `last` is
  the last sample as read, invalid or not; a window without a valid sample reports the invalid value for all
  four. No v1.0 sample is invalid (readings saturate at the range bounds); the rule is in place for sensor
  faults;
- boolean signals: `last`, and `count`, the rising edges (false to true) between consecutive samples of the
  trip; the value before a window's first sample is the previous window's last one, and a trip's first sample
  is never an edge.

Event messages: a rising edge of a boolean marked `event` in the catalogue (`abs_active`, `esc_active`,
`tcs_active` in v1.0; warning lamps and `sas_calibrated` are not event signals in v1.0) is sent at
the step where it is seen, with `trigger: {signal, value: true}`. These are the same edges `count` counts, so
a trip's first sample never sends one. Within a step, a vehicle's events come before the periodic message of a
window that closes at that step, which counts the same edges. No event is sent in a normal v1.0 stream (section
8: ABS, TCS and ESC never intervene); DTC events come with the fault overlay (section 6).

**Fault codes.** Every periodic message carries `dtcs` after `signals`, always present: the codes that failed at
least once in the run, with their status after the window's last step, in catalogue order; an empty list
without codes. An entry holds `code`, `ecu`, `test_failed`, `pending`, `confirmed`, `warning_indicator`,
`failed_cycles` and `first_failed`, the time of the first failed report (same time stamp form as
`window_start`). At a step where one of the four status bits of a code changes (not `failed_cycles` alone), a
**DTC event** is sent with `trigger: {signal: "dtcs", dtc: <entry>}`, the code's status after that step, and the
same `window_start` and `window_s` rules as the other events. Within a step, a vehicle's boolean-edge events
come first, then its DTC events in catalogue order, then the periodic message of a window that closes at that
step. A normal v1.0 stream (no fault scenario) sends no DTC event, and every `dtcs` is empty. The schema
(`simulator/schema/telemetry.schema.json`) defines one entry per code of the catalogue's `diagnostics` section;
uniqueness and order of the codes are guaranteed by the simulator, not by the schema. `schema_version` stays 1:
no version of the format has been released yet.

**Message envelope.** Every message carries `message_type` (`periodic` or `event`), `schema_version`,
`vehicle_id`, `seq` (monotonic sequence counter), `window_start` and `window_s`, similar in spirit to end-to-end
protection counters on vehicle networks. For an event, `window_start` is the time of the sample where the edge
is seen and `window_s` is 0.1, the physics step that sample describes (section 4).

**Time and serialisation.** Simulated time counts fleet steps from midnight (UTC) of the start date in
`simulator/config/stream.yaml`; a step becomes a time stamp in whole milliseconds (`step × 100`), ISO 8601
UTC such as `2026-01-05T06:00:37.000Z`, never through float seconds (`simulator/src/simulator/clock.py`). A
message is one compact JSON object (`simulator/src/simulator/serialise.py`): envelope keys in the order above,
then `signals` (in catalogue order; `mean`, `min`, `max`, `last` or `last`, `count`) and `dtcs` (entry keys in
the order above), or `trigger`; numbers as the shortest decimal that reads back to the same float, `window_s`
from the whole number of steps (0.3, not 0.30000000000000004); no NaN. The same seed gives the same bytes on the
same machine and numpy build; the partition key of a message is its vehicle ID.

**Delivery realism.** The transport layer injects, at configurable rates: gaps (e.g. tunnels), duplicates and
out-of-order delivery. The pipeline must ingest idempotently: a duplicate never creates a second measurement,
and a gap is detectable from the sequence counter.

Each vehicle has one sequence counter per run, from 0, shared by all message types
(`simulator/src/simulator/transport.py`). `seq` is assigned before any defect, so a lost message leaves a gap.
Each message then takes three uniform draws from the vehicle's `TRANSPORT` stream, always in the order gap,
duplicate, reorder, so changing one rate never moves another rate's decisions; the rates are in
`simulator/config/stream.yaml`, all 0 by default. A lost message is not delivered; a duplicate is delivered twice
in a row with the same `seq`; a reordered message is held, one at a time per vehicle, and delivered right after
the vehicle's next delivered message, or when its trip's last record arrives if none is delivered before. A
vehicle's defects depend only on the root seed, its ID and its own messages.

**Publishing.** The delivered messages go to standard output or a file as JSON Lines, or to a Kinesis stream
(`simulator/src/simulator/publishers.py`). The Kinesis publisher only targets a local emulator: its endpoint,
`AWS_ENDPOINT_URL`, must be `http(s)://localhost` or `127.0.0.1`, and its credentials come from
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` only, never from a profile or a `~/.aws` file; both checks run
before any client is created. Requests stay within the PutRecords limits (500 records, 10 MiB including
partition keys); records the service fails are sent again, up to 5 attempts, then the run fails. PutRecords
does not keep order, and a retried record lands after records sent later: a consumer must order a vehicle's
messages by `seq`.

**Message identity.** `seq` restarts at 0 on every run. Within a run, a message is identified by `vehicle_id`,
`message_type` and `window_start`, and an event also by `trigger.signal`, a DTC event also by `trigger.dtc.code`
(several events can share a step). Nothing in the envelope tells two runs apart: two runs over the same start
date, whatever their seeds, produce the same identities. How the M2 pipeline keeps runs apart for idempotent
ingestion is left to M2. `seq` orders a vehicle's messages and shows gaps within a run.

**Running the stream.** `vtda-simulator` (`simulator/src/simulator/cli.py`, `make stream`) takes every setting
as an argument or an environment variable (`.env.example`), the argument winning: seed, fleet size, days, target
(`stdout`, `file` or `kinesis`), output file, stream name, mode, start date (default: `start_date` of
`stream.yaml`), a message limit and the fault scenarios (section 6, default none): `--scenario NAME`, repeatable,
or `SIM_SCENARIOS`, a comma-separated list; an empty name is refused, and any `--scenario` replaces the variable
as a whole. The scenarios are loaded and resolved against the fleet with the seed before anything is published.
The transport rates are read from `stream.yaml` only. In `batch` mode the messages are published as fast as they
are made; in `paced` mode the messages of a fleet step are published when the wall time since the first
published step reaches the simulated time between them, parked periods included, and standard output or the
file is flushed after each step's messages. The exit code is 0 for a complete run, 2 for a refused setting or
configuration (nothing is published) and 1 for a publication that fails during the run.

## 6. Fault models (FR-02)

Faults are overlays on the normal model, activated by scenario files in `simulator/scenarios/` with a start time,
target vehicles and parameters.

| Scenario (v1.0) | Signature | Use case |
| --- | --- | --- |
| `caliper_drag` | One wheel's disc temperature rises more at each braking and cools less; other wheels unaffected | 1 |
| `coolant_sensor_short` | Coolant sensor circuit shorted to ground: low voltage on an NTC sensor reads as a very high temperature, so the value jumps to a stuck high reading faster than physically possible; DTC P0117 (circuit low) set | 2 |
| `batch_defect` | `caliper_drag` occurs with a higher probability on one production batch | 3 |

Reserved for after v1.0: steering angle sensor offset, EPS thermal derating, slow tyre leak, pad wear.

### Scenario files

Faults act at one of two levels, and the scenario file says which:

- **physical:** a model parameter changes (e.g. extra drag torque on one brake), and the symptoms emerge
  through the vehicle model — temperature, slight deceleration, everything stays consistent;
- **sensor:** the measured value is replaced (stuck, offset, short) and a DTC is set, while the true physical
  state continues unchanged.

A scenario is one file, `simulator/scenarios/<name>.yaml` (`simulator/src/simulator/scenarios.py`), loaded like
the configuration files: a declared structure per scenario, unknown keys refused, and every parameter as
`{value, unit, rationale}`. Its fields:

- `name`, equal to the file stem; it selects the effect (the three scenarios above);
- `level`, `physical` or `sensor`, which must match the effect;
- `targets`: `{vehicles: [...]}`, or for `batch_defect` `{batch, probability, other_batches_probability}`;
- `start` as `{day, time: "HH:MM"}`, simulated UTC with day 0 the start date (section 5), and an optional `end`
  of the same form, after `start` (absent: until the end of the run);
- `params`, and `expected_signature`, text for documentation only: the rules the scenario tests check live in
  the tests.

The committed `caliper_drag.yaml`:

```yaml
# Fault scenario (docs/simulator-spec.md, section 6): a dragging brake caliper on one wheel.
name: caliper_drag
level: physical
targets:
  vehicles:
    - VAN-042
start:
  day: 0
  time: "08:00"
params:
  wheel: fl
  drag_torque:
    value: 40
    unit: Nm
    rationale: >-
      Residual torque of a caliper whose piston or slide pins stick, leaving the pads in light
      contact with the disc. An order of magnitude chosen so the signature is clear while the van
      still drives normally, not a measured value: on the 0.35 m tyre it is a resisting force of
      114 N, about 14 % of the laden cruise resistance at 90 km/h (aerodynamic drag about 510 N
      plus rolling resistance about 320 N), or 0.035 to 0.05 m/s2 of deceleration (laden to empty).
expected_signature: >-
  brake_disc_temp_est_fl rises above brake_disc_temp_est_fr whenever the van moves, and cools less
  while it drives; the other wheels are unaffected.
```

`batch_defect.yaml` has the same `params` and targets a production batch, with `probability` (0.6) and
`other_batches_probability` (0.04) as parameters under `targets`.

**Activation.** A fault is active from the first fleet step at or after `start` up to the step before `end`.
A vehicle parked at `start` gets it from its next trip. Faults change no plan, route or schedule.

**Caliper drag** (`caliper_drag`, `batch_defect`; `simulator/src/simulator/faults.py`). Params: `wheel` and
`drag_torque`. While the wheel turns over a step (not on a step held at a stop or at rest at both ends), the
drag is a resisting force `F_d = drag_torque / r`, with `r` the vehicle's drawn tyre radius. It enters the
longitudinal force balance of its axle, so through the existing laws the traction rises and the friction brake
force falls by `F_d`. It also adds `brake_energy_to_disc · F_d · step distance / DT` to that disc's heating power.
The planner sets the acceleration, so the speed profile is unchanged except where the engine power limit binds:
`F_d` counts against the power cap like the other resistances, and the van accelerates `F_d / m` (0.035 to
0.05 m/s² for 40 N·m) less on those steps only, so the traction power never exceeds `engine_power_max`. The cap
binds in normal driving: a laden van pulling away at 1.2 m/s² needs 91.9 kW at 20 m/s and 119.3 kW at 25 m/s,
against 100 kW (`tests/unit/simulator/test_drive.py`). With the committed 40 N·m on the nominal 0.35 m tyre,
`F_d` = 114 N, about 1.5 kW into the disc at 15 m/s, for a steady rise of 77 K above the other front disc
(`tests/unit/simulator/test_thermal.py`). The rise grows with speed: 88 K at the 90 km/h cruise of the rural
segments.

**Coolant sensor short** (`coolant_sensor_short`). Param: `stuck_value` (140 °C, above any reading of the model
and inside the catalogue range, on its grid). From activation, the emitted `coolant_temp` is exactly
`stuck_value`, with no noise. The value is replaced after the sensor layer, whose noise draws are still consumed,
so no other reading moves. The true coolant state, its laws and the parked cool-down are unchanged. The P0117
monitor fails while the short is active (fault code status, below).

**Targets and seeds.** For `batch_defect`, each vehicle takes one uniform draw in [0, 1) from its `SCENARIO`
stream, indexed by the BLAKE2b key of the scenario name. The draw depends only on the root seed, the vehicle ID
and the scenario name, so adding or removing another scenario or vehicle never changes it. A vehicle of the
target batch is affected when its draw is below `probability`, any other vehicle when it is below
`other_batches_probability`; the affected vehicles are a function of the seed only. Selected scenarios act on
disjoint vehicles: a target vehicle or batch outside the fleet, a scenario selected twice, or a vehicle that
two scenarios act on (checked after the batch draws) is refused. A combination accepted with
one seed can therefore be refused with another; the error names the vehicle and the two scenarios. With seed 42
the three committed scenarios act on disjoint vehicles over the 100-vehicle fleet
(`tests/unit/simulator/test_scenarios.py`).

Parameters of each scenario are tuned so its signature appears within the scenario window; the scenario
test checks it does.

### Fault code status (FR-18)

Each fault code carries a subset of the UDS (ISO 14229) DTC status byte. The simulator does **not** implement
UDS services (no request/response, sessions or freeze frames); it only adopts the status semantics.

Structure, similar in spirit to a diagnostic event manager:

1. **Monitors** check fault conditions at each simulation step and report *failed* or *passed*.
2. A **fault manager** receives these reports, applies the cycle-based debounce and maintains each code's
   status bits.
3. Every status change is sent as an event message; periodic messages carry the current status of all codes.

The pipeline stores codes with their status, and the agent's vehicle data tool returns them with the signals
(code, ECU, status bits, first occurrence, number of failed cycles). This lets the agent distinguish a new
fault (pending), a persistent fault (confirmed and currently failing) and an intermittent fault (confirmed but
not currently failing).

| Bit | Name | Simulator behaviour |
| --- | --- | --- |
| 0 | `testFailed` | Set while the fault condition is present in the current monitoring sample |
| 2 | `pendingDTC` | Set when the fault occurred in the current or previous operation cycle; cleared after one full cycle without failure |
| 3 | `confirmedDTC` | Set after the fault occurred in N operation cycles (configurable, default 2); stays set until cleared |
| 7 | `warningIndicatorRequested` | Set with `confirmedDTC` for faults configured to request a warning lamp |

An operation cycle is one trip (ignition on to ignition off). Status changes are sent as event messages.
Confirmation thresholds are simulator parameters, not values taken from any real vehicle.

**Codes and the fault manager** (`simulator/src/simulator/diagnostics.py`). The codes are the `diagnostics`
section of `simulator/catalogue.yaml`: per code `code`, `ecu`, `description` and `warning_indicator`. v1.0 has
one, P0117 (`ecm`, engine coolant temperature sensor circuit low, warning lamp requested). Each code has a
monitor, which reports at every step of a trip for every vehicle driving: P0117 fails while the coolant sensor
short is active and passes otherwise. The fault manager keeps, per vehicle and code, a state carried across trips
and days, and never resets it:

- `test_failed` is the last report, kept between trips (not reset at ignition);
- at the first failed report of a cycle, `failed_cycles` (cumulative, never decreases) grows by one, `pending` is
  set, and `first_failed` takes the time of that report if it has none (never changed after);
- `confirmed` is set at the report that brings `failed_cycles` to `confirmation_cycles`
  (`simulator/config/diagnostics.yaml`, 2 trips). The failed cycles need not be consecutive, and `confirmed` is
  never cleared in v1.0;
- `warning_indicator` is `confirmed` for a code whose `warning_indicator` flag is set;
- `pending` is cleared at the last step of a cycle without a failed report;
- a code is reported from its first failed report for the rest of the run.

A code failed in one cycle is therefore pending, not confirmed. Failed in N cycles, it is confirmed, with the
warning when the flag is set, and a clean cycle clears only `pending`.

## 7. Verification (NFR-15)

1. **Catalogue conformity:** every emitted value respects its range and resolution; periodic messages respect
   the 10 s cadence (unit tests).
2. **Physical invariants** (property-based tests with Hypothesis, over many random trips), for example:
   - stationary vehicle: all wheel speeds and yaw rate are zero;
   - no braking and stationary: disc temperatures never increase;
   - normal operation: coolant temperature rate of change stays below a defined bound;
   - acceleration stays within the bounds of the vehicle model;
   - lateral acceleration ≈ speed × yaw rate, within tolerance;
   - without an injected fault, the two discs of an axle stay within a left/right spread bound, and the
     front/rear ratio of the axle mean rises above ambient, averaged over a window once the rear rise exceeds a
     threshold, stays within its bounds (`plausibility.yaml`; section 8).
3. **Normal-stream test:** 100 vehicles × 24 simulated hours produce **zero** anomalies (false-positive check,
   shared with FR-06). Until the FR-06 rules exist (M3), an anomaly is what the provisional stream check
   (`simulator/src/simulator/plausibility.py`) reports on the parsed messages: a statistic outside its catalogue
   range or grid, or at its invalid value; more rising edges than half a window's samples; a left/right disc
   spread, a front/rear disc ratio (over `disc_ratio_window` in whole 10 s windows), a coolant step between
   consecutive windows or a coolant maximum beyond the `plausibility.yaml` bounds, each widened by the
   measurement error of the emitted statistic. The check keeps a bounded state per vehicle, never a whole trip.
   `make test-24h` runs it (`tests/slow/test_fleet_run.py`, seed 42): every delivered message is validated
   against the committed schema and checked, and the test prints a summary (commit, counts, stream SHA-256,
   stage times, peak memory); `UNTIL=HH:MM` stops day 0 at that time, `VEHICLES=n` changes the fleet size.
4. **Scenario tests:** each fault model produces its expected signature, and only that one.
5. **Expert review:** a plot of one simulated vehicle-day (speed, accelerations, temperatures, pressures) is
   published in `docs/assets/` and reviewed by a domain expert before v1.0. `make vehicle-day` runs one fleet
   day (10 vans, seed 42), checks that every van's last ignition off is at or before `shift_end_latest`, that no
   trip overruns its plan by more than `trip_overrun_bound` and that no emitted value is NaN, and plots VAN-001's
   day to `docs/assets/m1-vehicle-day.png`: a full-day overview and two 3-minute zooms (hottest front disc, a
   delivery stop of that trip).

## 8. Assumptions and limits

- Parameter values are indicative orders of magnitude for a light commercial van, chosen from general public
  knowledge; they are listed with their rationale in `simulator/config/` and are not calibrated against any
  real vehicle.
- **Duty cycle and terrain.** A van-day is a regional delivery round: the shift starts between 06:30 and 07:30
  and ends between 16:00 and 18:30, in simulated UTC (the clock of section 5), with 4 to 6 trips and a lunch
  break; urban segments end in a delivery stop with probability 0.7. Over the 10 vans of `make vehicle-day`
  (seed 42; true distance from the day summary in `simulator/src/simulator/fleet_day.py`), a van drives 324.6
  to 427.5 km and makes 20 to 37 delivery stops (VAN-001: 415.9 km in 5 trips, 33 delivery stops). The terrain
  is temperate, low-altitude and hilly: urban grades within ±2 %, rural ±3 %, descents of 7 to 10 % lasting 2 to
  5 min; the grade is constant within a segment and steps at segment boundaries. Altitude is not tracked:
  descents are not balanced by climbs, and the atmospheric pressure stays at 1.013 bar. The ambient temperature
  is one value per day for the whole fleet (a fleet stream), drawn uniformly between −5 and 30 °C as the daily
  mean of a temperate lowland year: no diurnal cycle, the uniform draw over-weights the extremes, and one day
  tests one ambient.
- The single-track model is kinematic and is used at low lateral acceleration only; the simulator does not
  reproduce limit handling. Transient dynamics are reduced: no tyre relaxation lag, no roll, no yaw inertia or
  damping, so the yaw rate and lateral acceleration follow the steering angle within the step. Axle loads are
  static, so there is no pitch or load transfer under braking. `front_brake_share` (0.70) suits the load
  transferred to the front axle under braking, but the slip of each axle is computed on its static load: under
  braking the model overstates the front slip and understates the rear slip compared with a real van.
- The inertial sensor cluster (`accel_long`, `accel_lat`, `yaw_rate`) sits at the reference point, the rear axle
  centre, so `accel_lat = v · yaw_rate` and `accel_long = dv/dt` hold exactly. A real cluster sits near the
  centre of gravity, a distance `x` ahead of the rear axle (about 1.5 m laden to 2.0 m empty with the model's
  axle loads), and would read `a_y = v · ψ̇ + x · ψ̈` and `a_x = dv/dt − x · ψ̇²`. The worst case of the drive
  profile is the tightest curve (`urban_turn_radius_min` = 10 m at its curve speed 4.47 m/s, `ψ̇` = 0.447 rad/s)
  with the shortest curvature ramp: `curve_transition_time_min` = 2 s (the cap `R · angle / v` is never shorter,
  at least 2.47 s for downhill bends), so `ψ̈ = v / (R · t)` = 0.224 rad/s². The extra terms then reach 0.34 to
  0.44 m/s² on `a_y` on the ramps and −0.30 to −0.40 m/s² on `a_x` in the arc.
- Sensor noise is Gaussian, white and unbiased, clipped at 3 σ, so every measurement error of a true value inside
  the catalogue range is at most 3 σ plus half the resolution. There is no offset, drift or filtering (the
  coolant σ stands for the ECU's filtered reading). A wheel speed sensor reads exactly 0 at standstill. Readings
  saturate at the range bounds: a released brake (0 bar) reads 0 to 0.6 bar and a released accelerator 0 to
  0.6 %, exactly 0 in about 60 % of the samples; `brake_pedal_pressed` comes from the brake light switch on the
  true pressure, not from this reading.
- A shorted coolant sensor (section 6) reads its stuck value exactly, with no noise: a real shorted circuit gives
  a nearly constant voltage, so the noise of a working sensor does not apply. The jump happens within one step,
  and the value is held until the short ends.
- `accel_long` reads the derivative of the speed, `dv/dt`. A real accelerometer on a grade also reads the gravity
  component along the road, `g · sin(atan(grade))` (about 1 m/s² on a 10 % grade); the model leaves it out.
- Brake pedal at stops: whenever the van is at rest (speed 0 at both ends of a step) outside a delivery stop,
  the driver holds `max(standstill_brake_pressure, brake_pressure_gain · F_hold / brake_reference_mass)`, with
  `F_hold = m · g · |sin(atan(grade))|`. `standstill_brake_pressure` (10 bar) is checked at load to hold the laden
  van on `urban_grade_max`, the steepest grade of the urban segments where traffic stops lie. At rest also covers
  the unmarked step when the approach law brings the van to 0 one step before a stop captures it, which can be
  the last step at a final stop on a descent of up to 10 % (11.5 bar for a laden van): holding the pedal there
  keeps `brake_pedal_pressed` from dropping for 0.1 s, which would count as a false press. At a delivery stop
  the driver leaves the cab with the engine running: the pedal is released (0 bar, `brake_pedal_pressed` false)
  and the van is held by the parking brake, which is not modelled and has no signal. A delivery stop sits at the
  end of an urban segment, so the van may stand on the next segment's grade (rural up to 3 %, descent up to
  10 %). On every step at rest, delivery stops included, the model records no traction and a friction brake
  force of `F_hold` (supplied by the parking brake at a delivery, with the pedal released); the pressure still
  follows the rule above, not this force.
- When the van comes to rest at a stop, its speed is set to 0 from below `stop_speed_threshold` without a force:
  at most 0.1 m/s, i.e. at most ½ · m · (0.1 m/s)² per stop that no brake absorbs: 16.5 J for the heaviest van
  (m = `mass_empty` + `payload_max`, `van_model.yaml`), below 0.01 K on a disc.
- On a step where a stop cancels a pull-away commanded from rest, the position still advances with the commanded
  speed: the van and the odometer can advance up to about 6 mm on a step at rest (seen on 9 of 320 five-minute
  trips, with no missed stop). The brakes do no work on that step (no disc heating). The odometer also gets up to
  0.014 mm of rear slip from `F_hold` there, which is not physical at rest (static friction, like the disc
  power). Keeping the van in place shifts later positions and speeds and can leave it more than 1 cm short of a
  final stop; see issue #7.
- No pull-away happens inside a curve: trip starts and intermediate stops are at least `event_min_spacing`
  (50 m) away from any curve; the final stop can sit at a curve's end, but ignition goes off there. A van
  at rest therefore never steers. This is a property of the drive profile, not of the steering law, which only
  guarantees a zero steering rate in a step where the van does not move: a van pulling away inside a curve ramp
  would turn the wheel from rest, and a real driver may steer at standstill, which the profile never does.
- A trip ends at its final stop, inserted when the remaining planned time equals the time to stop at
  `approach_decel`. If the time runs out while the van is held at a traffic or delivery stop, or with such a stop
  before the stopping point, that stop becomes the final stop, so a trip can end at a traffic light or a delivery.
  Events (curves, stops) are at least `event_min_spacing` (50 m) apart. A trip's overrun past its planned duration
  is bounded by `trip_overrun_bound` (73.3 s), checked per trip by the loop invariants and by `make vehicle-day`;
  seed 42's largest overrun was 23.0 s.
- Cruise speeds are flat. On a constant limit the van holds the segment target speed exactly: the tracking term
  has nothing to correct, and there is no driver variation, traffic or speed noise. A cruise is a straight line
  in the true speed, and the measured speeds show only sensor noise.
- When a segment begins with a higher target speed, the pull-away ramp restarts from the current speed and its
  feed-forward asks for `pull_away_accel` (1.2 m/s²). On a descent this is more than gravity gives, so the driver
  presses the accelerator for five steps (0.5 s) between two braking phases (seed 42, VAN-001: at about 21 %,
  between 3.55 and 1.37 bar). This was seen at a segment boundary; a curve exit on a descent, where the ramp also
  restarts, has not been checked. See [#8](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/issues/8)
  (v2).
- Brake disc temperature is an uncalibrated first-order estimate. While parked (ignition off), the
  discs, the tyres and the coolant cool in closed form, `T_a + (T − T_a) · e^(−t/τ)`, with the time
  constant of each law at rest: `disc_cooling_tau_standstill` (600 s), `tyre_thermal_tau` (1200 s)
  and `coolant_cooldown_tau` (3600 s, engine off). The ambient switches to the next day's value at
  midnight, so a period that crosses midnight cools towards each day's ambient in turn. The fleet
  loop applies this at every trip start, from the actual ignition off; the temperatures, gear and
  odometer carry over between trips and days, and only the first trip of a simulation starts at
  the ambient temperature.
- Without an injected fault, the two discs of an axle stay within `disc_lr_spread_rel_max` (5 % of the larger
  rise) plus `disc_lr_spread_abs_max` (2 K) of each other, and the front/rear ratio of the axle mean rises above
  ambient stays in [1.69, 1.84] over 60 s windows once the rear rise exceeds 20 K (`plausibility.yaml`; invariant
  tests on the true state in `tests/unit/simulator/test_thermal.py`). Both follow from the model: the same cooling
  law on all four discs, a fixed brake split and per-wheel heat capacities within ±2 %. Real vans vary more
  (different front and rear cooling, caliper drag). On emitted samples the ratio bounds widen with the
  resolution of the disc estimates (1 K) and of the ambient (0.5 K), both noise-free: to [1.59, 1.95] at the 20 K
  threshold (`disc_ratio_min_rear_rise` rationale). The messages carry 10 s window means, whose disc error is one
  resolution (half from the samples, half from rounding the mean); the provisional stream check
  (`simulator/src/simulator/plausibility.py`) computes the widening from the catalogue resolutions on those means,
  with d = 1.25 K the error of an axle mean rise (1 K per disc mean, 0.25 K on the day's constant ambient). The
  bounds hold once the true rear rise exceeds 20 K, so the check evaluates the ratio only once the measured rise
  minus d does, above 21.25 K, where the widened bounds are [1.53, 2.01]; they narrow as the rise grows. The M3
  rules will derive their own.
- Caliper drag (section 6) is a constant resisting force on one wheel while it turns. Not modelled:
  - the pull to one side, since the single-track model is kinematic;
  - a fault code, since the brake ECU has no monitor for drag;
  - an estimate that stays blind to the drag: `brake_disc_temp_est_*` follows the model's disc temperature,
    whereas a real estimator computed from braking energy would not see the drag.

  The slip is computed per axle, so the drag slows both front wheel readings by the same axle slip, about
  0.04 % for 40 N·m on a laden van, below the sensor noise.
- `eps_temperature` reads the day's ambient (no EPS thermal model in v1.0); `eps_derating_active`,
  `brake_pad_wear_warning` and `brake_fluid_level_warning` are false and `sas_calibrated` true
  unless a scenario sets them.
- The coolant uses one time constant for the warm-up and for tracking within the regulated band; a
  real thermostat regulates faster once open.
- The engine runs for the whole trip and idles at every stop, delivery stops included (ignition on).
  The clutch is modelled only as the idle floor of the engine speed when pulling away in first
  gear; there are no shift times or torque interruptions. At rest the gear is first. At a delivery
  stop (0 bar, held by the parking brake, which is not modelled and has no signal) the clutch is
  open, so the van does not creep; no creep or idle-load torque is modelled.
- The four tyres of a van share one temperature (no load, brake heat or sun effect); their pressures
  differ only by the per-wheel cold pressure. Cold pressures are set at 20 °C whatever the day's
  ambient, so a nominal tyre reads 3.39 bar cold on a −5 °C day. Pressure follows the ideal gas on
  absolute pressure (gauge plus the day's atmospheric pressure).
- The reference speed is a simple estimate from wheel speeds, with no filter and no lag. Every wheel reading is
  taken at the nominal tyre radius, so the reference speed, pedal pressed or released (front mean included),
  carries the vehicle's tyre radius bias: up to ±1 % (`tyre_radius_spread`), about ±0.5 km/h at 50 km/h. While
  braking it also carries the wheel slip, which pulls it down. The smallest effect is the noise: while the pedal
  is pressed it is the fastest of the four corrected wheel speeds, and the maximum of four noisy readings is
  biased upwards by about 1.03 σ = +0.05 km/h on a straight road (σ = 0.05 km/h per wheel). The brake ECU uses
  one road-wheel angle for both front wheels, so its front axle correction leaves +1.01 % on the inner and
  −0.94 % on the outer front wheel in the 10 m curve at its curve speed; slip and the tyre radius bias also scale
  the yaw term it adds back.
- ABS, TCS and ESC never intervene in v1.0: in the worst case of the drive profiles, with the measurement errors
  at their bounds, the lowest margins are 2.13 (ABS), 1.86 (TCS) and 3.93 (ESC), checked from the
  configuration by a unit test (`van_model.yaml`, `ecu_slip_speed_min` and `esc_yaw_error_threshold`).
- Fault codes carry a subset of the UDS status bits with a simple cycle-based debounce; UDS services, freeze
  frames, DTC ageing and clearing are not simulated: `failed_cycles` never decreases and `confirmed` is never
  cleared within a run.
- Telemetry uses fixed 10 s aggregation windows plus event messages.
- The simulator demonstrates an architecture and a diagnostic workflow, not a validated vehicle model.
