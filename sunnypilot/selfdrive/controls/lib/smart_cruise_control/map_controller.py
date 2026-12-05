import json
import math
import os
import platform

from cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.navd.helpers import coordinate_from_param, Coordinate
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_smoothing import smooth_target_velocities
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_position import (
  DistanceHistory, MAX_AGE, advance_along, parse_mapd_position, uncertainty_margin,
)

MapState = VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.MapState

ACTIVE_STATES = (MapState.turning, )
ENABLED_STATES = (MapState.enabled, MapState.overriding, *ACTIVE_STATES)

R = 6373000.0  # approximate radius of earth in meters
TO_RADIANS = math.pi / 180
TO_DEGREES = 180 / math.pi
TARGET_JERK = -0.6  # m/s^3 There's some jounce limits that are not consistent so we're fudging this some
TARGET_ACCEL = -1.2  # m/s^2 should match up with the long planner limit
TARGET_OFFSET = 1.0  # seconds - This controls how soon before the curve you reach the target velocity. It also helps
                     # reach the target velocity when inaccuracies in the distance modeling logic would cause overshoot.
                     # The value is multiplied against the target velocity to determine the additional distance. This is
                     # done to keep the distance calculations consistent but results in the offset actually being less
                     # time than specified depending on how much of a speed differential there is between v_ego and the
                     # target velocity.
DEFAULT_TARGET_LAT_ACCEL = 2.0  # m/s^2, mapd's default when MapTargetLatA is not set

# Braking model for cars whose set speed is driven by cruise buttons (ICBM). Measured on a Hyundai Ioniq 5 (CAN FD):
# the stock cruise asks for about -0.17 m/s^2 per mph above the set speed, capped at -1.0 m/s^2, the car delivers
# that request regardless of road grade, and braking takes about 1 s to build after the first button press
# (default allows 1.5 s, for presses the car is slow to take).
# Both are settable (SmartCruiseControlMapIcbmBrakeAccel, SmartCruiseControlMapIcbmResponseDelay); these are defaults.
ICBM_BRAKE_ACCEL_DEFAULT = 1.0     # m/s^2, strongest braking the stock cruise requests when the set speed drops
ICBM_RESPONSE_DELAY_DEFAULT = 1.5  # s, from the target dropping to the car braking noticeably
ICBM_BRAKE_ACCEL_LIMITS = (0.3, 3.0)
ICBM_RESPONSE_DELAY_LIMITS = (0.0, 5.0)


def read_float_param(params: Params, key: str, default: float, limits: tuple[float, float]) -> float:
  """Float param clipped to limits, or the default when unset or invalid."""
  try:
    value = float(params.get(key))
  except (TypeError, ValueError):
    return default
  if not math.isfinite(value):
    return default
  return min(max(value, limits[0]), limits[1])


def read_target_lat_accel(params: Params) -> float:
  """Lateral acceleration mapd uses for its target velocities.

  mapd reads this from its own persistent param file at startup (it is not a
  registered openpilot param), so read the same file and fall back to mapd's default.
  """
  try:
    with open(os.path.join(params.get_param_path(), "MapTargetLatA")) as f:
      value = float(json.loads(f.read()))
    if math.isfinite(value) and value > 0:
      return value
  except (OSError, ValueError, TypeError):
    pass
  return DEFAULT_TARGET_LAT_ACCEL


def velocities_from_param(param: str, params: Params):
  if params is None:
    params = Params()

  json_str = params.get(param)
  if json_str is None:
    return None

  velocities = json.loads(json_str)

  return velocities


def calculate_accel(t, target_jerk, a_ego):
  return a_ego + target_jerk * t


def calculate_velocity(t, target_jerk, a_ego, v_ego):
  return v_ego + a_ego * t + target_jerk/2 * (t ** 2)


def calculate_distance(t, target_jerk, a_ego, v_ego):
  return t * v_ego + a_ego/2 * (t ** 2) + target_jerk/6 * (t ** 3)


# points should be in radians
# output is meters
def distance_to_point(ax, ay, bx, by):
  a = math.sin((bx-ax)/2)*math.sin((bx-ax)/2) + math.cos(ax) * math.cos(bx)*math.sin((by-ay)/2)*math.sin((by-ay)/2)
  c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

  return R * c  # in meters


class SmartCruiseControlMap:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self, button_control: bool = False):
    self.params = Params()
    self.button_control = button_control  # set speed is driven by cruise buttons (ICBM)
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else self.params
    self.enabled = self.params.get_bool("SmartCruiseControlMap")
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.state = MapState.disabled
    self.v_cruise = 0
    self.target_lat = 0.0
    self.target_lon = 0.0
    self.target_distance = 0.0  # m, straight-line distance to the point that sets v_target
    self.frame = -1

    # position from mapd's wheel odometry + GPS filter (MapdPosition), when it is running
    self.distance_history = DistanceHistory()
    self.mono_time = None
    self.position_sigma = 0.0              # m, along-road uncertainty of the position used
    self.position_margin = 0.0             # m, curves are treated as this much closer
    self.position_from_mapd = False
    self.gps_status = "unavailable"        # mapd's GPS status: ok / degraded / unavailable
    self.position_status = "ok"            # mapd's position status: ok / uncertain / untrusted / unavailable

    self.smoothing = self.params.get_bool("SmartCruiseControlMapSmoothing")
    self._read_icbm_braking()
    self.target_lat_accel = read_target_lat_accel(self.params)
    self._velocities_raw = None
    self._velocities_smoothing = None

    self.last_position = coordinate_from_param("LastGPSPosition", self.mem_params) or Coordinate(0.0, 0.0)
    self.target_velocities = []
    self._load_target_velocities()

  def _load_target_velocities(self) -> None:
    """Load mapd's target velocities, smoothing them when enabled.

    Smoothing is only recomputed when mapd publishes a new list or a setting changes.
    """
    raw = self.mem_params.get("MapTargetVelocities")
    if raw == self._velocities_raw and self.smoothing == self._velocities_smoothing:
      return
    self._velocities_raw = raw
    self._velocities_smoothing = self.smoothing

    try:
      velocities = json.loads(raw) if raw else []
    except (ValueError, TypeError):
      velocities = []
    if not isinstance(velocities, list):
      velocities = []

    # mapd with the odometry patch smooths itself and marks the entries
    already_smoothed = any(isinstance(p, dict) and p.get("smoothed") for p in velocities)
    if self.smoothing and not already_smoothed:
      velocities = smooth_target_velocities(velocities, self.target_lat_accel)
    self.target_velocities = velocities

  def _read_icbm_braking(self) -> None:
    self.icbm_braking = self.params.get_bool("SmartCruiseControlMapIcbmBraking")
    self.icbm_brake_accel = read_float_param(self.params, "SmartCruiseControlMapIcbmBrakeAccel",
                                             ICBM_BRAKE_ACCEL_DEFAULT, ICBM_BRAKE_ACCEL_LIMITS)
    self.icbm_response_delay = read_float_param(self.params, "SmartCruiseControlMapIcbmResponseDelay",
                                                ICBM_RESPONSE_DELAY_DEFAULT, ICBM_RESPONSE_DELAY_LIMITS)

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(self.v_target, MIN_V)

    return V_CRUISE_UNSET

  def get_a_target_from_control(self) -> float:
    return self.a_ego

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlMap")
      self.smoothing = self.params.get_bool("SmartCruiseControlMapSmoothing")
      self._read_icbm_braking()
      self.target_lat_accel = read_target_lat_accel(self.params)

  def _read_position(self) -> Coordinate:
    """mapd's filtered position moved forward by the wheel distance since; LastGPSPosition otherwise."""
    try:
      mapd = parse_mapd_position(self.mem_params.get("MapdPosition"))
    except Exception:
      mapd = None
    self.gps_status = str(mapd.get("gpsStatus", "unavailable")) if mapd else "unavailable"
    # without a filtered position (no GPS fix yet, or no odometry) there's nothing to call untrusted:
    # SCC-M falls back to LastGPSPosition and the GPS status says why
    self.position_status = (str(mapd.get("positionStatus", "ok")) if mapd.get("valid") else "unavailable") if mapd else "ok"

    if mapd and mapd.get("valid") and self.mono_time is not None:
      age = (self.mono_time - int(mapd.get("monoTime", 0))) * 1e-9
      ds = self.distance_history.distance_since(int(mapd.get("monoTime", 0))) if 0 <= age <= MAX_AGE else None
      if ds is not None:
        points = [(p["latitude"], p["longitude"]) for p in self.target_velocities
                  if isinstance(p, dict) and not (p.get("latitude", 0) == 0 and p.get("longitude", 0) == 0)]
        lat, lon = advance_along(points, float(mapd["latitude"]), float(mapd["longitude"]), float(mapd.get("bearing", 0.0)), ds)
        self.position_from_mapd = True
        self.position_sigma = float(mapd.get("sigma", 0.0))
        return Coordinate(lat, lon)

    self.position_from_mapd = False
    self.position_sigma = 0.0
    return coordinate_from_param("LastGPSPosition", self.mem_params) or Coordinate(0.0, 0.0)

  def update_calculations(self) -> None:
    self._load_target_velocities()
    self.last_position = self._read_position()
    self.position_margin = uncertainty_margin(self.position_sigma)
    lat = self.last_position.latitude
    lon = self.last_position.longitude

    if self.last_position is None or self.target_velocities is None:
      return

    min_dist = 1000
    min_idx = 0
    distances = []

    # find our location in the path
    for i in range(len(self.target_velocities)):
      target_velocity = self.target_velocities[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      d = distance_to_point(lat * TO_RADIANS, lon * TO_RADIANS, tlat * TO_RADIANS, tlon * TO_RADIANS)
      distances.append(d)
      if d < min_dist:
        min_dist = d
        min_idx = i

    # only look at values from our current position forward
    forward_points = self.target_velocities[min_idx:]
    forward_distances = distances[min_idx:]

    # braking the plan assumes: sunnypilot longitudinal, or the stock cruise's when ICBM drives the set speed
    use_icbm_model = self.button_control and self.icbm_braking
    target_accel = -self.icbm_brake_accel if use_icbm_model else TARGET_ACCEL
    response_d = self.v_ego * self.icbm_response_delay if use_icbm_model else 0.

    # find velocities that we are within the distance we need to adjust for
    valid_velocities = []
    for i in range(len(forward_points)):
      target_velocity = forward_points[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      tv = target_velocity["velocity"]
      if tv > self.v_ego:
        continue

      d = forward_distances[i]

      a_diff = (self.a_ego - target_accel)
      accel_t = abs(a_diff / TARGET_JERK)
      min_accel_v = calculate_velocity(accel_t, TARGET_JERK, self.a_ego, self.v_ego)

      max_d = 0
      if tv > min_accel_v:
        # calculate time needed based on target jerk
        a = 0.5 * TARGET_JERK
        b = self.a_ego
        c = self.v_ego - tv
        t_a = -1 * ((b**2 - 4 * a * c) ** 0.5 + b) / (2 * a)
        t_b = ((b**2 - 4 * a * c) ** 0.5 - b) / (2 * a)
        if not isinstance(t_a, complex) and t_a > 0:
          t = t_a
        else:
          t = t_b
        if isinstance(t, complex):
          continue

        max_d = max_d + calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)
      else:
        t = accel_t
        max_d = calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)

        # calculate additional time needed based on target accel
        t = abs((min_accel_v - tv) / target_accel)
        max_d += calculate_distance(t, 0, target_accel, min_accel_v)

      # an uncertain position counts the curve as closer, so braking starts early rather than late
      if d - self.position_margin < max_d + response_d + tv * TARGET_OFFSET:
        valid_velocities.append((float(tv), tlat, tlon, d))

    # Find the smallest velocity we need to adjust for
    min_v = 100.0
    target_lat = 0.0
    target_lon = 0.0
    target_distance = 0.0
    for tv, lat, lon, d in valid_velocities:
      if tv < min_v:
        min_v = tv
        target_lat = lat
        target_lon = lon
        target_distance = d

    if self.v_target < min_v and not (self.target_lat == 0 and self.target_lon == 0):
      for i in range(len(forward_points)):
        target_velocity = forward_points[i]
        tlat = target_velocity["latitude"]
        tlon = target_velocity["longitude"]
        tv = target_velocity["velocity"]
        if tv > self.v_ego:
          continue

        if tlat == self.target_lat and tlon == self.target_lon and tv == self.v_target:
          self.target_distance = forward_distances[i]
          return

      # not found so let's reset
      self.v_target = 0.0
      self.target_lat = 0.0
      self.target_lon = 0.0

    self.v_target = min_v
    self.target_lat = target_lat
    self.target_lon = target_lon
    self.target_distance = target_distance

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, TURNING
    if self.state != MapState.disabled:
      if not self.long_enabled or not self.enabled:
        self.state = MapState.disabled
      elif self.long_override:
        self.state = MapState.overriding

      else:
        # ENABLED
        if self.state == MapState.enabled:
          if self.v_cruise > self.v_target != 0:
            self.state = MapState.turning

        # TURNING
        elif self.state == MapState.turning:
          if self.v_cruise <= self.v_target or self.v_target == 0:
            self.state = MapState.enabled

        # OVERRIDING
        elif self.state == MapState.overriding:
          if not self.long_override:
            if self.v_cruise > self.v_target != 0:
              self.state = MapState.turning
            else:
              self.state = MapState.enabled

    # DISABLED
    elif self.state == MapState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = MapState.overriding
        else:
          self.state = MapState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def update(self, long_enabled: bool, long_override: bool, v_ego, a_ego, v_cruise, mono_time: int | None = None) -> None:
    """mono_time: carState logMonoTime (ns), to move mapd's position forward by the wheel distance since."""
    if mono_time is not None:
      self.mono_time = mono_time
      self.distance_history.add(mono_time, v_ego)
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise = v_cruise

    self.update_params()
    self.update_calculations()

    self.is_enabled, self.is_active = self._update_state_machine()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
