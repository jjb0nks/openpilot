"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Wheel odometer and GPS fix for mapd's position filter.

mapd runs once a second and keeps its own position along the road, carried forward
by wheel distance and corrected by GPS according to how much GPS can be trusted
(see odometry.go in mapd). For that it needs, at the same instant: how far the wheels
have gone, and the raw GPS fix with its reported accuracy and Doppler speed.

carState comes 100 times a second and the GPS fix 10 times; this process only ticks
once a second. So all messages since the last tick are read, in time order: wheel
speed is integrated into an odometer, and the odometer is read off at the moment of
the newest fix. Those go into LastGPSPosition next to the localizer position, which
is unchanged, so a stock mapd simply ignores them.
"""

MAX_GAP = 5.0          # s, wheel speed gaps longer than this are not integrated across
MAX_FIX_AGE = 1.5      # s, a fix older than this is not sent


class OdometryFeed:
  def __init__(self):
    self.distance = 0.0      # m, wheel distance since this process started
    self.last_t = None       # ns, time of the last wheel speed
    self.last_v = 0.0        # m/s
    self.fix = None          # newest GPS fix with the odometer at its time

  def add_speed(self, t_ns: int, v_ego: float) -> None:
    if self.last_t is not None:
      dt = (t_ns - self.last_t) * 1e-9
      if dt <= 0:
        return
      if dt <= MAX_GAP:
        self.distance += 0.5 * (v_ego + self.last_v) * dt
    self.last_t, self.last_v = t_ns, v_ego

  def distance_at(self, t_ns: int) -> float:
    """Odometer at t_ns, extrapolating from the last wheel speed by at most MAX_GAP."""
    if self.last_t is None:
      return self.distance
    dt = min(max((t_ns - self.last_t) * 1e-9, 0.0), MAX_GAP)
    return self.distance + self.last_v * dt

  def add_gps(self, t_ns: int, latitude: float, longitude: float, accuracy: float, speed: float,
              speed_accuracy: float, has_fix: bool) -> None:
    if not has_fix or self.last_t is None:
      return
    self.fix = {
      "odometer": self.distance_at(t_ns),
      "vEgo": self.last_v,
      "monoTime": int(t_ns),
      "gps": {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "accuracy": float(accuracy),
        "speed": float(speed),
        "speedAccuracy": float(speed_accuracy),
        "monoTime": int(t_ns),
      },
    }

  def process(self, events) -> None:
    """events: iterable of (logMonoTime, 'v', v_ego) or (logMonoTime, 'g', gps fields tuple)."""
    for t_ns, kind, value in sorted(events, key=lambda e: e[0]):
      if kind == 'v':
        self.add_speed(t_ns, value)
      elif kind == 'g':
        self.add_gps(t_ns, *value)

  def payload(self) -> dict:
    """Fields added to LastGPSPosition. Empty until wheel speed has been seen."""
    if self.last_t is None:
      return {}
    if self.fix is not None and (self.last_t - self.fix["monoTime"]) * 1e-9 <= MAX_FIX_AGE:
      return dict(self.fix)
    # no recent fix: odometer only, so mapd can keep carrying the position
    return {"odometer": self.distance, "vEgo": self.last_v, "monoTime": int(self.last_t), "gps": None}
