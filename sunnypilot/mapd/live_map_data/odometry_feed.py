"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Wheel odometer and GPS fix for mapd's position filter.

mapd runs once a second and keeps its own position along the road, carried forward
by wheel distance and corrected by GPS according to how much GPS can be trusted
(see odometry.go in mapd). For that it needs, at the same instant: how far the wheels
have gone, and the raw GPS fix with its reported accuracy and Doppler speed.

The wheel distance comes from longitudinalPlanSP, where plannerd publishes the running
total it integrates from carState (20 times a second, each stamped with that carState's
logMonoTime). It is not read from carState here: carState already has the 15 readers
msgq allows, and a 16th evicts every reader, which starves controls and the planner.

All plan and GPS messages since the last tick are read; the odometer is interpolated at
the moment of the newest fix. Those go into LastGPSPosition next to the localizer
position, which is unchanged, so a stock mapd simply ignores them.
"""
import bisect

MAX_FIX_AGE = 1.5      # s, a fix older than this (relative to the newest odometer) is not sent
HISTORY = 5.0          # s of odometer samples kept
MAX_EXTRAPOLATE = 1.0  # s, how far past the newest odometer sample a fix may be


class OdometryFeed:
  def __init__(self):
    self.samples: list[tuple[int, float]] = []  # (ns, m), increasing time
    self.fix = None                              # newest GPS fix with the odometer at its time

  @property
  def last_t(self):
    return self.samples[-1][0] if self.samples else None

  def add_odometer(self, t_ns: int, odometer: float) -> None:
    if t_ns <= 0:
      return
    if self.samples and t_ns <= self.samples[-1][0]:
      if odometer < self.samples[-1][1] - 1.0:  # plannerd restarted: start over
        self.samples = []
      else:
        return
    elif self.samples and odometer < self.samples[-1][1] - 1.0:
      self.samples = []
    self.samples.append((int(t_ns), float(odometer)))
    while self.samples and (self.samples[-1][0] - self.samples[0][0]) * 1e-9 > HISTORY:
      self.samples.pop(0)

  def _speed_near(self, i: int) -> float:
    """Wheel speed (m/s) from the odometer samples around index i."""
    a, b = max(i - 2, 0), min(i + 2, len(self.samples) - 1)
    if b <= a:
      return 0.0
    dt = (self.samples[b][0] - self.samples[a][0]) * 1e-9
    return (self.samples[b][1] - self.samples[a][1]) / dt if dt > 0 else 0.0

  def distance_at(self, t_ns: int) -> tuple[float, float] | None:
    """(odometer, speed) at t_ns, or None if t_ns is outside the samples."""
    if not self.samples:
      return None
    ts = [s[0] for s in self.samples]
    i = bisect.bisect_right(ts, t_ns)
    if i == 0:
      return None
    if i == len(ts):
      dt = (t_ns - ts[-1]) * 1e-9
      if dt > MAX_EXTRAPOLATE:
        return None
      v = self._speed_near(len(ts) - 1)
      return self.samples[-1][1] + v * dt, v
    (t0, d0), (t1, d1) = self.samples[i - 1], self.samples[i]
    f = (t_ns - t0) / (t1 - t0) if t1 > t0 else 0.0
    return d0 + f * (d1 - d0), self._speed_near(i)

  def add_gps(self, t_ns: int, latitude: float, longitude: float, accuracy: float, speed: float,
              speed_accuracy: float, has_fix: bool) -> None:
    if not has_fix:
      return
    at = self.distance_at(t_ns)
    if at is None:
      return
    odometer, v_ego = at
    self.fix = {
      "odometer": odometer,
      "vEgo": v_ego,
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
    """events: iterable of (logMonoTime, 'o', (odometerMonoTime, odometer)) or (logMonoTime, 'g', gps fields tuple).
    Odometer samples go in first, so a fix can be matched against odometer samples that arrived after it."""
    events = sorted(events, key=lambda e: e[0])
    for _, kind, value in events:
      if kind == 'o':
        self.add_odometer(*value)
    for t_ns, kind, value in events:
      if kind == 'g':
        self.add_gps(t_ns, *value)

  def payload(self) -> dict:
    """Fields added to LastGPSPosition. Empty until the odometer has been seen."""
    if not self.samples:
      return {}
    if self.fix is not None and (self.last_t - self.fix["monoTime"]) * 1e-9 <= MAX_FIX_AGE:
      return dict(self.fix)
    # no recent fix: odometer only, so mapd can keep carrying the position
    t, d = self.samples[-1]
    return {"odometer": d, "vEgo": self._speed_near(len(self.samples) - 1), "monoTime": int(t), "gps": None}
