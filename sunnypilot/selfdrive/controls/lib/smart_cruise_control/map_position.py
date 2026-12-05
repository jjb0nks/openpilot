"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Where SCC-M thinks the car is.

mapd (with the odometry patch) writes MapdPosition once a second: a position on the
road filtered from wheel odometry and GPS, how uncertain it is along the road (sigma),
and whether GPS and the position can be trusted. Each estimate is for a moment up to
about two seconds in the past (the GPS fix, then mapd's own one-second loop). At
40 mph that is up to 35 m, so before using it SCC-M moves it forward along the road by
the distance the wheels have covered since then.

Without that, SCC-M used LastGPSPosition, which is only refreshed once a second, so the
position it braked from was on average half a second behind the car.

When the position is uncertain, curves are treated as closer than they appear by up
to twice the extra uncertainty, so braking starts early rather than late.
"""
import json
import math
from collections import deque

EARTH_R = 6373000.0          # m, matches mapd
MAX_AGE = 3.0                # s, older estimates are not used
HISTORY = 5.0                # s, how much wheel distance history is kept
SIGMA_NOMINAL = 5.0          # m, uncertainty with good GPS; no extra margin below this
MARGIN_GAIN = 2.0            # margin per metre of uncertainty above nominal
MAX_MARGIN = 50.0            # m


class DistanceHistory:
  """Wheel distance against time (logMonoTime ns), to tell how far the car went since a moment."""

  def __init__(self):
    self.samples = deque()
    self.total = 0.0

  def add(self, t_ns: int, v_ego: float) -> None:
    if self.samples:
      t_last, d_last, v_last = self.samples[-1]
      dt = (t_ns - t_last) * 1e-9
      if dt <= 0:
        return
      if dt < 1.0:
        self.total += 0.5 * (v_ego + v_last) * dt
    self.samples.append((t_ns, self.total, v_ego))
    while self.samples and (t_ns - self.samples[0][0]) * 1e-9 > HISTORY:
      self.samples.popleft()

  def distance_since(self, t_ns: int) -> float | None:
    """Distance travelled from t_ns to the newest sample, or None if t_ns is outside the history."""
    if not self.samples or t_ns > self.samples[-1][0]:
      return None if not self.samples else 0.0
    if t_ns < self.samples[0][0]:
      return None
    lo, hi = 0, len(self.samples) - 1
    while hi - lo > 1:
      mid = (lo + hi) // 2
      if self.samples[mid][0] <= t_ns:
        lo = mid
      else:
        hi = mid
    t0, d0, v0 = self.samples[lo]
    d_at = d0 + v0 * (t_ns - t0) * 1e-9
    return max(self.total - d_at, 0.0)


def parse_mapd_position(raw) -> dict | None:
  """MapdPosition as a dict, or None when missing or written by a mapd without odometry."""
  if raw is None or raw == "":
    return None
  try:
    data = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
  except (ValueError, TypeError):
    return None
  if not isinstance(data, dict) or "gpsStatus" not in data:
    return None
  return data


def uncertainty_margin(sigma: float) -> float:
  """Extra distance (m) to treat curves as closer by, for a position uncertainty sigma (m)."""
  if not math.isfinite(sigma):
    return MAX_MARGIN
  return min(MARGIN_GAIN * max(sigma - SIGMA_NOMINAL, 0.0), MAX_MARGIN)


def _to_xy(lat0: float, lon0: float, lat: float, lon: float) -> tuple[float, float]:
  return (math.radians(lon - lon0) * math.cos(math.radians(lat0)) * EARTH_R, math.radians(lat - lat0) * EARTH_R)


def _to_latlon(lat0: float, lon0: float, x: float, y: float) -> tuple[float, float]:
  return lat0 + math.degrees(y / EARTH_R), lon0 + math.degrees(x / (EARTH_R * math.cos(math.radians(lat0))))


def advance_along(points: list[tuple[float, float]], lat: float, lon: float, bearing: float, ds: float) -> tuple[float, float]:
  """Move (lat, lon) ds metres forward along the road polyline `points` (in travel order).

  The start is projected onto the closest segment. Past the end of the polyline, or
  without one, the move continues straight along the last direction (or `bearing`, degrees).
  """
  if ds <= 0:
    return lat, lon
  xy = [_to_xy(lat, lon, p[0], p[1]) for p in points]
  best = None
  for i in range(len(xy) - 1):
    (ax, ay), (bx, by) = xy[i], xy[i + 1]
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    if seg2 <= 0:
      continue
    t = max(0.0, min(1.0, (-ax * dx - ay * dy) / seg2))
    d = math.hypot(ax + t * dx, ay + t * dy)
    if best is None or d < best[0]:
      best = (d, i, t)

  if best is None:
    h = math.radians(bearing)
    return _to_latlon(lat, lon, ds * math.sin(h), ds * math.cos(h))

  _, i, t = best
  (ax, ay), (bx, by) = xy[i], xy[i + 1]
  x, y = ax + t * (bx - ax), ay + t * (by - ay)
  remaining = ds
  while True:
    seg = math.hypot(bx - x, by - y)
    if remaining <= seg or i + 2 >= len(xy):
      if seg > 0:
        ux, uy = (bx - x) / seg, (by - y) / seg
      else:
        full = math.hypot(bx - ax, by - ay) or 1.0
        ux, uy = (bx - ax) / full, (by - ay) / full
      return _to_latlon(lat, lon, x + ux * remaining, y + uy * remaining)
    remaining -= seg
    i += 1
    x, y = bx, by
    (ax, ay), (bx, by) = xy[i], xy[i + 1]
