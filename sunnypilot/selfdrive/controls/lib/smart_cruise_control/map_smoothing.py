"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Curvature smoothing for Smart Cruise Control - Map (SCC-M).

mapd estimates curvature from every three consecutive OSM nodes. Where nodes are
only a few metres apart, sub-metre errors in how the road was drawn turn into large
curvature spikes, and SCC-M slows down for the single worst node. For example, on
the CA-1 to CA-17 connector in Santa Cruz, nodes 6-8 m apart give a 106 m radius
(32.5 mph at 2.0 m/s^2) for a curve that GPS traces show is about 155-180 m.

This module re-estimates curvature at each target point as the change in road
heading across a window around it, divided by the window length. Each heading is
the direction of a chord between two points interpolated along the OSM polyline,
so no single node decides it: node noise of d metres moves a heading by about
d / chord, and the curvature by that over the window length. With a 15 m chord and
a 50 m window, half a metre of noise is worth about 0.001 1/m, compared with about
0.03 1/m from three nodes 6 m apart. Real curves longer than the window keep their
true curvature.

Curves shorter than the window (hairpins, tight ramps) would be averaged down by a
long window, which is the unsafe direction. So a short window is computed as well,
and its value, minus the curvature that noise alone can produce over it, is used
when it is higher, but only if the long window turns the same way by at least
SHORT_NET_TURN of the short window's turn. A real tight curve keeps turning, so the
long window contains it; a mis-drawn jog in the map (left then right) mostly
cancels out over the long window and is ignored.
"""
import math

WINDOW = 50.0               # m, heading change is measured across this much road
CHORD = 15.0                # m, length of the chords that give each heading
SHORT_WINDOW = 20.0         # m, window used to catch curves shorter than WINDOW
SHORT_CHORD = 8.0           # m, chord length for the short window
SHORT_NOISE = 0.01          # 1/m, curvature the short window can show from node noise alone
SHORT_NET_TURN = 0.6        # long-window turn needed, as a share of the short-window turn
NO_CURVE_VELOCITY = 100.0   # m/s, same "no limit" sentinel SCC-M uses for min_v
EARTH_R = 6373000.0         # m, matches map_controller.R


def _project(points):
  """Equirectangular projection to metres around the first point (fine over a few km)."""
  lat0 = math.radians(points[0][0])
  lon0 = math.radians(points[0][1])
  cos0 = math.cos(lat0)
  return [((math.radians(lon) - lon0) * cos0 * EARTH_R, (math.radians(lat) - lat0) * EARTH_R) for lat, lon in points]


def _interp(xy, s, target):
  """Point at arc length `target` along the polyline xy with cumulative lengths s."""
  lo, hi = 0, len(s) - 1
  while hi - lo > 1:
    mid = (lo + hi) // 2
    if s[mid] <= target:
      lo = mid
    else:
      hi = mid
  seg = s[hi] - s[lo]
  t = 0.0 if seg <= 0 else (target - s[lo]) / seg
  return xy[lo][0] + t * (xy[hi][0] - xy[lo][0]), xy[lo][1] + t * (xy[hi][1] - xy[lo][1])


def _heading(xy, s, at, chord):
  """Direction (rad) of the chord of length `chord` centred at arc length `at`."""
  p = _interp(xy, s, at - chord / 2)
  q = _interp(xy, s, at + chord / 2)
  return math.atan2(q[1] - p[1], q[0] - p[0])


def window_curvature(xy, s, at, window, chord) -> float | None:
  """Mean curvature (1/m) over `window` metres of road centred near arc length `at`.

  Signed: positive for left turns. Near either end of the data the window is shifted
  inward so it still fits.
  Returns None when the data is shorter than the window and its chords.
  """
  half = window / 2 + chord / 2
  if s[-1] - s[0] < 2 * half:
    return None
  at = min(max(at, s[0] + half), s[-1] - half)
  turn = _heading(xy, s, at + window / 2, chord) - _heading(xy, s, at - window / 2, chord)
  turn = (turn + math.pi) % (2 * math.pi) - math.pi
  return turn / window


def smooth_target_velocities(target_velocities: list[dict], lat_accel: float,
                             window: float = WINDOW) -> list[dict]:
  """Return mapd's target velocity list with velocities from smoothed curvature.

  Each entry keeps its latitude and longitude, so SCC-M's point matching is unchanged.
  Entries mapd left empty (0, 0) or non-finite are passed through untouched.
  """
  if lat_accel <= 0:
    return target_velocities

  idx = [i for i, p in enumerate(target_velocities)
         if math.isfinite(p.get("latitude", math.nan)) and math.isfinite(p.get("longitude", math.nan))
         and not (p["latitude"] == 0 and p["longitude"] == 0)]
  if len(idx) < 3:
    return target_velocities

  xy = _project([(target_velocities[i]["latitude"], target_velocities[i]["longitude"]) for i in idx])
  s = [0.0]
  for k in range(1, len(xy)):
    s.append(s[-1] + math.dist(xy[k - 1], xy[k]))

  out = [dict(p) for p in target_velocities]
  for k, i in enumerate(idx):
    k_long = window_curvature(xy, s, s[k], window, CHORD)
    if k_long is None:
      continue  # less road than one window: keep mapd's own value
    k_short = window_curvature(xy, s, s[k], SHORT_WINDOW, SHORT_CHORD)
    curvature = abs(k_long)
    if k_short is not None and abs(k_short) - SHORT_NOISE > curvature:
      same_way = k_long * k_short > 0 and abs(k_long) * window >= SHORT_NET_TURN * abs(k_short) * SHORT_WINDOW
      if same_way:
        curvature = abs(k_short) - SHORT_NOISE  # a real curve shorter than the long window
    out[i]["velocity"] = math.sqrt(lat_accel / curvature) if curvature > 1e-6 else NO_CURVE_VELOCITY
  return out
