"""
Oxford: pure-numpy math for camera-based curve speed.

Everything here works on plain arrays so it can be unit tested and replayed
offline against logged modelV2 data without the rest of openpilot.

Values marked GUESS are first-pass tuning that should be checked against
real Ioniq 5 drives (see the Oxford vision plan for the data wishlist).
"""
from dataclasses import dataclass

import numpy as np

# Comfortable lateral acceleration by speed. Drivers accept more lateral g on slow,
# tight curves and less at highway speed. Fit from jude's raw rlogs (route
# 00000011--28aa0866e5, 30 manual bends, cruise off, no lead): his apex lateral accel
# is p50 3.2 m/s^2 at 13-16 m/s and 2.75 at 16-19 m/s. The camera reads curves a bit
# gentler than they are, so the table sits near his p25; with it the camera's curve
# speed is a median 0.99x his own speed, and slower than him on half the bends.
# GUESS outside 13-19 m/s (no data yet, highway especially).
A_LAT_COMFORT_BP = [8., 14.5, 17.5, 25., 36.]   # m/s  (~18, 32, 39, 56, 80 mph)
A_LAT_COMFORT_V = [3.0, 2.7, 2.3, 1.9, 1.5]     # m/s^2

# Deceleration used to work out how early to start slowing for a curve ahead.
# GUESS: ~0.1 g is a gentle "lift and roll" feel; stock Hyundai ACC shapes the rest.
A_DECEL_COMFORT = 1.0  # m/s^2

# Reach the curve speed this many seconds before the point of max curvature,
# so we are settled before turning in. GUESS.
T_CURVE_LEAD = 1.0  # s

# Ignore curvature this small (radius > 1 km). Removes noise on straight roads.
MIN_CURVATURE = 1e-3  # 1/m

# Replay on jude's raw rlogs: model curvature is within ~10% of the road out to 2 s ahead,
# ~26% at 2-4 s, and 55-90% off beyond 4 s. Only the first ~4 s (index 20 of the 33
# model points, T_IDXS[20] = 3.9 s) is trusted enough to overrule the map.
# Error grows with time ahead, not distance: binned by distance it changes a lot with
# speed (45-60 m: 62% off at 8-13 m/s, 24% at 16-25 m/s), binned by time it doesn't
# (3-4 s: 23% / 33% / 31%). A distance cap is added only as caution for highway speeds,
# where we have no data yet. GUESS: 120 m (bites above 30 m/s / 67 mph).
TRUST_IDX = 20
TRUST_MAX_DIST = 120.  # m

# Points closer than this use the measured car curvature instead of the model,
# because the model's first few points mostly echo the current state.
NEAR_DIST = 5.0  # m


@dataclass
class CurveEstimate:
  v_allowed: float          # m/s, fastest speed now that still lets us take the curve ahead comfortably
  v_curve: float            # m/s, comfortable speed at the tightest point ahead
  curve_dist: float         # m, distance to the point that limits v_allowed
  max_curvature: float      # 1/m, tightest curvature ahead
  sight_dist: float         # m, how far ahead the model path is trusted (TRUST_IDX)
  max_pred_lat_acc: float   # m/s^2, lat accel at the tightest point if we kept current speed
  dist: np.ndarray | None = None      # m, path points
  v_curve_pts: np.ndarray | None = None  # m/s, comfortable speed at each path point

  def v_curve_near(self, d: float, window: float) -> float:
    """Comfortable camera speed around distance d (min over +/- window). inf if no points there."""
    if self.dist is None or self.v_curve_pts is None:
      return float('inf')
    mask = np.abs(self.dist - d) <= window
    return float(np.min(self.v_curve_pts[mask])) if np.any(mask) else float('inf')


def comfort_lat_accel(v: np.ndarray | float) -> np.ndarray | float:
  return np.interp(v, A_LAT_COMFORT_BP, A_LAT_COMFORT_V)


def comfort_curve_speed(curvature: np.ndarray) -> np.ndarray:
  """Speed at which lateral accel equals the speed-dependent comfort limit.

  a_lat_comfort depends on v, so solve v^2 * k = a(v) by fixed-point iteration
  (converges in a few steps because a(v) is smooth and decreasing).
  """
  k = np.maximum(np.abs(curvature), MIN_CURVATURE)
  v = np.sqrt(comfort_lat_accel(20.) / k)
  for _ in range(6):
    v = np.sqrt(comfort_lat_accel(v) / k)
  return v


def path_curvature(yaw_rate: np.ndarray, velocity: np.ndarray, v_ego: float) -> np.ndarray:
  """Road curvature along the predicted path: k = yaw_rate / speed.

  This is the shape of the road, independent of how fast the model plans to go,
  which is what we want (the old controller used yaw_rate * v, i.e. lat accel at
  the model's own planned speed, so it shrank whenever the model slowed down).
  """
  v = np.maximum(np.asarray(velocity, dtype=float), max(v_ego, 1.0) * 0.5)
  v = np.maximum(v, 1.0)
  return np.asarray(yaw_rate, dtype=float) / v


def estimate(dist: np.ndarray, yaw_rate: np.ndarray, velocity: np.ndarray, v_ego: float,
             current_curvature: float) -> CurveEstimate:
  """Find the speed we may drive now so that, braking at A_DECEL_COMFORT, we reach every
  curve point ahead at no more than its comfortable speed (T_CURVE_LEAD early)."""
  dist = np.asarray(dist, dtype=float)
  k = np.abs(path_curvature(yaw_rate, velocity, v_ego))
  if len(k) >= 3:
    # 3-point median along the path: a single noisy model point cannot trigger a slowdown.
    kp = np.pad(k, 1, mode='edge')
    k = np.median(np.stack([kp[:-2], kp[1:-1], kp[2:]]), axis=0)
  near = dist < NEAR_DIST
  k[near] = np.maximum(k[near], abs(current_curvature))

  v_curve = comfort_curve_speed(k)
  braking_dist = np.maximum(dist - v_curve * T_CURVE_LEAD, 0.)
  v_allowed_pts = np.sqrt(v_curve ** 2 + 2. * A_DECEL_COMFORT * braking_dist)
  i_lim = int(np.argmin(v_allowed_pts))
  i_max = int(np.argmax(k))

  return CurveEstimate(
    v_allowed=float(v_allowed_pts[i_lim]),
    v_curve=float(v_curve[i_max]),
    curve_dist=float(dist[i_lim]),
    max_curvature=float(k[i_max]),
    sight_dist=min(float(dist[min(TRUST_IDX, len(dist) - 1)]), TRUST_MAX_DIST) if len(dist) else 0.,
    max_pred_lat_acc=float(v_ego ** 2 * k[i_max]),
    dist=dist,
    v_curve_pts=v_curve,
  )


# --- confidence -------------------------------------------------------------

# GUESS: all of the confidence weights below. They should be fit against drives
# where we know the true road shape (map geometry from the OSM tool + GPS).
YAW_STD_REF = 0.02         # rad/s, model yaw-rate std considered "uncertain"
LANE_PROB_FULL = 0.7       # lane line prob at which lane evidence counts fully
CONSISTENCY_REF = 1.5      # m/s, frame-to-frame std of v_allowed considered noisy


def model_confidence(yaw_rate: np.ndarray, yaw_rate_std: np.ndarray | None, ego_lane_probs: list[float]) -> float:
  """0..1 confidence from a single model frame."""
  c_std = 1.0
  if yaw_rate_std is not None and len(yaw_rate_std):
    # Compare uncertainty to signal near where the curve is.
    i = int(np.argmax(np.abs(yaw_rate)))
    rel = float(yaw_rate_std[i]) / YAW_STD_REF
    c_std = float(np.clip(1.0 - 0.5 * (rel - 1.0), 0., 1.))

  c_lane = 1.0
  if ego_lane_probs:
    c_lane = float(np.clip(np.mean(ego_lane_probs) / LANE_PROB_FULL, 0., 1.))

  return c_std * (0.5 + 0.5 * c_lane)


def consistency_confidence(history: np.ndarray) -> float:
  """0..1 confidence from how steady v_allowed has been over the last ~1 s."""
  if len(history) < 3:
    return 0.
  return float(np.clip(1.0 - np.std(history) / CONSISTENCY_REF, 0., 1.))


V_CRUISE_UNSET = 255  # same as selfdrive/car/cruise.py; kept local so this file needs only numpy

# --- Oxford: letting a confident camera estimate raise a lower map target ----------
# The map can be wrong (bad OSM geometry, wrong road matched, GPS error), and
# OSM curvature from sparse nodes tends to overstate how tight a curve is. When the
# camera can actually see the curve the map is slowing for, and is confident, we
# trust the camera. GUESS: all thresholds below.
CONF_OVERRIDE_START = 0.55   # below this, the map target stands as is
CONF_OVERRIDE_FULL = 0.85    # at or above this, the camera's speed is used in full
MAX_RAISE_FRAC = 0.35        # never raise the map target by more than 35%
SIGHT_MARGIN = 1.0           # the map's curve must lie within the camera's trusted distance
MATCH_WINDOW = 40.           # m. Compare map and camera around the map's curve point +/- this (GPS + OSM error).


def arbitrate_map_vision(map_v: float, map_dist: float, map_active: bool,
                         est: CurveEstimate | None, vision_conf: float, vision_valid: bool) -> tuple[float, bool]:
  """Returns (map target to use, whether the camera raised it).

  The map target is a speed for one curve point. We compare it with the camera's
  comfortable speed around that same point, and only when the camera can see it.
  """
  if not map_active or map_v >= V_CRUISE_UNSET or not vision_valid or est is None:
    return map_v, False
  # Camera cannot see the curve the map is braking for yet: keep the map target.
  if map_dist <= 0. or map_dist > est.sight_dist * SIGHT_MARGIN:
    return map_v, False
  vision_v = est.v_curve_near(map_dist, MATCH_WINDOW)
  if not np.isfinite(vision_v) or vision_v <= map_v:
    return map_v, False

  w = float(np.clip((vision_conf - CONF_OVERRIDE_START) / (CONF_OVERRIDE_FULL - CONF_OVERRIDE_START), 0., 1.))
  if w <= 0.:
    return map_v, False

  v_cap = map_v * (1. + MAX_RAISE_FRAC)
  v_new = map_v + w * (min(vision_v, v_cap) - map_v)
  return v_new, v_new > map_v + 1e-3
