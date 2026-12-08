"""Oxford: tests for the pure camera curve-speed math (numpy only)."""
import numpy as np

from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import vision_curve as vc

T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])  # same spacing as ModelConstants.T_IDXS


def _path(v: float, curvature_fn):
  """Constant-speed model path with road curvature given as a function of distance."""
  dist = v * T_IDXS
  k = np.array([curvature_fn(d) for d in dist])
  return dist, k * v, np.full_like(dist, v)  # dist, yaw rate, velocity


def test_straight_road_allows_high_speed():
  dist, yaw, vel = _path(30., lambda d: 0.)
  est = vc.estimate(dist, yaw, vel, 30., 0.)
  assert est.v_allowed > 35.


def test_curve_ahead_lowers_allowed_speed_and_points_at_curve():
  # 250 m radius curve starting 150 m ahead, at 30 m/s (108 km/h)
  dist, yaw, vel = _path(30., lambda d: 1 / 250. if d > 150. else 0.)
  est = vc.estimate(dist, yaw, vel, 30., 0.)
  v_comfort = float(vc.comfort_curve_speed(np.array([1 / 250.]))[0])
  assert 18. < v_comfort < 24.          # ~20 m/s / 72 km/h for R=250 m
  assert est.v_allowed < 30.            # must start slowing now
  assert est.v_allowed > v_comfort      # but not slam to curve speed yet
  assert 100. < est.curve_dist < 200.
  assert abs(est.max_curvature - 1 / 250.) < 1e-4


def test_curve_speed_independent_of_model_planned_speed():
  # Same road, but the model already plans to slow: curvature must not change.
  d = np.linspace(0, 200, 33)
  k = np.where(d > 100, 1 / 200., 0.)
  v_fast = np.full(33, 30.)
  v_slow = np.linspace(30., 18., 33)
  a = vc.estimate(d, k * v_fast, v_fast, 30., 0.)
  b = vc.estimate(d, k * v_slow, v_slow, 30., 0.)
  assert abs(a.max_curvature - b.max_curvature) < 1e-6
  assert abs(a.v_allowed - b.v_allowed) < 1e-6


def test_in_curve_uses_measured_curvature():
  dist, yaw, vel = _path(20., lambda d: 0.)
  est = vc.estimate(dist, yaw, vel, 20., 1 / 100.)
  assert est.curve_dist < vc.NEAR_DIST
  assert est.v_allowed < 17.


def test_comfort_lat_accel_decreases_with_speed():
  assert vc.comfort_lat_accel(10.) > vc.comfort_lat_accel(30.)


def test_confidence_ranges():
  yaw = np.linspace(0, 0.1, 33)
  assert vc.model_confidence(yaw, np.full(33, 0.005), [0.9, 0.9]) > 0.9
  assert vc.model_confidence(yaw, np.full(33, 0.06), [0.9, 0.9]) == 0.
  assert vc.consistency_confidence(np.full(20, 22.)) == 1.
  assert vc.consistency_confidence(np.array([15., 25., 15., 25.])) == 0.


def _est_with_curve(v_curve_at_150: float):
  d = np.linspace(0, 250, 33)
  v = np.where(np.abs(d - 150) < 20, v_curve_at_150, 40.)
  return vc.CurveEstimate(v_allowed=30., v_curve=v_curve_at_150, curve_dist=150., max_curvature=0.,
                          sight_dist=250., max_pred_lat_acc=0., dist=d, v_curve_pts=v)


def test_arbitration_confident_vision_raises_map():
  v, raised = vc.arbitrate_map_vision(15., 150., True, _est_with_curve(18.), 0.95, True)
  assert raised and abs(v - 18.) < 1e-6


def test_arbitration_raise_is_capped():
  v, raised = vc.arbitrate_map_vision(15., 150., True, _est_with_curve(30.), 0.95, True)
  assert raised and abs(v - 15. * (1 + vc.MAX_RAISE_FRAC)) < 1e-6


def test_arbitration_low_confidence_keeps_map():
  assert vc.arbitrate_map_vision(15., 150., True, _est_with_curve(18.), 0.3, True) == (15., False)


def test_arbitration_partial_confidence_blends():
  v, raised = vc.arbitrate_map_vision(15., 150., True, _est_with_curve(18.), 0.70, True)
  assert raised and 15. < v < 18.


def test_arbitration_curve_out_of_sight_keeps_map():
  assert vc.arbitrate_map_vision(15., 400., True, _est_with_curve(18.), 0.95, True) == (15., False)


def test_arbitration_never_lowers_map():
  assert vc.arbitrate_map_vision(20., 150., True, _est_with_curve(15.), 0.95, True) == (20., False)


def test_single_point_spike_is_ignored():
  dist, yaw, vel = _path(30., lambda d: 0.)
  yaw[20] = 1 / 50. * 30.  # one bogus 50 m radius point
  est = vc.estimate(dist, yaw, vel, 30., 0.)
  assert est.v_allowed > 35.
