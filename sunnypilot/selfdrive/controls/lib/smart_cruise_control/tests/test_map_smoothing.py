"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
import random

from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_smoothing import (
  NO_CURVE_VELOCITY, smooth_target_velocities,
)
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_target import hybrid_max_curvature, vision_output_target
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_handoff import (
  HANDOFF_DISTANCE, MAX_VISION_RAISE, TurnExitTracker, handoff_map_target,
)

LAT_A = 2.0
EARTH_R = 6373000.0
LAT0, LON0 = 37.0, -122.0


def to_points(xy, velocity=10.0):
  """Local metres -> mapd-style target velocity entries."""
  out = []
  for x, y in xy:
    lat = LAT0 + math.degrees(y / EARTH_R)
    lon = LON0 + math.degrees(x / (EARTH_R * math.cos(math.radians(LAT0))))
    out.append({"latitude": lat, "longitude": lon, "velocity": velocity})
  return out


def road(radius, turn_deg, spacing=6.0, jitter=0.0, seed=0, straight=150.0):
  """Straight, then an arc of `radius` turning `turn_deg`, then straight; nodes every `spacing` m."""
  rnd = random.Random(seed)
  pts, x, y, h = [], 0.0, 0.0, 0.0

  def add():
    pts.append((x + rnd.gauss(0, jitter), y + rnd.gauss(0, jitter)))

  for _ in range(int(straight / spacing)):
    add()
    x += spacing
  n = max(2, int(radius * math.radians(turn_deg) / spacing))
  for _ in range(n):
    h += math.radians(turn_deg) / n
    x += spacing * math.cos(h)
    y += spacing * math.sin(h)
    add()
  for _ in range(int(straight / spacing)):
    x += spacing * math.cos(h)
    y += spacing * math.sin(h)
    add()
  return pts


def min_radius(points):
  v = min(p["velocity"] for p in points)
  return v * v / LAT_A


class TestMapSmoothing:
  def test_clean_curves_keep_their_radius(self):
    for radius, turn in [(60, 90), (106, 60), (180, 60), (300, 40)]:
      r = min_radius(smooth_target_velocities(to_points(road(radius, turn)), LAT_A))
      assert 0.9 * radius <= r <= 1.05 * radius, (radius, r)

  def test_node_noise_is_averaged_out(self):
    # half a metre of node noise: mapd's three-node method reads these as ~15-25 m curves
    for radius, turn in [(106, 60), (180, 60)]:
      for seed in range(10):
        r = min_radius(smooth_target_velocities(to_points(road(radius, turn, jitter=0.3, seed=seed)), LAT_A))
        assert r >= 0.7 * radius, (radius, seed, r)

  def test_never_much_faster_than_the_real_curve(self):
    # the unsafe direction: a smoothed radius well above the true one
    for radius, turn in [(12, 180), (20, 180), (35, 90), (60, 90), (106, 60), (180, 60)]:
      for seed in range(10):
        r = min_radius(smooth_target_velocities(to_points(road(radius, turn, jitter=0.15, seed=seed)), LAT_A))
        assert r <= 1.15 * radius, (radius, seed, r)

  def test_straight_road_has_no_limit(self):
    pts = to_points([(6.0 * i, 0.0) for i in range(60)])
    assert all(p["velocity"] == NO_CURVE_VELOCITY for p in smooth_target_velocities(pts, LAT_A))

  def test_map_jog_is_not_a_hairpin(self):
    # a 3 m sideways jog between two nodes on an otherwise straight road; mapd reads it as a ~10 m hairpin
    xy = [(6.0 * i, 0.0) for i in range(30)] + [(6.0 * i, 3.0) for i in range(30, 60)]
    assert min_radius(smooth_target_velocities(to_points(xy), LAT_A)) > 200

  def test_entries_pass_through_and_keep_positions(self):
    pts = to_points(road(106, 60))
    pts.insert(5, {"latitude": 0.0, "longitude": 0.0, "velocity": 0.0})  # mapd's empty entry
    out = smooth_target_velocities(pts, LAT_A)
    assert len(out) == len(pts)
    assert out[5] == pts[5]
    assert all(a["latitude"] == b["latitude"] and a["longitude"] == b["longitude"] for a, b in zip(out, pts, strict=True))

  def test_too_little_data_is_unchanged(self):
    pts = to_points([(0, 0), (5, 0), (10, 1)])
    assert smooth_target_velocities(pts, LAT_A) == pts
    assert smooth_target_velocities([], LAT_A) == []


class TestVisionHandoff:
  def test_curve_beyond_handoff_distance_keeps_map(self):
    assert handoff_map_target(14.0, 18.0, True, HANDOFF_DISTANCE + 10) == 14.0

  def test_gate_is_distance_not_time(self):
    # 92 m used to be inside the gate at 41 mph (5 s); it is now outside whatever the speed
    assert handoff_map_target(14.0, 18.0, True, 92.0) == 14.0
    assert handoff_map_target(14.0, 18.0, True, HANDOFF_DISTANCE) == 18.0

  def test_vision_raises_map_on_turn_exit(self):
    assert handoff_map_target(14.0, 17.0, True, 40.0) == 17.0

  def test_after_vision_lets_go_raise_is_the_cap(self):
    # once SCC-V is back to plain enabled its target is the no-limit value: only the cap applies
    assert handoff_map_target(14.0, 70.8, True, 30.0) == 14.0 + MAX_VISION_RAISE

  def test_raise_is_capped(self):
    assert handoff_map_target(14.0, 40.0, True, 40.0) == 14.0 + MAX_VISION_RAISE

  def test_vision_never_lowers_map_target(self):
    assert handoff_map_target(14.0, 10.0, True, 40.0) == 14.0

  def test_no_raise_unless_exiting(self):
    # entering or in a turn, or no turn at all: the map's slowdown stands
    assert handoff_map_target(14.0, 255.0, False, 40.0) == 14.0
    assert handoff_map_target(14.0, 17.0, False, 10.0) == 14.0


class TestTurnExitTracker:
  def run(self, states, hold=3):
    t = TurnExitTracker(hold)
    return [t.update(leaving=s == 'leaving', holdable=s == 'enabled') for s in states]

  def test_entering_and_turning_are_not_exits(self):
    assert self.run(['enabled', 'entering', 'turning', 'turning']) == [False] * 4

  def test_leaving_is_an_exit_and_is_held(self):
    assert self.run(['turning', 'leaving', 'enabled', 'enabled', 'enabled', 'enabled']) == \
      [False, True, True, True, True, False]

  def test_new_curve_ends_the_exit(self):
    assert self.run(['leaving', 'enabled', 'entering', 'enabled']) == [True, True, False, False]

  def test_back_into_the_turn_ends_the_exit(self):
    assert self.run(['leaving', 'turning', 'enabled']) == [True, False, False]

  def test_override_or_disable_ends_the_exit(self):
    assert self.run(['leaving', 'overriding', 'enabled']) == [True, False, False]
    assert self.run(['leaving', 'disabled', 'enabled']) == [True, False, False]


class TestHybridCurvature:
  R = 50.0  # m, curve radius used in these tests

  def test_constant_speed_matches_plain_curvature(self):
    v = 15.0
    rate = [0.0] * 20 + [v / self.R] * 13
    assert abs(hybrid_max_curvature(rate, [v] * 33, v) - 1 / self.R) < 1e-9

  def test_predicted_braking_reads_the_real_curve(self):
    # model expects slowing from 20 to 12 m/s before a 50 m curve; yaw rate there = 12 / 50
    v_ego, v_curve = 20.0, 12.0
    vel = [20.0 - 8.0 * i / 20 for i in range(21)] + [v_curve] * 12
    rate = [0.0] * 21 + [v_curve / self.R] * 12
    assert abs(hybrid_max_curvature(rate, vel, v_ego) - 1 / self.R) < 1e-9
    # the current formula, lat acc / v_ego^2, under-reads it by (12/20)^2
    old = max(r * v for r, v in zip(rate, vel, strict=True)) / v_ego ** 2
    assert old < 0.4 / self.R

  def test_predicted_speed_up_is_not_trusted(self):
    # model expects speeding up from 10 to 14 m/s: curvature uses the current 10 m/s, not 14
    v_ego = 10.0
    rate = [14.0 / self.R] * 33
    assert abs(hybrid_max_curvature(rate, [14.0] * 33, v_ego) - 14.0 / (self.R * v_ego)) < 1e-9

  def test_low_speed_floor_and_empty(self):
    assert hybrid_max_curvature([0.2], [0.0], 0.0) == 0.2
    assert hybrid_max_curvature([], [], 10.0) == 0.0


class TestVisionCurveSpeedTarget:
  H = 4.0  # SCC-V's _NO_OVERSHOOT_TIME_HORIZON

  def test_default_keeps_entering_offset(self):
    assert vision_output_target(16.0, -1.0, self.H, curve_speed_only=False) == 12.0

  def test_curve_speed_only_drops_braking_offset(self):
    assert vision_output_target(16.0, -1.0, self.H, curve_speed_only=True) == 16.0

  def test_curve_speed_only_keeps_leaving_boost(self):
    assert vision_output_target(16.0, 0.5, self.H, curve_speed_only=True) == 18.0
