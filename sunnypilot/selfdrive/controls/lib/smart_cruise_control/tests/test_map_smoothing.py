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
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_target import vision_output_target
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_handoff import (
  MAX_VISION_RAISE, VISION_HORIZON, handoff_map_target,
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
  def test_curve_beyond_camera_keeps_map(self):
    v_ego = 20.0
    far = v_ego * VISION_HORIZON + 10
    assert handoff_map_target(14.0, 18.0, True, far, v_ego) == 14.0

  def test_vision_raises_map_when_it_sees_the_curve(self):
    assert handoff_map_target(14.0, 17.0, True, 50.0, 20.0) == 17.0

  def test_raise_is_capped(self):
    assert handoff_map_target(14.0, 40.0, True, 50.0, 20.0) == 14.0 + MAX_VISION_RAISE

  def test_vision_never_lowers_map_target(self):
    assert handoff_map_target(14.0, 10.0, True, 50.0, 20.0) == 14.0

  def test_no_raise_when_vision_sees_no_curve(self):
    assert handoff_map_target(14.0, 255.0, False, 50.0, 20.0) == 14.0


class TestVisionCurveSpeedTarget:
  H = 4.0  # SCC-V's _NO_OVERSHOOT_TIME_HORIZON

  def test_default_keeps_entering_offset(self):
    assert vision_output_target(16.0, -1.0, self.H, curve_speed_only=False) == 12.0

  def test_curve_speed_only_drops_braking_offset(self):
    assert vision_output_target(16.0, -1.0, self.H, curve_speed_only=True) == 16.0

  def test_curve_speed_only_keeps_leaving_boost(self):
    assert vision_output_target(16.0, 0.5, self.H, curve_speed_only=True) == 18.0
