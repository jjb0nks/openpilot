"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import math

from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_position import (
  MAX_MARGIN, DistanceHistory, advance_along, parse_mapd_position, uncertainty_margin,
)

EARTH_R = 6373000.0
LAT0, LON0 = 37.0, -122.0


def to_latlon(x, y):
  return LAT0 + math.degrees(y / EARTH_R), LON0 + math.degrees(x / (EARTH_R * math.cos(math.radians(LAT0))))


def to_xy(lat, lon):
  return math.radians(lon - LON0) * math.cos(math.radians(LAT0)) * EARTH_R, math.radians(lat - LAT0) * EARTH_R


def arc(radius, degrees, step=5.0):
  """Points of a left curve of `radius` starting at the origin heading north."""
  pts = []
  n = int(radius * math.radians(degrees) / step)
  for i in range(n + 1):
    a = i * step / radius
    pts.append(to_latlon(-radius + radius * math.cos(a), radius * math.sin(a)))
  return pts


class TestDistanceHistory:
  def test_distance_since_interpolates(self):
    h = DistanceHistory()
    for i in range(101):  # 5 s at 20 Hz, 10 m/s
      h.add(int(i * 0.05e9), 10.0)
    assert abs(h.distance_since(int(2.0e9)) - 30.0) < 1e-6
    assert abs(h.distance_since(int(2.025e9)) - 29.75) < 1e-6

  def test_outside_history(self):
    h = DistanceHistory()
    for i in range(200):  # 10 s, history keeps 5
      h.add(int(i * 0.05e9), 10.0)
    assert h.distance_since(int(1.0e9)) is None
    assert h.distance_since(int(20e9)) == 0.0
    assert DistanceHistory().distance_since(0) is None


class TestAdvanceAlong:
  def test_follows_the_curve(self):
    pts = arc(50.0, 120)
    lat, lon = advance_along(pts, pts[0][0], pts[0][1], 0.0, 50.0 * math.radians(60))
    x, y = to_xy(lat, lon)
    want = (-50 + 50 * math.cos(math.radians(60)), 50 * math.sin(math.radians(60)))
    assert math.hypot(x - want[0], y - want[1]) < 0.5  # chords of 5 m on a 50 m radius

  def test_past_the_end_goes_straight(self):
    pts = [to_latlon(0, 0), to_latlon(0, 10)]
    lat, lon = advance_along(pts, *pts[0], 0.0, 25.0)
    x, y = to_xy(lat, lon)
    assert abs(x) < 1e-6 and abs(y - 25.0) < 1e-6

  def test_no_road_uses_bearing(self):
    lat, lon = advance_along([], LAT0, LON0, 90.0, 10.0)
    x, y = to_xy(lat, lon)
    assert abs(x - 10.0) < 1e-6 and abs(y) < 1e-6

  def test_zero_distance(self):
    assert advance_along(arc(50, 90), 37.1, -122.1, 0.0, 0.0) == (37.1, -122.1)


class TestParseAndMargin:
  def test_parse(self):
    raw = json.dumps({"valid": True, "latitude": 37.0, "longitude": -122.0, "gpsStatus": "ok"})
    assert parse_mapd_position(raw)["valid"]
    assert parse_mapd_position("{}") is None  # stock mapd's reset value
    assert parse_mapd_position(None) is None
    assert parse_mapd_position("not json") is None

  def test_margin(self):
    assert uncertainty_margin(3.0) == 0.0
    assert uncertainty_margin(15.0) == 20.0
    assert uncertainty_margin(1000.0) == MAX_MARGIN
    assert uncertainty_margin(float('nan')) == MAX_MARGIN
