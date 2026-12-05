"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.sunnypilot.mapd.live_map_data.odometry_feed import OdometryFeed

S = int(1e9)


def gps(lat=37.0, has_fix=True):
  return (lat, -122.0, 3.5, 10.0, 0.3, has_fix)


class TestOdometryFeed:
  def test_nothing_before_wheel_speed(self):
    f = OdometryFeed()
    f.process([(0, 'g', gps())])
    assert f.payload() == {}

  def test_odometer_at_fix_time(self):
    f = OdometryFeed()
    events = [(i * S // 100, 'v', 10.0) for i in range(101)]  # 1 s at 10 m/s
    events.append((S // 2 + S // 200, 'g', gps()))           # fix half way (between two wheel samples)
    f.process(reversed(events))                              # order of arrival does not matter
    p = f.payload()
    assert abs(p["odometer"] - 5.05) < 1e-6
    assert p["monoTime"] == S // 2 + S // 200 and p["gps"]["accuracy"] == 3.5 and p["vEgo"] == 10.0

  def test_acceleration_is_integrated(self):
    f = OdometryFeed()
    f.process([(i * S // 100, 'v', i / 10.0) for i in range(101)])  # 0 -> 10 m/s in 1 s
    assert abs(f.distance - 5.0) < 1e-6

  def test_no_fix_sends_odometer_only(self):
    f = OdometryFeed()
    f.process([(i * S // 100, 'v', 10.0) for i in range(101)] + [(S // 2, 'g', gps(has_fix=False))])
    p = f.payload()
    assert p["gps"] is None and abs(p["odometer"] - 10.0) < 1e-6 and p["monoTime"] == S

  def test_old_fix_is_dropped(self):
    f = OdometryFeed()
    f.process([(0, 'v', 10.0), (0, 'g', gps())])
    f.process([(i * S // 10, 'v', 10.0) for i in range(1, 31)])  # 3 s later, no new fix
    assert f.payload()["gps"] is None

  def test_long_gap_not_integrated(self):
    f = OdometryFeed()
    f.process([(0, 'v', 10.0), (10 * S, 'v', 10.0)])
    assert f.distance == 0.0
