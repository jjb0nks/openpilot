"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import os
import re

from openpilot.sunnypilot.mapd.live_map_data.odometry_feed import OdometryFeed

S = int(1e9)


def gps(lat=37.0, has_fix=True):
  return (lat, -122.0, 3.5, 10.0, 0.3, has_fix)


def odo(t_ns, d):
  # as OsmMapData passes it: (logMonoTime of the plan, 'o', (odometerMonoTime, odometer))
  return (t_ns + S // 100, 'o', (t_ns, d))


class TestOdometryFeed:
  def test_nothing_before_odometer(self):
    f = OdometryFeed()
    f.process([(0, 'g', gps())])
    assert f.payload() == {}

  def test_odometer_at_fix_time(self):
    f = OdometryFeed()
    events = [odo(i * S // 20, 10.0 * i / 20) for i in range(21)]  # 1 s at 10 m/s, 20 Hz
    events.append((S // 2 + S // 40, 'g', gps()))                    # fix between two samples
    f.process(reversed(events))
    p = f.payload()
    assert abs(p["odometer"] - 5.25) < 1e-6
    assert abs(p["vEgo"] - 10.0) < 1e-6
    assert p["monoTime"] == S // 2 + S // 40 and p["gps"]["accuracy"] == 3.5

  def test_fix_slightly_after_newest_odometer_is_extrapolated(self):
    f = OdometryFeed()
    f.process([odo(i * S // 20, 10.0 * i / 20) for i in range(21)] + [(S + S // 10, 'g', gps())])
    assert abs(f.payload()["odometer"] - 11.0) < 1e-6

  def test_no_fix_sends_odometer_only(self):
    f = OdometryFeed()
    f.process([odo(i * S // 20, 10.0 * i / 20) for i in range(21)] + [(S // 2, 'g', gps(has_fix=False))])
    p = f.payload()
    assert p["gps"] is None and abs(p["odometer"] - 10.0) < 1e-6 and p["monoTime"] == S

  def test_old_fix_is_dropped(self):
    f = OdometryFeed()
    f.process([odo(0, 0.0), odo(S // 20, 0.5), (S // 40, 'g', gps())])
    f.process([odo(i * S // 20, 0.5 * i) for i in range(2, 61)])  # 3 s later, no new fix
    assert f.payload()["gps"] is None

  def test_planner_restart_starts_over(self):
    f = OdometryFeed()
    f.process([odo(i * S // 20, 100.0 + i) for i in range(10)])
    f.process([odo(S + i * S // 20, float(i)) for i in range(5)])
    assert f.samples[0][1] == 0.0 and len(f.samples) == 5


def test_mapd_manager_never_reads_car_state():
  """carState already has the 15 readers msgq allows; a 16th evicts them all (controls, planner, ...)."""
  here = os.path.dirname(os.path.abspath(__file__))
  for name in ("osm_map_data.py", "base_map_data.py", "odometry_feed.py"):
    src = open(os.path.join(here, "..", "live_map_data", name)).read()
    code = "\n".join(line for line in src.splitlines() if not line.strip().startswith("#"))
    assert not re.search(r"sub_sock\(\s*['\"]carState|SubMaster\([^)]*['\"]carState", code), name
