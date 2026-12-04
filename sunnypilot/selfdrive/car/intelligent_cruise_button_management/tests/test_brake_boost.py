"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.brake_boost import (
  BOOST_GAP, MAX_EXTRA, boosted_set_speed,
)

MPH = CV.MPH_TO_MS


class TestBrakeBoost:
  def test_small_slowdown_is_not_boosted(self):
    assert boosted_set_speed(50 * MPH, 53 * MPH, False) == (50 * MPH, False)

  def test_far_above_target_uses_target(self):
    # already 6+ mph above the target: the stock cruise brakes at full strength, no deeper drop needed
    assert boosted_set_speed(40 * MPH, 50 * MPH, False) == (40 * MPH, True)

  def test_close_to_target_drops_below_it(self):
    v_set, active = boosted_set_speed(40 * MPH, 44 * MPH, False)
    assert active
    assert abs(v_set - (44 * MPH - BOOST_GAP)) < 1e-9  # 38 mph keeps a 6 mph gap

  def test_never_more_than_max_extra_below_target(self):
    _, active = boosted_set_speed(40 * MPH, 50 * MPH, False)
    for tenth in range(30, 200):
      v_set, active = boosted_set_speed(40 * MPH, 40 * MPH + tenth / 10 * MPH, active)
      assert v_set >= 40 * MPH - MAX_EXTRA - 1e-9

  def test_never_above_target(self):
    for v_ego in range(30, 80):
      for active in (False, True):
        v_set, _ = boosted_set_speed(40 * MPH, v_ego * MPH, active)
        assert v_set <= 40 * MPH + 1e-9

  def test_releases_near_target(self):
    _, active = boosted_set_speed(40 * MPH, 50 * MPH, False)
    v_set, active = boosted_set_speed(40 * MPH, 42.5 * MPH, active)
    assert not active and v_set == 40 * MPH

  def test_hysteresis_keeps_boost_between_release_and_engage(self):
    _, active = boosted_set_speed(40 * MPH, 50 * MPH, False)
    _, active = boosted_set_speed(40 * MPH, 43.5 * MPH, active)  # between release (3) and engage (4) mph
    assert active
