"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

ICBM brake boost: a deeper set-speed drop while slowing for a curve, released near the target.

Measured on a Hyundai Ioniq 5 (CAN FD): the stock cruise asks for about -0.17 m/s^2 per mph the car is above
the set speed, capped at -1.0 m/s^2 from about 6 mph. So when ICBM sets the curve speed itself, braking
starts firm but fades as the car closes in, and the last few mph take several seconds.

With the boost, the set speed is the lower of the target and the car's speed minus BOOST_GAP, so the stock cruise
keeps braking at its maximum all the way down instead of easing off over the last 6 mph. It is never more than
MAX_EXTRA below the target. Once the car is within RELEASE_GAP of the target, the set speed goes back to the target
and the braking still in progress (about 1 s to fade) closes the rest of the gap.

The set speed only ever goes below the target, never above it, so a car ahead can't cause it to wind up.
"""
from openpilot.common.constants import CV

BOOST_GAP = 6.0 * CV.MPH_TO_MS    # set speed this far below the car's speed gets the stock cruise's strongest braking
ENGAGE_GAP = 4.0 * CV.MPH_TO_MS   # only boost slowdowns of at least this much
RELEASE_GAP = 3.0 * CV.MPH_TO_MS  # hand the set speed back to the target this close to it
MAX_EXTRA = 8.0 * CV.MPH_TO_MS    # never put the set speed more than this below the target


def boosted_set_speed(v_target: float, v_ego: float, active: bool) -> tuple[float, bool]:
  """Set speed (m/s) for ICBM to press towards, and whether the boost is active.

  v_target: planner target speed (m/s). v_ego: car speed (m/s). active: boost state from the previous call.
  """
  gap = v_ego - v_target
  if active and gap <= RELEASE_GAP:
    active = False
  elif not active and gap >= ENGAGE_GAP:
    active = True

  if not active:
    return v_target, False
  return max(v_target - MAX_EXTRA, min(v_target, v_ego - BOOST_GAP)), True
