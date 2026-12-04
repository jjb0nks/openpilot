"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Output speed for Smart Cruise Control - Vision (SCC-V).

SCC-V works out a curve speed from the model's predicted lateral acceleration, then
adds a_target * horizon to it. While entering a curve a_target is a planned braking
rate (-0.2 to -1.0 m/s^2), so the output sits up to 4 m/s (about 9 mph) below the
curve speed. That suits sunnypilot's own longitudinal control, which treats it as a
short-term target. With Intelligent Cruise Button Management (ICBM) the output
becomes the car's set speed, and the stock cruise slows all the way down to it.

With the curve-speed option on, cars whose set speed is driven by ICBM drop the
downward part of that offset: the set speed goes to the curve speed itself, and the
stock cruise does its own braking to get there. The upward part (used when leaving
a curve) is kept.
"""


def vision_output_target(v_curve: float, a_target: float, horizon: float, curve_speed_only: bool) -> float:
  """SCC-V output target (m/s) from its curve speed v_curve (already floored at MIN_V)."""
  offset = a_target * horizon
  if curve_speed_only:
    offset = max(offset, 0.0)
  return v_curve + offset
