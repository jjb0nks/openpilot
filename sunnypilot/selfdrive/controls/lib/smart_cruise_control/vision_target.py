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

Curvature correction: SCC-V gets the sharpest curve ahead by dividing the model's
predicted lateral acceleration (turn rate x predicted speed) by the current speed
squared. That is only the curve's curvature if the model expects the speed to stay
the same. When the model expects braking before the curve, it under-reads the
curve, so the target is too fast. hybrid_max_curvature() divides each point's turn
rate by the speed the model expects there instead, but never by more than the
current speed, because the model's predicted speed-ups tend to be optimistic.
"""
import numpy as np


def vision_output_target(v_curve: float, a_target: float, horizon: float, curve_speed_only: bool) -> float:
  """SCC-V output target (m/s) from its curve speed v_curve (already floored at MIN_V)."""
  offset = a_target * horizon
  if curve_speed_only:
    offset = max(offset, 0.0)
  return v_curve + offset


def hybrid_max_curvature(rate_plan, vel_plan, v_ego: float) -> float:
  """Sharpest curvature (1/m) on the model's predicted path.

  rate_plan: predicted yaw rate at each point (rad/s). vel_plan: predicted speed at
  each point (m/s). Each point's curvature is |yaw rate| / speed, using the lower of
  the predicted and current speed (and at least 1 m/s).
  """
  rate = np.abs(np.asarray(rate_plan, dtype=float))
  v_ref = np.maximum(np.minimum(np.asarray(vel_plan, dtype=float), v_ego), 1.0)
  return float(np.max(rate / v_ref)) if rate.size else 0.0
