"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Map-to-vision hand-off for Smart Cruise Control.

SCC-M knows about curves long before the camera can see them, but its curve speed
comes from map geometry and can be too low. Once the curve is close enough that
SCC-V is looking at it, SCC-V measures the curve the car is actually on. With the
hand-off on, the map target may be raised to SCC-V's target in that situation, by
at most MAX_VISION_RAISE, so a bad map or a fooled camera can't move it far.
"""
VISION_HORIZON = 5.0    # s, how far ahead (in time at the current speed) SCC-V is trusted to see a curve
MAX_VISION_RAISE = 4.5  # m/s (about 10 mph), most SCC-V may raise the map target


def handoff_map_target(v_map: float, v_vision: float, vision_on_curve: bool,
                       target_distance: float, v_ego: float) -> float:
  """Map target after the hand-off.

  v_map: SCC-M output target (m/s). v_vision: SCC-V output target (m/s).
  vision_on_curve: SCC-V is entering or in a turn, so it sees a curve ahead.
  target_distance: distance (m) from the car to the map point that sets v_map.
  """
  if not vision_on_curve:
    return v_map  # camera doesn't see a curve (or can't): keep the map's slowdown
  if target_distance > max(v_ego, 0.0) * VISION_HORIZON:
    return v_map  # curve still beyond what the camera can see: map alone decides
  return min(max(v_map, v_vision), v_map + MAX_VISION_RAISE)
