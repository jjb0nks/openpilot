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

The camera's curve estimate gets worse with distance, not with time: in logs from
Empire Grade (20-41 mph) and Highway 17 (about 50 mph), estimates within 40 m were
more than 5 mph off 2-13% of the time, 20-23% at 40-60 m, and 30-60% beyond 60 m.
So the hand-off waits until the map's curve is within a fixed distance.
"""
HANDOFF_DISTANCE = 50.0  # m, how close the map's curve must be before SCC-V is trusted on it
MAX_VISION_RAISE = 4.5   # m/s (about 10 mph), most SCC-V may raise the map target


def handoff_map_target(v_map: float, v_vision: float, vision_on_curve: bool,
                       target_distance: float) -> float:
  """Map target after the hand-off.

  v_map: SCC-M output target (m/s). v_vision: SCC-V output target (m/s).
  vision_on_curve: SCC-V is entering or in a turn, so it sees a curve ahead.
  target_distance: distance (m) from the car to the map point that sets v_map.
  """
  if not vision_on_curve:
    return v_map  # camera doesn't see a curve (or can't): keep the map's slowdown
  if target_distance > HANDOFF_DISTANCE:
    return v_map  # curve still too far for the camera to judge well: map alone decides
  return min(max(v_map, v_vision), v_map + MAX_VISION_RAISE)
