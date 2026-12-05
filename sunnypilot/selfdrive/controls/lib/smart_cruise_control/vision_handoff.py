"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Map-to-vision hand-off for Smart Cruise Control, on the way out of turns.

SCC-M knows about curves long before the camera can see them, and its braking for
them stands. But on the way out, map smoothing and the map's own geometry keep the
target low for a while after the road has straightened, so the car is slow to speed
back up. SCC-V sees the road opening up. So while the car is exiting a turn (SCC-V
in its leaving state, or for EXIT_HOLD_TIME after it, as long as SCC-V sees no new
curve) the map target may be raised to SCC-V's target, by at most MAX_VISION_RAISE,
so a bad map or a fooled camera can't move it far. On the way into a turn the map
target is left alone.

The camera's curve estimate gets worse with distance, not with time: in logs from
Empire Grade (20-41 mph) and Highway 17 (about 50 mph), estimates within 40 m were
more than 5 mph off 2-13% of the time, 20-23% at 40-60 m, and 30-60% beyond 60 m.
So the hand-off waits until the map's curve is within a fixed distance.
"""
HANDOFF_DISTANCE = 50.0  # m, how close the map's curve must be before SCC-V is trusted on it
MAX_VISION_RAISE = 4.5   # m/s (about 10 mph), most SCC-V may raise the map target
EXIT_HOLD_TIME = 2.0     # s, the exit lasts this long after SCC-V stops reporting it, if no new curve shows up


class TurnExitTracker:
  """Whether the car is exiting a turn, from SCC-V's state each cycle.

  SCC-V's leaving state only lasts while lateral acceleration falls from 1.3 to 1.1 m/s^2,
  which is often a fraction of a second. The exit is held for hold_frames more cycles while
  SCC-V is back in its plain enabled state (no curve ahead); any other state ends it.
  """

  def __init__(self, hold_frames: int):
    self.hold_frames = hold_frames
    self.frames_left = 0

  def update(self, leaving: bool, holdable: bool) -> bool:
    """leaving: SCC-V is leaving a turn. holdable: SCC-V is enabled and sees no curve."""
    if leaving:
      self.frames_left = self.hold_frames
      return True
    if holdable and self.frames_left > 0:
      self.frames_left -= 1
      return True
    self.frames_left = 0
    return False


def handoff_map_target(v_map: float, v_vision: float, exiting_turn: bool,
                       target_distance: float) -> float:
  """Map target after the hand-off.

  v_map: SCC-M output target (m/s). v_vision: SCC-V output target (m/s), or its
  no-limit value once SCC-V no longer sees a curve.
  exiting_turn: from TurnExitTracker.
  target_distance: distance (m) from the car to the map point that sets v_map.
  """
  if not exiting_turn:
    return v_map  # entering a turn, or not in one: keep the map's slowdown
  if target_distance > HANDOFF_DISTANCE:
    return v_map  # curve still too far for the camera to judge well: map alone decides
  return min(max(v_map, v_vision), v_map + MAX_VISION_RAISE)
