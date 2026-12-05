"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import cereal.messaging as messaging
from cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_controller import SmartCruiseControlVision
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_controller import SmartCruiseControlMap
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_handoff import (
  EXIT_HOLD_TIME, TurnExitTracker, handoff_map_target,
)

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState


class SmartCruiseControl:
  def __init__(self, button_control: bool = False):
    self.params = Params()
    self.vision = SmartCruiseControlVision(button_control)
    self.map = SmartCruiseControlMap(button_control)
    self.vision_handoff = self.params.get_bool("SmartCruiseControlMapVisionHandoff")
    self.turn_exit = TurnExitTracker(int(EXIT_HOLD_TIME / DT_MDL))
    self.frame = -1

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.vision_handoff = self.params.get_bool("SmartCruiseControlMapVisionHandoff")

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float, v_cruise: float) -> None:
    self.frame += 1
    self._update_params()

    self.map.update(long_enabled, long_override, v_ego, a_ego, v_cruise, mono_time=sm.logMonoTime['carState'])
    self.vision.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)

    # On the way out of a turn, let SCC-V raise the map's lingering low target (capped) so the car speeds back up
    # sooner. Not on the way in: there the map's earlier, lower target stands.
    exiting = self.turn_exit.update(leaving=self.vision.state == VisionState.leaving,
                                    holdable=self.vision.state == VisionState.enabled)
    if self.vision_handoff and self.map.is_active and self.vision.enabled:
      self.map.output_v_target = handoff_map_target(self.map.output_v_target, self.vision.output_v_target,
                                                    exiting, self.map.target_distance)
