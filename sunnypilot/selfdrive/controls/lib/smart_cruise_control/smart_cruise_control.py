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
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_handoff import handoff_map_target

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState

HANDOFF_VISION_STATES = (VisionState.entering, VisionState.turning)


class SmartCruiseControl:
  def __init__(self, button_control: bool = False):
    self.params = Params()
    self.vision = SmartCruiseControlVision(button_control)
    self.map = SmartCruiseControlMap(button_control)
    self.vision_handoff = self.params.get_bool("SmartCruiseControlMapVisionHandoff")
    self.frame = -1

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.vision_handoff = self.params.get_bool("SmartCruiseControlMapVisionHandoff")

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float, v_cruise: float) -> None:
    self.frame += 1
    self._update_params()

    self.map.update(long_enabled, long_override, v_ego, a_ego, v_cruise)
    self.vision.update(sm, long_enabled, long_override, v_ego, a_ego, v_cruise)

    # Map far, vision near: once SCC-V sees the curve SCC-M is slowing for, let it raise the map target (capped).
    if self.vision_handoff and self.map.is_active and self.vision.enabled:
      self.map.output_v_target = handoff_map_target(self.map.output_v_target, self.vision.output_v_target,
                                                    self.vision.state in HANDOFF_VISION_STATES,
                                                    self.map.target_distance, v_ego)
