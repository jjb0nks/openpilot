"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

import cereal.messaging as messaging
from cereal import custom, log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_controller import SmartCruiseControlVision

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState


def generate_modelV2(speed: float = 30., curvature_fn=lambda d: 0.):
  """Constant-speed model path; road curvature given as a function of distance ahead."""
  model = messaging.new_message('modelV2')
  t = np.array(ModelConstants.T_IDXS)
  dist = speed * t
  k = np.array([curvature_fn(d) for d in dist])
  position = log.XYZTData.new_message()
  position.x = [float(x) for x in dist]
  model.modelV2.position = position
  orientationRate = log.XYZTData.new_message()
  orientationRate.z = [float(z) for z in k * speed]
  orientationRate.zStd = [0.005 for _ in t]
  model.modelV2.orientationRate = orientationRate
  velocity = log.XYZTData.new_message()
  velocity.x = [float(speed) for _ in t]
  model.modelV2.velocity = velocity
  model.modelV2.laneLineProbs = [0.5, 0.9, 0.9, 0.5]
  return model


def generate_carState():
  car_state = messaging.new_message('carState')
  speed = 30
  v_cruise = 50
  car_state.carState.vEgo = float(speed)
  car_state.carState.standstill = False
  car_state.carState.vCruise = float(v_cruise * 3.6)

  return car_state


def generate_controlsState():
  controls_state = messaging.new_message('controlsState')
  controls_state.controlsState.curvature = 0.0

  return controls_state


class TestSmartCruiseControlVision:

  def setup_method(self):
    self.params = Params()
    self.reset_params()
    self.scc_v = SmartCruiseControlVision()

    mdl = generate_modelV2()
    cs = generate_carState()
    controls_state = generate_controlsState()
    self.sm = {'modelV2': mdl.modelV2, 'carState': cs.carState, 'controlsState': controls_state.controlsState}

  def reset_params(self):
    self.params.put_bool("SmartCruiseControlVision", True, block=True)

  def test_initial_state(self):
    assert self.scc_v.state == VisionState.disabled
    assert not self.scc_v.is_active
    assert self.scc_v.output_v_target == V_CRUISE_UNSET
    assert self.scc_v.output_a_target == 0.

  def test_system_disabled(self):
    self.params.put_bool("SmartCruiseControlVision", False, block=True)
    self.scc_v.enabled = self.params.get_bool("SmartCruiseControlVision")

    for _ in range(int(10. / DT_MDL)):
      self.scc_v.update(self.sm, True, False, 0., 0., 0.)
    assert self.scc_v.state == VisionState.disabled
    assert not self.scc_v.is_active

  def test_disabled(self):
    for _ in range(int(10. / DT_MDL)):
      self.scc_v.update(self.sm, False, False, 0., 0., 0.)
    assert self.scc_v.state == VisionState.disabled

  def test_transition_disabled_to_enabled(self):
    for _ in range(int(10. / DT_MDL)):
      self.scc_v.update(self.sm, True, False, 0., 0., 0.)
    assert self.scc_v.state == VisionState.enabled

  def _run(self, seconds: float, v_ego: float, v_cruise: float = 40.):
    for _ in range(int(seconds / DT_MDL)):
      self.scc_v.update(self.sm, True, False, v_ego, 0., v_cruise)

  def test_straight_road_stays_enabled(self):
    self._run(3., 30.)
    assert self.scc_v.state == VisionState.enabled
    assert self.scc_v.output_v_target == V_CRUISE_UNSET
    assert self.scc_v.confidence > 0.8

  def test_curve_ahead_enters_and_lowers_target(self):
    self.sm['modelV2'] = generate_modelV2(30., lambda d: 1 / 200. if d > 120. else 0.).modelV2
    self._run(3., 30.)
    assert self.scc_v.state == VisionState.entering
    assert MIN_V <= self.scc_v.output_v_target < 30.
    assert self.scc_v.output_a_target < 0.
    assert 80. < self.scc_v.curve_dist < 200.

  def test_in_curve_is_turning(self):
    self.sm['modelV2'] = generate_modelV2(25., lambda d: 1 / 150.).modelV2
    self.sm['controlsState'].curvature = 1 / 150.
    self._run(3., 25.)
    assert self.scc_v.state == VisionState.turning

  def test_single_spike_does_not_enter(self):
    mdl = generate_modelV2(30.)
    z = list(mdl.modelV2.orientationRate.z)
    z[20] = 30. / 50.
    mdl.modelV2.orientationRate.z = z
    self.sm['modelV2'] = mdl.modelV2
    self._run(3., 30.)
    assert self.scc_v.state == VisionState.enabled

  def test_target_rises_smoothly_after_curve(self):
    self.sm['modelV2'] = generate_modelV2(20., lambda d: 1 / 120.).modelV2
    self._run(3., 20.)
    assert self.scc_v.is_active
    v_before = self.scc_v.output_v_target
    self.sm['modelV2'] = generate_modelV2(20.).modelV2
    self._run(1., 20.)
    assert self.scc_v.state == VisionState.leaving
    assert self.scc_v.output_v_target - v_before <= 0.7  # ~0.6 m/s^2 rate limit over 1 s
