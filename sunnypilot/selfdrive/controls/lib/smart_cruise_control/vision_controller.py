"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Oxford rewrite: the controller now reads the road curvature along the driving
model's predicted path (yaw rate / speed vs distance), works out the fastest speed
that still lets us brake gently into the tightest point ahead, and publishes a
confidence score so the planner can let a confident camera estimate raise a lower
map-based target. Math lives in vision_curve.py.
"""
from collections import deque

import numpy as np

import cereal.messaging as messaging
from cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import vision_curve as vc

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState

ACTIVE_STATES = (VisionState.entering, VisionState.turning, VisionState.leaving)
ENABLED_STATES = (VisionState.enabled, VisionState.overriding, *ACTIVE_STATES)

# State machine hysteresis. GUESS values.
_ENTER_MARGIN = 1.0      # m/s. Start a cycle when the allowed speed is this far below current/cruise speed.
_ABORT_MARGIN = 2.5      # m/s. Abort ENTERING when the allowed speed climbs back this far above v_ego.
_TURNING_TIME = 1.5      # s. Limiting point closer than this (in time) counts as being in the curve.
_TURNING_MIN_DIST = 15.  # m.
_LEAVING_MARGIN = 1.0    # m/s. Allowed speed within this of v_ego (or below) means the curve still limits us.
_EXIT_MARGIN = 2.0       # m/s. TURNING -> LEAVING once allowed speed is this far above v_ego (hysteresis).

# Output shaping.
_V_FILTER_TAU = 0.5      # s. Light filter on the raw estimate to stop frame noise reaching ICBM.
_LEAVING_ACC = 0.6       # m/s^2. How fast the target may rise again on the way out. GUESS.
_A_TARGET_TIME = 2.0     # s. a_target = (v_target - v_ego) / this, clipped.
_A_TARGET_MIN = -1.5
_A_TARGET_MAX = 0.6

_CONF_HISTORY = int(1.0 / DT_MDL)  # 1 s of estimates for the consistency check
_CONF_TAU = 0.5          # s. Smoothing on the published confidence.


class SmartCruiseControlVision:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.enabled = self.params.get_bool("SmartCruiseControlVision")
    self.v_cruise_setpoint = 0.

    self.state = VisionState.disabled
    self.current_lat_acc = 0.
    self.max_pred_lat_acc = 0.

    self.estimate: vc.CurveEstimate | None = None
    self.v_allowed = V_CRUISE_UNSET     # filtered raw estimate
    self.v_out = V_CRUISE_UNSET         # rate-limited output while active
    self.confidence = 0.
    self._history: deque[float] = deque(maxlen=_CONF_HISTORY)

  # --- public helpers used by the planner --------------------------------------

  @property
  def valid(self) -> bool:
    return self.estimate is not None and self.is_enabled

  @property
  def sight_dist(self) -> float:
    return self.estimate.sight_dist if self.estimate is not None else 0.

  @property
  def curve_dist(self) -> float:
    return self.estimate.curve_dist if self.estimate is not None else 0.

  def get_a_target_from_control(self) -> float:
    return self.a_target

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(self.v_out, MIN_V)
    return V_CRUISE_UNSET

  # --- update ------------------------------------------------------------------

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlVision")

  def _update_calculations(self, sm: messaging.SubMaster) -> None:
    if not self.long_enabled:
      self.estimate = None
      self._history.clear()
      self.confidence = 0.
      return

    model = sm['modelV2']
    current_curvature = sm['controlsState'].curvature
    self.current_lat_acc = self.v_ego ** 2 * abs(current_curvature)

    dist = np.array(model.position.x)
    yaw_rate = np.array(model.orientationRate.z)
    vel = np.array(model.velocity.x)
    n = min(len(dist), len(yaw_rate), len(vel))
    if n < 2:
      self.estimate = None
      return

    est = vc.estimate(dist[:n], yaw_rate[:n], vel[:n], self.v_ego, current_curvature)
    self.estimate = est
    self.max_pred_lat_acc = est.max_pred_lat_acc

    # light low-pass so frame jitter does not reach the cruise buttons
    if self.v_allowed == V_CRUISE_UNSET:
      self.v_allowed = est.v_allowed
    else:
      alpha = DT_MDL / (DT_MDL + _V_FILTER_TAU)
      self.v_allowed += alpha * (est.v_allowed - self.v_allowed)

    # confidence
    self._history.append(est.v_allowed)
    yaw_std = np.array(model.orientationRate.zStd)[:n] if len(model.orientationRate.zStd) else None
    lane_probs = list(model.laneLineProbs)[1:3]
    c_now = vc.model_confidence(yaw_rate[:n], yaw_std, lane_probs) * vc.consistency_confidence(np.array(self._history))
    alpha_c = DT_MDL / (DT_MDL + _CONF_TAU)
    self.confidence += alpha_c * (c_now - self.confidence)

  def _in_curve(self) -> bool:
    # The limiting point is close AND it is actually limiting us (on a straight road the
    # limiting point is trivially at 0 m, but v_allowed is then well above v_ego).
    est = self.estimate
    return est is not None and self.v_allowed <= self.v_ego + _LEAVING_MARGIN and \
      est.curve_dist <= max(_TURNING_MIN_DIST, self.v_ego * _TURNING_TIME)

  def _update_state_machine(self) -> tuple[bool, bool]:
    v_ref = min(self.v_ego, self.v_cruise_setpoint) if self.v_cruise_setpoint > 0 else self.v_ego

    if self.state != VisionState.disabled:
      if not self.long_enabled or not self.enabled:
        self.state = VisionState.disabled
      elif self.long_override:
        self.state = VisionState.overriding
      elif self.estimate is None:
        self.state = VisionState.enabled

      elif self.state == VisionState.enabled:
        if self.v_ego > MIN_V and self.v_allowed < v_ref - _ENTER_MARGIN:
          self.state = VisionState.turning if self._in_curve() else VisionState.entering

      elif self.state == VisionState.overriding:
        self.state = VisionState.enabled

      elif self.state == VisionState.entering:
        if self._in_curve():
          self.state = VisionState.turning
        elif self.v_allowed > self.v_ego + _ABORT_MARGIN:
          self.state = VisionState.enabled

      elif self.state == VisionState.turning:
        if self.v_allowed > self.v_ego + _EXIT_MARGIN:
          self.state = VisionState.leaving

      elif self.state == VisionState.leaving:
        if self.v_allowed < self.v_ego - _ENTER_MARGIN:
          self.state = VisionState.turning if self._in_curve() else VisionState.entering
        # Done once the rate-limited target has caught up with what the road allows.
        elif self.v_out >= min(self.v_allowed, self.v_cruise_setpoint) - 0.1:
          self.state = VisionState.enabled

    elif self.long_enabled and self.enabled:
      self.state = VisionState.overriding if self.long_override else VisionState.enabled

    return self.state in ENABLED_STATES, self.state in ACTIVE_STATES

  def _update_solution(self) -> float:
    if self.state not in ACTIVE_STATES:
      self.v_out = max(self.v_ego, self.v_allowed) if self.v_allowed != V_CRUISE_UNSET else self.v_ego
      return self.a_ego

    # Drops follow the estimate straight away (safety); rises are rate limited so
    # the car rolls back on smoothly and ICBM is not asked to chase noise.
    if self.v_allowed <= self.v_out:
      self.v_out = self.v_allowed
    else:
      self.v_out = min(self.v_allowed, self.v_out + _LEAVING_ACC * DT_MDL)

    return float(np.clip((self.v_out - self.v_ego) / _A_TARGET_TIME, _A_TARGET_MIN, _A_TARGET_MAX))

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise_setpoint = v_cruise_setpoint

    self._update_params()
    self._update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()
    self.a_target = self._update_solution()
    self.v_target = self.v_out

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
