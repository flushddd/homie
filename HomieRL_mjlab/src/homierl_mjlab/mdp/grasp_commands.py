"""Homie waist-grasp target (phase-2 waist bend; phase-3 loco/waist/reach mix).

Phase-2 (default): ``waist_curriculum`` + ``is_waist``; ``enable_arm_reach``
stays False so ``is_target`` stays 0. Arm pose comes from the upper-body
random curriculum in ``env_cfgs`` events.
Phase-3: ``enable_arm_reach`` + ternary mode mix
  ``(p_loco, p_waist_only, p_reach)`` → flags ``(0,0) / (1,0) / (1,1)``.

Viser play: ``create_gui`` exposes target_x/y/z sliders **and** a 3D XYZ
transform gizmo (Enable ON → force ``is_waist`` + stand still; drag the
gizmo or move sliders — they stay in sync).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

from homierl_mjlab.mdp.curriculum import CurriculumScheduler

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

# Homie waist-bend training ranges (``g1_inspire_wiast_config1.target.ranges``).
# Narrow paper defaults (0.15..0.35 / -0.05..0.1) never exceed arm reach 0.49
# → ``need_waist`` stays 0 → ``deviation_waist_joint`` only has zero_loss (keep upright).
_DEFAULT_POS_X = (0.05, 0.65)
_DEFAULT_POS_Y = (-0.35, 0.35)
_DEFAULT_POS_Z = (-1.0, 0.2)
# Phase-3 curriculum starts closer / shallower, then expands to the defaults.
_START_POS_X = (0.15, 0.30)
_START_POS_Y = (-0.12, 0.12)
_START_POS_Z = (-0.25, 0.05)
# Zero reach at start (loco + light waist); ramp reach after warmup in env_cfgs.
_START_MODE_PROBS = (0.80, 0.20, 0.0)  # loco / waist_only / reach
_END_MODE_PROBS = (0.25, 0.25, 0.50)

_ARM_REACH = 0.49
_LEFT_REF = (0.0, 0.1, 0.29)
_RIGHT_REF = (0.0, -0.1, 0.29)


def _lerp_pair(
  start: tuple[float, float], end: tuple[float, float], alpha: float
) -> tuple[float, float]:
  a = float(alpha)
  return (
    start[0] + a * (end[0] - start[0]),
    start[1] + a * (end[1] - start[1]),
  )


def _lerp_triple(
  start: tuple[float, float, float],
  end: tuple[float, float, float],
  alpha: float,
) -> tuple[float, float, float]:
  a = float(alpha)
  return (
    start[0] + a * (end[0] - start[0]),
    start[1] + a * (end[1] - start[1]),
    start[2] + a * (end[2] - start[2]),
  )


class GraspTargetCommand(CommandTerm):
  """Waist-only grasp targets (Homie commented ``waist_on`` path)."""

  cfg: GraspTargetCommandCfg

  def __init__(self, cfg: GraspTargetCommandCfg, env: ManagerBasedRlEnv):
    self.cfg = cfg
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]

    self.target_position = torch.zeros(self.num_envs, 3, device=self.device)
    self.target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.is_target = torch.zeros(self.num_envs, 1, device=self.device)
    self.is_waist = torch.zeros(self.num_envs, 1, device=self.device)
    self.is_target_height = torch.zeros(self.num_envs, 1, device=self.device)
    self.extend_dist = torch.zeros(self.num_envs, 1, device=self.device)
    self.need_waist = torch.zeros(self.num_envs, 1, device=self.device)
    self.is_reachable = torch.zeros(self.num_envs, 1, device=self.device)
    self.target_arm = torch.zeros(self.num_envs, 1, device=self.device)
    self.init_robot_poses = torch.zeros(self.num_envs, 3, device=self.device)

    # Arm curriculum kept for API parity but never enabled (waist-only stage).
    self.arm_curriculum = CurriculumScheduler(
      start_step=50 * 0,
      end_step=50 * 20000,
      min_value=0.5,
      max_value=1.0,
      warmup=50 * 8000,
      ramp=8000,
    )
    # Waist-only stage: start immediately (Homie used start=50*1000).
    self.waist_curriculum = CurriculumScheduler(
      start_step=0,
      end_step=50 * 14000,
      min_value=0.5,
      max_value=0.9,
      warmup=50 * 8000,
      ramp=8000,
    )
    # Phase-3: reach share / target-range expand with ``reach_ratio`` (0→1).
    # Ratio is bumped from tracking_x_vel (same gate as loco arm curriculum),
    # not wall-clock — see ``bump_reach_mode_curriculum_from_tracking``.
    self.reach_ratio = float(cfg.init_reach_ratio)
    # Phase-2+: waist-bend reward scale 0→1 after height tracking is solid
    # (``bump_bend_curriculum_from_tracking`` / ``deviation_waist_joint``).
    self.bend_ratio = float(cfg.init_bend_ratio)
    self.arm_on = False
    self.waist_on = False

    self._left_shoulder_id: int | None = None
    self._right_shoulder_id: int | None = None
    self._left_ee_id: int | None = None
    self._right_ee_id: int | None = None
    for pattern, attr in (
      (".*left_shoulder_pitch_link", "_left_shoulder_id"),
      (".*right_shoulder_pitch_link", "_right_shoulder_id"),
      (".*left_wrist_yaw_link", "_left_ee_id"),
      (".*right_wrist_yaw_link", "_right_ee_id"),
    ):
      try:
        ids, _ = self.robot.find_bodies(pattern, preserve_order=True)
        if len(ids):
          setattr(self, attr, int(ids[0]))
      except Exception:  # noqa: BLE001
        pass

    self.metrics["grasp_active"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["extend_dist"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["need_waist"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["waist_curriculum"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["bend_curriculum"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["bend_curriculum"][:] = self.bend_ratio
    if bool(cfg.enable_arm_reach):
      self.metrics["reach_mode_alpha"] = torch.zeros(self.num_envs, device=self.device)
      self.metrics["target_range_alpha"] = torch.zeros(self.num_envs, device=self.device)
      self.metrics["reach_prob"] = torch.zeros(self.num_envs, device=self.device)

    # Viser play GUI (set by create_gui).
    self._gui_enabled: viser.GuiCheckboxHandle | None = None
    self._gui_sliders: list[viser.GuiSliderHandle] = []
    self._gui_get_env_idx: Callable[[], int] | None = None
    self._gui_extend_dist: Any | None = None
    self._gui_shoulder_dist: Any | None = None
    self._gui_need_waist: Any | None = None
    self._gui_waist_pitch_rad: Any | None = None
    self._gui_waist_pitch_deg: Any | None = None
    self._gui_xform: Any | None = None
    self._gui_xform_dragging: bool = False
    self._gui_syncing_sliders: bool = False
    # Play: ramp body-frame target toward slider/gizmo (avoid Enable snap).
    self._gui_was_active: bool = False
    # Linear EMA (no quintic — retarget re-anchor caused a mid-reach Z dip).
    import os as _os

    _oracle = str(_os.environ.get("HOMIE_PLAY_ORACLE_SUBGOAL", "")).strip() in (
      "1",
      "true",
      "True",
      "yes",
      "YES",
    )
    # Match slow play target easing.
    self._gui_smooth_alpha: float = 0.1
    self._gui_arm_chase: Any | None = None
    self._waist_pitch_joint_id: int | None = None
    try:
      ids, _ = self.robot.find_joints("waist_pitch_joint", preserve_order=True)
      if len(ids):
        self._waist_pitch_joint_id = int(ids[0])
    except Exception:  # noqa: BLE001
      pass

  @property
  def command(self) -> torch.Tensor:
    """Obs: ``[is_target, is_waist, extend_dist, tx, ty, tz, target_arm]``."""
    return torch.cat(
      (
        self.is_target,
        self.is_waist,
        self.extend_dist,
        self.target_position,
        self.target_arm,
      ),
      dim=-1,
    )

  def _mode_progress(self) -> float:
    """0→1 reach curriculum from tracking-gated bumps (not wall-clock)."""
    return float(min(max(self.reach_ratio, 0.0), 1.0))

  def _range_progress(self) -> float:
    """Target ranges expand with the same tracking-gated reach ratio."""
    return self._mode_progress()

  def _normalized_mode_probs(self) -> tuple[float, float, float]:
    """Phase-3 mix: ``(p_loco, p_waist_only, p_reach)``, curriculum + renormalized."""
    p = _lerp_triple(self.cfg.mode_probs_start, self.cfg.mode_probs, self._mode_progress())
    a, b, c = float(p[0]), float(p[1]), float(p[2])
    s = a + b + c
    if s <= 0.0:
      return _END_MODE_PROBS
    return a / s, b / s, c / s

  def _current_pos_ranges(self) -> tuple[tuple[float, float], ...]:
    """XY/Z sample ranges: start (near) → end (far) with reach_ratio."""
    alpha = self._range_progress()
    return (
      _lerp_pair(self.cfg.pos_x_start, self.cfg.pos_x, alpha),
      _lerp_pair(self.cfg.pos_y_start, self.cfg.pos_y, alpha),
      _lerp_pair(self.cfg.pos_z_start, self.cfg.pos_z, alpha),
    )

  def _sample_mode_flags(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase-3 ternary modes: loco | waist_only | reach → (0,0) | (1,0) | (1,1)."""
    p_loco, p_wo, _p_reach = self._normalized_mode_probs()
    u = torch.rand(n, device=self.device)
    mode = torch.zeros(n, dtype=torch.long, device=self.device)
    mode = torch.where(u >= p_loco, torch.ones_like(mode), mode)
    mode = torch.where(u >= (p_loco + p_wo), torch.full_like(mode, 2), mode)
    is_waist = (mode >= 1).float().unsqueeze(-1)
    is_target = (mode == 2).float().unsqueeze(-1)
    return is_waist, is_target

  def _refresh_curriculum(
    self,
    *,
    reshuffle_waist: bool = False,
    env_ids: torch.Tensor | None = None,
  ) -> None:
    """Waist-only: ``arm_on`` forced off; ``waist_on`` from Homie waist schedule.

    Homie commented waist path::

        if not waist_on: is_waist = 0
        else: is_target = 0; is_waist = (rand < 0.5)

    Important: when ``reshuffle_waist``, only shuffle ``env_ids`` (the envs
    being target-resampled). Reshuffling *all* envs while only writing targets
    for a subset leaves new waist envs with zero targets → ``need_waist=0``
    forever (TB: need_waist/extend_dist ≈ 0).

    Phase-3 (``enable_arm_reach``): always on; ternary mix
    ``mode_probs_start`` → ``mode_probs``. ``is_target`` is the reach mode.
    """
    step = int(self._env.common_step_counter)
    self.arm_on = bool(self.cfg.enable_arm_reach)
    if self.arm_on:
      self._refresh_reach_curriculum(
        step, reshuffle_waist=reshuffle_waist, env_ids=env_ids
      )
      return
    # Phase-2: arm reach stays off; is_target stays 0.
    self.arm_on = False
    self.is_target.zero_()
    prob2 = self.waist_curriculum.value(step)
    was_on = self.waist_on
    self.waist_on = prob2 >= 0.5
    self.metrics["waist_curriculum"][:] = prob2
    if not self.waist_on:
      self.is_waist.zero_()
      return
    if not (reshuffle_waist or not was_on):
      return
    if env_ids is None or (reshuffle_waist and not was_on):
      # First time waist turns on: assign mask for everyone once.
      rand = torch.rand(self.num_envs, 1, device=self.device)
      self.is_waist[:] = (rand < 0.5).float()
      return
    # Only reshuffle envs that also get new targets below.
    n = len(env_ids)
    if n == 0:
      return
    rand = torch.rand(n, 1, device=self.device)
    self.is_waist[env_ids] = (rand < 0.5).float()

  def _refresh_reach_curriculum(
    self,
    step: int,
    *,
    reshuffle_waist: bool,
    env_ids: torch.Tensor | None,
  ) -> None:
    """Phase-3: loco / waist-only / reach mix. Does not run in phase-2."""
    del step
    was_on = self.waist_on
    self.waist_on = True
    mode_alpha = self._mode_progress()
    range_alpha = self._range_progress()
    if "reach_mode_alpha" in self.metrics:
      self.metrics["reach_mode_alpha"][:] = mode_alpha
      self.metrics["target_range_alpha"][:] = range_alpha
    _pl, _pw, pr = self._normalized_mode_probs()
    self.metrics["waist_curriculum"][:] = pr
    if "reach_prob" in self.metrics:
      self.metrics["reach_prob"][:] = pr
    if not (reshuffle_waist or not was_on):
      return
    if env_ids is None or (reshuffle_waist and not was_on):
      is_w, is_t = self._sample_mode_flags(self.num_envs)
      self.is_waist[:] = is_w
      self.is_target[:] = is_t
      return
    n = len(env_ids)
    if n == 0:
      return
    is_w, is_t = self._sample_mode_flags(n)
    self.is_waist[env_ids] = is_w
    self.is_target[env_ids] = is_t

  def _waist_gate(self, env_ids: torch.Tensor) -> torch.Tensor:
    return self.is_waist[env_ids]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Homie ``_resample_target_commands``: XY (+ arm/need_waist); z from twist."""
    self._refresh_curriculum(reshuffle_waist=True, env_ids=env_ids)
    if len(env_ids) == 0:
      return
    if self.arm_on:
      self._sample_phase3_targets(env_ids)
      return
    n = len(env_ids)
    gate = self._waist_gate(env_ids)

    rx = torch.empty(n, 1, device=self.device).uniform_(*self.cfg.pos_x)
    ry = torch.empty(n, 1, device=self.device).uniform_(*self.cfg.pos_y)
    self.target_position[env_ids, 0:1] = rx * gate
    self.target_position[env_ids, 1:2] = ry * gate
    # Re-apply Homie z after waist reshuffle (twist may have used stale is_waist).
    # is_target_height already implies is_height in Homie bands.
    self.resample_target_z(env_ids)
    self.init_robot_poses[env_ids] = self.robot.data.root_link_pos_w[env_ids, :3]

  def _finalize_waist_targets(
    self, env_ids: torch.Tensor, gate: torch.Tensor
  ) -> None:
    """Arm side + ``need_waist`` (does not own ``is_target_height``)."""
    n = len(env_ids)
    is_left = self.target_position[env_ids, 1] > 0.0
    self.target_arm[env_ids] = torch.where(
      is_left,
      torch.ones(n, device=self.device),
      torch.full((n,), 2.0, device=self.device),
    ).unsqueeze(-1) * gate
    left_ref = torch.tensor(_LEFT_REF, device=self.device)
    right_ref = torch.tensor(_RIGHT_REF, device=self.device)
    ref = torch.where(is_left.unsqueeze(-1), left_ref, right_ref)
    # Homie default: 3D to standing shoulder. Low target_z alone then forces
    # need_waist → bend reward while height rewards ask for squat.
    # When ``is_target_height`` (height squat path): XY-only so squat is not
    # mislabeled as bend; otherwise keep Homie 3D for far horizontal reach.
    dist_3d = torch.linalg.norm(self.target_position[env_ids, 0:3] - ref, dim=-1)
    dist_xy = torch.linalg.norm(
      self.target_position[env_ids, 0:2] - ref[:, 0:2], dim=-1
    )
    ith = self.is_target_height[env_ids].squeeze(-1) > 0.5
    dist = torch.where(ith, dist_xy, dist_3d)
    self.need_waist[env_ids] = ((dist - _ARM_REACH) > 0.0).float().unsqueeze(-1) * gate

  def resample_target_z(
    self,
    env_ids: torch.Tensor,
    is_height: torch.Tensor | None = None,
    is_target_height: torch.Tensor | None = None,
  ) -> None:
    """Homie ``target_z = U(pos_z)*is_height*is_target_height*is_waist + 0.3``.

    Two squat paths (Homie ``_resample_commands``):
    - height-cmd: ``is_height & is_waist & ~is_target_height`` → z stays 0.3,
      height offset on twist.
    - target-height: ``is_height & is_target_height & is_waist`` → sample z;
      ``h_ref`` from ``target_z`` in height rewards.

    Phase-3 (``enable_arm_reach``): ignore the twist band and sample the
    curriculum box so reach / bend are not gated by ``is_height``.
    """
    if self.arm_on:
      self._sample_phase3_targets(env_ids)
      return
    if len(env_ids) == 0:
      return
    n = len(env_ids)
    gate = self._waist_gate(env_ids)
    rz = torch.empty(n, 1, device=self.device).uniform_(*self.cfg.pos_z)
    if is_height is not None and is_target_height is not None:
      h = is_height.float().view(n, 1)
      ith = is_target_height.float().view(n, 1)
      self.target_position[env_ids, 2:3] = rz * h * ith * gate + 0.3
    elif is_target_height is not None:
      ith = is_target_height.float().view(n, 1)
      self.target_position[env_ids, 2:3] = rz * ith * gate + 0.3
    else:
      ith = self.is_target_height[env_ids]
      self.target_position[env_ids, 2:3] = rz * ith * gate + 0.3
    self._finalize_waist_targets(env_ids, gate)
    self._refresh_world_target(env_ids)

  def _sample_phase3_targets(self, env_ids: torch.Tensor) -> None:
    """Phase-3 xyz from the range curriculum. ``need_waist`` stays XY-when-ith."""
    if len(env_ids) == 0:
      return
    n = len(env_ids)
    gate = self._waist_gate(env_ids)
    pos_x, pos_y, pos_z = self._current_pos_ranges()
    rx = torch.empty(n, 1, device=self.device).uniform_(*pos_x)
    ry = torch.empty(n, 1, device=self.device).uniform_(*pos_y)
    rz = torch.empty(n, 1, device=self.device).uniform_(*pos_z)
    self.target_position[env_ids, 0:1] = rx * gate
    self.target_position[env_ids, 1:2] = ry * gate
    z = rz * gate + 0.3
    self.target_position[env_ids, 2:3] = z
    # Non-neutral z → squat h_ref path. Set before need_waist so ith uses XY.
    self.is_target_height[env_ids] = (torch.abs(z - 0.3) > 1e-3).float() * gate
    self._finalize_waist_targets(env_ids, gate)
    self.init_robot_poses[env_ids] = self.robot.data.root_link_pos_w[env_ids, :3]
    # Freeze world anchor so the grasp point stays put while the base squats.
    self._freeze_anchor_from_base(env_ids)

  def _refresh_world_target(self, env_ids: torch.Tensor | None = None) -> None:
    """Homie: XY = pelvis + R_yaw(t_xy); Z = 0.74 + t_z (relative height)."""
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return
    root = self.robot.data.root_link_pos_w[env_ids, :3]
    heading = yaw_quat(self.robot.data.root_link_quat_w[env_ids])
    delta = quat_apply(heading, self.target_position[env_ids])
    self.target_pos_w[env_ids, :2] = root[:, :2] + delta[:, :2]
    self.target_pos_w[env_ids, 2] = (
      float(self.cfg.base_height_target) + self.target_position[env_ids, 2]
    )

  def _freeze_anchor_from_base(self, env_ids: torch.Tensor | None = None) -> None:
    """Phase-3: freeze world grasp. Z uses Homie ``0.74 + t_z``, not pelvis_z."""
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return
    # Same placement as Homie / ``_refresh_world_target`` (Z ≠ pelvis + t_z).
    self._refresh_world_target(env_ids)

  def _reproject_base_from_anchor(self, env_ids: torch.Tensor | None = None) -> None:
    """Phase-3 step: body XY from frozen world; body Z = world_z − 0.74."""
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    if len(env_ids) == 0:
      return
    root = self.robot.data.root_link_pos_w[env_ids, :3]
    heading = yaw_quat(self.robot.data.root_link_quat_w[env_ids])
    delta = self.target_pos_w[env_ids] - root
    # XY: yaw-only inverse (Homie body frame). Z: relative to standing base.
    body = quat_apply_inverse(heading, delta)
    body[:, 2] = self.target_pos_w[env_ids, 2] - float(self.cfg.base_height_target)
    self.target_position[env_ids] = body

  def _update_extend_dist(self) -> None:
    active = (self.is_waist.squeeze(-1) > 0).nonzero(as_tuple=False).flatten()
    self.extend_dist.zero_()
    self.is_reachable.zero_()
    if len(active) == 0:
      return
    if self.arm_on:
      self._reproject_base_from_anchor(active)
    else:
      self._refresh_world_target(active)

    left = active[(self.target_arm[active, 0] == 1)]
    right = active[(self.target_arm[active, 0] == 2)]

    def _shoulder_pos(env_ids: torch.Tensor, body_id: int | None) -> torch.Tensor:
      if body_id is not None:
        return self.robot.data.body_link_pos_w[env_ids, body_id]
      return self.robot.data.root_link_pos_w[env_ids, :3]

    if len(left):
      sh = _shoulder_pos(left, self._left_shoulder_id)
      d = torch.linalg.norm(sh - self.target_pos_w[left], dim=-1, keepdim=True)
      self.extend_dist[left] = torch.clamp(d - _ARM_REACH, min=0.0)
      self.is_reachable[left] = (d < _ARM_REACH).float()
    if len(right):
      sh = _shoulder_pos(right, self._right_shoulder_id)
      d = torch.linalg.norm(sh - self.target_pos_w[right], dim=-1, keepdim=True)
      self.extend_dist[right] = torch.clamp(d - _ARM_REACH, min=0.0)
      self.is_reachable[right] = (d < _ARM_REACH).float()

  def _apply_twist_override(self) -> None:
    """Waist envs: zero velocity only (Homie ``commands *= (1-is_waist)``).

    Do **not** wipe height — Homie still samples squat offsets on waist
    (``is_height * is_waist * (1-is_target_height)``) and tracks ``h_ref`` from
    low ``target_z`` when ``is_target_height``.
    """
    active = self.is_waist.squeeze(-1) > 0.5
    if not torch.any(active):
      return
    try:
      twist = self._env.command_manager.get_term("twist")
    except Exception:  # noqa: BLE001
      return
    twist.vel_command_b[active] = 0.0
    if hasattr(twist, "vel_command_w"):
      twist.vel_command_w[active] = 0.0
    twist.is_standing_env[active] = True

  def _update_metrics(self) -> None:
    self.metrics["grasp_active"][:] = self.is_waist.squeeze(-1)
    self.metrics["extend_dist"][:] = self.extend_dist.squeeze(-1)
    self.metrics["need_waist"][:] = self.need_waist.squeeze(-1)
    self.metrics["bend_curriculum"][:] = self.bend_ratio

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids
    # Viser play: Enable ON → waist target owns viewed env (zeros vel).
    # Enable OFF → release viewed env so Twist joystick/height work.
    if self._gui_enabled is not None:
      if self._gui_active():
        self._apply_gui_target()
        return
      self._release_gui_env()
      # Play with GUI present: do not keep random is_waist fighting Twist.
      return
    was_on = self.waist_on
    self._refresh_curriculum(reshuffle_waist=False)
    if self.waist_on and not was_on:
      # Curriculum just flipped on → assign waist mask + targets once.
      self._resample_command(torch.arange(self.num_envs, device=self.device))
    if not self.waist_on:
      self.extend_dist.zero_()
      self.need_waist.zero_()
      self.is_reachable.zero_()
      self.target_arm.zero_()
      self.target_position.zero_()
      self.is_target_height.zero_()
    else:
      off = (self.is_waist.squeeze(-1) < 0.5).nonzero(as_tuple=False).flatten()
      if len(off):
        self.target_position[off] = 0.0
        self.target_arm[off] = 0.0
        self.need_waist[off] = 0.0
        self.extend_dist[off] = 0.0
        self.is_reachable[off] = 0.0
        if self.arm_on:
          self.is_target[off] = 0.0
          self.is_target_height[off] = 0.0
    self._update_extend_dist()
    self._apply_twist_override()

  def _gui_active(self) -> bool:
    return self._gui_enabled is not None and bool(self._gui_enabled.value)

  def _release_gui_env(self) -> None:
    """Clear waist flags on the viewed env so Twist commands are not zeroed."""
    self._gui_was_active = False
    if self._gui_get_env_idx is None:
      return
    idx = int(self._gui_get_env_idx())
    self.is_waist[idx] = 0.0
    self.is_target[idx] = 0.0
    self.is_target_height[idx] = 0.0
    self.target_position[idx] = 0.0
    self.target_arm[idx] = 0.0
    self.need_waist[idx] = 0.0
    self.extend_dist[idx] = 0.0
    self.is_reachable[idx] = 0.0

  def _apply_manual_target(self, idx: int, x: float, y: float, z: float) -> None:
    """Force waist mode + body-frame target on one env (Viser play)."""
    self.waist_on = True
    self.arm_on = bool(self.cfg.enable_arm_reach)
    self.is_waist[idx] = 1.0
    # Phase-2 play stays waist-only. Phase-3 play drives the reach (EE) path.
    self.is_target[idx] = 1.0 if self.arm_on else 0.0
    # Play: no twist band — treat non-neutral z as Homie ``is_target_height``.
    self.is_target_height[idx] = 1.0 if abs(z - 0.3) > 1e-3 else 0.0
    self.target_position[idx, 0] = x
    self.target_position[idx, 1] = y
    self.target_position[idx, 2] = z
    self.target_arm[idx] = 1.0 if y > 0.0 else 2.0
    ref = _LEFT_REF if y > 0.0 else _RIGHT_REF
    # Match train: target-height (non-neutral z) → XY need_waist; else 3D.
    if abs(z - 0.3) > 1e-3:
      dist = float(np.hypot(x - ref[0], y - ref[1]))
    else:
      dist = float(np.linalg.norm([x - ref[0], y - ref[1], z - ref[2]]))
    self.need_waist[idx] = 1.0 if (dist - _ARM_REACH) > 0.0 else 0.0
    env_ids = torch.tensor([idx], device=self.device, dtype=torch.long)
    if self.arm_on:
      self._freeze_anchor_from_base(env_ids)
    else:
      self._refresh_world_target(env_ids)
    self._update_extend_dist()
    self._apply_twist_override()
    # Target-height squat: reward h_ref = base+z+href_above via _command_height_target.
    if z <= 0.0:
      try:
        twist = self._env.command_manager.get_term("twist")
        # Height obs stays at base when ith; do not fold h_ref into height_cmd.
        twist.height_command[idx] = 0.0
        twist.is_height_env[idx] = False
        twist.is_standing_env[idx] = True
      except Exception:  # noqa: BLE001
        pass

  def _body_xyz_from_world(self, idx: int, xw: float, yw: float, zw: float) -> tuple[float, float, float]:
    """World → Homie body cmd: XY vs pelvis/yaw; Z = world_z − 0.74."""
    ids = torch.tensor([idx], device=self.device, dtype=torch.long)
    tw = torch.tensor([[xw, yw, zw]], device=self.device, dtype=torch.float32)
    root = self.robot.data.root_link_pos_w[ids, :3]
    heading = yaw_quat(self.robot.data.root_link_quat_w[ids])
    delta = tw - root
    body = quat_apply_inverse(heading, delta)[0]
    z = zw - float(self.cfg.base_height_target)
    return float(body[0].item()), float(body[1].item()), float(z)

  def _seed_gui_target_from_ee(self, idx: int) -> None:
    """On Enable edge: start target at current palm so approach is gradual."""
    from homierl_mjlab.mdp.palm import link_point_pos_w, palm_offset_tensor

    arm = float(self.target_arm[idx, 0].item())
    ee_body = self._left_ee_id if arm < 1.5 else self._right_ee_id
    if ee_body is None:
      p = self.robot.data.root_link_pos_w[idx]
    else:
      off = palm_offset_tensor(
        self.device, torch.float32, left=(arm < 1.5)
      )
      ids = torch.tensor([idx], device=self.device, dtype=torch.long)
      p = link_point_pos_w(self.robot, ee_body, off, ids)[0]
    x, y, z = self._body_xyz_from_world(
      idx, float(p[0].item()), float(p[1].item()), float(p[2].item())
    )
    if len(self._gui_sliders) >= 3:
      sx, sy, sz = self._gui_sliders
      x = float(np.clip(x, sx.min, sx.max))
      y = float(np.clip(y, sy.min, sy.max))
      z = float(np.clip(z, sz.min, sz.max))
    self.target_position[idx, 0] = x
    self.target_position[idx, 1] = y
    self.target_position[idx, 2] = z

  def _apply_gui_target(self) -> None:
    if self._gui_get_env_idx is None or len(self._gui_sliders) < 3:
      return
    # While dragging the 3D gizmo, world pose owns the target (still smoothed).
    idx = int(self._gui_get_env_idx())
    just_on = not self._gui_was_active
    self._gui_was_active = True
    if just_on:
      # Seed arm choice from slider before reading EE.
      y_des0 = float(self._gui_sliders[1].value)
      self.target_arm[idx] = 1.0 if y_des0 > 0.0 else 2.0
      self._seed_gui_target_from_ee(idx)
      # Critical: sync sliders to the seeded palm. Otherwise x_des stays at
      # GUI defaults (e.g. x=0.40 forward) and every step smooths away from
      # the hand → IK/waist yank the robot forward on Enable.
      self._set_sliders_from_body(
        float(self.target_position[idx, 0].item()),
        float(self.target_position[idx, 1].item()),
        float(self.target_position[idx, 2].item()),
      )

    x_des = float(self._gui_sliders[0].value)
    y_des = float(self._gui_sliders[1].value)
    z_des = float(self._gui_sliders[2].value)
    a = float(self._gui_smooth_alpha)
    x = (1.0 - a) * float(self.target_position[idx, 0].item()) + a * x_des
    y = (1.0 - a) * float(self.target_position[idx, 1].item()) + a * y_des
    z = (1.0 - a) * float(self.target_position[idx, 2].item()) + a * z_des
    self._apply_manual_target(idx, x, y, z)

  def _set_sliders_from_body(self, x: float, y: float, z: float) -> None:
    """Push body-frame xyz into sliders without re-entering drag handlers."""
    if len(self._gui_sliders) < 3:
      return
    self._gui_syncing_sliders = True
    try:
      sx, sy, sz = self._gui_sliders
      x = float(np.clip(x, sx.min, sx.max))
      y = float(np.clip(y, sy.min, sy.max))
      z = float(np.clip(z, sz.min, sz.max))
      sx.value = x
      sy.value = y
      sz.value = z
    finally:
      self._gui_syncing_sliders = False

  def _apply_world_drag(self, xw: float, yw: float, zw: float) -> None:
    """Viser gizmo drag: write desired body xyz into sliders (smoothed in compute)."""
    if self._gui_get_env_idx is None:
      return
    idx = int(self._gui_get_env_idx())
    x, y, z = self._body_xyz_from_world(idx, xw, yw, zw)
    self._set_sliders_from_body(x, y, z)

  def _sync_gui_xform(self) -> None:
    """Show/hide XYZ gizmo and keep it on the live world target."""
    if self._gui_xform is None or self._gui_get_env_idx is None:
      return
    if not self._gui_active():
      self._gui_xform.visible = False
      self._gui_xform_dragging = False
      return
    self._gui_xform.visible = True
    if self._gui_xform_dragging:
      return
    idx = int(self._gui_get_env_idx())
    p = self.target_pos_w[idx]
    self._gui_xform.position = (
      float(p[0].item()),
      float(p[1].item()),
      float(p[2].item()),
    )

  def _shoulder_target_dist(self, idx: int) -> float:
    """Live ‖shoulder_w − target_w‖ for the viewed env (Homie ``dist``)."""
    arm = float(self.target_arm[idx, 0].item())
    body_id = None
    if arm == 1.0:
      body_id = self._left_shoulder_id
    elif arm == 2.0:
      body_id = self._right_shoulder_id
    if body_id is None:
      sh = self.robot.data.root_link_pos_w[idx]
    else:
      sh = self.robot.data.body_link_pos_w[idx, body_id]
    tgt = self.target_pos_w[idx]
    return float(torch.linalg.norm(sh - tgt).item())

  def _sync_gui_readouts(self) -> None:
    """Push live extend_dist / shoulder dist / waist_pitch (rad+deg) to Viser."""
    if self._gui_get_env_idx is None:
      return
    if (
      self._gui_extend_dist is None
      and self._gui_shoulder_dist is None
      and self._gui_waist_pitch_rad is None
      and self._gui_waist_pitch_deg is None
    ):
      return
    idx = int(self._gui_get_env_idx())
    d = self._shoulder_target_dist(idx)
    if self._gui_shoulder_dist is not None:
      self._gui_shoulder_dist.value = d
    if self._gui_extend_dist is not None:
      # Same as Homie: clamp(dist - 0.49, min=0). Not ‖pelvis→target‖.
      self._gui_extend_dist.value = float(self.extend_dist[idx, 0].item())
    if self._waist_pitch_joint_id is not None:
      q = float(self.robot.data.joint_pos[idx, self._waist_pitch_joint_id].item())
      if self._gui_waist_pitch_rad is not None:
        self._gui_waist_pitch_rad.value = q
      if self._gui_waist_pitch_deg is not None:
        self._gui_waist_pitch_deg.value = q * (180.0 / np.pi)

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Viser: Enable + body-frame sliders + world-frame XYZ drag gizmo."""
    del on_change, request_action
    from viser import Icon

    # Body-frame ranges (match obs). Train: z = U(pos_z)+0.3 only when
    # is_height & is_target_height & is_waist; else 0.3 (height-cmd squat).
    x_lo, x_hi = float(self.cfg.pos_x[0]), float(self.cfg.pos_x[1])
    y_lo, y_hi = float(self.cfg.pos_y[0]), float(self.cfg.pos_y[1])
    z_lo = float(self.cfg.pos_z[0]) + 0.3  # e.g. -0.7
    z_hi = float(self.cfg.pos_z[1]) + 0.3  # e.g. 0.5
    # Mild defaults: avoid deep squat on Enable (z≪0.3 → sudden h_ref drop).
    # Clamp into cfg ranges (Stage3 may narrow pos_y to the trained arm side).
    def _clamp(v: float, lo: float, hi: float) -> float:
      if lo > hi:
        lo, hi = hi, lo
      return float(min(max(v, lo), hi))

    x0 = _clamp(0.40, x_lo, x_hi)
    y0 = _clamp(0.12, y_lo, y_hi)
    z0 = _clamp(0.10, z_lo, z_hi)

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox(
        "Enable waist target",
        initial_value=False,
        hint="OFF=loco (Twist). ON=waist/reach mode + XYZ gizmo. Set target first, then Arm chase.",
      )
      import os as _os

      _oracle = str(_os.environ.get("HOMIE_PLAY_ORACLE_SUBGOAL", "")).strip() in (
        "1",
        "true",
        "True",
        "yes",
        "YES",
      )
      # body-only stability play must not inherit oracle's default Arm chase ON
      # (raised arms → teacher/student waist 后仰, looks like banana stand).
      _force_hold = bool(
        getattr(self._env, "_homie_play_force_hold_arms", False)
      )
      # Default OFF: forward Twist + Arm chase toward a lateral grasp made the
      # base crab/strafe. Enable waist target → set XYZ → then Arm chase ON.
      _chase0 = False
      arm_chase = server.gui.add_checkbox(
        "Arm chase (slow)",
        initial_value=_chase0,
        hint=(
          "OFF=hold arms (loco / Twist). ON=slow IK toward waist XYZ — "
          "turn on only after Enable waist target (else sideways pull)."
          + (" [body-only: forced OFF]" if _force_hold else "")
          + (" [oracle remap]" if _oracle else "")
        ),
      )
      self._env._homie_play_arm_chase = _chase0

      @arm_chase.on_update
      def _(_ev, _ac=arm_chase, _env=self._env) -> None:
        if bool(getattr(_env, "_homie_play_force_hold_arms", False)):
          _env._homie_play_arm_chase = False
          if bool(_ac.value):
            _ac.value = False
          return
        _env._homie_play_arm_chase = bool(_ac.value)

      self._gui_arm_chase = arm_chase
      sx = server.gui.add_slider(
        "target_x (body)",
        min=x_lo,
        max=x_hi,
        step=0.01,
        initial_value=x0,
      )
      sy = server.gui.add_slider(
        "target_y (body)",
        min=y_lo,
        max=y_hi,
        step=0.01,
        initial_value=y0,
      )
      sz = server.gui.add_slider(
        "target_z (rel, +0.74→world)",
        min=z_lo,
        max=z_hi,
        step=0.01,
        initial_value=z0,
        hint="Homie relative height: world_z = 0.74 + z. z=0.3 → world 1.04; z=0 → world 0.74; low z → squat h_ref.",
      )
      shoulder_readout = server.gui.add_number(
        "shoulder→target (m)",
        initial_value=0.0,
        step=0.001,
        disabled=True,
        hint="Live ‖shoulder_pitch_link − target_w‖. target_x=0.65 is from pelvis, not shoulder.",
      )
      extend_readout = server.gui.add_number(
        "extend_dist (m)",
        initial_value=0.0,
        step=0.001,
        disabled=True,
        hint="Homie: max(0, shoulder→target − 0.49).",
      )
      pitch_rad = server.gui.add_number(
        "waist_pitch (rad)",
        initial_value=0.0,
        step=0.001,
        disabled=True,
        hint="Live waist_pitch_joint in radians.",
      )
      pitch_deg = server.gui.add_number(
        "waist_pitch (deg)",
        initial_value=0.0,
        step=0.1,
        disabled=True,
        hint="Live waist_pitch_joint in degrees.",
      )
      reset_btn = server.gui.add_button("Reset target", icon=Icon.REFRESH)

      @reset_btn.on_click
      def _(_) -> None:
        self._gui_xform_dragging = False
        sx.value = x0
        sy.value = y0
        sz.value = z0

    # World-frame XYZ gizmo (translation only). Hidden until Enable ON.
    xform = server.scene.add_transform_controls(
      f"/homie/{name}/grasp_xyz",
      scale=0.18,
      line_width=2.0,
      disable_rotations=True,
      depth_test=False,
      position=(0.45, 0.10, 0.54),
      visible=False,
    )

    @xform.on_update
    def _on_xform(event) -> None:
      phase = getattr(event, "phase", "update")
      if phase == "start":
        self._gui_xform_dragging = True
      elif phase == "end":
        self._gui_xform_dragging = False
      if not self._gui_active():
        return
      pos = event.target.position
      self._apply_world_drag(float(pos[0]), float(pos[1]), float(pos[2]))

    self._gui_enabled = enabled
    self._gui_sliders = [sx, sy, sz]
    self._gui_shoulder_dist = shoulder_readout
    self._gui_extend_dist = extend_readout
    self._gui_waist_pitch_rad = pitch_rad
    self._gui_waist_pitch_deg = pitch_deg
    self._gui_get_env_idx = get_env_idx
    self._gui_xform = xform
    self._gui_xform_dragging = False

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    super().compute(dt, env_ids)
    # After Twist joystick: waist Enable ON zeros vel; Enable OFF releases env.
    if self._gui_enabled is None:
      return
    if self._gui_active():
      self._apply_gui_target()
    else:
      self._release_gui_env()
    self._sync_gui_readouts()
    self._sync_gui_xform()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    """Draw grasp target sphere (world) when waist is active."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    targets = self.target_pos_w.detach().cpu().numpy()
    is_w = self.is_waist.detach().cpu().numpy().reshape(-1)
    for batch in env_indices:
      if is_w[batch] < 0.5:
        continue
      center = targets[batch]
      if np.linalg.norm(center) < 1e-6:
        continue
      visualizer.add_sphere(
        center,
        radius=0.04,
        color=(1.0, 0.25, 0.15, 0.85),
        label=f"grasp_{batch}",
      )


@dataclass(kw_only=True)
class GraspTargetCommandCfg(CommandTermCfg):
  """Config for Homie waist grasp targets (arm training off)."""

  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (4.0, 4.0)
  debug_vis: bool = True
  base_height_target: float = 0.74
  pos_x: tuple[float, float] = _DEFAULT_POS_X
  pos_y: tuple[float, float] = _DEFAULT_POS_Y
  pos_z: tuple[float, float] = _DEFAULT_POS_Z
  # Phase-3: enable arm reach (is_target) for EE residual + IK.
  # Default False so phase-2 waist-only grasp is unchanged.
  enable_arm_reach: bool = False
  # Phase-2 fraction is hard-coded 0.5 in ``_refresh_curriculum`` (not this field).
  is_waist_prob: float = 0.5
  # Phase-3 ternary mix (loco, waist_only, reach); lerp via tracking-gated ratio.
  mode_probs_start: tuple[float, float, float] = _START_MODE_PROBS
  mode_probs: tuple[float, float, float] = _END_MODE_PROBS
  # Kept for API/back-compat; mode progress is tracking-gated, not wall-clock.
  mode_curriculum_warmup: int = 0
  mode_curriculum_ramp: int = 50 * 10000
  pos_x_start: tuple[float, float] = _START_POS_X
  pos_y_start: tuple[float, float] = _START_POS_Y
  pos_z_start: tuple[float, float] = _START_POS_Z
  target_range_warmup: int = 0
  target_range_ramp: int = 50 * 12000
  # Same gate as loco arm random curriculum (``bump_upper_body…``).
  init_reach_ratio: float = 0.0
  reach_reward_name: str = "tracking_x_vel"
  reach_threshold_frac: float = 0.8
  reach_ratio_step: float = 0.05
  # Phase-2+: bend reward scale; bumped from ``tracking_base_height``.
  init_bend_ratio: float = 0.0
  bend_reward_name: str = "tracking_base_height"
  bend_threshold_frac: float = 0.8
  bend_ratio_step: float = 0.05

  def build(self, env: ManagerBasedRlEnv) -> GraspTargetCommand:
    return GraspTargetCommand(self, env)
