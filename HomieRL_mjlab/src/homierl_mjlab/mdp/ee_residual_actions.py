"""Phase-3 EE residual → arm joints via damped least-squares IK.

Tracks the **palm TCP** (offset on ``wrist_yaw_link``), not the wrist origin.

Homie ``legged_robot422`` path::

  pos_error = (target - palm) + delta_e3[:3]
  pos_error = clip(pos_error, ±0.1)
  q_arm ← DLS IK on clipped error; clamp to joint limits

Policy residual: ``tanh * scale`` then ``ee_delta_clip``. Rate-limits:
Cartesian ``ee_error_clip``, per-iter ``max_joint_delta``, and total IK
solution ``max_ik_solution_delta`` vs measured q. With ``lock_wrist``,
wrist joints stay at default; IK runs on shoulder+elbow only.

Inactive reach envs (``is_target=0``) hold arm joints at default, or at the
3.3 idle hang pose when ``idle_arm_hang`` is on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from homierl_mjlab.mdp.base_frame import (
  rotate_world_to_base,
  world_to_base,
)
from homierl_mjlab.mdp.palm import link_point_pos_w, palm_offset_tensor

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_LEFT_ARM = (
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
)
_RIGHT_ARM = (
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
_LEFT_ARM_BODIES = (
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_link",
  "left_wrist_pitch_link",
  "left_wrist_yaw_link",
)
_RIGHT_ARM_BODIES = (
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_link",
  "right_wrist_pitch_link",
  "right_wrist_yaw_link",
)
_ARM_AXES_LOCAL = (
  (0.0, 1.0, 0.0),
  (1.0, 0.0, 0.0),
  (0.0, 0.0, 1.0),
  (0.0, 1.0, 0.0),
  (1.0, 0.0, 0.0),
  (0.0, 1.0, 0.0),
  (0.0, 0.0, 1.0),
)
# G1 elbow=0 puts the palm ~36 cm forward. Pitch 0.40 + elbow 1.00 tucks the
# idle palm beside the torso at z≈0.52 so it does not spear a front crate.
_IDLE_HANG_LEFT = (0.40, 0.0, 0.0, 1.00, 0.0, 0.0, 0.0)
_IDLE_HANG_RIGHT = (0.40, 0.0, 0.0, 1.00, 0.0, 0.0, 0.0)


def _quat_apply(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat_wxyz.unbind(-1)
  vx, vy, vz = vec.unbind(-1)
  tx = 2.0 * (y * vz - z * vy)
  ty = 2.0 * (z * vx - x * vz)
  tz = 2.0 * (x * vy - y * vx)
  return torch.stack(
    (
      vx + w * tx + y * tz - z * ty,
      vy + w * ty + z * tx - x * tz,
      vz + w * tz + x * ty - y * tx,
    ),
    dim=-1,
  )


class EeResidualIkAction(ActionTerm):
  """Homie-style clipped EE error → multi-iter DLS IK → joint targets."""

  cfg: EeResidualIkActionCfg

  def __init__(self, cfg: EeResidualIkActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self.robot = env.scene[cfg.entity_name]
    self._raw = torch.zeros(self.num_envs, 3, device=self.device)
    self._delta = torch.zeros(self.num_envs, 3, device=self.device)
    self._scale = torch.tensor(cfg.ee_delta_scale, device=self.device, dtype=torch.float32)
    self._clip = torch.tensor(cfg.ee_delta_clip, device=self.device, dtype=torch.float32)
    self._err_clip = torch.tensor(
      cfg.ee_error_clip, device=self.device, dtype=torch.float32
    )

    jnames = list(self.robot.joint_names)
    bnames = list(self.robot.body_names)

    def _jids(names: tuple[str, ...]) -> torch.Tensor:
      return torch.tensor(
        [jnames.index(n) for n in names], device=self.device, dtype=torch.long
      )

    def _bids(names: tuple[str, ...]) -> torch.Tensor:
      return torch.tensor(
        [bnames.index(n) for n in names], device=self.device, dtype=torch.long
      )

    self._left_ids = _jids(_LEFT_ARM)
    self._right_ids = _jids(_RIGHT_ARM)
    self._left_bodies = _bids(_LEFT_ARM_BODIES)
    self._right_bodies = _bids(_RIGHT_ARM_BODIES)
    # Track palm TCP (offset on wrist_yaw), not the wrist joint origin.
    self._left_ee = bnames.index("left_wrist_yaw_link")
    self._right_ee = bnames.index("right_wrist_yaw_link")
    self._left_palm_off = palm_offset_tensor(self.device, torch.float32, left=True)
    self._right_palm_off = palm_offset_tensor(self.device, torch.float32, left=False)
    self._axes_local = torch.tensor(
      _ARM_AXES_LOCAL, device=self.device, dtype=torch.float32
    )
    self._damping = float(cfg.ik_damping)
    self._max_dq = float(cfg.max_joint_delta)
    self._max_sol_dq = float(cfg.max_ik_solution_delta)
    self._ik_iters = int(cfg.ik_iterations)
    self._null_k = float(cfg.nullspace_gain)
    self._lock_wrist = bool(cfg.lock_wrist)
    self._avoid_container = bool(cfg.avoid_container)
    self._avoid_d_safe = float(cfg.avoid_d_safe)
    self._avoid_lift_margin = float(cfg.avoid_lift_margin)
    self._avoid_xy_slow = float(cfg.avoid_xy_slow)
    self._avoid_repulsion = float(cfg.avoid_repulsion_gain)
    self._idle_arm_hang = bool(getattr(cfg, "idle_arm_hang", False))
    self._residual_after_clip = bool(getattr(cfg, "residual_after_clip", False))
    self._err_clip_final = float(getattr(cfg, "ee_error_clip_final", 0.10))
    self._elbow_pref = float(cfg.elbow_pref)
    self._retract_boost = float(cfg.retract_nullspace_boost)
    self._require_play_arm_chase = bool(cfg.require_play_arm_chase)
    # Soft joint limits for post-IK clamp (J, 2).
    limits = self.robot.data.soft_joint_pos_limits[0]
    self._left_lim = limits[self._left_ids].clone()
    self._right_lim = limits[self._right_ids].clone()
    # Smoothed joint command (like Homie arm goal hold / phase-1/2 interp).
    default = self.robot.data.default_joint_pos
    self._left_hang = torch.tensor(
      _IDLE_HANG_LEFT, device=self.device, dtype=torch.float32
    )
    self._right_hang = torch.tensor(
      _IDLE_HANG_RIGHT, device=self.device, dtype=torch.float32
    )
    self._left_cmd = default[:, self._left_ids].clone()
    self._right_cmd = default[:, self._right_ids].clone()
    if self._idle_arm_hang:
      self._left_cmd[:] = self._left_hang
      self._right_cmd[:] = self._right_hang
    self._blend = float(cfg.joint_target_blend)
    self._use_policy_delta = bool(cfg.use_policy_delta)
    # Proximal nullspace: light shoulders, strong elbow → bent-arm preference so
    # the arm retracts when the target moves closer/higher (avoids stuck stretch).
    n_arm = int(self._left_ids.numel())
    null_w = torch.zeros(n_arm, device=self.device, dtype=torch.float32)
    null_w[0:3] = 0.2
    if n_arm >= 4:
      null_w[3] = 1.8  # elbow
    if n_arm >= 7 and not self._lock_wrist:
      null_w[4:7] = 2.0
    self._null_w = null_w
    # Proximal DOFs for position IK when wrists are locked (shoulder×3 + elbow).
    self._n_prox = 4 if (self._lock_wrist and n_arm >= 7) else n_arm

  @property
  def action_dim(self) -> int:
    return 3

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  @property
  def ee_delta(self) -> torch.Tensor:
    """Clipped residual in meters, Homie base frame."""
    return self._delta

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    if not self._use_policy_delta:
      # Oracle / inject: ignore residual; DLS still chases (target-ee).
      self._delta.zero_()
      return
    delta = self._scale * torch.tanh(self._raw)
    self._delta = torch.maximum(torch.minimum(delta, self._clip), -self._clip)

  def _idle_pose(
    self, default: torch.Tensor, joint_ids: torch.Tensor, hang: torch.Tensor
  ) -> torch.Tensor:
    if self._idle_arm_hang:
      return hang.view(1, -1).expand(default.shape[0], -1)
    return default[:, joint_ids]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    default = self.robot.data.default_joint_pos
    left_idle = self._idle_pose(default, self._left_ids, self._left_hang)
    right_idle = self._idle_pose(default, self._right_ids, self._right_hang)
    if env_ids is None:
      self._raw.zero_()
      self._delta.zero_()
      self._left_cmd[:] = left_idle
      self._right_cmd[:] = right_idle
    else:
      self._raw[env_ids] = 0.0
      self._delta[env_ids] = 0.0
      self._left_cmd[env_ids] = left_idle[env_ids]
      self._right_cmd[env_ids] = right_idle[env_ids]

  def apply_actions(self) -> None:
    grasp = self._env.command_manager.get_term("grasp")
    arm = grasp.target_arm.squeeze(-1)
    # Reach mode only (is_target=1). Waist-only / loco keep arms at idle pose.
    is_reach = grasp.is_target.squeeze(-1) > 0.5
    # Play demo: hold arms until Viser "Arm chase" is ON (set target first).
    if self._require_play_arm_chase and not bool(
      getattr(self._env, "_homie_play_arm_chase", False)
    ):
      is_reach = torch.zeros_like(is_reach)
    left_mask = is_reach & (arm > 0.5) & (arm < 1.5)
    right_mask = is_reach & (arm > 1.5)

    default = self.robot.data.default_joint_pos
    left_idle = self._idle_pose(default, self._left_ids, self._left_hang)
    right_idle = self._idle_pose(default, self._right_ids, self._right_hang)
    left_tgt = left_idle.clone()
    right_tgt = right_idle.clone()

    # Homie: error = (target - ee) + delta, then clip (rate-limit toward target).
    tgt_b = world_to_base(self.robot, grasp.target_pos_w)

    if bool(left_mask.any()):
      left_tgt = self._ik_toward_target(
        env_mask=left_mask,
        joint_ids=self._left_ids,
        body_ids=self._left_bodies,
        ee_body=self._left_ee,
        palm_offset=self._left_palm_off,
        target_base=tgt_b,
        limits=self._left_lim,
        cmd_buf=self._left_cmd,
        out_targets=left_tgt,
      )
    if bool(right_mask.any()):
      right_tgt = self._ik_toward_target(
        env_mask=right_mask,
        joint_ids=self._right_ids,
        body_ids=self._right_bodies,
        ee_body=self._right_ee,
        palm_offset=self._right_palm_off,
        target_base=tgt_b,
        limits=self._right_lim,
        cmd_buf=self._right_cmd,
        out_targets=right_tgt,
      )

    # Non-reach: ease commands back to idle pose so play on/off is not a hard snap.
    # BODY BC arm curriculum owns idle arm PD targets — do not stomp them back
    # to default (that zeroed phase-2 arm distribution and made waist BC OOD
    # when IK later raised the arms).
    idle = ~is_reach
    body_arm_curr = bool(getattr(self._env, "_homie_body_arm_curriculum", False))
    if body_arm_curr and not bool(is_reach.any()):
      return
    if bool(idle.any()):
      ids = idle.nonzero(as_tuple=False).flatten()
      if body_arm_curr:
        # Reach envs still IK above; idle envs leave targets to curriculum.
        pass
      else:
        a = self._blend
        self._left_cmd[ids] = (1.0 - a) * self._left_cmd[ids] + a * left_idle[ids]
        self._right_cmd[ids] = (1.0 - a) * self._right_cmd[ids] + a * right_idle[ids]
        left_tgt[ids] = self._left_cmd[ids]
        right_tgt[ids] = self._right_cmd[ids]

    if body_arm_curr and bool(idle.any()):
      # Only write IK targets for reach envs; idle kept by curriculum event.
      if bool(left_mask.any()):
        self.robot.set_joint_position_target(
          left_tgt, joint_ids=self._left_ids
        )
      if bool(right_mask.any()):
        self.robot.set_joint_position_target(
          right_tgt, joint_ids=self._right_ids
        )
      return

    self.robot.set_joint_position_target(left_tgt, joint_ids=self._left_ids)
    self.robot.set_joint_position_target(right_tgt, joint_ids=self._right_ids)

  def _ik_toward_target(
    self,
    *,
    env_mask: torch.Tensor,
    joint_ids: torch.Tensor,
    body_ids: torch.Tensor,
    ee_body: int,
    palm_offset: torch.Tensor,
    target_base: torch.Tensor,
    limits: torch.Tensor,
    cmd_buf: torch.Tensor,
    out_targets: torch.Tensor,
  ) -> torch.Tensor:
    ids = env_mask.nonzero(as_tuple=False).flatten()
    if ids.numel() == 0:
      return out_targets

    # Always seed from measured q + measured J/ee (same pose). Seeding from
    # cmd_buf while J is at the real config makes the step inconsistent and
    # the arm can thrash.
    q0 = self.robot.data.joint_pos[ids][:, joint_ids].clone()
    q = q0.clone()
    q_default = self.robot.data.default_joint_pos[ids][:, joint_ids]
    # Nullspace preference: Homie-style bent elbow (not fully stretched).
    q_pref = q_default.clone()
    if int(joint_ids.numel()) >= 4 and abs(self._elbow_pref) > 1e-6:
      q_pref[:, 3] = self._elbow_pref
    # Hold wrists at default pose for the whole solve (orientation lock).
    n_prox = int(self._n_prox)
    if self._lock_wrist and n_prox < int(joint_ids.numel()):
      q[:, n_prox:] = q_default[:, n_prox:]
      q0[:, n_prox:] = q_default[:, n_prox:]
      q_pref[:, n_prox:] = q_default[:, n_prox:]
    # Palm TCP in world (hand center), not wrist_yaw origin.
    ee_w = link_point_pos_w(self.robot, ee_body, palm_offset, ids)
    ee_b = world_to_base(self.robot, ee_w, ids)
    # Homie: pos_error = (target - ee) + delta_e3, then clip.
    # 3.3 guidance: clip the lift/avoid chase first, then add residual so a
    # saturated rim waypoint cannot swallow the policy correction.
    err = target_base[ids] - ee_b
    if not self._residual_after_clip:
      err = err + self._delta[ids]
    # Open-crate lift-over + SDF repulsion so IK does not plow through walls.
    if self._avoid_container:
      from homierl_mjlab.mdp.sdf_observations import container_ik_avoidance_bias

      grasp = self._env.command_manager.get_term("grasp")
      elbow_w = self.robot.data.body_link_pos_w[ids, int(body_ids[3].item())]
      shoulder_w = self.robot.data.body_link_pos_w[ids, int(body_ids[0].item())]
      err = err + container_ik_avoidance_bias(
        self._env,
        ids,
        ee_w,
        grasp.target_pos_w[ids],
        d_safe=self._avoid_d_safe,
        lift_margin=self._avoid_lift_margin,
        xy_slow=self._avoid_xy_slow,
        repulsion_gain=self._avoid_repulsion,
        elbow_w=elbow_w,
        shoulder_w=shoulder_w,
      )
    err = torch.maximum(torch.minimum(err, self._err_clip), -self._err_clip)
    if self._residual_after_clip:
      err = err + self._delta[ids]
      final = err.new_tensor(self._err_clip_final)
      err = torch.maximum(torch.minimum(err, final), -final)

    m = int(ids.numel())
    n_arm = int(joint_ids.numel())
    eye3 = torch.eye(3, device=self.device, dtype=q.dtype).expand(m, 3, 3)
    eye_n = torch.eye(n_prox, device=self.device, dtype=q.dtype).expand(m, n_prox, n_prox)
    J_full = self._geometric_jacobian_base(ids, body_ids, ee_w)
    J = J_full[:, :, :n_prox]
    ee = ee_b
    null_w = self._null_w[:n_prox].to(dtype=q.dtype)
    # Retract boost when EE is farther from shoulder than the target (over-reach).
    sh_w = self.robot.data.body_link_pos_w[ids, int(body_ids[0].item())]
    grasp = self._env.command_manager.get_term("grasp")
    tgt_w = grasp.target_pos_w[ids]
    d_ee = torch.linalg.norm(ee_w - sh_w, dim=-1)
    d_tgt = torch.linalg.norm(tgt_w - sh_w, dim=-1)
    over = torch.clamp(d_ee - d_tgt, min=0.0)
    null_scale = 1.0 + self._retract_boost * (over / 0.20).clamp(max=2.0)
    null_k = self._null_k * null_scale  # (M,)
    for _ in range(self._ik_iters):
      Jt = J.transpose(1, 2)
      JJt = torch.bmm(J, Jt)
      A = JJt + (self._damping**2) * eye3
      # Recompute remaining error toward the same clipped step goal.
      step_goal = ee_b + err
      delta_x = torch.linalg.solve(A, (step_goal - ee).unsqueeze(-1)).squeeze(-1)
      dq = torch.bmm(Jt, delta_x.unsqueeze(-1)).squeeze(-1)
      # Proximal nullspace (bent-elbow preference); wrists stay hard-locked.
      if self._null_k > 0.0:
        A_inv_J = torch.linalg.solve(A, J)
        Jpinv = torch.bmm(Jt, A_inv_J)
        N = eye_n - Jpinv
        dq_null = null_w * (q_pref[:, :n_prox] - q[:, :n_prox])
        dq_null = null_k.unsqueeze(-1) * dq_null
        dq = dq + torch.bmm(N, dq_null.unsqueeze(-1)).squeeze(-1)
      dq = torch.clamp(dq, -self._max_dq, self._max_dq)
      q[:, :n_prox] = q[:, :n_prox] + dq
      ee = ee + torch.bmm(J, dq.unsqueeze(-1)).squeeze(-1)

    # Cap total IK solution vs measured q (proximal only).
    if self._max_sol_dq > 0.0:
      dq_tot = torch.clamp(q[:, :n_prox] - q0[:, :n_prox], -self._max_sol_dq, self._max_sol_dq)
      q[:, :n_prox] = q0[:, :n_prox] + dq_tot
    # Hard lock wrists to default after IK.
    if self._lock_wrist and n_prox < n_arm:
      q[:, n_prox:] = q_default[:, n_prox:]
    # Homie: clamp to dof limits after IK.
    q = torch.maximum(torch.minimum(q, limits[:, 1]), limits[:, 0])
    if self._lock_wrist and n_prox < n_arm:
      q[:, n_prox:] = q_default[:, n_prox:]

    # Blend proximal toward IK; keep wrists locked at default (no lag).
    a = self._blend
    cmd_buf[ids, :n_prox] = (1.0 - a) * cmd_buf[ids, :n_prox] + a * q[:, :n_prox]
    if self._lock_wrist and n_prox < n_arm:
      cmd_buf[ids, n_prox:] = q_default[:, n_prox:]
    else:
      cmd_buf[ids, n_prox:] = (1.0 - a) * cmd_buf[ids, n_prox:] + a * q[:, n_prox:]
    out_targets = out_targets.clone()
    out_targets[ids] = cmd_buf[ids]
    return out_targets

  def _geometric_jacobian_base(
    self,
    ids: torch.Tensor,
    body_ids: torch.Tensor,
    ee_w: torch.Tensor,
  ) -> torch.Tensor:
    """Positional Jacobian of point ``ee_w`` in Homie base frame ``(M, 3, n_arm)``."""
    n_arm = int(body_ids.numel())
    J_w = torch.zeros(ids.numel(), 3, n_arm, device=self.device, dtype=ee_w.dtype)
    for i in range(n_arm):
      bi = int(body_ids[i].item())
      origin = self.robot.data.body_link_pos_w[ids, bi]
      quat = self.robot.data.body_link_quat_w[ids, bi]
      axis_l = self._axes_local[i].expand(ids.numel(), 3)
      axis_w = _quat_apply(quat, axis_l)
      J_w[:, :, i] = torch.cross(axis_w, ee_w - origin, dim=-1)
    J_b = torch.zeros_like(J_w)
    for i in range(n_arm):
      J_b[:, :, i] = rotate_world_to_base(self.robot, J_w[:, :, i], ids)
    return J_b


@dataclass(kw_only=True)
class EeResidualIkActionCfg(ActionTermCfg):
  """Config for Homie-style clipped EE error + DLS IK."""

  entity_name: str = "robot"
  # Policy residual (meters) after tanh.
  ee_delta_scale: tuple[float, float, float] = (0.03, 0.03, 0.05)
  ee_delta_clip: tuple[float, float, float] = (0.04, 0.04, 0.06)
  # Homie clips (target-ee+delta) to ±0.1 — this is the main yank prevention.
  ee_error_clip: tuple[float, float, float] = (0.10, 0.10, 0.10)
  ik_damping: float = 0.08
  # Per-iteration joint step inside DLS.
  max_joint_delta: float = 0.08
  # Total |q_ik - q_meas| after all IK iters (0 = disable). Caps yank from
  # stacking ik_iterations * max_joint_delta.
  max_ik_solution_delta: float = 0.10
  ik_iterations: int = 4
  # 1.0 = apply IK q immediately; lower = interpolate (play / soft start).
  joint_target_blend: float = 0.35
  # Proximal nullspace toward bent-elbow preference (works with lock_wrist).
  nullspace_gain: float = 0.12
  # Homie reach elbow rest (~0.8 rad). Pulls arm out of full extension.
  elbow_pref: float = 0.8
  # Extra nullspace when ||EE-shoulder|| > ||target-shoulder|| (over-reach).
  retract_nullspace_boost: float = 2.5
  # Hard-hold wrist_roll/pitch/yaw at default; IK only on shoulder+elbow.
  lock_wrist: bool = True
  # IK-layer open-crate avoidance (lift-over + SDF repulsion). Reward still
  # learns residual clearance; this stops the chase from ignoring walls.
  avoid_container: bool = True
  avoid_d_safe: float = 0.05
  avoid_lift_margin: float = 0.05
  avoid_xy_slow: float = 0.25
  avoid_repulsion_gain: float = 1.0
  # 3.3: idle / non-reach arms tuck with bent elbows instead of all-zero raise.
  idle_arm_hang: bool = False
  # 3.3: clip lift/avoid chase first, then add residual.
  residual_after_clip: bool = False
  ee_error_clip_final: float = 0.10
  # If False, ignore policy EE residual (recommended for play on phase-2 ckpt).
  use_policy_delta: bool = True
  # Play demo: IK only runs when env._homie_play_arm_chase is True.
  require_play_arm_chase: bool = False
  fd_eps: float = 1e-3

  def build(self, env: ManagerBasedRlEnv) -> EeResidualIkAction:
    return EeResidualIkAction(self, env)
