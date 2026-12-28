"""Stage-3.2 / 3.3 BPTT on inherited HIM.

3.2 obstacle-free: small-LR HIM + frozen-teacher BC; imag track OFF by default.
3.3 SDF avoidance (``sdf_to_ee``): freeze HIM trunk; SDF → EE residual only;
imag safe/margin via live-matched DLS palm step vs **base-frame** geom;
body BC locked.
Legacy body-inject path kept for old ckpts (not recommended).
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from homierl_mjlab.mdp.observations import (
  HOMIE_ACTION_OBS_DIM,
  HOMIE_GRASP_DIM,
  HOMIE_PROPRIO_DIM,
)
from homierl_mjlab.rl.stage3_bptt.env_bridge import (
  root_quat_wxyz_from_state,
  splice_loco_proprio_from_state,
)
from homierl_mjlab.rl.stage3_bptt.geom_clearance import (
  arm_proxy_clearance,
  ik_avoidance_bias_from_geom,
  palm_probe_clearance,
  sdf_query_from_geom,
)
from homierl_mjlab.rl.stage3_bptt.networks import WorldModel
from homierl_mjlab.rl.stage3_bptt.replay import EpisodeReplay
from homierl_mjlab.rl.stage3_bptt.rewards_stage3 import (
  action_scale_reward,
  approach_reward,
  margin_reward,
  safe_reward,
  soft_stability_reward,
  soft_survive_reward,
  smooth_reward,
  target_reward,
  tilt_angle_from_root_quat,
  tracking_ang_z_reward,
  tracking_height_reward,
  tracking_lin_xy_reward,
)
from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor


def _finite(t: torch.Tensor) -> bool:
  return bool(torch.isfinite(t).all().item())


def _params_finite(module: nn.Module) -> bool:
  for p in module.parameters():
    if not torch.isfinite(p).all():
      return False
  return True


def _math_isfinite(x: float) -> bool:
  return bool(math.isfinite(x))


class HimBpttTrainer:
  """Obstacle-free BPTT: preserve HIM loco while opening WM imagination grads."""

  def __init__(
    self,
    cfg: Stage3HimInheritCfg,
    *,
    actor: HIMSdfExtendedActor,
    state_dim: int,
    control_dim: int,
    n_joints: int,
    loco_target_ids: torch.Tensor,
    default_joint_pos: torch.Tensor,
    goal_dim: int = 3,
    geom_dim: int = 10,
    one_step_obs: int = 229,
    hist_len: int = 6,
  ):
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.actor = actor.to(self.device)
    self.state_dim = int(state_dim)
    self.control_dim = int(control_dim)
    self.n_joints = int(n_joints)
    self.goal_dim = int(goal_dim)
    self.geom_dim = int(geom_dim)
    self.ctx_dim = self.goal_dim + self.geom_dim
    self.one_step = int(one_step_obs)
    self.hist_len = int(hist_len)
    self.loco_ids = loco_target_ids.to(device=self.device, dtype=torch.long)
    self.default_q = default_joint_pos.to(device=self.device).view(1, -1)

    # Frozen expert for BC (re-snapshot after load_actor for 3.3).
    self.teacher: HIMSdfExtendedActor | None = None
    if bool(cfg.bc_use_frozen_teacher):
      self.snapshot_teacher()

    self.wm = WorldModel(
      self.state_dim,
      self.control_dim,
      ctx_dim=self.ctx_dim,
      hidden=tuple(cfg.wm_hidden),
      residual_clip=float(cfg.wm_residual_clip),
    ).to(self.device)

    actor_lr = float(
      cfg.actor_lr
      if cfg.actor_lr is not None
      else float(cfg.wm_lr) * float(cfg.old_actor_lr_ratio)
    )
    self.actor_lr = actor_lr
    self._configure_trainable()
    self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=float(cfg.wm_lr))
    self.iteration = 0

  def _configure_trainable(self) -> None:
    """Apply freeze flags and rebuild actor optimizer."""
    cfg = self.cfg
    if bool(cfg.freeze_him_trunk):
      # 3.3: HIM frozen, SDF trainable.
      self.actor.freeze_old_actor(True)
    else:
      self.actor.freeze_old_actor(False)
      if bool(cfg.freeze_sdf_in_bptt):
        for p in self.actor.sdf_parameters():
          p.requires_grad_(False)
    trainable = [p for p in self.actor.parameters() if p.requires_grad]
    if not trainable:
      raise RuntimeError("no trainable actor parameters — check freeze flags")
    self.opt_actor = torch.optim.Adam(trainable, lr=self.actor_lr)

  def snapshot_teacher(self) -> None:
    """Freeze a deepcopy of the current student as the BC expert."""
    self.teacher = deepcopy(self.actor)
    self.teacher.eval()
    for p in self.teacher.parameters():
      p.requires_grad_(False)

  def load_wm(self, path: str | Path) -> dict:
    payload = torch.load(path, map_location=self.device, weights_only=False)
    self.wm.load_state_dict(payload["wm_state_dict"])
    return payload

  def load_actor(self, path: str | Path) -> None:
    """Load student weights only; call ``snapshot_teacher`` after if needed."""
    payload = torch.load(path, map_location=self.device, weights_only=False)
    sd = payload.get("model_state_dict") or payload.get("actor_state_dict")
    if sd is None:
      raise KeyError(f"no actor weights in {path}")
    self.actor.load_state_dict(sd, strict=False)
    # Re-apply freezes (load may reset requires_grad on some builds).
    self._configure_trainable()

  def _phi_from_step(self, step: torch.Tensor) -> torch.Tensor:
    k = int(self.cfg.sdf_query_count)
    off = HOMIE_PROPRIO_DIM + HOMIE_ACTION_OBS_DIM + HOMIE_GRASP_DIM
    if step.shape[-1] >= off + k:
      return step[..., off : off + k]
    return torch.ones(step.shape[0], k, device=step.device, dtype=step.dtype)

  def _hist_from_step(self, step: torch.Tensor) -> torch.Tensor:
    """Warm-fill HIM history from a single one-step obs (BPTT start)."""
    return step.repeat(1, self.hist_len)

  def _body_to_control(
    self, a_body: torch.Tensor, logged_u: torch.Tensor
  ) -> torch.Tensor:
    """Differentiable loco targets; keep arm joints from logged ``u`` (detached)."""
    cfg = self.cfg
    u = logged_u.detach().clone()
    scale = float(cfg.body_action_scale)
    def_q = self.default_q.expand(a_body.shape[0], -1)
    loco = def_q[:, self.loco_ids] + scale * a_body
    u = u.clone()
    u[:, self.loco_ids] = loco
    return u

  def _ee_raw_to_delta_m(self, a_ee: torch.Tensor) -> torch.Tensor:
    """Match env ``EeResidualIkAction``: scale * tanh(raw), then clip."""
    cfg = self.cfg
    scale = torch.tensor(
      cfg.ee_delta_scale, device=a_ee.device, dtype=a_ee.dtype
    )
    clip = torch.tensor(
      cfg.ee_delta_clip, device=a_ee.device, dtype=a_ee.dtype
    )
    delta = scale * torch.tanh(a_ee)
    return torch.maximum(torch.minimum(delta, clip), -clip)

  def _apply_palm_ee_delta(
    self, s: torch.Tensor, a_ee: torch.Tensor
  ) -> torch.Tensor:
    """Legacy imag palm step: ``palm_b += ee_delta_m``."""
    delta = self._ee_raw_to_delta_m(a_ee)
    palm = s[..., -3:] + delta
    return torch.cat((s[..., :-3], palm), dim=-1)

  def _apply_palm_dls_step(
    self,
    s: torch.Tensor,
    a_ee: torch.Tensor,
    *,
    goals: torch.Tensor,
    geoms: torch.Tensor | None,
    present: torch.Tensor | None,
  ) -> torch.Tensor:
    """Match live DLS: clip lift/avoid chase, then add residual, then blend.

    Residual grads therefore see the same Cartesian IK error the collector
    applies: ``clip(clip((waypoint-palm)+avoid, ±0.08)+delta, ±0.10)``.
    """
    cfg = self.cfg
    palm = s[..., -3:]
    delta = self._ee_raw_to_delta_m(a_ee)
    goal = goals.reshape(palm.shape[0], -1)[..., :3]
    err = goal - palm
    if geoms is not None:
      bias = ik_avoidance_bias_from_geom(
        palm,
        geoms,
        goal,
        arm_left=str(cfg.arm_side).lower().startswith("l"),
        d_safe=float(cfg.sdf_d_safe),
        lift_margin=float(getattr(cfg, "avoid_lift_margin", 0.08)),
        xy_slow=float(getattr(cfg, "avoid_xy_slow", 0.25)),
        repulsion_gain=float(getattr(cfg, "avoid_repulsion_gain", 1.0)),
        d_max=float(cfg.sdf_d_max),
      )
      if present is not None:
        bias = bias * present.reshape(-1, 1).to(dtype=bias.dtype)
      err = err + bias
    clip = float(getattr(cfg, "ee_error_clip", 0.08))
    err = torch.maximum(torch.minimum(err, err.new_tensor(clip)), err.new_tensor(-clip))
    err = err + delta
    final = float(getattr(cfg, "ee_error_clip_final", 0.10))
    err = torch.maximum(
      torch.minimum(err, err.new_tensor(final)), err.new_tensor(-final)
    )
    blend = float(getattr(cfg, "joint_target_blend", 0.28))
    palm = palm + blend * err
    return torch.cat((s[..., :-3], palm), dim=-1)

  def _cmds_from_loco_step(self, step: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Decode Homie proprio cmds: twist (scaled) + absolute height."""
    cfg = self.cfg
    twist_s = step[..., 0:3]
    h_cmd = step[..., 3:4].squeeze(-1)
    cmd_lin = twist_s[..., 0:2] / max(float(cfg.obs_lin_vel_scale), 1e-6)
    cmd_yaw = twist_s[..., 2] / max(float(cfg.obs_ang_vel_scale), 1e-6)
    return cmd_lin, cmd_yaw, h_cmd

  def _imag_reward(
    self,
    s: torch.Tensor,
    a: torch.Tensor,
    last_a: torch.Tensor,
    a_ref: torch.Tensor,
    cmd_lin: torch.Tensor,
    cmd_yaw: torch.Tensor,
    h_cmd: torch.Tensor,
    *,
    goals: torch.Tensor | None = None,
    geoms: torch.Tensor | None = None,
    present: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = self.cfg
    quat = root_quat_wxyz_from_state(s)
    tilt = tilt_angle_from_root_quat(quat)
    root_z = s[..., -14]
    lin = s[..., -9:-6]
    ang = s[..., -6:-3]
    palm = s[..., -3:]

    track_lin = tracking_lin_xy_reward(
      lin, cmd_lin, sigma=float(cfg.track_lin_sigma)
    )
    track_ang = tracking_ang_z_reward(
      ang, cmd_yaw, sigma=float(cfg.track_ang_sigma)
    )
    track_h = tracking_height_reward(
      root_z, h_cmd, error_scale=float(cfg.track_height_scale)
    )
    stab = soft_stability_reward(
      tilt,
      limit_rad=float(cfg.stability_limit_rad),
      soft_rad=float(cfg.stability_soft_rad),
    )
    survive = soft_survive_reward(
      tilt,
      root_z,
      min_z=float(cfg.survive_min_z),
    )
    scale_r = action_scale_reward(
      a, a_ref, floor_frac=float(cfg.action_scale_floor_frac)
    )
    sm = smooth_reward(a, last_a)

    r = (
      float(cfg.w_imag_track_lin) * track_lin
      + float(cfg.w_imag_track_ang) * track_ang
      + float(cfg.w_imag_track_height) * track_h
      + float(cfg.w_imag_stability) * stab
      + float(cfg.w_imag_survive) * survive
      + float(cfg.w_imag_action_scale) * scale_r
      + float(cfg.w_imag_smooth) * sm
    )
    terms = {
      "track_lin": track_lin,
      "track_ang": track_ang,
      "track_h": track_h,
      "stab": stab,
      "survive": survive,
      "ascale": scale_r,
      "smooth": sm,
    }

    w_safe = float(cfg.w_imag_safe)
    w_margin = float(cfg.w_imag_margin)
    clr = None
    safe = None
    margin = None
    gate = None
    if geoms is not None and (w_safe > 0.0 or w_margin > 0.0 or goals is not None):
      arm_left = str(cfg.arm_side).lower().startswith("l")
      if bool(getattr(cfg, "use_arm_proxy_clearance", True)):
        clr = arm_proxy_clearance(
          palm,
          geoms,
          arm_left=arm_left,
          d_max=float(cfg.sdf_d_max),
        )
      else:
        clr = palm_probe_clearance(
          palm, geoms, d_max=float(cfg.sdf_d_max)
        )
      safe = safe_reward(clr, float(cfg.sdf_d_safe), d_max=float(cfg.sdf_d_max))
      margin = margin_reward(
        clr, float(cfg.sdf_d_safe), d_max=float(cfg.sdf_d_max)
      )
      gate = (
        present.reshape(-1).to(dtype=safe.dtype)
        if present is not None
        else torch.ones_like(safe)
      )
      if w_safe > 0.0 or w_margin > 0.0:
        r = r + gate * (w_safe * safe + w_margin * margin)
        terms["safe"] = safe
        terms["margin"] = margin
        terms["clr_min"] = torch.amin(clr, dim=-1)

    # EE dual: keep reach on while entering the crate. Drop it only when the
    # palm itself is penetrating a wall; shoulder/elbow near-misses stay on
    # the avoidance term.
    w_tgt = float(getattr(cfg, "w_imag_ee_target", 0.0))
    w_app = float(getattr(cfg, "w_imag_ee_approach", 0.0))
    if goals is not None and (w_tgt > 0.0 or w_app > 0.0):
      g = goals.reshape(palm.shape[0], -1)[..., :3]
      ee_tgt = target_reward(palm, g, float(cfg.ee_target_sigma))
      ee_app = approach_reward(palm, g, float(cfg.ee_approach_sigma))
      reach_w = torch.ones_like(ee_tgt)
      if clr is not None and gate is not None:
        if bool(getattr(cfg, "use_arm_proxy_clearance", True)):
          palm_clr_m = clr[..., -1] * float(cfg.sdf_d_max)
        else:
          palm_clr_m = clr[..., 0] * float(cfg.sdf_d_max)
        palm_hit = palm_clr_m < 0.0
        near = (gate > 0.5) & palm_hit
        reach_w = torch.where(near, torch.zeros_like(reach_w), reach_w)
      r = r + reach_w * (w_tgt * ee_tgt + w_app * ee_app)
      terms["ee_target"] = ee_tgt
      terms["ee_approach"] = ee_app
    return r, terms

  def update_actor_bptt(self, replay: EpisodeReplay) -> dict[str, float]:
    cfg = self.cfg
    h = int(cfg.imagine_horizon)
    windows = replay.sample_contiguous_windows(
      int(cfg.bptt_batch), max(h, 1), num_envs_hint=replay.num_envs
    )
    states, controls, rewards = windows[0], windows[1], windows[2]
    goals = windows[5]
    geoms = windows[6]
    present = windows[7]
    actor_acts = windows[9]
    loco_obs = windows[10]
    live_clr = windows[11] if len(windows) > 11 else None
    if actor_acts is None or loco_obs is None:
      raise RuntimeError("Stage-3 BPTT replay missing actor_action / loco_obs")

    states = torch.nan_to_num(states)
    controls = torch.nan_to_num(controls)
    rewards = torch.nan_to_num(rewards)
    goals = torch.nan_to_num(goals)
    geoms = torch.nan_to_num(geoms)
    present = torch.nan_to_num(present).reshape(-1)
    if live_clr is not None:
      live_clr = torch.nan_to_num(live_clr)
    # loco_obs stores full HIM history at decision time (hist_len * one_step).
    hist = torch.nan_to_num(loco_obs[:, 0].detach())
    if hist.shape[-1] == self.one_step:
      hist = self._hist_from_step(hist)
    elif hist.shape[-1] != self.hist_len * self.one_step:
      raise RuntimeError(
        f"loco_obs last dim {hist.shape[-1]} != "
        f"{self.hist_len * self.one_step} (full hist) or {self.one_step}"
      )
    a_logged = torch.nan_to_num(actor_acts[:, 0].detach())
    step0 = hist[:, -self.one_step :]
    if bool(cfg.use_geom_phi_in_imag):
      phi = sdf_query_from_geom(
        geoms,
        query_count=int(cfg.sdf_query_count),
        d_max=float(cfg.sdf_d_max),
      )
    else:
      phi = self._phi_from_step(step0)
    # No sampled box → far SDF, so the EE head is not asked to dodge.
    if bool(getattr(cfg, "sdf_to_ee", False)):
      far = torch.ones_like(phi)
      phi = torch.where(present.reshape(-1, 1) > 0.5, phi, far)
    cmd_lin, cmd_yaw, h_cmd = self._cmds_from_loco_step(step0)
    ctx = torch.cat((goals, geoms), dim=-1)

    # Body dim is always num_actions; logged may be body14 or body14+ee3.
    body_dim = int(cfg.num_actions)
    sdf_to_ee = bool(getattr(cfg, "sdf_to_ee", False))
    del a_logged  # logged actions unused; BC target is teacher forward_base
    trust = float(getattr(cfg, "body_trust_region", 0.0))
    with torch.no_grad():
      a_loco = self.actor.forward_base(hist)[..., :body_dim].detach()
    if self.teacher is not None:
      with torch.no_grad():
        a_bc_tgt = self.teacher.forward_base(hist)[..., :body_dim].detach()
      bc_src = "teacher"
    else:
      a_bc_tgt = a_loco
      bc_src = "loco_base"

    # Freeze WM weights; grads still flow into controls/actions.
    for p in self.wm.parameters():
      p.requires_grad_(False)

    s = states[:, 0].detach()
    last_a = torch.zeros_like(a_bc_tgt)
    returns: list[torch.Tensor] = []
    term_acc: dict[str, list[torch.Tensor]] = {}
    discount = torch.ones(s.shape[0], device=self.device)
    a0 = None
    a0_ee = None
    ee_costs: list[torch.Tensor] = []
    w_ee_abs = float(getattr(cfg, "w_ee_l2_absent", 0.0))
    w_ee_pres = float(getattr(cfg, "w_ee_l2_present", 0.0))
    for t in range(h):
      if sdf_to_ee:
        # Loco locked: no SDF grads into body. EE residual gets clearance grads.
        with torch.no_grad():
          a_body = self.actor.forward_base(hist)[..., :body_dim]
        goal_err = goals.reshape(s.shape[0], -1)[..., :3] - s[..., -3:]
        raw_clip = float(getattr(cfg, "ee_raw_clip", 1.0))
        a_ee = self.actor.forward_ee(phi, goal_err).clamp(-raw_clip, raw_clip)
        a = a_body
        if a0 is None:
          a0 = a_body
          a0_ee = a_ee
        if w_ee_abs > 0.0 or w_ee_pres > 0.0:
          w_ee = w_ee_abs * (1.0 - present) + w_ee_pres * present
          ee_costs.append(w_ee * a_ee.pow(2).mean(dim=-1))
      else:
        a_raw = self.actor(hist, phi)[..., :body_dim]
        a_raw = a_raw.clamp(-5.0, 5.0)
        if trust > 0.0:
          with torch.no_grad():
            a_loco_t = self.actor.forward_base(hist)[..., :body_dim]
          a = a_loco_t + (a_raw - a_loco_t).clamp(-trust, trust)
        else:
          a = a_raw
        a_ee = None
        if a0 is None:
          a0 = a
      logged_u = controls[:, min(t, controls.shape[1] - 1)]
      u = self._body_to_control(a, logged_u)
      s = self.wm(s, u, ctx)
      if sdf_to_ee and a_ee is not None:
        # Live-matched DLS palm step so reach/avoid grads hit the IK error.
        s = self._apply_palm_dls_step(
          s, a_ee, goals=goals, geoms=geoms, present=present
        )
      r, terms = self._imag_reward(
        s,
        a,
        last_a,
        a_bc_tgt,
        cmd_lin,
        cmd_yaw,
        h_cmd,
        goals=goals,
        geoms=geoms,
        present=present,
      )
      returns.append(discount * r)
      for k, v in terms.items():
        term_acc.setdefault(k, []).append(v.detach())
      discount = discount * float(cfg.gamma)
      last_a = a
      # Closed-loop imag: refresh last proprio frame; keep cmds/actions hist.
      hist = splice_loco_proprio_from_state(
        hist,
        s,
        n_joints=self.n_joints,
        default_q=self.default_q,
        loco_one_step_dim=self.one_step,
      )

    j = torch.stack(returns, dim=0).sum(0)
    # When live arm is penetrating, amplify imag return (more SDF pressure).
    if live_clr is not None and float(cfg.w_imag_safe) > 0.0:
      live_worst = torch.amin(live_clr[:, 0], dim=-1).detach()
      pen = ((present > 0.5) & (live_worst < 0.0)).to(dtype=j.dtype)
      boost = 1.0 + float(cfg.live_pen_imag_boost) * pen
      j = j * boost
    loss_imag = -j.mean()
    per = torch.mean((a0 - a_bc_tgt).pow(2), dim=-1)
    # Present-gated BC: full weight on clean envs; reduced when container on.
    # sdf_to_ee: body is forward_base so BC ~0; still anchors if trunk unfreezes.
    w_clean = float(cfg.w_bc_preserve)
    w_pres = float(cfg.w_bc_when_present)
    w_bc = w_clean * (1.0 - present) + w_pres * present
    if bool(cfg.bc_live_reward_weight):
      live = rewards[:, 0].detach()
      w_live = torch.softmax(live / (live.std().clamp_min(1e-3)), dim=0) * live.shape[0]
      loss_bc = (w_bc * w_live * per).mean()
    else:
      loss_bc = (w_bc * per).mean()
    loss_ee = (
      torch.stack(ee_costs, dim=0).mean()
      if ee_costs
      else torch.zeros((), device=self.device)
    )
    loss = loss_bc + loss_imag + loss_ee

    metrics = self._step_actor(loss)
    with torch.no_grad():
      metrics["bptt_J"] = float(j.mean().item())
      metrics["bptt_bc"] = float(loss_bc.item())
      metrics["bptt_ee_l2"] = float(loss_ee.detach().item())
      metrics["bptt_a_norm"] = float(a0.norm(dim=-1).mean().item())
      metrics["bptt_a_err"] = float((a0 - a_bc_tgt).norm(dim=-1).mean().item())
      metrics["bptt_teacher_mse"] = float(per.mean().item())
      metrics["bptt_bc_src"] = 1.0 if bc_src == "teacher" else 0.0
      metrics["bptt_body_trust"] = float(trust)
      metrics["bptt_sdf_to_ee"] = 1.0 if sdf_to_ee else 0.0
      if a0_ee is not None:
        metrics["bptt_ee_norm"] = float(a0_ee.norm(dim=-1).mean().item())
        metrics["bptt_ee_abs"] = float(a0_ee.abs().mean().item())
      if trust > 0.0 and not sdf_to_ee:
        metrics["bptt_a_delta_loco"] = float(
          (a0 - a_loco).norm(dim=-1).mean().item()
        )
      metrics["bptt_present_frac"] = float(present.mean().item())
      metrics["bptt_live_r"] = float(rewards[:, 0].mean().item())
      if live_clr is not None:
        lw = torch.amin(live_clr[:, 0], dim=-1)
        metrics["bptt_live_clr_min"] = float(lw.mean().item())
        if bool((present > 0.5).any()):
          metrics["bptt_live_negc"] = float(
            (lw[present > 0.5] < 0.0).float().mean().item()
          )
      n_sdf = sum(p.numel() for p in self.actor.sdf_parameters() if p.requires_grad)
      metrics["bptt_sdf_trainable"] = float(n_sdf)
      for k, vs in term_acc.items():
        metrics[f"bptt_{k}"] = float(torch.stack(vs, dim=0).mean().item())
    for p in self.wm.parameters():
      p.requires_grad_(True)
    self.iteration += 1
    return metrics

  def update_wm_light(self, replay: EpisodeReplay) -> dict[str, float]:
    """Optional keep-alive WM update (unweighted Huber)."""
    cfg = self.cfg
    if int(cfg.wm_updates_in_bptt) <= 0 or bool(cfg.freeze_wm_in_bptt):
      return {}
    windows = replay.sample_contiguous_windows(
      cfg.wm_batch, cfg.wm_window, num_envs_hint=replay.num_envs
    )
    states, controls = windows[0], windows[1]
    goals, geoms = windows[5], windows[6]
    states = torch.nan_to_num(states)
    controls = torch.nan_to_num(controls)
    ctx = torch.cat((torch.nan_to_num(goals), torch.nan_to_num(geoms)), dim=-1)
    pred = []
    s = states[:, 0]
    for t in range(cfg.wm_window):
      s = self.wm(s, controls[:, t], ctx)
      pred.append(s)
    pred_s = torch.stack(pred, dim=1)
    target = states[:, 1:]
    loss = F.huber_loss(pred_s, target, delta=float(cfg.wm_huber_delta))
    if not _finite(loss):
      return {"wm_loss": float("nan"), "wm_loss_skipped": 1.0}
    self.opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(nn.utils.clip_grad_norm_(self.wm.parameters(), cfg.grad_clip))
    self.opt_wm.step()
    return {"wm_loss": float(loss.detach().item()), "wm_grad_norm": gn}

  def _step_actor(self, loss: torch.Tensor) -> dict[str, float]:
    cfg = self.cfg
    if not _finite(loss):
      self.opt_actor.zero_grad(set_to_none=True)
      return {"actor_loss": float("nan"), "actor_skipped": 1.0}
    before = deepcopy(self.actor.state_dict()) if cfg.nan_guard else None
    self.opt_actor.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for p in self.actor.parameters() if p.requires_grad]
    gn = float(nn.utils.clip_grad_norm_(params, cfg.grad_clip))
    if cfg.nan_guard and not _math_isfinite(gn):
      self.opt_actor.zero_grad(set_to_none=True)
      return {
        "actor_loss": float(loss.detach().item()),
        "actor_skipped": 1.0,
        "actor_grad_norm": gn,
      }
    self.opt_actor.step()
    if cfg.nan_guard and not _params_finite(self.actor):
      assert before is not None
      self.actor.load_state_dict(before)
      self.opt_actor.zero_grad(set_to_none=True)
      return {"actor_loss": float("nan"), "actor_restored": 1.0}
    return {
      "actor_loss": float(loss.detach().item()),
      "actor_grad_norm": gn,
    }

  def save(
    self,
    path: str | Path,
    *,
    extras: dict | None = None,
    stage: str | None = None,
  ) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
      {
        "stage": str(stage or ("3.3" if self.cfg.freeze_him_trunk else "3.2")),
        "iteration": self.iteration,
        "actor_state_dict": self.actor.state_dict(),
        "wm_state_dict": self.wm.state_dict(),
        "opt_actor_state_dict": self.opt_actor.state_dict(),
        "opt_wm_state_dict": self.opt_wm.state_dict(),
        "actor_lr": self.actor_lr,
        "freeze_him_trunk": bool(self.cfg.freeze_him_trunk),
        "sdf_to_ee": bool(getattr(self.cfg, "sdf_to_ee", False)),
        "extras": extras or {},
      },
      path,
    )
