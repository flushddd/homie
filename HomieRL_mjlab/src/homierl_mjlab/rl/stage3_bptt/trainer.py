"""World-model fit + critic TD + short-horizon BPTT actor updates."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from homierl_mjlab.rl.stage3_bptt.cfg import (
  ACTION_SEMANTICS_BODY_EE,
  Stage3BpttCfg,
)
from homierl_mjlab.rl.stage3_bptt.networks import Stage3Actor, Stage3Critic, WorldModel
from homierl_mjlab.rl.stage3_bptt.replay import EpisodeReplay
from homierl_mjlab.rl.stage3_bptt.rewards_stage3 import (
  soft_stability_reward,
  stage3_reward,
  tilt_angle_from_root_quat,
)


def _finite(x: torch.Tensor) -> bool:
  return bool(torch.isfinite(x).all().item())


def _sanitize(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
  return tuple(
    torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0) for t in tensors
  )


def _params_finite(module: nn.Module) -> bool:
  for p in module.parameters():
    if not torch.isfinite(p).all():
      return False
  return True


def math_isfinite(x: float) -> bool:
  return x == x and abs(x) != float("inf")


def _pack_actor_out(out: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
  if isinstance(out, tuple):
    return torch.cat(out, dim=-1)
  return out


def _upright_mask_from_loco(
  loco: torch.Tensor, *, one_step: int = 229, hist: int = 6
) -> torch.Tensor:
  """True when last hist frame has ``is_waist=0`` (loco-idle only).

  Do not use extend_dist≈0: waist-on + reachable targets also have extend≈0,
  and treating those as upright zero-targets / abs-loss fights real bend BC.
  """
  # Phase-3 actor: proprio(68)+actions(17)+grasp(7)+…; grasp=[ith,is_waist,ext,…]
  proprio = 68
  act_slots = 17
  is_waist_i = proprio + act_slots + 1
  if loco.shape[-1] < hist * one_step:
    # Fallback: treat all as upright (no extra weight).
    return torch.ones(loco.shape[0], device=loco.device, dtype=torch.bool)
  base = (hist - 1) * one_step
  is_waist = loco[:, base + is_waist_i]
  return is_waist < 0.5


def _body_mse_weighted(
  pred: torch.Tensor,
  tgt: torch.Tensor,
  *,
  waist_weight: float = 1.0,
  waist_slice: slice = slice(12, 14),
  upright_mask: torch.Tensor | None = None,
  upright_waist_weight: float = 1.0,
) -> torch.Tensor:
  """Per-dim MSE; upweight waist_roll/pitch (LOCO idx 12:14).

  When ``upright_mask`` is set, waist dims on those rows use
  ``upright_waist_weight`` (usually > waist_weight) so bend-mode labels do not
  dominate standing BC.
  """
  err2 = (pred - tgt).pow(2)
  if err2.shape[-1] < 14:
    return err2.mean()
  ww = float(waist_weight)
  # waist_weight=0 → legs-only MSE (dims :12), used with body_waist_use_teacher.
  if ww <= 0.0:
    return err2[..., :12].mean()
  scale = torch.ones(err2.shape[-1], device=err2.device, dtype=err2.dtype)
  scale[waist_slice] = ww
  err2 = err2 * scale.view(*([1] * (err2.ndim - 1)), -1)
  uw = float(upright_waist_weight)
  if upright_mask is not None and uw != ww and uw > 0.0:
    m = upright_mask.reshape(-1).to(device=err2.device)
    if m.numel() == err2.shape[0] and bool(m.any()):
      # Replace waist weight with upright weight on masked rows.
      boost = uw / max(ww, 1e-6)
      err2 = err2.clone()
      err2[m, waist_slice] = err2[m, waist_slice] * boost
  return err2.mean()


class Stage3BpttTrainer:
  """Alternating: WM → critic → BPTT actor (+ teacher BC for body_ee)."""

  def __init__(
    self,
    cfg: Stage3BpttCfg,
    *,
    state_dim: int,
    control_dim: int,
    obs_dim: int,
    feat_dim: int,
    goal_dim: int,
    geom_dim: int,
    control_fn: Callable[..., torch.Tensor],
    obs_fn: Callable[..., torch.Tensor],
    feat_fn: Callable[..., torch.Tensor],
    geom_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    palm_step_fn: Callable[..., torch.Tensor] | None = None,
    num_envs: int = 1,
    loco_obs_dim: int = 0,
  ):
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.control_fn = control_fn
    self.obs_fn = obs_fn
    self.feat_fn = feat_fn
    self.geom_fn = geom_fn
    self.palm_step_fn = palm_step_fn
    self.num_envs_hint = int(num_envs)
    self.control_mode = str(getattr(cfg, "control_mode", "body_ee_palm_delta"))
    self.body_ee = self.control_mode == "body_ee_palm_delta"
    self.body_dim = int(getattr(cfg, "body_dim", 14))
    self.ee_dim = int(getattr(cfg, "ee_dim", 3))
    self.obs_dim = int(obs_dim)
    self.loco_obs_dim = max(0, int(loco_obs_dim))
    self.action_semantics = cfg.resolve_action_semantics()
    self.actor_out_dim = self.body_dim + self.ee_dim if self.body_ee else 3

    self.actor = Stage3Actor(
      obs_dim,
      cfg.actor_hidden,
      body_dim=self.body_dim,
      ee_dim=self.ee_dim,
      ee_delta_scale_m=float(getattr(cfg, "ee_delta_scale_m", 0.03)),
      action_scale_m=(
        float(cfg.subgoal_offset_scale_m)
        if self.control_mode == "hierarchical_subgoal"
        else float(cfg.action_scale_m)
      ),
      control_mode=self.control_mode,
      near_zero_body_init=self.body_ee,
      loco_obs_dim=self.loco_obs_dim if self.body_ee else 0,
      body_action_clip=float(getattr(cfg, "body_action_clip", 100.0)),
    ).to(self.device)
    self.critic = Stage3Critic(feat_dim, cfg.critic_hidden).to(self.device)
    self.critic_tgt = Stage3Critic(feat_dim, cfg.critic_hidden).to(self.device)
    self.critic_tgt.load_state_dict(self.critic.state_dict())
    self.wm = WorldModel(
      state_dim,
      control_dim,
      ctx_dim=goal_dim + geom_dim,
      hidden=cfg.wm_hidden,
      residual_clip=float(cfg.wm_residual_clip),
    ).to(self.device)

    self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
    self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.wm_lr)

    self.replay = EpisodeReplay(
      cfg.replay_capacity,
      state_dim,
      control_dim,
      goal_dim,
      geom_dim,
      self.device,
      num_envs=self.num_envs_hint,
      actor_action_dim=self.actor_out_dim,
      teacher_body_dim=self.body_dim if self.body_ee else 0,
      loco_obs_dim=self.loco_obs_dim if self.body_ee else 0,
      action_semantics=self.action_semantics,
    )
    self.last_action = torch.zeros(1, self.actor_out_dim, device=self.device)
    self.iter = 0
    self.nan_streak = 0
    self._last_good: dict | None = None
    self._body_frozen = False
    self._iters_since_arm_unlock = 0
    # Progressive curriculum: when False, imag zeros EE delta (body-only phase).
    self.arm_unlocked = not (
      bool(getattr(cfg, "curriculum_auto", False)) and self.body_ee
    )
    # Static (non-auto) runs start unlocked — freeze body immediately if configured.
    self.set_arm_unlocked(self.arm_unlocked)
    self.snapshot_good()

  def _body_params(self) -> list[nn.Parameter]:
    if getattr(self.actor, "body_net", None) is None:
      return []
    return list(self.actor.body_net.parameters())

  def _ee_params(self) -> list[nn.Parameter]:
    if getattr(self.actor, "ee_net", None) is not None:
      return list(self.actor.ee_net.parameters())
    return [p for n, p in self.actor.named_parameters() if "body_net" not in n]

  def _rebuild_actor_opt(self, *, freeze_body: bool) -> None:
    """Adam on ee-only when body frozen; full actor otherwise (fresh moments)."""
    lr = float(self.cfg.actor_lr)
    params = self._ee_params() if freeze_body else list(self.actor.parameters())
    if not params:
      params = list(self.actor.parameters())
    self.opt_actor = torch.optim.Adam(params, lr=lr)

  def set_arm_unlocked(self, unlocked: bool) -> None:
    """Curriculum hook: unlock EE training; optionally freeze loco body_net.

    If ``freeze_body_delay_iters>0``, keep body trainable after unlock until
    ``tick_body_freeze()`` hits the delay (avoids freeze-on-spike at unlock).
    """
    unlocked = bool(unlocked)
    was = bool(self.arm_unlocked)
    self.arm_unlocked = unlocked
    if unlocked and not was:
      self._iters_since_arm_unlock = 0
    if not unlocked:
      self._iters_since_arm_unlock = 0
      self._apply_body_freeze(False)
      return
    delay = int(getattr(self.cfg, "freeze_body_delay_iters", 0) or 0)
    if delay > 0:
      # Stay trainable; freeze later via tick_body_freeze.
      self._apply_body_freeze(False)
      return
    want_freeze = (
      self.body_ee
      and bool(getattr(self.cfg, "freeze_body_after_unlock", True))
      and getattr(self.actor, "body_net", None) is not None
    )
    self._apply_body_freeze(want_freeze)

  def _apply_body_freeze(self, want_freeze: bool) -> None:
    want_freeze = bool(want_freeze) and getattr(self.actor, "body_net", None) is not None
    for p in self._body_params():
      p.requires_grad_(not want_freeze)
    if want_freeze != self._body_frozen:
      self._rebuild_actor_opt(freeze_body=want_freeze)
      self._body_frozen = want_freeze
      print(
        f"[stage3_bptt] body_net {'FROZEN' if want_freeze else 'trainable'} "
        f"(arm_unlocked={self.arm_unlocked}, "
        f"since_unlock={self._iters_since_arm_unlock})"
      )

  def tick_body_freeze(self) -> bool:
    """After unlock, freeze body once delay elapses. Returns True if newly frozen."""
    if not self.arm_unlocked or self._body_frozen:
      return False
    if not bool(getattr(self.cfg, "freeze_body_after_unlock", True)):
      return False
    delay = int(getattr(self.cfg, "freeze_body_delay_iters", 0) or 0)
    self._iters_since_arm_unlock += 1
    if delay > 0 and self._iters_since_arm_unlock < delay:
      return False
    before = self._body_frozen
    self._apply_body_freeze(True)
    return (not before) and bool(self._body_frozen)

  def snapshot_good(self) -> None:
    self._last_good = {
      "actor": deepcopy(self.actor.state_dict()),
      "critic": deepcopy(self.critic.state_dict()),
      "critic_tgt": deepcopy(self.critic_tgt.state_dict()),
      "wm": deepcopy(self.wm.state_dict()),
    }

  def restore_good(self) -> bool:
    if self._last_good is None:
      return False
    self.actor.load_state_dict(self._last_good["actor"])
    self.critic.load_state_dict(self._last_good["critic"])
    self.critic_tgt.load_state_dict(self._last_good["critic_tgt"])
    self.wm.load_state_dict(self._last_good["wm"])
    return True

  def decay_lrs(self, factor: float) -> None:
    f = float(factor)
    for opt in (self.opt_wm, self.opt_critic, self.opt_actor):
      for pg in opt.param_groups:
        pg["lr"] = float(pg["lr"]) * f

  def _step_or_skip(
    self,
    *,
    loss: torch.Tensor,
    opt: torch.optim.Optimizer,
    module: nn.Module,
    key: str,
  ) -> dict[str, float]:
    cfg = self.cfg
    if not _finite(loss):
      opt.zero_grad(set_to_none=True)
      return {key: float("nan"), f"{key}_skipped": 1.0}
    before = deepcopy(module.state_dict()) if cfg.nan_guard else None
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(nn.utils.clip_grad_norm_(module.parameters(), cfg.grad_clip))
    if cfg.nan_guard and (not math_isfinite(gn)):
      opt.zero_grad(set_to_none=True)
      return {
        key: float(loss.detach().item()),
        f"{key}_skipped": 1.0,
        f"{key}_grad_norm": gn,
      }
    opt.step()
    if cfg.nan_guard and not _params_finite(module):
      assert before is not None
      module.load_state_dict(before)
      opt.zero_grad(set_to_none=True)
      return {key: float("nan"), f"{key}_restored": 1.0}
    return {key: float(loss.detach().item()), f"{key}_grad_norm": gn}

  def _tilt_from_state(self, state: torch.Tensor) -> torch.Tensor:
    from homierl_mjlab.rl.stage3_bptt.env_bridge import root_quat_wxyz_from_state

    quat = root_quat_wxyz_from_state(state)
    return tilt_angle_from_root_quat(quat)

  def _unpack_windows(self, windows: tuple) -> tuple:
    """Compat: 8 / 10 / 11-tuple (+teacher, actor_a, loco_obs)."""
    if len(windows) == 11:
      return windows
    if len(windows) == 10:
      return windows + (None,)
    if len(windows) == 8:
      return windows + (None, None, None)
    raise RuntimeError(f"Unexpected window tuple len={len(windows)}")

  def update_world_model(self) -> dict[str, float]:
    cfg = self.cfg
    windows = self.replay.sample_contiguous_windows(
      cfg.wm_batch, cfg.wm_window, num_envs_hint=getattr(self, "num_envs_hint", None)
    )
    states, controls, _, _, _, goals, geoms, *_rest = self._unpack_windows(windows)
    states, controls, goals, geoms = _sanitize(states, controls, goals, geoms)
    ctx = torch.cat((goals, geoms), dim=-1)
    pred = []
    s = states[:, 0]
    for t in range(cfg.wm_window):
      s = self.wm(s, controls[:, t], ctx)
      pred.append(s)
    pred_s = torch.stack(pred, dim=1)
    target = states[:, 1:]
    loss = F.huber_loss(pred_s, target, delta=float(cfg.wm_huber_delta))
    return self._step_or_skip(loss=loss, opt=self.opt_wm, module=self.wm, key="wm_loss")

  def update_critic(self) -> dict[str, float]:
    cfg = self.cfg
    windows = self.replay.sample_contiguous_windows(
      cfg.wm_batch, cfg.wm_window, num_envs_hint=getattr(self, "num_envs_hint", None)
    )
    (
      states,
      controls,
      rewards,
      terms,
      _truncs,
      goals,
      geoms,
      _present,
      _teacher,
      _actor_a,
      _loco,
    ) = self._unpack_windows(windows)
    states, controls, rewards, terms, goals, geoms = _sanitize(
      states, controls, rewards, terms, goals, geoms
    )
    clip = float(cfg.reward_clip)
    if cfg.clip_critic_reward:
      clipped = rewards.clamp(-clip, clip)
      clip_frac = float((rewards.abs() > clip).float().mean().item())
    else:
      clipped = rewards
      clip_frac = 0.0
    b, h, _ = controls.shape
    feats = []
    for t in range(h + 1):
      feats.append(self.feat_fn(states[:, t], goals, geoms))
    values = torch.stack([self.critic(f) for f in feats], dim=1)
    with torch.no_grad():
      v_tgt = torch.stack([self.critic_tgt(f) for f in feats], dim=1)
      returns = torch.zeros(b, h, device=self.device)
      gae = torch.zeros(b, device=self.device)
      for t in reversed(range(h)):
        mask = 1.0 - terms[:, t]
        delta = clipped[:, t] + cfg.gamma * mask * v_tgt[:, t + 1] - v_tgt[:, t]
        gae = delta + cfg.gamma * cfg.lam * mask * gae
        returns[:, t] = gae + v_tgt[:, t]
    loss = F.mse_loss(values[:, :-1], returns.detach())
    out = self._step_or_skip(
      loss=loss, opt=self.opt_critic, module=self.critic, key="critic_loss"
    )
    out["critic_reward_clip_frac"] = clip_frac
    if out.get("critic_loss_skipped") or out.get("critic_loss_restored"):
      return out
    with torch.no_grad():
      for p, pt in zip(self.critic.parameters(), self.critic_tgt.parameters()):
        pt.data.mul_(1.0 - cfg.target_critic_tau).add_(cfg.target_critic_tau * p.data)
    return out

  def _update_actor_body_bc(self) -> dict[str, float]:
    """BODY-phase loco distill: MSE(a_body, teacher) on real replay windows only."""
    cfg = self.cfg
    w_t = float(cfg.w_teacher)
    if w_t <= 0.0 or not self.body_ee:
      return {"actor_loss": 0.0, "w_teacher": 0.0, "body_phase_bc_only": 1.0}
    if getattr(self.actor, "body_net", None) is None:
      return {"actor_loss": float("nan"), "body_phase_bc_only": 1.0}
    # Longer windows → more BC samples per update (wm_window default 8).
    horizon = max(1, int(cfg.wm_window))
    batch = max(64, int(cfg.wm_batch))
    windows = self.replay.sample_contiguous_windows(
      batch,
      horizon,
      num_envs_hint=getattr(self, "num_envs_hint", None),
    )
    (
      _states,
      _controls,
      _rewards,
      _terms,
      _truncs,
      _goals,
      _geoms,
      _present,
      teacher_body,
      _actor_logged,
      loco_obs,
    ) = self._unpack_windows(windows)
    if teacher_body is None or loco_obs is None:
      return {
        "actor_loss": float("nan"),
        "teacher_mse": float("nan"),
        "body_phase_bc_only": 1.0,
        "w_teacher": w_t,
      }
    # teacher_body / loco_obs: (B, H, ·) for H=horizon (controls length H).
    loco = loco_obs.reshape(-1, loco_obs.shape[-1])
    tgt = teacher_body.reshape(-1, teacher_body.shape[-1]).detach()
    if loco.shape[-1] != int(self.loco_obs_dim):
      raise RuntimeError(
        f"loco_obs dim {loco.shape[-1]} != loco_obs_dim {self.loco_obs_dim}"
      )
    pred = self.actor._clip_body(self.actor.body_net(loco))
    hist = max(1, int(getattr(cfg, "loco_history_length", 6)))
    one = max(1, int(self.loco_obs_dim) // hist)
    upright = _upright_mask_from_loco(loco, one_step=one, hist=hist)
    # Legs-only BC only when ablating with teacher-spliced waist at exec.
    waist_from_teacher = bool(getattr(cfg, "body_waist_use_teacher", False))
    ww = (
      0.0
      if waist_from_teacher
      else float(getattr(cfg, "body_bc_waist_weight", 1.0))
    )
    uw = (
      0.0
      if waist_from_teacher
      else float(getattr(cfg, "body_bc_upright_waist_weight", 1.0))
    )
    teacher_mse = _body_mse_weighted(
      pred,
      tgt,
      waist_weight=ww,
      upright_mask=upright,
      upright_waist_weight=uw,
    )
    loss = w_t * teacher_mse
    # Dedicated upright-waist L2 → 0 (not diluted by 14-D mean MSE).
    waist_abs_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
    w_abs = float(getattr(cfg, "body_bc_upright_waist_abs_loss", 0.0))
    if (
      (not waist_from_teacher)
      and w_abs > 0.0
      and pred.shape[-1] >= 14
      and bool(upright.any())
    ):
      waist_abs_loss = pred[upright, 12:14].pow(2).mean()
      loss = loss + w_abs * waist_abs_loss
    out = self._step_or_skip(
      loss=loss, opt=self.opt_actor, module=self.actor, key="actor_loss"
    )
    gn = out.get("actor_loss_grad_norm", out.get("actor_grad_norm", 0.0))
    pred_wp = pred[:, 13].detach() if pred.shape[-1] > 13 else None
    pred_wp_up = (
      pred_wp[upright]
      if pred_wp is not None and bool(upright.any())
      else None
    )
    mapped = {
      "actor_loss": out.get("actor_loss", float("nan")),
      "actor_grad_norm": float(gn) if gn == gn else 0.0,
      "teacher_mse": float(teacher_mse.detach().item())
      if _finite(teacher_mse)
      else float("nan"),
      "upright_waist_abs_loss": float(waist_abs_loss.detach().item())
      if _finite(waist_abs_loss)
      else float("nan"),
      "actor_a_body_norm": float(pred.detach().norm(dim=-1).mean().item()),
      "actor_a_ee_norm": 0.0,
      "J_mean": 0.0,
      "w_teacher": w_t,
      "body_bc_waist_weight": float(getattr(cfg, "body_bc_waist_weight", 1.0)),
      "body_bc_upright_frac": float(upright.float().mean().item()),
      "teacher_waist_pitch_mean": float(tgt[:, 13].mean().item())
      if tgt.shape[-1] > 13
      else float("nan"),
      "pred_waist_pitch_mean": float(pred_wp.mean().item())
      if pred_wp is not None
      else float("nan"),
      "pred_waist_pitch_upright_mean": float(pred_wp_up.mean().item())
      if pred_wp_up is not None
      else float("nan"),
      "pred_waist_pitch_upright_abs": float(pred_wp_up.abs().mean().item())
      if pred_wp_up is not None
      else float("nan"),
      "body_phase_bc_only": 1.0,
      "grad_body_bptt": 0.0,
      "grad_body_mse": float("nan"),
      "grad_body_mse_x_w": float("nan"),
      "grad_body_cos_mse_bptt": 0.0,
      "imag_reward_clip_frac": 0.0,
      "imag_present_frac": 0.0,
      "imag_use_palm_step": 0.0,
    }
    if out.get("actor_loss_skipped"):
      mapped["actor_skipped"] = 1.0
    if out.get("actor_loss_restored"):
      mapped["actor_restored"] = 1.0
    return mapped

  def update_actor_bptt(self) -> dict[str, float]:
    """Freeze WM + critic **weights**; grads still flow through WM/critic inputs."""
    cfg = self.cfg
    # BODY: pure teacher BC on real trajectories (imag J fights distill otherwise).
    if (
      self.body_ee
      and (not self.arm_unlocked)
      and bool(getattr(cfg, "body_phase_bc_only", True))
    ):
      return self._update_actor_body_bc()

    windows = self.replay.sample_contiguous_windows(
      max(32, cfg.wm_batch // 4),
      1,
      num_envs_hint=getattr(self, "num_envs_hint", None),
    )
    (
      states,
      _controls,
      _rewards,
      _terms,
      _truncs,
      goals,
      geoms,
      present,
      teacher_body,
      _actor_logged,
      loco_obs,
    ) = self._unpack_windows(windows)
    states, goals, geoms, present = _sanitize(states, goals, geoms, present)
    s = states[:, 0].detach().requires_grad_(True)
    ctx = torch.cat((goals, geoms), dim=-1)
    last_a = torch.zeros(s.shape[0], self.actor_out_dim, device=self.device)
    # Freeze real HIM loco obs at window start during imagination (no WM for it).
    loco0 = None
    if loco_obs is not None and self.loco_obs_dim > 0:
      loco0 = loco_obs[:, 0].detach()
    returns = []
    discount = torch.ones(s.shape[0], device=self.device)
    surv = torch.ones(s.shape[0], device=self.device)
    present_b = present.reshape(s.shape[0]) if cfg.imag_use_present else None
    term_acc: dict[str, list[torch.Tensor]] = {}
    clip = float(cfg.reward_clip)
    clip_hits = 0
    clip_total = 0
    teacher_mse = None

    for p in self.wm.parameters():
      p.requires_grad_(False)
    for p in self.critic.parameters():
      p.requires_grad_(False)

    use_palm = bool(cfg.use_palm_step) and self.palm_step_fn is not None
    a0_body = None
    a0_ee = None
    for _t in range(cfg.imagine_horizon):
      try:
        obs = self.obs_fn(s, goals, geoms, last_a, loco_obs=loco0)
      except TypeError:
        obs = self.obs_fn(s, goals, geoms, last_a)
      obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
      a_out = self.actor(obs)
      if self.body_ee and isinstance(a_out, tuple):
        a_body_t, a_ee_t = a_out
        if not self.arm_unlocked:
          a_ee_t = torch.zeros_like(a_ee_t)
        # Unlock + freeze: stop imag grads into loco/waist (keep BODY BC).
        if self._body_frozen:
          a_body_t = a_body_t.detach()
        a = torch.cat((a_body_t, a_ee_t), dim=-1)
        if a0_body is None:
          a0_body, a0_ee = a_body_t, a_ee_t
      else:
        a = _pack_actor_out(a_out)
      u = self.control_fn(s, a, goals, geoms)
      s_wm = self.wm(s, u, ctx)
      if use_palm:
        palm_kin = self.palm_step_fn(s, a, goals, geoms)
        s = torch.cat((s_wm[..., :-3], palm_kin), dim=-1)
      else:
        s = s_wm
      palm, clearance = self.geom_fn(s, goals, geoms)
      stab = None
      if float(cfg.w_stability) != 0.0:
        tilt = self._tilt_from_state(s)
        stab = soft_stability_reward(
          tilt,
          limit_rad=cfg.stability_limit_rad,
          soft_rad=cfg.stability_soft_rad,
        )
      smooth_a = a[..., -3:] if self.body_ee else a
      smooth_last = last_a[..., -3:] if self.body_ee else last_a
      # Body phase: no reach in imag (arm locked); loco PPO is only on real collect.
      reach_on = bool(self.arm_unlocked) or not self.body_ee
      r, terms = stage3_reward(
        palm_pos=palm,
        goal_pos=goals[..., :3],
        clearance=clearance,
        action=smooth_a,
        last_action=smooth_last,
        sigma_p=cfg.sigma_p,
        sigma_far=cfg.sigma_far,
        d_safe=cfg.d_safe,
        d_max=cfg.d_max,
        reach_threshold=cfg.reach_threshold,
        w_target=cfg.w_target if reach_on else 0.0,
        w_approach=cfg.w_approach if reach_on else 0.0,
        w_safe=cfg.w_safe,
        w_margin=cfg.w_margin,
        w_smooth=cfg.w_smooth if reach_on else 0.0,
        w_soft_success=cfg.w_soft_success if reach_on else 0.0,
        w_stability=cfg.w_stability,
        stability=stab,
        present=present_b,
        return_terms=True,
      )
      for k, v in terms.items():
        term_acc.setdefault(k, []).append(v.detach())
      if cfg.clip_imag_reward:
        clip_hits += int((r.abs() > clip).sum().item())
        clip_total += int(r.numel())
        r = r.clamp(-clip, clip)
      if cfg.imag_soft_survival:
        tilt = self._tilt_from_state(s)
        soft = soft_stability_reward(
          tilt,
          limit_rad=cfg.stability_limit_rad,
          soft_rad=cfg.stability_soft_rad,
        )
        surv = surv * (0.5 + 0.5 * (1.0 + soft)).clamp(0.05, 1.0)
      returns.append(discount * surv * r)
      discount = discount * cfg.gamma
      last_a = a

    feat_h = self.feat_fn(s, goals, geoms)
    v_h = self.critic(feat_h)
    j = torch.stack(returns, dim=0).sum(0) + discount * surv * v_h
    loss = -j.mean()

    # Teacher BC on real logged targets at window start (body head only).
    # Skip when body_net frozen — MSE cannot update it and would only waste graph.
    w_t = float(cfg.w_teacher) if self.body_ee else 0.0
    if (
      self.body_ee
      and (not self._body_frozen)
      and teacher_body is not None
      and a0_body is not None
      and w_t > 0.0
    ):
      tgt = teacher_body[:, 0].detach()
      ww = (
        0.0
        if bool(getattr(cfg, "body_waist_use_teacher", False))
        else float(getattr(cfg, "body_bc_waist_weight", 1.0))
      )
      teacher_mse = _body_mse_weighted(
        a0_body,
        tgt,
        waist_weight=ww,
      )
      loss = loss + w_t * teacher_mse

    # Diagnostic: body_net grad norms for MSE vs BPTT (same batch, before step).
    body_grad_mse = float("nan")
    body_grad_bptt = float("nan")
    body_grad_cos = float("nan")
    if (
      self.body_ee
      and (not self._body_frozen)
      and a0_body is not None
      and getattr(self.actor, "body_net", None) is not None
    ):
      try:
        body_params = [p for n, p in self.actor.named_parameters() if "body_net" in n]
        loss_bptt_only = -j.mean()

        def _body_flat(loss_t: torch.Tensor) -> torch.Tensor:
          grads = torch.autograd.grad(
            loss_t,
            body_params,
            retain_graph=True,
            allow_unused=True,
          )
          chunks = [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, body_params)
          ]
          return torch.cat(chunks)

        g_bptt = _body_flat(loss_bptt_only)
        g_mse = (
          _body_flat(teacher_mse)
          if teacher_mse is not None
          else torch.zeros_like(g_bptt)
        )
        body_grad_bptt = float(g_bptt.norm().item())
        body_grad_mse = float(g_mse.norm().item())
        if float(g_bptt.norm()) > 1e-12 and float(g_mse.norm()) > 1e-12:
          body_grad_cos = float(
            F.cosine_similarity(g_mse.unsqueeze(0), g_bptt.unsqueeze(0)).item()
          )
        else:
          body_grad_cos = 0.0
      except Exception:  # noqa: BLE001
        pass

    out = self._step_or_skip(
      loss=loss, opt=self.opt_actor, module=self.actor, key="actor_loss"
    )
    gn = out.get("actor_loss_grad_norm", out.get("actor_grad_norm", 0.0))
    mapped = {
      "actor_loss": out.get("actor_loss", float("nan")),
      "actor_grad_norm": float(gn) if gn == gn else 0.0,
      "J_mean": float(j.detach().mean()) if _finite(j) else float("nan"),
      "imag_reward_clip_frac": float(clip_hits) / max(clip_total, 1),
      "imag_present_frac": float(present.mean().item()),
      "imag_use_palm_step": 1.0 if use_palm else 0.0,
      "w_teacher": w_t if not self._body_frozen else 0.0,
      "body_frozen": 1.0 if self._body_frozen else 0.0,
      "body_phase_bc_only": 0.0,
      "grad_body_mse": body_grad_mse,
      "grad_body_bptt": body_grad_bptt,
      "grad_body_mse_x_w": (
        w_t * body_grad_mse if body_grad_mse == body_grad_mse else float("nan")
      ),
      "grad_body_cos_mse_bptt": body_grad_cos,
    }
    if teacher_mse is not None and _finite(teacher_mse):
      mapped["teacher_mse"] = float(teacher_mse.detach().item())
    if a0_body is not None:
      mapped["actor_a_body_norm"] = float(a0_body.detach().norm(dim=-1).mean().item())
    if a0_ee is not None:
      mapped["actor_a_ee_norm"] = float(a0_ee.detach().norm(dim=-1).mean().item())
    for k, vs in term_acc.items():
      stacked = torch.stack(vs, dim=0)
      mapped[f"imag/{k}"] = float(stacked.float().mean().cpu())
    if out.get("actor_loss_skipped"):
      mapped["actor_skipped"] = 1.0
    if out.get("actor_loss_restored"):
      mapped["actor_restored"] = 1.0

    for p in self.wm.parameters():
      p.requires_grad_(True)
    for p in self.critic.parameters():
      p.requires_grad_(True)
    return mapped

  def train_iteration(self) -> dict[str, float]:
    logs: dict[str, float] = {}
    for _ in range(self.cfg.wm_updates_per_iter):
      logs.update(self.update_world_model())
    for _ in range(self.cfg.critic_updates_per_iter):
      logs.update(self.update_critic())
    n_actor = int(self.cfg.actor_updates_per_iter)
    if (
      self.body_ee
      and (not self.arm_unlocked)
      and bool(getattr(self.cfg, "body_phase_bc_only", True))
    ):
      n_actor = max(n_actor, int(getattr(self.cfg, "body_phase_actor_updates", 8)))
    for _ in range(n_actor):
      logs.update(self.update_actor_bptt())
    logs["actor_updates"] = float(n_actor)
    self.iter += 1
    logs["iter"] = float(self.iter)

    bad = any(
      (k in logs and isinstance(logs[k], float) and not math_isfinite(logs[k]))
      for k in ("wm_loss", "critic_loss", "actor_loss", "J_mean")
    ) or any(
      logs.get(k, 0.0) > 0.5
      for k in ("wm_loss_restored", "critic_loss_restored", "actor_restored")
    )
    if bad:
      self.nan_streak += 1
      logs["nan_streak"] = float(self.nan_streak)
      if self.cfg.nan_guard and self.nan_streak >= int(self.cfg.nan_reload_patience):
        self.restore_good()
        self.decay_lrs(self.cfg.nan_lr_decay)
        self.nan_streak = 0
        logs["nan_reloaded"] = 1.0
        logs["wm_lr"] = float(self.opt_wm.param_groups[0]["lr"])
    else:
      self.nan_streak = 0
      self.snapshot_good()
      logs["nan_streak"] = 0.0
    return logs

  def state_dict(self) -> dict:
    return {
      "actor": self.actor.state_dict(),
      "critic": self.critic.state_dict(),
      "critic_tgt": self.critic_tgt.state_dict(),
      "wm": self.wm.state_dict(),
      "opt_actor": self.opt_actor.state_dict(),
      "opt_critic": self.opt_critic.state_dict(),
      "opt_wm": self.opt_wm.state_dict(),
      "iter": self.iter,
      "cfg": asdict(self.cfg),
      "reward_schema": "stage3_v2_present_approach_stability",
      "action_semantics": self.action_semantics,
      "control_mode": self.control_mode,
      "actor_out_dim": self.actor_out_dim,
      "obs_dim": self.obs_dim,
      "loco_obs_dim": self.loco_obs_dim,
      "loco_history_length": int(
        getattr(self.cfg, "loco_history_length", 6)
      ),
      "loco_one_step_dim": int(
        self.loco_obs_dim
        // max(1, int(getattr(self.cfg, "loco_history_length", 6)))
        if self.loco_obs_dim > 0
        else 0
      ),
      "arm_unlocked": bool(self.arm_unlocked),
      "body_frozen": bool(self._body_frozen),
    }

  def load_state_dict(self, sd: dict, *, allow_legacy: bool = False) -> None:
    schema = sd.get("reward_schema")
    if schema not in (None, "stage3_v2_present_approach_stability"):
      raise RuntimeError(
        f"Incompatible Stage3 checkpoint reward_schema={schema!r}; "
        "expected stage3_v2_present_approach_stability (or legacy None). "
        "Do not silent-load — restart from phase-2 loco ckpt."
      )
    ckpt_sem = sd.get("action_semantics")
    if ckpt_sem is None and not allow_legacy:
      # Old 3-D hier / residual ckpts lack the field — refuse for body_ee.
      if self.body_ee or self.action_semantics == ACTION_SEMANTICS_BODY_EE:
        raise RuntimeError(
          "Refusing to load Stage3 checkpoint without action_semantics "
          f"(current={self.action_semantics!r}). Old 3-D hierarchical actors "
          "are incompatible with body14_ee3_palm_delta_v4_loco_hist6 — train fresh."
        )
    elif ckpt_sem is not None and ckpt_sem != self.action_semantics:
      raise RuntimeError(
        f"action_semantics mismatch: ckpt={ckpt_sem!r} vs "
        f"trainer={self.action_semantics!r}. Do not silent-load."
      )
    ckpt_out = sd.get("actor_out_dim")
    if ckpt_out is not None and int(ckpt_out) != int(self.actor_out_dim):
      raise RuntimeError(
        f"actor_out_dim mismatch: ckpt={ckpt_out} vs trainer={self.actor_out_dim}"
      )
    self.actor.load_state_dict(sd["actor"])
    self.critic.load_state_dict(sd["critic"])
    self.critic_tgt.load_state_dict(sd["critic_tgt"])
    self.wm.load_state_dict(sd["wm"])
    # May rebuild Adam (ee-only); load opt after so param groups match.
    self.set_arm_unlocked(bool(sd.get("arm_unlocked", self.arm_unlocked)))
    try:
      self.opt_actor.load_state_dict(sd["opt_actor"])
    except (ValueError, RuntimeError) as exc:
      print(f"[warn] opt_actor not restored after body freeze: {exc}")
    self.opt_critic.load_state_dict(sd["opt_critic"])
    self.opt_wm.load_state_dict(sd["opt_wm"])
    self.iter = int(sd.get("iter", 0))
    self.snapshot_good()
