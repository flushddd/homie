"""Real-sim collector: Stage-3 body+EE (or legacy hierarchical / residual)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from homierl_mjlab.mdp.base_frame import world_to_base
from homierl_mjlab.mdp.sdf_observations import arm_clearance_field, sdf_query_field
from homierl_mjlab.rl.him_runner import HomieOnPolicyRunner
from homierl_mjlab.rl.stage3_bptt.cfg import Stage3BpttCfg
from homierl_mjlab.rl.stage3_bptt.env_bridge import (
  attractor_delta,
  goal_geom_from_env,
  pack_robot_state,
  palm_pos_base,
)
from homierl_mjlab.rl.stage3_bptt.geom_clearance import (
  _present_from_geom,
  palm_probe_clearance,
  sdf_query_from_geom,
)
from homierl_mjlab.rl.stage3_bptt.hierarchical import (
  HierarchicalSubgoalState,
  PalmDeltaSubgoalState,
  attractor_offset_w,
  attractor_palm_delta_b,
  body_ee_obs_dim,
  body_ee_reach_obs_dim,
  build_body_ee_obs,
  build_hierarchical_obs,
  hierarchical_obs_dim,
  inject_subgoal_into_grasp,
)


def flat_him_actor_obs(obs_td) -> torch.Tensor:
  """Flatten Phase-3 env actor / policy obs used by frozen HIM."""
  if "actor" in obs_td.keys():
    return obs_td["actor"]
  if "policy" in obs_td.keys():
    return obs_td["policy"]
  keys = list(obs_td.keys())
  if not keys:
    raise KeyError("empty observation TensorDict")
  return obs_td[keys[0]]
from homierl_mjlab.rl.stage3_bptt.networks import Stage3Actor
from homierl_mjlab.rl.stage3_bptt.replay import EpisodeReplay
from homierl_mjlab.rl.stage3_bptt.rewards_stage3 import (
  mean_terms,
  soft_stability_reward,
  stage3_reward,
  tilt_angle_from_root_quat,
)


def _configure_grasp_phase2_waist(
  env_cfg, cfg: Stage3BpttCfg, *, play: bool = False
) -> None:
  """Keep phase-2 waist sampling so teacher BC sees need_waist / extend_dist.

  Phase-2 HIM was trained with ``enable_arm_reach=False`` (is_target=0),
  waist_curriculum + is_waist≈50%, and XY targets that set need_waist when
  beyond arm reach. Stage3 previously forced always-reach + palm inject,
  which zeroed those signals and taught near-zero waist_pitch.
  """
  grasp = env_cfg.commands.get("grasp")
  if grasp is None:
    return
  # Play: leave registered play_env_cfg alone (oracle uses enable_arm_reach=True
  # + Viser-owned grasp). Train: phase-2 waist-only labels for BODY BC.
  if play:
    return
  grasp.enable_arm_reach = False
  # Bend already learned in phase-2; keep reward scale fully on.
  grasp.init_bend_ratio = 1.0
  # Lock XY to the Stage3 arm side so need_waist matches the palm.
  side = str(getattr(cfg, "arm_side", "right")).lower()
  if side.startswith("l"):
    grasp.pos_y = (0.02, 0.35)
  else:
    grasp.pos_y = (-0.35, -0.02)
  # Unused while enable_arm_reach=False; leave phase-3 mode_probs alone.


def _configure_body_arm_curriculum(env_cfg, cfg: Stage3BpttCfg, *, play: bool) -> None:
  """Phase-2 random arms during BODY BC (train only).

  Phase-2 HIM was trained with ``upper_body_curriculum``; Stage3 previously
  left arms PD-held at default via EE idle, so teacher waist labels never saw
  raised arms — student then banana-bent when play/IK moved them.
  """
  if play or not bool(getattr(cfg, "body_arm_curriculum", True)):
    return
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  import homierl_mjlab.mdp as homie_mdp
  from homierl_mjlab.robot.g1_constants import ARM_JOINT_NAMES

  events = getattr(env_cfg, "events", None)
  if events is None:
    return
  arm_cfg = SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)
  events["init_upper_curriculum"] = EventTermCfg(
    func=homie_mdp.init_upper_body_curriculum,
    mode="startup",
    params={"asset_cfg": arm_cfg, "init_ratio": 1.0},
  )
  events["upper_body_curriculum"] = EventTermCfg(
    func=homie_mdp.update_upper_body_pose_curriculum,
    mode="step",
    params={"asset_cfg": arm_cfg, "upper_interval": 50},
  )
  events["reset_upper_curriculum"] = EventTermCfg(
    func=homie_mdp.reset_upper_body_curriculum,
    mode="reset",
    params={
      "asset_cfg": arm_cfg,
      "reward_name": "tracking_x_vel",
      "threshold_frac": 0.8,
      "ratio_step": 0.0,
    },
  )


def _configure_curriculum(
  env_cfg, cfg: Stage3BpttCfg, *, play: bool = False
) -> None:
  """A / auto-start: no crate. B: crate mix. Auto later raises presence live."""
  _configure_grasp_phase2_waist(env_cfg, cfg, play=play)
  _configure_body_arm_curriculum(env_cfg, cfg, play=play)
  cont = env_cfg.commands.get("container")
  if cont is None:
    return
  auto = bool(getattr(cfg, "curriculum_auto", False))
  cur = str(cfg.curriculum).upper()
  # Phase-2 grasp has no is_target; gate crates on need_waist / low-z instead.
  if auto or cur == "A":
    cont.presence_prob = 0.0
    cont.debug_vis = False
    # Still wire crate flags so live presence bumps work when auto advances.
    if auto:
      cont.presence_requires_reach = False
      cont.presence_requires_need_waist = True
      cont.presence_also_on_low_z = True
      cont.relocate_grasp_when_present = bool(cfg.relocate_grasp_when_present)
    return
  cont.presence_prob = float(cfg.curriculum_b_presence_prob)
  cont.presence_requires_reach = False
  cont.presence_requires_need_waist = True
  cont.presence_also_on_low_z = True
  cont.relocate_grasp_when_present = bool(cfg.relocate_grasp_when_present)
  cont.debug_vis = False
  actions = getattr(env_cfg, "actions", None)
  ee = actions.get("ee_residual") if isinstance(actions, dict) else None
  if ee is not None:
    if hasattr(ee, "avoid_d_safe"):
      ee.avoid_d_safe = float(cfg.d_safe)
    if hasattr(ee, "avoid_lift_margin"):
      ee.avoid_lift_margin = float(cfg.avoid_lift_margin)
    if hasattr(ee, "avoid_repulsion_gain"):
      ee.avoid_repulsion_gain = float(cfg.avoid_repulsion_gain)
    if hasattr(ee, "avoid_xy_slow"):
      ee.avoid_xy_slow = float(cfg.avoid_xy_slow)


def _active_arm_clearance(
  clr6: torch.Tensor, *, arm_left: bool
) -> torch.Tensor:
  return clr6[:, :3] if arm_left else clr6[:, 3:6]


def meters_to_ee_raw(
  delta_m: torch.Tensor, scale: tuple[float, float, float]
) -> torch.Tensor:
  """Invert ``delta = scale * tanh(raw)`` for EeResidualIkAction."""
  s = torch.tensor(scale, device=delta_m.device, dtype=delta_m.dtype)
  x = torch.clamp(delta_m / s.clamp_min(1e-6), -0.999, 0.999)
  return 0.5 * torch.log((1.0 + x) / (1.0 - x))


def normalize_teacher_actions(
  actions: torch.Tensor,
  *,
  mode: str = "none",
  clip: float = 100.0,
) -> torch.Tensor:
  """Align HIM teacher means with Stage3 ``a_body`` (phase-1/2 joint space).

  Default ``none``/``raw``: same as Homie ``clip_actions=100`` — no tanh.
  Legacy ``tanh`` kept for old v1/v2 checkpoints only.
  """
  m = str(mode).lower().strip()
  if m in ("tanh", "soft", "normalize"):
    return torch.tanh(actions)
  if m in ("none", "raw", "identity", ""):
    c = float(clip)
    if c > 0.0:
      return actions.clamp(-c, c)
    return actions
  c = float(clip)
  return actions.clamp(-c, c)


def apply_teacher_waist(
  a_body: torch.Tensor,
  teacher_body: torch.Tensor,
  *,
  enabled: bool = True,
) -> torch.Tensor:
  """Replace LOCO waist dims 12:14 with teacher (legs-only student body)."""
  if not enabled or a_body.shape[-1] < 14 or teacher_body.shape[-1] < 14:
    return a_body
  out = a_body.clone()
  out[..., 12:14] = teacher_body[..., 12:14]
  return out


def safe_exec_body(
  a_body: torch.Tensor,
  teacher_body: torch.Tensor,
  *,
  mix: float,
  trust: float,
  max_norm: float = 0.0,
  waist_trust: float | None = None,
  waist_use_teacher: bool = False,
) -> torch.Tensor:
  """Blend actor body into teacher (same raw HIM space), then trust-region.

  Both tensors must already match phase-1/2 joint actions (see
  ``normalize_teacher_actions``). Then::

    exec = teacher + clip(blend(actor, teacher) - teacher, ±trust)

  ``mix=0`` → pure teacher. ``mix=1`` + ``trust>0`` → actor stays near teacher.

  ``waist_trust`` (if set) applies a tighter clamp on LOCO waist dims 12:13
  (roll/pitch). MJCF ``waist_pitch`` axis +Y: **negative ≈ 后仰**, positive ≈
  前倾 — early-frozen students often park a negative pitch residual inside the
  full-body trust band and look banana-bent while still "within trust".

  ``waist_use_teacher``: after blend/trust, force dims 12:14 to teacher (legs
  may deviate; waist always phase-2).
  """
  mix = float(max(0.0, min(1.0, mix)))
  if mix <= 1e-8:
    return teacher_body
  a = a_body
  if max_norm > 1e-8:
    n = torch.linalg.norm(a, dim=-1, keepdim=True).clamp_min(1e-6)
    a = a * (float(max_norm) / n).clamp(max=1.0)
  blended = (1.0 - mix) * teacher_body + mix * a
  trust = float(trust)
  if trust <= 1e-8:
    out = blended
  else:
    delta = (blended - teacher_body).clamp(-trust, trust)
    wt = trust if waist_trust is None else float(waist_trust)
    if (
      wt + 1e-8 < trust
      and delta.shape[-1] >= 14
      and not waist_use_teacher
    ):
      delta = delta.clone()
      delta[..., 12:14] = (blended - teacher_body)[..., 12:14].clamp(-wt, wt)
    out = teacher_body + delta
  return apply_teacher_waist(out, teacher_body, enabled=waist_use_teacher)


def _scalarize_log_val(v) -> float:
  if isinstance(v, torch.Tensor):
    return float(v.detach().float().mean().cpu())
  return float(v)


def _aggregate_ep_logs(ep_logs: list[dict]) -> dict[str, float]:
  if not ep_logs:
    return {}
  keys = {k for ep in ep_logs for k in ep}
  out: dict[str, float] = {}
  for key in sorted(keys):
    vals = [_scalarize_log_val(ep[key]) for ep in ep_logs if key in ep]
    if vals:
      out[f"ppo/{key}"] = sum(vals) / len(vals)
  return out


class Stage3SimCollector:
  """Phase-3 env + frozen phase-2 HIM teacher + Stage-3 actor/attractor."""

  def __init__(
    self,
    cfg: Stage3BpttCfg,
    *,
    stage2_checkpoint: str,
    num_envs: int = 64,
    ee_mode: Literal["attractor", "actor"] = "attractor",
    actor: Stage3Actor | None = None,
    play: bool = False,
    env_spacing: float | None = None,
  ):
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.ee_mode = ee_mode
    self.arm_left = cfg.arm_side == "left"
    self.actor = actor
    self.play = bool(play)

    env_cfg = load_env_cfg(
      "Mjlab-Homie-Flat-Unitree-G1-Phase3", play=self.play
    )
    env_cfg.scene.num_envs = int(num_envs)
    if env_spacing is not None:
      env_cfg.scene.env_spacing = float(env_spacing)
    env_cfg.seed = int(cfg.seed)
    _configure_curriculum(env_cfg, cfg, play=self.play)
    self.control_mode = str(
      getattr(cfg, "control_mode", "body_ee_palm_delta")
    )
    self.body_ee = self.control_mode == "body_ee_palm_delta"
    self.hierarchical = self.control_mode == "hierarchical_subgoal"
    # Progressive curriculum: start with arm locked unless auto disabled.
    auto = bool(getattr(cfg, "curriculum_auto", False)) and self.body_ee
    self.arm_unlocked = not auto
    self._presence_prob = (
      0.0
      if auto or str(cfg.curriculum).upper() == "A"
      else float(cfg.curriculum_b_presence_prob)
    )
    ee = env_cfg.actions.get("ee_residual") if hasattr(env_cfg, "actions") else None
    if ee is not None and (self.hierarchical or self.body_ee):
      # Loco/BC owns joint_pos; residual Δp off (DLS only if play arm-chase).
      ee.use_policy_delta = False
      ee.avoid_container = False
      if self.play:
        ee.require_play_arm_chase = True

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(self.device))
    self.vec = RslRlVecEnvWrapper(raw_env)
    self.env = self.vec.unwrapped

    rl_cfg = load_rl_cfg("Mjlab-Homie-Flat-Unitree-G1-Phase3")
    train_cfg = asdict(rl_cfg)

    self.runner = HomieOnPolicyRunner(
      self.vec, train_cfg, log_dir=None, device=str(self.device)
    )
    if not stage2_checkpoint:
      raise ValueError("stage2_checkpoint is required for frozen loco / teacher")
    path = Path(stage2_checkpoint)
    if not path.is_file():
      raise FileNotFoundError(path)
    self.runner.load(str(path), strict=False)
    if not self.play:
      self.runner._maybe_setup_teacher()
    self.runner.alg.actor_critic.eval()
    for p in self.runner.alg.actor_critic.parameters():
      p.requires_grad_(False)
    self.policy = self.runner.get_inference_policy(device=str(self.device))

    ee_cfg = self.env.action_manager.get_term("ee_residual").cfg
    self.ee_scale = tuple(float(x) for x in ee_cfg.ee_delta_scale)

    robot = self.env.scene["robot"]
    self.n_joints = int(robot.data.joint_pos.shape[-1])
    self._state0 = pack_robot_state(self.env, arm_left=self.arm_left)
    self.state_dim = int(self._state0.shape[-1])
    self.control_dim = self.n_joints
    self.goal_dim = 3
    self.geom_dim = 10
    self.body_dim = int(getattr(cfg, "body_dim", 14))
    self.ee_dim = int(getattr(cfg, "ee_dim", 3))
    self.actor_out_dim = (
      self.body_dim + self.ee_dim if self.body_ee else 3
    )

    # HIM one-step actor obs; body_net sees stacked history like teacher.
    self.include_loco_obs = bool(
      self.body_ee and getattr(cfg, "include_loco_obs", True)
    )
    self.loco_history_length = max(
      1, int(getattr(cfg, "loco_history_length", 6))
    )
    try:
      self.loco_one_step_dim = int(
        flat_him_actor_obs(self.vec.get_observations()).shape[-1]
      )
    except Exception:  # noqa: BLE001
      self.loco_one_step_dim = 0
    if not self.include_loco_obs:
      self.loco_one_step_dim = 0
      self.loco_history_length = 1
    # Flat dim fed to body_net / stored in replay (= teacher act_inference width).
    self.loco_obs_dim = int(self.loco_one_step_dim * self.loco_history_length)

    if self.body_ee:
      self.reach_obs_dim = body_ee_reach_obs_dim(
        cfg.sdf_query_count, action_dim=self.actor_out_dim
      )
      self.obs_dim = body_ee_obs_dim(
        cfg.sdf_query_count,
        action_dim=self.actor_out_dim,
        loco_obs_dim=self.loco_obs_dim,
      )
      self.actor_action_scale = float(cfg.ee_delta_scale_m)
    elif self.hierarchical:
      self.reach_obs_dim = hierarchical_obs_dim(cfg.sdf_query_count)
      self.obs_dim = self.reach_obs_dim
      self.actor_action_scale = float(cfg.subgoal_offset_scale_m)
    else:
      self.reach_obs_dim = 3 + 3 + 3 + cfg.sdf_query_count + 6
      self.obs_dim = self.reach_obs_dim
      self.actor_action_scale = float(cfg.action_scale_m)
    self.feat_dim = self.state_dim + self.goal_dim + self.geom_dim

    self.last_a = torch.zeros(
      self.env.num_envs, self.actor_out_dim, device=self.device
    )
    self._last_loco_obs: torch.Tensor | None = None
    self._loco_hist = (
      torch.zeros(
        self.env.num_envs, self.loco_obs_dim, device=self.device
      )
      if self.loco_obs_dim > 0
      else None
    )
    # Per-env warm-fill (match HomieInferencePolicy / history_adapter reset).
    self._loco_need_fill = (
      torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
      if self.loco_obs_dim > 0
      else None
    )
    self._env_ep_id = torch.zeros(
      self.env.num_envs, device=self.device, dtype=torch.long
    )
    self._ep_len = torch.zeros(self.env.num_envs, device=self.device)
    self._last_mean_ep_len = 0.0
    self.hier = HierarchicalSubgoalState(self.env.num_envs, self.device)
    self.palm_state = PalmDeltaSubgoalState(self.env.num_envs, self.device)
    if self.body_ee:
      self.palm_state.ensure_all(self.env, arm_left=self.arm_left)
    else:
      self.hier.ensure_all(self.env, arm_left=self.arm_left)
    # Sync BODY arm-curriculum flag with initial lock state.
    self.set_arm_unlocked(self.arm_unlocked)

  def set_arm_unlocked(self, unlocked: bool) -> None:
    self.arm_unlocked = bool(unlocked)
    # BODY: random-arm curriculum owns idle arms. ARM+: IK owns arms.
    use_curr = (
      (not self.arm_unlocked)
      and bool(getattr(self.cfg, "body_arm_curriculum", True))
      and (not self.play)
    )
    self.env._homie_body_arm_curriculum = use_curr

  def set_presence_prob(self, prob: float) -> None:
    """Live-update container presence (progressive curriculum)."""
    p = float(max(0.0, min(1.0, prob)))
    self._presence_prob = p
    try:
      cont = self.env.command_manager.get_term("container")
      cont.cfg.presence_prob = p
      if hasattr(cont, "presence_prob"):
        # Some terms mirror cfg onto an attribute used at resample.
        cont.presence_prob = p
    except Exception:  # noqa: BLE001
      pass

  def max_episode_length_steps(self) -> float:
    """Approx policy steps per episode (for body-phase ep_len gate)."""
    try:
      cfg = self.env.cfg
      ep_s = float(getattr(cfg, "episode_length_s", 0.0) or 0.0)
      dt = float(self.env.step_dt)
      if ep_s > 0.0 and dt > 0.0:
        return max(ep_s / dt, 1.0)
    except Exception:  # noqa: BLE001
      pass
    return 500.0

  def _force_reach_flags(self) -> None:
    """Play/diagnose helper: force waist+reach flags (not used in train collect).

    Train keeps phase-2 ``is_waist`` / ``is_target`` from grasp resampling.
    """
    grasp = self.env.command_manager.get_term("grasp")
    grasp.is_target[:] = 1.0
    grasp.is_waist[:] = 1.0
    grasp.waist_on = True

  def _sync_true_goal_from_grasp(self) -> None:
    """Refresh cached true goal from env grasp (phase-2 resampled targets)."""
    grasp = self.env.command_manager.get_term("grasp")
    if self.body_ee:
      self.palm_state.p_goal_w = grasp.target_pos_w.detach().clone()
    elif self.hierarchical:
      self.hier.p_goal_w = grasp.target_pos_w.detach().clone()

  def _expose_true_goal_for_teacher(self) -> None:
    """Restore true ``p_goal`` on waist-active envs after ARM ``p_sub`` inject.

    Only touch ``is_waist>0`` rows. Injecting into idle envs rewrites
    ``target_position`` while ``is_waist=0`` — phase-2/oracle never do that
    (idle grasp trail is all zeros) and it poisons BODY BC labels.
    """
    try:
      grasp = self.env.command_manager.get_term("grasp")
      active = (grasp.is_waist.squeeze(-1) > 0.5).nonzero(as_tuple=False).flatten()
    except Exception:  # noqa: BLE001
      active = torch.arange(self.env.num_envs, device=self.device)
    if active.numel() == 0:
      return
    if self.body_ee:
      inject_subgoal_into_grasp(
        self.env, self.palm_state.p_goal_w, env_ids=active
      )
    elif self.hierarchical:
      inject_subgoal_into_grasp(self.env, self.hier.p_goal_w, env_ids=active)

  def _sdf_clr(self) -> tuple[torch.Tensor, torch.Tensor]:
    try:
      sdf = sdf_query_field(
        self.env,
        query_count=self.cfg.sdf_query_count,
        d_max=self.cfg.d_max,
        include_valid=False,
      )
    except Exception:  # noqa: BLE001
      sdf = torch.zeros(
        self.env.num_envs, self.cfg.sdf_query_count, device=self.device
      )
    try:
      clr = arm_clearance_field(self.env, d_max=self.cfg.d_max)
    except Exception:  # noqa: BLE001
      clr = torch.ones(self.env.num_envs, 6, device=self.device) * self.cfg.d_max
    return sdf, clr

  def _current_loco_step(self) -> torch.Tensor | None:
    """One-step HIM actor obs (env frame), not history."""
    if self.loco_one_step_dim <= 0:
      return None
    loco = flat_him_actor_obs(self.vec.get_observations())
    if loco.shape[-1] != self.loco_one_step_dim:
      raise RuntimeError(
        f"loco one-step dim changed: got {loco.shape[-1]} "
        f"expected {self.loco_one_step_dim}"
      )
    return loco

  def _advance_loco_hist(self, step: torch.Tensor) -> torch.Tensor:
    """Append one-step loco; envs in ``_loco_need_fill`` warm-start like HIM."""
    assert self._loco_hist is not None and self._loco_need_fill is not None
    # Detach so env InferenceMode tensors do not poison the rolling buffer.
    with torch.inference_mode(False):
      step = step.detach()
      one = self.loco_one_step_dim
      h = self.loco_history_length
      if h <= 1:
        self._loco_hist[:] = step
        self._loco_need_fill.zero_()
        return self._loco_hist
      new_hist = torch.cat([self._loco_hist[:, one:], step], dim=-1)
      if bool(self._loco_need_fill.any()):
        ids = self._loco_need_fill.nonzero(as_tuple=False).flatten()
        new_hist[ids] = step[ids].repeat(1, h)
        self._loco_need_fill[ids] = False
      self._loco_hist[:] = new_hist
      return self._loco_hist

  def _build_actor_obs(self, *, loco_hist: torch.Tensor | None = None) -> torch.Tensor:
    sdf, clr = self._sdf_clr()
    if self.body_ee:
      return build_body_ee_obs(
        self.env,
        self.palm_state,
        arm_left=self.arm_left,
        sdf=sdf,
        clearance=clr,
        last_a=self.last_a,
        loco_obs=loco_hist if loco_hist is not None else self._loco_hist,
      )
    if self.hierarchical:
      return build_hierarchical_obs(
        self.env,
        self.hier,
        arm_left=self.arm_left,
        sdf=sdf,
        clearance=clr,
      )
    palm = palm_pos_base(self.env, arm_left=self.arm_left)
    goal, _ = goal_geom_from_env(self.env)
    return torch.cat((palm, goal, self.last_a[..., :3], sdf, clr), dim=-1)

  def _actor_body_ee(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(a_body, a_ee_delta_m)``. EE may use pre-inject reach; body is
    refreshed post-inject on stacked loco hist in ``collect`` (do not advance
    hist here — pre-inject would desync teacher)."""
    n = self.env.num_envs
    if self.ee_mode == "actor" and self.actor is not None:
      obs = self._build_actor_obs()
      with torch.no_grad():
        out = self.actor(obs)
      if isinstance(out, tuple):
        return out[0], out[1]
      return torch.zeros(n, self.body_dim, device=self.device), out

    # Attractor: EE toward true goal; body from frozen teacher after inject.
    a_ee = attractor_palm_delta_b(
      self.env,
      self.palm_state,
      arm_left=self.arm_left,
      scale_m=min(self.cfg.ee_delta_scale_m, 0.02),
    )
    a_body = torch.zeros(n, self.body_dim, device=self.device)
    return a_body, a_ee

  def _high_level_action_legacy(self) -> torch.Tensor:
    """3-D hierarchical / residual path."""
    if self.ee_mode == "actor" and self.actor is not None:
      obs = self._build_actor_obs()
      with torch.no_grad():
        out = self.actor(obs)
      return out if not isinstance(out, tuple) else out[1]
    if self.hierarchical:
      return attractor_offset_w(
        self.env,
        self.hier,
        arm_left=self.arm_left,
        scale_m=min(self.cfg.subgoal_offset_scale_m, 0.25),
        clip_m=self.cfg.subgoal_offset_scale_m,
      )
    delta = attractor_delta(
      self.env,
      arm_left=self.arm_left,
      scale=min(self.cfg.action_scale_m, 0.015),
      clip=self.cfg.action_scale_m,
    )
    if str(self.cfg.curriculum).upper() != "A":
      try:
        from homierl_mjlab.mdp.palm import (
          LEFT_EE_LINK,
          RIGHT_EE_LINK,
          link_point_pos_w,
          palm_offset_tensor,
        )
        from homierl_mjlab.mdp.sdf_observations import container_ik_avoidance_bias

        robot = self.env.scene["robot"]
        ee_name = LEFT_EE_LINK if self.arm_left else RIGHT_EE_LINK
        ids, _ = robot.find_bodies(ee_name, preserve_order=True)
        env_ids = torch.arange(self.env.num_envs, device=self.device)
        off = palm_offset_tensor(
          self.device, robot.data.joint_pos.dtype, left=self.arm_left
        )
        ee_w = link_point_pos_w(robot, int(ids[0]), off, env_ids)
        grasp = self.env.command_manager.get_term("grasp")
        bias = container_ik_avoidance_bias(
          self.env,
          env_ids,
          ee_w,
          grasp.target_pos_w,
          d_safe=self.cfg.d_safe,
          lift_margin=float(self.cfg.avoid_lift_margin),
          xy_slow=float(self.cfg.avoid_xy_slow),
          repulsion_gain=float(self.cfg.avoid_repulsion_gain),
          d_max=self.cfg.d_max,
        )
        delta = delta + bias
      except Exception:  # noqa: BLE001
        pass
    return delta

  def _true_goal_base(self) -> torch.Tensor:
    env_ids = torch.arange(self.env.num_envs, device=self.device)
    if self.body_ee:
      return world_to_base(
        self.env.scene["robot"], self.palm_state.p_goal_w, env_ids
      )
    if self.hierarchical:
      return world_to_base(self.env.scene["robot"], self.hier.p_goal_w, env_ids)
    goal, _ = goal_geom_from_env(self.env)
    return goal

  def _applied_joint_targets(self) -> torch.Tensor:
    robot = self.env.scene["robot"]
    u = robot.data.default_joint_pos.clone()
    jp = self.env.action_manager.get_term("joint_pos")
    tids = jp.target_ids
    u[:, tids] = jp._processed_actions - robot.data.encoder_bias[:, tids]
    ee = self.env.action_manager.get_term("ee_residual")
    if self.arm_left:
      u[:, ee._left_ids] = ee._left_cmd
    else:
      u[:, ee._right_ids] = ee._right_cmd
    return u

  def collect(self, replay: EpisodeReplay, num_steps: int) -> dict[str, float]:
    # Do not force is_waist/is_target — keep phase-2 grasp resampling.
    if self.body_ee:
      self.palm_state.ensure_all(self.env, arm_left=self.arm_left)
      self._sync_true_goal_from_grasp()
    else:
      self.hier.ensure_all(self.env, arm_left=self.arm_left)
    obs_td = self.vec.get_observations()
    n = self.env.num_envs
    coll_env_sum = 0.0
    present_sum = 0.0
    rew_sum = 0.0
    ppo_step_rew_sum = 0.0
    reach_sum = 0.0
    clear_reach_sum = 0.0
    dist_sum = 0.0
    teacher_mse_sum = 0.0
    body_norm_sum = 0.0
    ee_norm_sum = 0.0
    need_waist_sum = 0.0
    extend_dist_sum = 0.0
    is_waist_sum = 0.0
    teacher_waist_pitch_sum = 0.0
    teacher_waist_pitch_upright_sum = 0.0
    actor_waist_pitch_upright_sum = 0.0
    actor_waist_pitch_upright_abs_sum = 0.0
    upright_count = 0.0
    actor_upright_count = 0.0
    term_sums: dict[str, float] = {}
    ep_logs: list[dict] = []
    finished_ep_lens: list[float] = []

    for _step_i in range(int(num_steps)):
      state = pack_robot_state(self.env, arm_left=self.arm_left)
      _, geom = goal_geom_from_env(self.env)

      teacher_body = torch.zeros(n, self.body_dim, device=self.device)
      packed_a = torch.zeros(n, self.actor_out_dim, device=self.device)

      if self.body_ee:
        from homierl_mjlab.rl.stage3_bptt.hierarchical import palm_pos_world

        # BODY: grasp stays phase-2 resampled (need_waist / extend_dist).
        # ARM: IK chases p_sub, then restore true p_goal for teacher/BC.
        if not self.arm_unlocked:
          self._sync_true_goal_from_grasp()
          a_ee = torch.zeros(n, 3, device=self.device)
          p_sub = palm_pos_world(self.env, arm_left=self.arm_left)
          self.palm_state.p_sub_w = p_sub.clone()
          self.palm_state.last_delta_b.zero_()
          # Do NOT inject/expose here. GraspCommandTerm already owns targets;
          # inject rewrites body XYZ on is_waist=0 → OOD BC (same bug as play).
          # Temporary idle mix for loco BC only — always restore after query.
          idle_frac = float(getattr(self.cfg, "body_bc_idle_frac", 0.0))
          idle_ids = torch.zeros(0, device=self.device, dtype=torch.long)
          idle_snap: dict = {}
          if idle_frac > 0.0:
            from homierl_mjlab.rl.stage3_bptt.hierarchical import (
              clear_grasp_idle_for_loco,
              restore_grasp_rows,
              snapshot_grasp_rows,
            )

            idle_ids = (
              torch.rand(n, device=self.device) < idle_frac
            ).nonzero(as_tuple=False).flatten()
            if idle_ids.numel() > 0:
              idle_snap = snapshot_grasp_rows(self.env, idle_ids)
              clear_grasp_idle_for_loco(self.env, idle_ids)
        else:
          idle_ids = torch.zeros(0, device=self.device, dtype=torch.long)
          idle_snap = {}
          _, a_ee = self._actor_body_ee()
          p_sub = self.palm_state.apply_palm_delta_base(
            self.env,
            a_ee,
            arm_left=self.arm_left,
            rate_m=self.cfg.subgoal_rate_limit_m,
          )
          # Restore true goal on waist envs before loco teacher / body_net.
          self._expose_true_goal_for_teacher()

        goal = self._true_goal_base()
        # Teacher + student share the same loco frame (phase-2 grasp distro).
        # Capture upright mask WHILE idle clear is active (before restore).
        upright_at_query: torch.Tensor | None = None
        try:
          obs_td = self.vec.get_observations()
          loco_step = flat_him_actor_obs(obs_td)
          if self._loco_hist is not None:
            loco_hist = self._advance_loco_hist(loco_step)
            self._last_loco_obs = loco_hist.detach()
          with torch.inference_mode():
            full_teacher = self.policy(obs_td)
          try:
            g = self.env.command_manager.get_term("grasp")
            upright_at_query = g.is_waist.squeeze(-1) < 0.5
          except Exception:  # noqa: BLE001
            upright_at_query = None
        finally:
          # Undo temporary idle clear so waist curriculum survives to next step.
          if idle_ids.numel() > 0 and idle_snap:
            from homierl_mjlab.rl.stage3_bptt.hierarchical import (
              restore_grasp_rows,
            )

            restore_grasp_rows(self.env, idle_ids, idle_snap)
        # Same space as phase-1/2: raw HIM mean, ±clip_actions (default 100).
        full_teacher = normalize_teacher_actions(
          full_teacher,
          mode=str(getattr(self.cfg, "teacher_action_norm", "none")),
          clip=float(getattr(self.cfg, "teacher_action_clip", 100.0)),
        )
        # Raw teacher for sim exec (may banana under raised arms — keeps balance).
        teacher_exec = full_teacher[..., : self.body_dim].detach()
        # BC labels: optionally zero waist when not bending so student stands
        # upright; exec still uses teacher_exec.
        teacher_body = teacher_exec
        if bool(getattr(self.cfg, "body_bc_zero_waist_when_upright", False)):
          try:
            # Must use pre-restore mask: after restore, idle rows look waist-on
            # again and would skip zeroing despite idle loco/teacher query.
            if upright_at_query is None:
              g = self.env.command_manager.get_term("grasp")
              upright_at_query = g.is_waist.squeeze(-1) < 0.5
            upright = upright_at_query
            if bool(upright.any()) and teacher_exec.shape[-1] >= 14:
              teacher_body = teacher_exec.clone()
              teacher_body[upright, 12:14] = 0.0
          except Exception:  # noqa: BLE001
            pass
        if (
          self.ee_mode == "actor"
          and self.actor is not None
          and getattr(self.actor, "body_net", None) is not None
          and self._last_loco_obs is not None
        ):
          with torch.no_grad():
            a_body = self.actor._clip_body(
              self.actor.body_net(self._last_loco_obs)
            )
        else:
          a_body = teacher_exec.clone()
        waist_from_teacher = bool(
          getattr(self.cfg, "body_waist_use_teacher", False)
        )
        # Legs-only student: waist always phase-2 teacher (exec + logged a_body).
        a_body = apply_teacher_waist(
          a_body, teacher_exec, enabled=waist_from_teacher
        )
        if not self.arm_unlocked:
          a_ee = torch.zeros(n, 3, device=self.device)
        packed_a = torch.cat((a_body, a_ee), dim=-1)
        # Sim exec: never apply raw a_body. Normalized teacher (+ trust-region)
        # keeps feet on the ground; packed_a still stores actor for BC / critic.
        # BODY phase (arm locked): mix=body_exec_mix (default 0 → pure teacher).
        # ARM/BOX: mix=1 but still clipped to ±body_trust_region around teacher.
        pure_teacher = (not self.arm_unlocked) and bool(
          getattr(self.cfg, "body_exec_teacher", True)
        )
        mix = (
          float(getattr(self.cfg, "body_exec_mix", 0.0))
          if pure_teacher
          else 1.0
        )
        _wt = getattr(self.cfg, "body_waist_trust_region", None)
        exec_body = safe_exec_body(
          a_body,
          teacher_exec,
          mix=mix,
          trust=float(getattr(self.cfg, "body_trust_region", 0.20)),
          max_norm=float(getattr(self.cfg, "body_max_norm", 0.0)),
          waist_trust=(
            None
            if _wt is None or float(_wt) < 0.0
            else float(_wt)
          ),
          waist_use_teacher=waist_from_teacher,
        )
        act = full_teacher.clone()
        act[:, : self.body_dim] = exec_body
        # Env policy action is 14-D (IK residual off). Only pad if the env
        # still exposes a 3-D EE action slot (legacy use_policy_delta=True).
        env_act = int(self.env.action_manager.total_action_dim)
        if env_act >= 17 and act.shape[-1] >= 17:
          act[:, 14:17] = 0.0
        elif env_act >= 17 and act.shape[-1] == 14:
          act = torch.cat(
            (act, torch.zeros(n, 3, device=self.device)), dim=-1
          )
        elif act.shape[-1] > env_act:
          act = act[:, :env_act]
        smooth_a = packed_a
        try:
          grasp = self.env.command_manager.get_term("grasp")
          # True-goal view (before ARM p_sub inject).
          need_waist_sum += float(grasp.need_waist.float().mean().item())
          extend_dist_sum += float(grasp.extend_dist.float().mean().item())
          is_waist_sum += float(grasp.is_waist.float().mean().item())
          if teacher_body.shape[-1] > 13:
            wp = teacher_body[:, 13]
            teacher_waist_pitch_sum += float(wp.mean().item())
            upright = grasp.is_waist.squeeze(-1) < 0.5
            if bool(upright.any()):
              teacher_waist_pitch_upright_sum += float(wp[upright].mean().item())
              upright_count += 1.0
              if a_body.shape[-1] > 13:
                aw = a_body[upright, 13]
                actor_waist_pitch_upright_sum += float(aw.mean().item())
                actor_waist_pitch_upright_abs_sum += float(aw.abs().mean().item())
                actor_upright_count += 1.0
        except Exception:  # noqa: BLE001
          pass
        # ARM: after teacher/BC, inject p_sub so DLS IK chases the subgoal.
        if self.arm_unlocked:
          inject_subgoal_into_grasp(self.env, p_sub)
      else:
        high_a = self._high_level_action_legacy()
        if self.hierarchical:
          p_sub = self.hier.apply_offset(
            high_a,
            scale_m=self.cfg.subgoal_offset_scale_m,
            rate_m=self.cfg.subgoal_rate_limit_m,
          )
          inject_subgoal_into_grasp(self.env, p_sub)
          obs_td = self.vec.get_observations()
          ee_delta = torch.zeros(n, 3, device=self.device)
        else:
          ee_delta = high_a
        with torch.inference_mode():
          full_a = self.policy(obs_td)
        full_a = normalize_teacher_actions(
          full_a,
          mode=str(getattr(self.cfg, "teacher_action_norm", "none")),
          clip=float(getattr(self.cfg, "teacher_action_clip", 100.0)),
        )
        teacher_body = full_a[..., : self.body_dim].detach()
        ee_raw = meters_to_ee_raw(ee_delta, self.ee_scale)
        act = full_a.clone()
        env_act = int(self.env.action_manager.total_action_dim)
        if env_act >= 17 and act.shape[-1] >= 17:
          act[:, 14:17] = ee_raw
        elif env_act >= 17 and act.shape[-1] == 14:
          act = torch.cat((act, ee_raw), dim=-1)
        elif act.shape[-1] > env_act:
          act = act[:, :env_act]
        packed_a = high_a
        smooth_a = high_a
        goal = self._true_goal_base()

      obs_td, ppo_rew, dones, extras = self.vec.step(act)
      control = self._applied_joint_targets()
      next_state = pack_robot_state(self.env, arm_left=self.arm_left)

      palm = palm_pos_base(self.env, arm_left=self.arm_left)
      try:
        clr6 = arm_clearance_field(self.env, d_max=self.cfg.d_max)
      except Exception:  # noqa: BLE001
        clr6 = torch.ones(n, 6, device=self.device) * self.cfg.d_max
      clr = _active_arm_clearance(clr6, arm_left=self.arm_left)
      try:
        present = self.env.command_manager.get_term("container").present
      except Exception:  # noqa: BLE001
        present = torch.zeros(n, device=self.device)
      stab = None
      if float(self.cfg.w_stability) != 0.0:
        from homierl_mjlab.rl.stage3_bptt.env_bridge import root_quat_wxyz_from_state

        quat = root_quat_wxyz_from_state(state)
        tilt = tilt_angle_from_root_quat(quat)
        stab = soft_stability_reward(
          tilt,
          limit_rad=self.cfg.stability_limit_rad,
          soft_rad=self.cfg.stability_soft_rad,
        )
      # Smooth uses EE slice when body_ee so loco BC noise does not dominate.
      smooth_now = smooth_a[..., -3:] if self.body_ee else smooth_a
      smooth_prev = self.last_a[..., -3:] if self.body_ee else self.last_a
      # Body phase: drop Stage3 reach terms (arm locked); keep stability/safe.
      reach_on = bool(self.arm_unlocked) or not self.body_ee
      r_s3, terms = stage3_reward(
        palm_pos=palm,
        goal_pos=goal,
        clearance=clr,
        action=smooth_now,
        last_action=smooth_prev,
        sigma_p=self.cfg.sigma_p,
        sigma_far=self.cfg.sigma_far,
        d_safe=self.cfg.d_safe,
        d_max=self.cfg.d_max,
        reach_threshold=self.cfg.reach_threshold,
        w_target=self.cfg.w_target if reach_on else 0.0,
        w_approach=self.cfg.w_approach if reach_on else 0.0,
        w_safe=self.cfg.w_safe,
        w_margin=self.cfg.w_margin,
        w_smooth=self.cfg.w_smooth if reach_on else 0.0,
        w_soft_success=self.cfg.w_soft_success if reach_on else 0.0,
        w_stability=self.cfg.w_stability,
        stability=stab,
        present=present,
        return_terms=True,
      )
      # Phase-1/2 loco stack from env (tracking / orientation / height / …).
      ppo = ppo_rew.reshape(n).to(dtype=r_s3.dtype, device=r_s3.device)
      w_loco = float(getattr(self.cfg, "w_loco", 1.0))
      r = r_s3 + w_loco * ppo
      terms["r"] = r
      terms["ppo_loco"] = ppo
      terms["w_loco"] = w_loco * ppo
      for k, v in mean_terms(terms, prefix="real/").items():
        term_sums[k] = term_sums.get(k, 0.0) + v
      dist = torch.linalg.norm(palm - goal, dim=-1)
      reach_ok = (dist < float(self.cfg.reach_threshold)).float()
      clear_ok = reach_ok * ((clr.min(dim=-1).values >= 0.0) | (present < 0.5)).float()
      reach_sum += float(reach_ok.mean().item())
      clear_reach_sum += float(clear_ok.mean().item())
      dist_sum += float(dist.mean().item())
      if self.body_ee:
        body_slice = packed_a[..., : self.body_dim]
        ee_slice = packed_a[..., self.body_dim :]
        teacher_mse_sum += float(
          torch.mean((body_slice - teacher_body) ** 2).item()
        )
        body_norm_sum += float(body_slice.norm(dim=-1).mean().item())
        ee_norm_sum += float(ee_slice.norm(dim=-1).mean().item())

      dones_f = dones.float()
      truncated = torch.zeros_like(dones_f)
      if isinstance(extras, dict) and "time_outs" in extras:
        truncated = extras["time_outs"].float()
      terminated = (dones_f - truncated).clamp(min=0.0)
      if isinstance(extras, dict):
        log = extras.get("log") or extras.get("episode")
        if log:
          ep_logs.append(log)
      env_ids = torch.arange(n, device=self.device)
      replay.add_batch(
        state=state,
        control=control,
        next_state=next_state,
        reward=r,
        terminated=terminated,
        truncated=truncated,
        goal=goal,
        geom=geom,
        present=present,
        env_id=env_ids,
        episode_id=self._env_ep_id,
        actor_action=packed_a.detach(),
        teacher_body=teacher_body.detach(),
        loco_obs=(
          None
          if self._last_loco_obs is None
          else self._last_loco_obs.detach()
        ),
      )
      self.last_a = packed_a.detach()
      if self.body_ee:
        self.palm_state.last_body = packed_a[..., : self.body_dim].detach()
      self._ep_len += 1.0
      done_mask = dones.bool()
      if bool(done_mask.any()):
        done_ids = done_mask.nonzero(as_tuple=False).flatten()
        finished_ep_lens.extend(self._ep_len[done_mask].detach().cpu().tolist())
        self._ep_len[done_mask] = 0.0
        self._env_ep_id[done_mask] += 1
        self.last_a[done_mask] = 0.0
        if self.body_ee:
          self.palm_state.reset_envs(self.env, done_ids, arm_left=self.arm_left)
        else:
          self.hier.reset_envs(self.env, done_ids, arm_left=self.arm_left)
        # Mark done envs for warm-fill on the *next* post-inject frame so
        # student hist matches teacher HomieInferencePolicy refill.
        if self._loco_need_fill is not None:
          self._loco_need_fill[done_ids] = True
        if hasattr(self.policy, "reset"):
          self.policy.reset(done_ids)
      rew_sum += float(r.mean().item())
      ppo_step_rew_sum += float(ppo_rew.mean().item())
      hit = (clr.min(dim=-1).values < 0.0) & (present > 0.5)
      coll_env_sum += float(hit.float().mean().item())
      present_sum += float((present > 0.5).float().mean().item())

    denom = max(num_steps, 1)
    out = {
      "collect_steps": float(num_steps),
      "collect_rew_mean": rew_sum / denom,
      "ppo_step_rew_mean": ppo_step_rew_sum / denom,
      "collect_neg_clearance_frac": coll_env_sum / denom,
      "collect_present_frac": present_sum / denom,
      "reach_success_frac": reach_sum / denom,
      "clear_reach_success_frac": clear_reach_sum / denom,
      "mean_goal_distance": dist_sum / denom,
      "replay_size": float(replay.size),
      "ppo_ep_log_count": float(len(ep_logs)),
      "control_mode_body_ee": 1.0 if self.body_ee else 0.0,
      "control_mode_hierarchical": 1.0 if self.hierarchical else 0.0,
      "arm_unlocked": 1.0 if self.arm_unlocked else 0.0,
      "presence_prob": float(self._presence_prob),
      "w_loco": float(getattr(self.cfg, "w_loco", 1.0)),
      "body_exec_teacher": (
        1.0
        if (
          self.body_ee
          and (not self.arm_unlocked)
          and bool(getattr(self.cfg, "body_exec_teacher", True))
        )
        else 0.0
      ),
      "body_exec_mix": float(
        getattr(self.cfg, "body_exec_mix", 0.0)
        if (
          self.body_ee
          and (not self.arm_unlocked)
          and bool(getattr(self.cfg, "body_exec_teacher", True))
        )
        else (1.0 if self.body_ee else 0.0)
      ),
      "body_trust_region": float(
        getattr(self.cfg, "body_trust_region", 0.20) if self.body_ee else 0.0
      ),
    }
    if self.body_ee:
      out["teacher_mse_collect"] = teacher_mse_sum / denom
      out["actor_body_norm"] = body_norm_sum / denom
      out["actor_ee_norm"] = ee_norm_sum / denom
      out["grasp_need_waist_frac"] = need_waist_sum / denom
      out["grasp_extend_dist_mean"] = extend_dist_sum / denom
      out["grasp_is_waist_frac"] = is_waist_sum / denom
      out["teacher_waist_pitch_mean"] = teacher_waist_pitch_sum / denom
      out["teacher_waist_pitch_upright_mean"] = (
        teacher_waist_pitch_upright_sum / upright_count
        if upright_count > 0
        else float("nan")
      )
      out["actor_waist_pitch_upright_mean"] = (
        actor_waist_pitch_upright_sum / actor_upright_count
        if actor_upright_count > 0
        else float("nan")
      )
      out["actor_waist_pitch_upright_abs"] = (
        actor_waist_pitch_upright_abs_sum / actor_upright_count
        if actor_upright_count > 0
        else float("nan")
      )
      out["body_arm_curriculum"] = (
        1.0 if bool(getattr(self.env, "_homie_body_arm_curriculum", False)) else 0.0
      )
    for k, v in term_sums.items():
      out[k] = v / denom
    if finished_ep_lens:
      self._last_mean_ep_len = float(sum(finished_ep_lens) / len(finished_ep_lens))
      out["mean_episode_length"] = self._last_mean_ep_len
      out["episode_length_count"] = float(len(finished_ep_lens))
    else:
      out["mean_episode_length"] = float(self._last_mean_ep_len)
      out["episode_length_count"] = 0.0
    out.update(_aggregate_ep_logs(ep_logs))
    return out

  def make_fns(self):
    """Callables for Stage3BpttTrainer imagination.

    Returns ``(control_fn, obs_fn, feat_fn, geom_fn, palm_step_fn)``.
    """
    arm_left = self.arm_left
    n_j = self.n_joints
    ee = self.env.action_manager.get_term("ee_residual")
    arm_ids = ee._left_ids if arm_left else ee._right_ids
    jp = self.env.action_manager.get_term("joint_pos")
    loco_ids = jp.target_ids
    body_ee = self.body_ee
    hierarchical = self.hierarchical
    rate_m = float(self.cfg.subgoal_rate_limit_m)
    max_dq = float(self.cfg.max_joint_delta)
    body_dim = self.body_dim
    body_scale = float(getattr(self.cfg, "body_action_scale", 0.25))
    cart_to_joint = 2.0
    default_q = self.env.scene["robot"].data.default_joint_pos[0].detach().clone()

    def palm_step_fn(state, action, goal, geom):
      """Differentiable palm move: palm+delta (body_ee) / hier / residual."""
      del goal, geom
      palm = state[..., -3:]
      if body_ee:
        delta = action[..., -3:] if action.shape[-1] > 3 else action
        step = torch.clamp(delta, -rate_m, rate_m)
        return palm + step
      if hierarchical:
        target = action[..., -3:] if action.shape[-1] > 3 else action
        err = target - palm
        n = torch.linalg.norm(err, dim=-1, keepdim=True).clamp_min(1e-9)
        step = err * (rate_m / n).clamp(max=1.0)
        return palm + step
      step = torch.clamp(
        action[..., -3:] if action.shape[-1] > 3 else action,
        -rate_m,
        rate_m,
      )
      return palm + step

    def control_fn(state, action, goal, geom):
      del goal, geom
      q = state[..., :n_j]
      palm = state[..., -3:]
      u = q.clone()
      if body_ee:
        a_body = action[..., :body_dim]
        a_ee = action[..., body_dim : body_dim + 3]
        # Homie decode on loco joints: q = q_default + scale * a_body.
        u = u.clone()
        def_q = default_q.to(device=u.device, dtype=u.dtype).unsqueeze(0).expand_as(u)
        u[:, loco_ids] = def_q[:, loco_ids] + body_scale * a_body
        err = a_ee
        k = min(3, int(arm_ids.numel()))
        if k > 0:
          dq = torch.clamp(err[:, :k] * cart_to_joint, -max_dq, max_dq)
          idx = arm_ids[:k]
          u[:, idx] = u[:, idx] + dq
        return u
      delta_p = action[..., -3:] if action.shape[-1] > 3 else action
      if hierarchical:
        err = delta_p - palm
      else:
        err = delta_p
      k = min(3, int(arm_ids.numel()))
      if k > 0:
        dq = torch.clamp(err[:, :k] * cart_to_joint, -max_dq, max_dq)
        u = u.clone()
        idx = arm_ids[:k]
        u[:, idx] = u[:, idx] + dq
      return u

    d_max = float(self.cfg.d_max)
    sdf_k = int(self.cfg.sdf_query_count)
    actor_out = self.actor_out_dim
    loco_dim = int(self.loco_obs_dim)
    loco_one = int(self.loco_one_step_dim)
    from homierl_mjlab.rl.stage3_bptt.env_bridge import splice_loco_proprio_from_state

    def obs_fn(state, goal, geom, last_a, loco_obs=None):
      """Build Stage3 actor obs.

      Imag: ``loco_obs`` is the frozen 6-frame stack from replay; only the
      **latest** frame's proprio is spliced from predicted ``state``.
      """
      palm = state[..., -3:]
      b = state.shape[0]
      if geom is not None and geom.shape[-1] >= 10:
        present = _present_from_geom(geom).reshape(b, 1)
        sdf = sdf_query_from_geom(geom, query_count=sdf_k, d_max=d_max) * present
        clr3 = palm_probe_clearance(palm, geom, d_max=d_max)
        clr3 = torch.where(present > 0.5, clr3, torch.ones_like(clr3) * d_max)
        pad = torch.ones(b, 3, device=state.device, dtype=state.dtype) * d_max
        clr = (
          torch.cat((clr3, pad), dim=-1)
          if arm_left
          else torch.cat((pad, clr3), dim=-1)
        )
      else:
        sdf = torch.zeros(b, sdf_k, device=state.device)
        clr = torch.ones(b, 6, device=state.device) * d_max
      if last_a.shape[-1] != actor_out:
        pad_a = torch.zeros(b, actor_out, device=state.device, dtype=state.dtype)
        n_copy = min(actor_out, last_a.shape[-1])
        pad_a[..., :n_copy] = last_a[..., :n_copy]
        last_a = pad_a
      if body_ee:
        # palm, goal, goal-palm, prev_sub-palm≈0, last_a, sdf, clr
        zero = torch.zeros_like(palm)
        reach = torch.cat(
          (palm, goal[..., :3], goal[..., :3] - palm, zero, last_a, sdf, clr),
          dim=-1,
        )
        if loco_dim <= 0:
          return reach
        if loco_obs is None:
          loco = torch.zeros(b, loco_dim, device=state.device, dtype=state.dtype)
        else:
          loco = loco_obs
          if loco.dim() == 3:
            loco = loco[:, 0]
          if loco.shape[-1] != loco_dim:
            raise RuntimeError(
              f"obs_fn loco dim {loco.shape[-1]} != {loco_dim}"
            )
          loco = splice_loco_proprio_from_state(
            loco,
            state,
            n_joints=n_j,
            default_q=default_q,
            loco_one_step_dim=loco_one,
          )
        return torch.cat((loco, reach), dim=-1)
      if hierarchical:
        return torch.cat(
          (palm, goal[..., :3], goal[..., :3], palm, last_a[..., :3], sdf, clr),
          dim=-1,
        )
      return torch.cat((palm, goal[..., :3], last_a[..., :3], sdf, clr), dim=-1)

    def feat_fn(state, goal, geom):
      return torch.cat((state, goal, geom), dim=-1)

    def geom_fn(state, goal, geom):
      del goal
      palm = state[..., -3:]
      if geom is not None and geom.shape[-1] >= 10:
        clearance = palm_probe_clearance(palm, geom, d_max=d_max)
      else:
        clearance = torch.ones(state.shape[0], 3, device=state.device) * d_max
      return palm, clearance

    return control_fn, obs_fn, feat_fn, geom_fn, palm_step_fn
