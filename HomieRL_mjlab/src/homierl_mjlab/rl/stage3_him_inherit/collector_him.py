"""Stage-3.2 collector: inherited HIM body + realtime DLS IK → full ``u`` replay.

No SuperMimic student / BC. The remapped Stage-2 HIM *is* the body policy.
Optional small body noise + palm attractor diversify the control distribution
for world-model pretraining (README Stage-3.2).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from homierl_mjlab.mdp.observations import (
  HOMIE_ACTION_OBS_DIM,
  HOMIE_GRASP_DIM,
  HOMIE_PROPRIO_DIM,
)
from homierl_mjlab.rl.him_runner import HomieOnPolicyRunner
from homierl_mjlab.rl.stage3_bptt.collector import flat_him_actor_obs
from homierl_mjlab.rl.stage3_bptt.env_bridge import (
  attractor_delta,
  goal_geom_from_env,
  pack_robot_state,
  palm_pos_base,
)
from homierl_mjlab.rl.stage3_bptt.hierarchical import inject_subgoal_into_grasp
from homierl_mjlab.rl.stage3_bptt.replay import EpisodeReplay
from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor
from homierl_mjlab.rl.stage3_him_inherit.load_him import load_him_from_phase2


def _normal_tensor(t: torch.Tensor, *, sanitize: bool = True) -> torch.Tensor:
  """Clone out of InferenceMode so later inplace / env writes stay valid."""
  with torch.inference_mode(False):
    out = t.detach().clone()
    if sanitize and torch.is_floating_point(out) and not bool(torch.isfinite(out).all()):
      out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _configure_clean_phase3(env_cfg, cfg: Stage3HimInheritCfg) -> None:
  """No crate by default; EE residual off unless ``sdf_to_ee`` (3.3 grasp avoid)."""
  from mjlab.envs.mdp import terminations as term_mdp
  from mjlab.managers.termination_manager import TerminationTermCfg

  cont = env_cfg.commands.get("container")
  if cont is not None:
    cont.presence_prob = float(cfg.presence_prob)
    cont.debug_vis = False
    # 3.3+: our waist/target collect often has is_target=0 (arm reach off),
    # so presence_requires_reach would zero all crates. Allow hard-reach waist/low-z.
    # Relax even when presence starts at 0 so a later crate ramp can spawn.
    if bool(getattr(cfg, "container_presence_relax_reach", True)):
      cont.presence_requires_reach = False
  ee = env_cfg.actions.get("ee_residual") if hasattr(env_cfg, "actions") else None
  if ee is not None:
    if bool(getattr(cfg, "sdf_to_ee", False)):
      # SDF → EE residual; analytic IK avoid assists while policy learns.
      ee.use_policy_delta = True
      ee.avoid_container = True
      ee.ee_delta_scale = tuple(cfg.ee_delta_scale)
      ee.ee_delta_clip = tuple(cfg.ee_delta_clip)
      if hasattr(ee, "ee_error_clip"):
        clip = float(getattr(cfg, "ee_error_clip", 0.08))
        ee.ee_error_clip = (clip, clip, clip)
      if hasattr(ee, "joint_target_blend"):
        ee.joint_target_blend = float(getattr(cfg, "joint_target_blend", 0.28))
      if hasattr(ee, "avoid_d_safe"):
        ee.avoid_d_safe = float(cfg.sdf_d_safe)
      if hasattr(ee, "avoid_lift_margin"):
        ee.avoid_lift_margin = float(getattr(cfg, "avoid_lift_margin", 0.08))
      if hasattr(ee, "avoid_xy_slow"):
        ee.avoid_xy_slow = float(getattr(cfg, "avoid_xy_slow", 0.25))
      if hasattr(ee, "avoid_repulsion_gain"):
        ee.avoid_repulsion_gain = float(getattr(cfg, "avoid_repulsion_gain", 1.0))
      # 3.3 guidance: idle hang + residual outside the lift/avoid clip.
      if hasattr(ee, "idle_arm_hang"):
        ee.idle_arm_hang = True
      if hasattr(ee, "residual_after_clip"):
        ee.residual_after_clip = True
      if hasattr(ee, "ee_error_clip_final"):
        ee.ee_error_clip_final = float(getattr(cfg, "ee_error_clip_final", 0.10))
    else:
      ee.use_policy_delta = False
      ee.avoid_container = False
  # Prefer phase-2-like waist/grasp so HIM stays in-distribution.
  # Waist/target-distance posture: body lean/squat for far/low grasp targets.
  grasp = env_cfg.commands.get("grasp")
  if grasp is not None:
    grasp.enable_arm_reach = False
    grasp.init_bend_ratio = 1.0
    side = str(cfg.arm_side).lower()
    if side.startswith("l"):
      grasp.pos_y = (0.02, 0.35)
    else:
      grasp.pos_y = (-0.35, -0.02)
    if bool(getattr(cfg, "wm_waist_posture_collect", True)):
      # More waist + target-height modes so WM sees posture↔target coupling.
      if hasattr(grasp, "is_waist_prob"):
        grasp.is_waist_prob = 0.6
      if hasattr(grasp, "mode_probs"):
        # (idle-ish, waist, target) — bias waist/target for dyn/posture data.
        grasp.mode_probs = (0.20, 0.40, 0.40)
      if hasattr(grasp, "mode_probs_start"):
        grasp.mode_probs_start = (0.30, 0.40, 0.30)
      # Keep low-z targets so height + lean are in the replay.
      if hasattr(grasp, "pos_z"):
        grasp.pos_z = (-1.0, 0.2)
      if hasattr(grasp, "pos_z_start"):
        grasp.pos_z_start = (-0.35, 0.05)

  # Optional floor cut. Default off: squat targets ~0.25 m, so z<0.35
  # false-kills good episodes (ep~70, fall_frac=1) instead of real collapses.
  # fell_over (70°) still catches hard tips; soft sink remains in-distribution.
  min_z = float(getattr(cfg, "terminate_below_height", 0.0))
  if min_z > 0.0:
    env_cfg.terminations["root_too_low"] = TerminationTermCfg(
      func=term_mdp.root_height_below_minimum,
      params={"minimum_height": min_z},
    )
  # Optional: drop interval pushes during WM pretrain for longer clean rollouts.
  if bool(getattr(cfg, "disable_push_for_wm", True)):
    env_cfg.events.pop("push_robot", None)

  # Twist ranges + gentle vel curriculum.
  # Phase-3 default jumps to (-1.0,1.5)/(±1.0) at 250k steps and wipes standish —
  # that mass-fell the frozen HIM around iter ~500. Replace with mild expands.
  twist = env_cfg.commands.get("twist")
  if twist is not None and hasattr(twist, "ranges"):
    if bool(getattr(cfg, "wm_standish_twist", True)):
      twist.ranges.lin_vel_x = tuple(cfg.wm_twist_lin_x)
      twist.ranges.lin_vel_y = tuple(cfg.wm_twist_lin_y)
      twist.ranges.ang_vel_z = tuple(cfg.wm_twist_ang_z)
  if "command_vel" in getattr(env_cfg, "curriculum", {}):
    if bool(getattr(cfg, "wm_vel_curriculum", True)):
      from mjlab.managers.curriculum_manager import CurriculumTermCfg
      from mjlab.tasks.velocity.mdp import curriculums as vel_curr

      env_cfg.curriculum["command_vel"] = CurriculumTermCfg(
        func=vel_curr.commands_vel,
        params={
          "command_name": "twist",
          "velocity_stages": [
            {
              "step": 0,
              "lin_vel_x": tuple(cfg.wm_twist_lin_x),
              "lin_vel_y": tuple(cfg.wm_twist_lin_y),
              "ang_vel_z": tuple(cfg.wm_twist_ang_z),
            },
            {
              "step": int(cfg.wm_vel_stage1_step),
              "lin_vel_x": tuple(cfg.wm_vel_stage1_lin_x),
              "lin_vel_y": tuple(cfg.wm_vel_stage1_lin_y),
              "ang_vel_z": tuple(cfg.wm_vel_stage1_ang_z),
            },
            {
              "step": int(cfg.wm_vel_stage2_step),
              "lin_vel_x": tuple(cfg.wm_vel_stage2_lin_x),
              "lin_vel_y": tuple(cfg.wm_vel_stage2_lin_y),
              "ang_vel_z": tuple(cfg.wm_vel_stage2_ang_z),
            },
          ],
        },
      )
    else:
      env_cfg.curriculum.pop("command_vel", None)


class HimInheritCollector:
  """Real-sim collector for Stage-3.2 WM pretrain."""

  def __init__(
    self,
    cfg: Stage3HimInheritCfg,
    *,
    stage2_checkpoint: str | None = None,
    num_envs: int | None = None,
    play: bool = False,
    build_extended_actor: bool = True,
  ):
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.arm_left = str(cfg.arm_side).lower().startswith("l")
    self.play = bool(play)
    ckpt = stage2_checkpoint or cfg.stage2_checkpoint
    n_envs = int(num_envs if num_envs is not None else cfg.num_envs)

    env_cfg = load_env_cfg(
      "Mjlab-Homie-Flat-Unitree-G1-Phase3", play=self.play
    )
    env_cfg.scene.num_envs = n_envs
    env_cfg.seed = int(cfg.seed)
    _configure_clean_phase3(env_cfg, cfg)

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=str(self.device))
    self.vec = RslRlVecEnvWrapper(raw_env)
    self.env = self.vec.unwrapped

    # Runner provides Homie history + remapped HIM inference (deploy path).
    rl_cfg = load_rl_cfg("Mjlab-Homie-Flat-Unitree-G1-Phase3")
    train_cfg = asdict(rl_cfg)
    self.runner = HomieOnPolicyRunner(
      self.vec, train_cfg, log_dir=None, device=str(self.device)
    )
    path = Path(ckpt)
    if not path.is_file():
      raise FileNotFoundError(path)
    self.runner.load(str(path), strict=False)
    self.runner.alg.actor_critic.eval()
    for p in self.runner.alg.actor_critic.parameters():
      p.requires_grad_(False)
    self.policy = self.runner.get_inference_policy(device=str(self.device))

    # Optional extended actor (frozen) for later BPTT wiring / export parity.
    self.extended: HIMSdfExtendedActor | None = None
    if build_extended_actor:
      ac, _cov = load_him_from_phase2(
        path,
        one_step_obs=cfg.one_step_obs,
        num_actions=cfg.num_actions,
        actor_history_length=cfg.actor_history_length,
        device=str(self.device),
      )
      self.extended = HIMSdfExtendedActor(
        ac,
        sdf_in_dim=cfg.sdf_query_count,
        sdf_latent_dim=cfg.sdf_latent_dim,
        sdf_encoder_hidden=cfg.sdf_encoder_hidden,
        enable_sdf_extension=cfg.enable_sdf_extension,
        sdf_to_ee=bool(getattr(cfg, "sdf_to_ee", False)),
        ee_dim=int(getattr(cfg, "ee_dim", 3)),
      )
      self.extended.freeze_old_actor(True)
      self.extended.eval()

    robot = self.env.scene["robot"]
    self.n_joints = int(robot.data.joint_pos.shape[-1])
    self.state_dim = int(pack_robot_state(self.env, arm_left=self.arm_left).shape[-1])
    self.control_dim = self.n_joints
    self.goal_dim = 3
    self.geom_dim = 10
    self.body_dim = int(cfg.num_actions)
    self.ee_dim = int(getattr(cfg, "ee_dim", 3))
    self.sdf_to_ee = bool(getattr(cfg, "sdf_to_ee", False))
    self._last_ee = torch.zeros(n_envs, self.ee_dim, device=self.device)
    self.reach_frac = float(getattr(cfg, "reach_frac_start", 0.25))
    self._reach_on = torch.zeros(n_envs, dtype=torch.bool, device=self.device)
    self._resample_reach(torch.arange(n_envs, device=self.device))
    jp = self.env.action_manager.get_term("joint_pos")
    self.loco_target_ids = jp.target_ids.detach().clone()
    self.default_joint_pos = robot.data.default_joint_pos[0].detach().clone()
    self.hist_len = int(cfg.actor_history_length)
    try:
      self.one_step = int(flat_him_actor_obs(self.vec.get_observations()).shape[-1])
    except Exception:  # noqa: BLE001
      self.one_step = int(cfg.one_step_obs)
    self.loco_hist = torch.zeros(
      n_envs, self.hist_len * self.one_step, device=self.device
    )
    self._loco_need_fill = torch.ones(n_envs, dtype=torch.bool, device=self.device)

    self._env_ep_id = torch.zeros(n_envs, device=self.device, dtype=torch.long)
    self._ep_len = torch.zeros(n_envs, device=self.device)
    # Completed-episode stats must survive short collect windows. A 50-step
    # window often finishes 0–1 episodes, so window-only ep/fall is not loco health.
    self._recent_ep_lens: deque[float] = deque(maxlen=512)
    self._recent_falls: deque[float] = deque(maxlen=512)
    self._apply_idle_hang()

  def _advance_hist(self, step: torch.Tensor) -> torch.Tensor:
    """Step-major HIM history (warm-fill on reset), matching Homie adapter.

    Always roll history for every env, then warm-fill freshly reset ids.
    Skipping the roll whenever any env resets freezes HIM obs for the
    survivors and turns isolated falls into a collect cascade.
    """
    with torch.inference_mode(False):
      if bool(getattr(self.loco_hist, "is_inference", lambda: False)()):
        self.loco_hist = self.loco_hist.clone()
      if bool(getattr(self._loco_need_fill, "is_inference", lambda: False)()):
        self._loco_need_fill = self._loco_need_fill.clone()
      step = _normal_tensor(step)
      new_hist = torch.cat((self.loco_hist[:, self.one_step :], step), dim=-1)
      if bool(self._loco_need_fill.any()):
        ids = self._loco_need_fill.nonzero(as_tuple=False).flatten()
        new_hist[ids] = step[ids].repeat(1, self.hist_len)
        self._loco_need_fill[ids] = False
      self.loco_hist = new_hist
      return self.loco_hist

  def _sdf_phi_from_step(self, step: torch.Tensor) -> torch.Tensor:
    """Extract 64 φ channels from Phase-3 one-step obs (or safe ones)."""
    k = int(self.cfg.sdf_query_count)
    # Layout: proprio68 | a17 | grasp7 | sdf128 | ...
    off = HOMIE_PROPRIO_DIM + HOMIE_ACTION_OBS_DIM + HOMIE_GRASP_DIM
    if step.shape[-1] >= off + k:
      return step[..., off : off + k]
    return torch.ones(step.shape[0], k, device=step.device, dtype=step.dtype)

  def _body_action(self, obs_td) -> torch.Tensor:
    """HIM body (+ optional EE raw when ``sdf_to_ee``).

    ``sdf_to_ee``: body always ``forward_base`` (loco locked); EE from SDF head.
    Legacy: optional SDF body inject + trust-region vs ``forward_base``.
    """
    step = _normal_tensor(flat_him_actor_obs(obs_td).float())
    self._last_loco_step = step
    hist = self._advance_hist(step)
    self._last_loco_hist = hist
    if self.extended is not None:
      phi = self._sdf_phi_from_step(step)
      with torch.inference_mode():
        if self.sdf_to_ee:
          goal_b, _geom = goal_geom_from_env(self.env)
          palm_b = palm_pos_base(self.env, arm_left=self.arm_left)
          goal_err = (goal_b - palm_b).float()
          a_body, a_ee = self.extended.act_body_ee(hist, phi, goal_err)
          clip = float(getattr(self.cfg, "ee_raw_clip", 1.0))
          a_body = a_body[..., : self.body_dim].float()
          a_ee = a_ee[..., : self.ee_dim].float().clamp(-clip, clip)
        else:
          a = self.extended.act_inference(hist, phi)[..., : self.body_dim].float()
          trust = float(getattr(self.cfg, "body_trust_region", 0.0))
          if trust > 0.0:
            a_loco = self.extended.forward_base(hist)[..., : self.body_dim].float()
            a = a_loco + (a - a_loco).clamp(-trust, trust)
          a_body = a
          a_ee = torch.zeros(
            a.shape[0], self.ee_dim, device=a.device, dtype=a.dtype
          )
      self._last_ee = _normal_tensor(a_ee)
      return _normal_tensor(a_body)
    # Fallback: runner remapped HIM (still no BC student / mix).
    with torch.inference_mode():
      full = self.policy(obs_td)
    a = _normal_tensor(full[..., : self.body_dim].float())
    self._last_ee = torch.zeros(
      a.shape[0], self.ee_dim, device=a.device, dtype=a.dtype
    )
    return a

  def set_reach_frac(self, frac: float) -> None:
    self.reach_frac = float(max(0.0, min(1.0, frac)))

  def _resample_reach(self, env_ids: torch.Tensor) -> None:
    if env_ids.numel() == 0:
      return
    if bool(getattr(self.cfg, "arm_reach_always", False)):
      self._reach_on[env_ids] = True
      return
    if int(getattr(self.cfg, "reach_curriculum_iters", 0)) > 0:
      draw = torch.rand(env_ids.numel(), device=self.device)
      self._reach_on[env_ids] = draw < float(self.reach_frac)
      return
    self._reach_on[env_ids] = False

  def _enable_dls_reach_for_present(self, present: torch.Tensor) -> None:
    """Unlock DLS after policy obs; keep HIM obs path via prior is_target=0.

    Reach curriculum holds a per-episode mask. Box presence is separate.
    """
    reach_all = bool(getattr(self.cfg, "arm_reach_always", False))
    use_curr = int(getattr(self.cfg, "reach_curriculum_iters", 0)) > 0
    reach_pres = bool(getattr(self.cfg, "arm_reach_when_present", False))
    if not reach_all and not use_curr and not reach_pres:
      return
    try:
      grasp = self.env.command_manager.get_term("grasp")
    except Exception:  # noqa: BLE001
      return
    if reach_all:
      ids = torch.arange(self.env.num_envs, device=self.device)
    elif use_curr:
      ids = self._reach_on.nonzero(as_tuple=False).flatten()
    else:
      if not bool((present > 0.5).any()):
        return
      ids = (present > 0.5).nonzero(as_tuple=False).flatten()
    if ids.numel() == 0:
      return
    # Unlock DLS against the real grasp goal. Do not rewrite ``target_pos_w``
    # to a palm-local carrot: that collapses ``|palm-goal|`` to ~1 cm.
    # EE residual is the current end-effector delta added in IK
    # (``err = (target - ee) + delta``).
    grasp.is_target[ids] = 1.0
    # Side already fixed by cfg; ensure arm flag matches collect arm.
    arm_code = 1.0 if self.arm_left else 2.0
    if hasattr(grasp, "target_arm"):
      grasp.target_arm[ids] = arm_code

  def _applied_joint_targets(self) -> torch.Tensor:
    """Full PD targets including DLS arm cmds (executed ``u`` for WM)."""
    robot = self.env.scene["robot"]
    u = robot.data.default_joint_pos.clone()
    jp = self.env.action_manager.get_term("joint_pos")
    tids = jp.target_ids
    u[:, tids] = jp._processed_actions - robot.data.encoder_bias[:, tids]
    ee = self.env.action_manager.get_term("ee_residual")
    # Both arms: idle hang (or default) plus the active-arm DLS command.
    u[:, ee._left_ids] = ee._left_cmd
    u[:, ee._right_ids] = ee._right_cmd
    return u

  def _pad_env_action(
    self, a_body: torch.Tensor, a_ee: torch.Tensor | None = None
  ) -> torch.Tensor:
    n = a_body.shape[0]
    env_act = int(self.env.action_manager.total_action_dim)
    if env_act <= self.body_dim:
      return a_body[:, :env_act]
    body = a_body[:, : self.body_dim]
    rem = env_act - self.body_dim
    if a_ee is not None and rem >= self.ee_dim:
      ee = a_ee[:, : self.ee_dim]
      if rem > self.ee_dim:
        pad = torch.zeros(
          n, rem - self.ee_dim, device=self.device, dtype=a_body.dtype
        )
        return torch.cat((body, ee, pad), dim=-1)
      return torch.cat((body, ee), dim=-1)
    pad = torch.zeros(n, rem, device=self.device, dtype=a_body.dtype)
    return torch.cat((body, pad), dim=-1)

  def set_presence_prob(self, p: float) -> None:
    """Runtime container presence (Stage-3.3+)."""
    self.cfg.presence_prob = float(p)
    try:
      cont = self.env.command_manager.get_term("container")
      cont.cfg.presence_prob = float(p)
      if float(p) > 0.0 and bool(
        getattr(self.cfg, "container_presence_relax_reach", True)
      ):
        cont.cfg.presence_requires_reach = False
    except Exception:  # noqa: BLE001
      pass

  def collect(self, replay: EpisodeReplay, num_steps: int) -> dict[str, float]:
    n = self.env.num_envs
    noise_std = float(self.cfg.body_action_noise_std)
    use_attr = bool(self.cfg.arm_attractor)
    body_norm_sum = 0.0
    u_norm_sum = 0.0
    live_r_sum = 0.0
    present_sum = 0.0
    neg_clr_sum = 0.0
    neg_act_sum = 0.0
    neg_idle_sum = 0.0
    sphere_neg = torch.zeros(6, device=self.device)
    palm_goal_sum = 0.0
    palm_goal_n = 0.0
    crate_lift_sum = 0.0
    crate_hover_sum = 0.0
    crate_descend_sum = 0.0
    crate_phase_n = 0.0
    n_term = 0.0
    n_trunc = 0.0
    ep_lens: list[float] = []

    for _ in range(int(num_steps)):
      state = pack_robot_state(self.env, arm_left=self.arm_left)
      goal, geom = goal_geom_from_env(self.env)
      try:
        present = self.env.command_manager.get_term("container").present.float()
      except Exception:  # noqa: BLE001
        present = torch.zeros(n, device=self.device)
      present_sum += float(present.mean().item())
      clr = torch.zeros(n, 6, device=self.device)
      try:
        from homierl_mjlab.mdp.sdf_observations import arm_clearance_field

        clr = arm_clearance_field(self.env, d_max=float(self.cfg.sdf_d_max))
        # Worst-sphere negative clearance among present envs.
        worst = torch.amin(clr, dim=-1)
        if bool(present.any()):
          mask = present > 0.5
          neg_clr_sum += float((worst[mask] < 0).float().mean().item())
          act = clr[mask][:, :3] if self.arm_left else clr[mask][:, 3:6]
          idle = clr[mask][:, 3:6] if self.arm_left else clr[mask][:, :3]
          neg_act_sum += float((torch.amin(act, dim=-1) < 0).float().mean().item())
          neg_idle_sum += float((torch.amin(idle, dim=-1) < 0).float().mean().item())
          sphere_neg += (clr[mask] < 0).float().mean(dim=0)
      except Exception:  # noqa: BLE001
        pass
      try:
        from homierl_mjlab.mdp.sdf_observations import crate_entry_phase_masks
        from homierl_mjlab.rl.stage3_bptt.hierarchical import palm_pos_world

        palm_w = palm_pos_world(self.env, arm_left=self.arm_left)
        grasp = self.env.command_manager.get_term("grasp")
        dist = torch.linalg.norm(palm_w - grasp.target_pos_w, dim=-1)
        reach = self._reach_on
        if bool(reach.any()):
          palm_goal_sum += float(dist[reach].mean().item())
          palm_goal_n += 1.0
        if bool((present > 0.5).any()):
          lift, hover, descend = crate_entry_phase_masks(
            self.env,
            palm_w,
            lift_margin=float(getattr(self.cfg, "avoid_lift_margin", 0.08)),
            inset=0.05,
          )
          mask = present > 0.5
          crate_lift_sum += float(lift[mask].float().mean().item())
          crate_hover_sum += float(hover[mask].float().mean().item())
          crate_descend_sum += float(descend[mask].float().mean().item())
          crate_phase_n += 1.0
      except Exception:  # noqa: BLE001
        pass

      if use_attr and not bool(getattr(self.cfg, "arm_reach_when_present", False)):
        # Legacy WM diversify: attractor inject (DLS still needs is_target).
        from homierl_mjlab.rl.stage3_bptt.hierarchical import palm_pos_world

        palm_w = palm_pos_world(self.env, arm_left=self.arm_left)
        delta_b = attractor_delta(
          self.env,
          arm_left=self.arm_left,
          scale=float(self.cfg.arm_attractor_scale),
          clip=float(self.cfg.arm_attractor_clip),
        )
        robot = self.env.scene["robot"]
        root_q = robot.data.root_link_quat_w
        w, x, y, z = root_q.unbind(-1)
        bx, by, bz = delta_b.unbind(-1)
        ww = (
          (1 - 2 * (y * y + z * z)) * bx
          + (2 * (x * y - w * z)) * by
          + (2 * (x * z + w * y)) * bz
        )
        wy = (
          (2 * (x * y + w * z)) * bx
          + (1 - 2 * (x * x + z * z)) * by
          + (2 * (y * z - w * x)) * bz
        )
        wz = (
          (2 * (x * z - w * y)) * bx
          + (2 * (y * z + w * x)) * by
          + (1 - 2 * (x * x + y * y)) * bz
        )
        p_sub_w = palm_w + torch.stack((ww, wy, wz), dim=-1)
        inject_subgoal_into_grasp(self.env, p_sub_w)

      obs_td = self.vec.get_observations()
      a_body = self._body_action(obs_td)
      loco_hist = self._last_loco_hist
      a_ee = self._last_ee
      if self.sdf_to_ee:
        # Residual only on envs currently in the reach curriculum.
        clip = float(getattr(self.cfg, "ee_raw_clip", 1.0))
        a_ee = a_ee.clamp(-clip, clip)
        if int(getattr(self.cfg, "reach_curriculum_iters", 0)) > 0 and not bool(
          getattr(self.cfg, "arm_reach_always", False)
        ):
          a_ee = a_ee * self._reach_on.to(dtype=a_ee.dtype).unsqueeze(-1)
        self._last_ee = a_ee
      if noise_std > 0.0 and not self.sdf_to_ee:
        a_body = a_body + noise_std * torch.randn_like(a_body)
        a_body = a_body.clamp(-100.0, 100.0)
        trust = float(getattr(self.cfg, "body_trust_region", 0.0))
        if trust > 0.0 and self.extended is not None:
          # Re-anchor after noise so collect cannot leave the loco band.
          with torch.inference_mode():
            a_loco = self.extended.forward_base(loco_hist)[
              ..., : self.body_dim
            ].float()
          a_body = a_loco + (a_body - a_loco).clamp(-trust, trust)
      # Log body14 (+ ee3 when sdf_to_ee) for BPTT.
      a_logged = (
        torch.cat((a_body, a_ee), dim=-1) if self.sdf_to_ee else a_body
      )

      # After policy obs: unlock DLS on the reach-curriculum mask (crate is separate).
      self._enable_dls_reach_for_present(present)

      act = _normal_tensor(
        self._pad_env_action(a_body, a_ee if self.sdf_to_ee else None)
      )
      _obs_td, ppo_rew, dones, extras = self.vec.step(act)
      # Restore is_target=0 so next HIM obs stays phase-2-like (DLS already ran).
      if bool(getattr(self.cfg, "arm_reach_when_present", False)) or bool(
        getattr(self.cfg, "arm_reach_always", False)
      ) or int(getattr(self.cfg, "reach_curriculum_iters", 0)) > 0:
        try:
          self.env.command_manager.get_term("grasp").is_target.zero_()
        except Exception:  # noqa: BLE001
          pass
      control = _normal_tensor(self._applied_joint_targets())
      next_state = pack_robot_state(self.env, arm_left=self.arm_left)
      bad = ~torch.isfinite(next_state).all(dim=-1)
      n_bad = int(bad.sum().item())
      bad_ids = bad.nonzero(as_tuple=False).flatten()
      if n_bad:
        self.env.reset(env_ids=bad_ids)
        next_state = pack_robot_state(self.env, arm_left=self.arm_left)
        self._loco_need_fill[bad_ids] = True
        self._resample_reach(bad_ids)
        self._apply_idle_hang(bad_ids)
        if hasattr(self.policy, "reset"):
          self.policy.reset(bad_ids)
        print(
          f"[stage3.collect] reset {n_bad} non-finite env(s); "
          "history will warm-fill"
        )
      next_state = _normal_tensor(next_state)
      state = _normal_tensor(state)
      loco_hist = _normal_tensor(loco_hist)
      a_logged = _normal_tensor(a_logged)

      dones_f = (dones > 0).float()
      truncated = torch.zeros_like(dones_f)
      if isinstance(extras, dict) and "time_outs" in extras:
        truncated = extras["time_outs"].float()
      terminated = (dones_f - truncated).clamp(min=0.0)
      # Live loco stack (tracking / height / …) for 3.2 BC reweight + metrics.
      live_r = ppo_rew.reshape(n).to(device=self.device, dtype=state.dtype)

      env_id = torch.arange(n, device=self.device, dtype=torch.long)
      replay.add_batch(
        state=state,
        control=control,
        next_state=next_state,
        reward=live_r,
        terminated=terminated,
        truncated=truncated,
        goal=goal,
        geom=geom,
        present=present,
        env_id=env_id,
        episode_id=self._env_ep_id,
        actor_action=a_logged,
        loco_obs=loco_hist,
        clearance=clr,
      )

      body_norm_sum += float(a_body.norm(dim=-1).mean().item())
      u_norm_sum += float(control.norm(dim=-1).mean().item())
      live_r_sum += float(live_r.mean().item())
      self._ep_len += 1.0
      n_term += float(terminated.sum().item())
      n_trunc += float(truncated.sum().item())
      done_mask = dones > 0
      if n_bad:
        nan_only = bad.clone()
        nan_only[done_mask] = False
        if bool(nan_only.any()):
          n_term += float(nan_only.sum().item())
        done_mask = done_mask.clone()
        done_mask[bad_ids] = True
      done_ids = done_mask.nonzero(as_tuple=False).flatten()
      if done_ids.numel():
        for i in done_ids.tolist():
          ep_len_i = float(self._ep_len[i].item())
          fell = float(terminated[i].item()) > 0.5
          if n_bad and bool(bad[i].item()):
            fell = True
          ep_lens.append(ep_len_i)
          self._recent_ep_lens.append(ep_len_i)
          self._recent_falls.append(1.0 if fell else 0.0)
        self._ep_len[done_ids] = 0.0
        self._env_ep_id[done_ids] += 1
        self._loco_need_fill[done_ids] = True
        self._resample_reach(done_ids)
        self._apply_idle_hang(done_ids)
        if hasattr(self.policy, "reset"):
          self.policy.reset(done_ids)

    steps = max(1, int(num_steps))
    sphere = (sphere_neg / steps).detach().cpu().tolist()
    names = ("l_sh", "l_el", "l_palm", "r_sh", "r_el", "r_palm")
    recent_n = float(len(self._recent_ep_lens))
    recent_ep = (
      float(sum(self._recent_ep_lens) / recent_n) if recent_n > 0.0 else 0.0
    )
    recent_fall = (
      float(sum(self._recent_falls) / recent_n) if recent_n > 0.0 else 0.0
    )
    window_ep = float(sum(ep_lens) / len(ep_lens)) if ep_lens else 0.0
    out = {
      "collect_steps": float(num_steps * n),
      "body_action_norm": body_norm_sum / steps,
      "control_norm": u_norm_sum / steps,
      "mean_live_r": live_r_sum / steps,
      "mean_ep_len": recent_ep,
      "window_ep_len": window_ep,
      "ep_samples": recent_n,
      "fall_frac": recent_fall,
      "timeout_frac": float(n_trunc / max(1.0, n_term + n_trunc)),
      "done_count": float(len(ep_lens)),
      "presence_prob": float(self.cfg.presence_prob),
      "present_frac": present_sum / steps,
      "neg_clearance_frac": neg_clr_sum / steps,
      "neg_clearance_active": neg_act_sum / steps,
      "neg_clearance_idle": neg_idle_sum / steps,
      "reach_frac": float(self._reach_on.float().mean().item()),
      "palm_goal": palm_goal_sum / max(palm_goal_n, 1.0),
      "crate_lift_frac": crate_lift_sum / max(crate_phase_n, 1.0),
      "crate_hover_frac": crate_hover_sum / max(crate_phase_n, 1.0),
      "crate_descend_frac": crate_descend_sum / max(crate_phase_n, 1.0),
    }
    for name, val in zip(names, sphere, strict=True):
      out[f"neg_{name}"] = float(val)
    return out

  def _apply_idle_hang(self, env_ids: torch.Tensor | None = None) -> None:
    """Write the 3.3 hang pose into sim so idle arms start tucked, not raised."""
    if not self.sdf_to_ee:
      return
    try:
      ee = self.env.action_manager.get_term("ee_residual")
    except Exception:  # noqa: BLE001
      return
    if not bool(getattr(ee, "_idle_arm_hang", False)):
      return
    robot = self.env.scene["robot"]
    if env_ids is None:
      ids = torch.arange(self.env.num_envs, device=self.device)
    else:
      ids = env_ids.reshape(-1).to(device=self.device, dtype=torch.long)
    if ids.numel() == 0:
      return
    n = int(ids.numel())
    left = ee._left_hang.view(1, -1).expand(n, -1).to(
      device=robot.data.joint_pos.device, dtype=robot.data.joint_pos.dtype
    )
    right = ee._right_hang.view(1, -1).expand(n, -1).to(
      device=robot.data.joint_pos.device, dtype=robot.data.joint_pos.dtype
    )
    zeros_l = torch.zeros_like(left)
    zeros_r = torch.zeros_like(right)
    robot.write_joint_state_to_sim(left, zeros_l, joint_ids=ee._left_ids, env_ids=ids)
    robot.write_joint_state_to_sim(right, zeros_r, joint_ids=ee._right_ids, env_ids=ids)
    robot.set_joint_position_target(left, joint_ids=ee._left_ids, env_ids=ids)
    robot.set_joint_position_target(right, joint_ids=ee._right_ids, env_ids=ids)
    ee._left_cmd[ids] = left
    ee._right_cmd[ids] = right
    # qpos writes do not refresh link poses until a forward kinematics pass.
    self.env.sim.forward()

  def recover_envs(self) -> None:
    """Hard-reset the vec env and HIM history after a mass-fall window."""
    self.vec.reset()
    n = int(self.env.num_envs)
    with torch.inference_mode(False):
      self.loco_hist = torch.zeros_like(self.loco_hist)
      self._loco_need_fill = torch.ones(
        n, dtype=torch.bool, device=self.device
      )
      self._ep_len.zero_()
      self._recent_ep_lens.clear()
      self._recent_falls.clear()
      self._last_ee = torch.zeros_like(self._last_ee)
      self._env_ep_id += 1
    self._resample_reach(torch.arange(n, device=self.device))
    self._apply_idle_hang()
    if hasattr(self.policy, "reset"):
      self.policy.reset()
    try:
      self.env.command_manager.get_term("grasp").is_target.zero_()
    except Exception:  # noqa: BLE001
      pass

  def make_replay(self, capacity: int | None = None) -> EpisodeReplay:
    cap = int(capacity if capacity is not None else self.cfg.replay_capacity)
    act_dim = self.body_dim + (self.ee_dim if self.sdf_to_ee else 0)
    sem = (
      "him_inherit_body14_ee3_v1"
      if self.sdf_to_ee
      else "him_inherit_body14_v0"
    )
    return EpisodeReplay(
      capacity=cap,
      state_dim=self.state_dim,
      control_dim=self.control_dim,
      goal_dim=self.goal_dim,
      geom_dim=self.geom_dim,
      device=self.device,
      num_envs=self.env.num_envs,
      actor_action_dim=act_dim,
      teacher_body_dim=0,
      loco_obs_dim=int(self.hist_len * self.one_step),
      clearance_dim=6,
      action_semantics=sem,
    )
