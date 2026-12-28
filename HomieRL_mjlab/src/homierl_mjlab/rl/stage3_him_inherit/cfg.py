"""Independent Stage-3 HIM-inherit config (v2 curriculum; not stage3_bptt)."""

from __future__ import annotations

from dataclasses import dataclass, field

from homierl_mjlab.rl.stage3_him_inherit.curriculum import CurriculumCfg


@dataclass
class Stage3HimInheritCfg:
  """HIM inheritance + SuperMimic WM/BPTT (v2 phases).

  Formal phases: 3.0 inherit → 3.1 WM → 3.2 obstacle-free BPTT → 3.3/3.4 SDF.
  Default: Stage-3.0 validation only (no optimizer / no WM).
  """

  # --- actor ---
  actor_type: str = "him_sdf_extended"
  stage2_checkpoint: str = "logs/rsl_rl/homie_g1/phase2/model_18600.pt"
  preserve_him_history: bool = True
  actor_history_length: int = 6
  one_step_obs: int = 229
  num_actions: int = 14
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)
  one_step_critic_obs: int | None = None
  freeze_old_actor: bool = True
  # v2: teacher BC OFF; teacher never mixes into executed actions.
  enable_teacher_bc: bool = False

  # --- arm ---
  arm_control: str = "realtime_dls_ik"
  arm_side: str = "right"
  arm_attractor: bool = False  # Stage-3.0 stand: OFF; WM collect may enable
  arm_attractor_scale: float = 0.015
  arm_attractor_clip: float = 0.02

  # --- SDF extension ---
  enable_sdf_extension: bool = True
  sdf_query_count: int = 64
  sdf_latent_dim: int = 32
  sdf_encoder_hidden: tuple[int, ...] = (64, 64)
  sdf_d_max: float = 0.40
  sdf_d_safe: float = 0.05
  consistency_max_abs: float = 1e-5

  # --- world model (opened only in formal phase 3.1) ---
  world_model_pretrain: bool = False
  body_action_noise_std: float = 0.0
  presence_prob: float = 0.0
  # WM collect hygiene: reset collapsed (but still upright) robots.
  # 0 disables root_too_low (squat cmds go ~0.25; 0.35 was false-killing eps).
  terminate_below_height: float = 0.0
  disable_push_for_wm: bool = True
  # Twist ranges + gentle vel curriculum (replaces phase-3's abrupt 250k expand).
  # Steps are env ``common_step_counter`` (≈ iter * collect_steps_per_iter).
  wm_standish_twist: bool = True
  wm_twist_lin_x: tuple[float, float] = (-0.30, 0.50)
  wm_twist_lin_y: tuple[float, float] = (-0.20, 0.20)
  wm_twist_ang_z: tuple[float, float] = (-0.40, 0.40)
  wm_vel_curriculum: bool = True
  # ~iter 800 @ 512 steps/env — expand only after WM has seen stable standish data.
  wm_vel_stage1_step: int = 400_000
  wm_vel_stage1_lin_x: tuple[float, float] = (-0.45, 0.70)
  wm_vel_stage1_lin_y: tuple[float, float] = (-0.25, 0.25)
  wm_vel_stage1_ang_z: tuple[float, float] = (-0.55, 0.55)
  # ~iter 1400 — still well below full phase-3 (±1.0 / 1.5).
  wm_vel_stage2_step: int = 700_000
  wm_vel_stage2_lin_x: tuple[float, float] = (-0.60, 0.90)
  wm_vel_stage2_lin_y: tuple[float, float] = (-0.30, 0.30)
  wm_vel_stage2_ang_z: tuple[float, float] = (-0.70, 0.70)
  # Collect waist/squat/target-distance posture (body lean for grasp target).
  wm_waist_posture_collect: bool = True
  wm_hidden: tuple[int, ...] = (512, 512, 256)
  wm_lr: float = 3e-4
  # Longer window so multi-step vel/height matter for 3.2 imag horizon.
  wm_window: int = 6
  wm_batch: int = 256
  wm_warmup_steps: int = 2048
  wm_residual_clip: float = 0.5
  wm_huber_delta: float = 1.0
  # Later imag steps get higher loss weight (BPTT uses multi-step dyn).
  wm_horizon_late_boost: float = 2.0
  # Block weights on packed state q|qd|root_pos3|quat4|lin3|ang3|palm3.
  # Vel/height/quat/palm upweighted for track + target-distance posture BPTT.
  wm_w_q: float = 1.0
  wm_w_qd: float = 0.25
  wm_w_root: float = 1.0
  wm_w_root_z: float = 2.5
  wm_w_quat: float = 1.5
  wm_w_lin: float = 1.5
  wm_w_ang: float = 1.5
  wm_w_palm: float = 2.0
  wm_updates_per_iter: int = 4
  collect_steps_per_iter: int = 512
  replay_capacity: int = 200_000
  grad_clip: float = 1.0
  nan_guard: bool = True
  # Legacy full-state monitors (not used to open 3.2).
  wm_max_step_rmse: float = 0.15
  wm_max_h_rmse: float = 0.35
  wm_max_step_rmse_loose: float = 0.22
  # Pose gate (q / root_pos / palm).
  wm_max_q_rmse: float = 0.035
  wm_max_root_rmse: float = 0.035
  wm_max_palm_rmse: float = 0.030
  wm_max_pose_step_rmse: float = 0.035
  wm_max_pose_h_rmse: float = 0.050
  # Dyn gate (lin / ang / height_z / quat) — required to open 3.2.
  wm_max_lin_rmse: float = 0.080
  # Ang is hardest; looser so pose∧dyn streak is reachable (~0.16–0.17 train).
  wm_max_ang_rmse: float = 0.180
  wm_max_height_rmse: float = 0.030
  wm_max_quat_rmse: float = 0.050
  wm_max_dyn_step_rmse: float = 0.090
  wm_max_dyn_h_rmse: float = 0.140
  wm_pose_ready_streak: int = 20
  rollout_horizon: int = 4
  old_actor_lr_ratio: float = 0.05

  # --- Stage-3.2 obstacle-free BPTT (capability preservation) ---
  actor_lr: float | None = None  # default: wm_lr * old_actor_lr_ratio
  imagine_horizon: int = 4
  bptt_batch: int = 64
  bptt_updates_per_iter: int = 2
  wm_updates_in_bptt: int = 1  # light WM keep-alive; 0 = freeze WM
  w_bc_preserve: float = 5.0
  # 3.2 BC target: frozen phase-2 HIM (snapshot at trainer init), not self-actions.
  # Self-imitation (bc_use_frozen_teacher=False) drifts with the student and is unsafe.
  bc_use_frozen_teacher: bool = True
  # Imag through WM: track OFF in 3.2 (WM Jacobian destroys loco). Keep weak
  # stab/survive/ascale; loco capability comes from frozen-teacher BC + live ep.
  w_imag_stability: float = 0.2
  w_imag_smooth: float = 0.005
  w_imag_track_lin: float = 0.0
  w_imag_track_ang: float = 0.0
  w_imag_track_height: float = 0.0
  w_imag_survive: float = 0.5
  w_imag_action_scale: float = 1.0
  track_lin_sigma: float = 0.25
  track_ang_sigma: float = 0.25
  track_height_scale: float = 4.0
  survive_min_z: float = 0.20
  action_scale_floor_frac: float = 0.75
  # Obs command_twist uses Homie scales (lin=2, ang=0.5); height is absolute m.
  obs_lin_vel_scale: float = 2.0
  obs_ang_vel_scale: float = 0.5
  stability_limit_rad: float = 0.5
  stability_soft_rad: float = 0.25
  gamma: float = 0.99
  body_action_scale: float = 0.25  # HOMIE_ACTION_SCALE
  freeze_wm_in_bptt: bool = True
  freeze_sdf_in_bptt: bool = True  # 3.2 obstacle-free: no SDF training yet
  # Optional: up-weight BC on high live-reward windows (relative within batch).
  # Off by default with frozen teacher — expert labels already define the anchor.
  bc_live_reward_weight: bool = False

  # --- Stage-3.3 SDF obstacle avoidance ---
  # Freeze inherited HIM trunk; train only SDF/EE branch.
  freeze_him_trunk: bool = False
  # Correct 3.3 wire: SDF → 3-D EE residual (DLS); loco = frozen HIM only.
  # Legacy False = SDF inject into body h0 (causes ep~70 loco collapse).
  sdf_to_ee: bool = False
  ee_dim: int = 3
  # Match Phase-3 EeResidualIkActionCfg scales (raw → tanh*scale → clip).
  ee_delta_scale: tuple[float, float, float] = (0.02, 0.02, 0.03)
  ee_delta_clip: tuple[float, float, float] = (0.02, 0.02, 0.03)
  # Match Phase-3 EeResidualIkAction: clip IK error, then blend joint targets.
  ee_error_clip: float = 0.08
  # After adding residual outside the chase clip, cap the combined step.
  ee_error_clip_final: float = 0.10
  joint_target_blend: float = 0.28
  avoid_lift_margin: float = 0.08
  avoid_xy_slow: float = 0.25
  avoid_repulsion_gain: float = 1.0
  # Clamp raw EE before tanh so residual cannot saturate and yank the torso.
  ee_raw_clip: float = 1.0
  # Stop 3.3 if finished episodes stay this short after a collect hard-reset.
  # 0 = off. First short window hard-resets collect and skips BPTT.
  stop_ep_len: float = 200.0
  # Imag EE dual objective: reach goal + avoid box (present-gated).
  # safe: penalty only when EE is inside d_safe (don't touch).
  # margin: extra "get farther" — usually off so residual does not saturate.
  w_imag_safe: float = 0.0
  w_imag_margin: float = 0.0
  # Reach: palm → grasp goal. Live DLS follows the reach curriculum.
  # Kept on during crate entry; gated off only while the palm is penetrating.
  w_imag_ee_target: float = 0.0
  w_imag_ee_approach: float = 0.0
  ee_target_sigma: float = 0.08
  ee_approach_sigma: float = 0.35
  # Mild EE L2. Absent must stay ~0 so empty envs can still reach.
  w_ee_l2_absent: float = 0.0
  w_ee_l2_present: float = 0.0
  # BC weight when container present (0 → only clean envs lock loco).
  # With sdf_to_ee, body is always forward_base so BC stays ~0; keep high.
  w_bc_when_present: float = 0.0
  # Clip SDF body residual vs frozen HIM ``forward_base`` (legacy body-inject).
  # Unused when sdf_to_ee (body never leaves forward_base).
  body_trust_region: float = 0.0
  # Prefer analytic SDF field from packed geom in imagination (static box).
  use_geom_phi_in_imag: bool = True
  # Shoulder/elbow/palm proxies (vs palm-only probes) for imag clearance.
  use_arm_proxy_clearance: bool = True
  # Extra imag return scale when live arm_clearance is penetrating.
  live_pen_imag_boost: float = 1.0
  # When container present: unlock DLS so the arm chases the real grasp
  # goal. EE residual is a clipped palm delta on that IK error.
  arm_reach_when_present: bool = False
  # 3.3: DLS reach on every env (box is sampled separately for avoidance).
  arm_reach_always: bool = False
  # Reach curriculum: start with a fraction of envs, then ramp to all.
  # 0 disables the ramp and uses arm_reach_always / arm_reach_when_present.
  reach_frac_start: float = 0.25
  reach_frac_end: float = 1.0
  reach_curriculum_iters: int = 0
  # Mild presence for first 3.3 runs (raise later in 3.4).
  presence_prob_stage33: float = 0.35
  # DLS-first: keep crates off until reach is full and loco stays up.
  dls_first: bool = False
  presence_open_reach_frac: float = 0.99
  dls_stable_ep: float = 800.0
  dls_stable_windows: int = 8
  dls_stable_min_done: int = 100
  # Collapse gate uses rolling completed episodes, not one short collect window.
  stop_ep_min_samples: int = 32
  presence_curriculum_iters: int = 400
  # If True, drop container ``presence_requires_reach`` (is_target gate) so
  # waist/low-z hard-reach episodes still get crates under our collect modes.
  container_presence_relax_reach: bool = True

  # --- curriculum (v2) ---
  curriculum: CurriculumCfg = field(default_factory=CurriculumCfg)

  # --- loop ---
  num_envs: int = 64
  max_iterations: int = 500
  save_interval: int = 50
  log_dir: str = "logs/stage3_him_inherit"
  device: str = "cpu"
  seed: int = 0
  extra: dict = field(default_factory=dict)
