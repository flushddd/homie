#!/usr/bin/env python3
"""Stage-3 HIM-inherit training entry (v2 curriculum; not train_stage3_bptt).

Formal phases (auto_advance=False):
  3.0 — Policy inheritance validation → scripts/validate_stage3_0.py
  3.1 — World-model pretrain (actor frozen)
  3.2 — Obstacle-free BPTT (capability preservation; small HIM LR)
  3.3 — SDF obstacle avoidance (freeze HIM; train SDF + imag clearance)

Examples::

  # Stage-3.0 first (required)
  .venv/bin/python scripts/validate_stage3_0.py \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt

  # Offline WM smoke
  .venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 --synthetic-smoke

  # Real WM pretrain (only after 3.0 passes)
  .venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 \\
    --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --num-envs 64 --device cuda:0

  # Held-out WM eval (no train; fresh collect + frozen ckpt)
  .venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 --eval-wm \\
    logs/stage3_him_inherit/.../wm_latest.pt \\
    --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --num-envs 64 --seed 1 --device cuda:0

  # Stage-3.2 obstacle-free BPTT (after 3.1 poseGate WM)
  .venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.2 \\
    --wm-checkpoint logs/stage3_him_inherit/.../wm_latest.pt \\
    --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --num-envs 1024 --device cuda:0 --body-noise 0.01

  # Stage-3.3 SDF avoidance (after stable 3.2 noImagTrack)
  .venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.3 \\
    --wm-checkpoint logs/stage3_him_inherit/.../wm_5000.pt \\
    --resume-actor logs/stage3_him_inherit/.../bptt_latest.pt \\
    --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --num-envs 1024 --device cuda:0 --presence-prob 0.35
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(_ROOT / "src"))


def _resolve_ckpt(path: str) -> Path:
  p = Path(path)
  if p.is_file():
    return p
  alt = _ROOT / path
  if alt.is_file():
    return alt
  raise FileNotFoundError(path)


class _TeeStream:
  """Write to console and a run-local train.log under HomieRL_mjlab/logs/."""

  def __init__(self, primary, secondary):
    self.primary = primary
    self.secondary = secondary

  def write(self, data: str) -> int:
    self.primary.write(data)
    self.secondary.write(data)
    return len(data)

  def flush(self) -> None:
    self.primary.flush()
    self.secondary.flush()

  def fileno(self):
    return self.primary.fileno()

  def isatty(self) -> bool:
    return bool(getattr(self.primary, "isatty", lambda: False)())


def _attach_run_train_log(log_dir: Path) -> Path:
  """Mirror stdout/stderr into ``log_dir/train.log`` (project-local)."""
  log_dir = Path(log_dir)
  log_dir.mkdir(parents=True, exist_ok=True)
  path = log_dir / "train.log"
  fh = open(path, "a", encoding="utf-8", buffering=1)
  sys.stdout = _TeeStream(sys.__stdout__, fh)
  sys.stderr = _TeeStream(sys.__stderr__, fh)
  atexit.register(fh.close)
  print(f"[log] console also → {path.resolve()}")
  return path


def run_synthetic_smoke(device: str) -> int:
  from homierl_mjlab.rl.stage3_him_inherit.consistency import (
    run_stage30_stage31_checks,
  )
  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.wm_trainer import synthetic_wm_smoke

  # 3.0/3.1 still need a real phase-2 ckpt on disk.
  ckpt = _ROOT / "logs/rsl_rl/homie_g1/phase2/model_18600.pt"
  if ckpt.is_file():
    cfg = Stage3HimInheritCfg(stage2_checkpoint=str(ckpt), device="cpu")
    out = run_stage30_stage31_checks(cfg)
    for r in out["results"]:
      print(f"  [{'PASS' if r.ok else 'FAIL'}] {r.name}: {r.max_abs:.3e}")
    if not out["ok"]:
      return 1
  else:
    print("[warn] phase-2 ckpt missing; skipping 3.0/3.1 in smoke")

  last = synthetic_wm_smoke(device=device)
  print(json.dumps(last, indent=2))
  print("[ok] Stage-3.1 synthetic WM smoke passed")
  return 0


def run_wm_pretrain(args: argparse.Namespace) -> int:
  from torch.utils.tensorboard import SummaryWriter

  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector
  from homierl_mjlab.rl.stage3_him_inherit.wm_trainer import HimWorldModelTrainer

  ckpt = _resolve_ckpt(args.stage2_checkpoint)
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_name = (args.run_name or "stage3_him_wm").strip() or "stage3_him_wm"
  log_dir = Path(args.log_dir)
  if not log_dir.is_absolute():
    log_dir = _ROOT / log_dir
  log_dir = log_dir / f"{stamp}_{run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  _attach_run_train_log(log_dir)

  cfg = Stage3HimInheritCfg(
    device=args.device,
    stage2_checkpoint=str(ckpt),
    num_envs=int(args.num_envs),
    log_dir=str(log_dir),
    world_model_pretrain=True,
    wm_window=int(args.wm_window),
    wm_batch=int(args.wm_batch),
    wm_warmup_steps=int(args.warmup_collect),
    collect_steps_per_iter=int(args.collect_per_iter),
    wm_updates_per_iter=int(args.wm_updates),
    max_iterations=int(args.max_iterations),
    body_action_noise_std=float(args.body_noise),
    presence_prob=float(args.presence_prob),
    arm_attractor=bool(args.arm_attractor),
    terminate_below_height=float(args.min_height),
    wm_standish_twist=not bool(args.full_twist),
    wm_pose_ready_streak=int(args.pose_streak),
    seed=int(args.seed),
  )
  # Replay must hold warmup + ongoing collect.
  need = cfg.num_envs * max(cfg.wm_warmup_steps // max(cfg.num_envs, 1) + 64, 1000)
  cfg.replay_capacity = max(int(args.replay_capacity), need)

  print(
    f"[stage3.1] HIM inherit WM pretrain (v2)\n"
    f"  ckpt={ckpt}\n"
    f"  log_dir={log_dir}\n"
    f"  num_envs={cfg.num_envs} wm_window={cfg.wm_window} "
    f"noise={cfg.body_action_noise_std} presence={cfg.presence_prob}\n"
    f"  min_z={cfg.terminate_below_height} standish_twist={cfg.wm_standish_twist} "
    f"w_lin={cfg.wm_w_lin} w_ang={cfg.wm_w_ang} w_hz={cfg.wm_w_root_z} "
    f"ang_gate={cfg.wm_max_ang_rmse} "
    f"vel_curr={cfg.wm_vel_curriculum} "
    f"s1@{cfg.wm_vel_stage1_step} s2@{cfg.wm_vel_stage2_step} "
    f"waist_posture={cfg.wm_waist_posture_collect} "
    f"pose_streak_need={cfg.wm_pose_ready_streak}"
  )

  collector = HimInheritCollector(
    cfg,
    stage2_checkpoint=str(ckpt),
    num_envs=cfg.num_envs,
    build_extended_actor=True,
  )
  replay = collector.make_replay()
  trainer = HimWorldModelTrainer(
    cfg,
    state_dim=collector.state_dim,
    control_dim=collector.control_dim,
    goal_dim=collector.goal_dim,
    geom_dim=collector.geom_dim,
    n_joints=collector.n_joints,
  )
  if args.resume_wm:
    wm_path = _resolve_ckpt(args.resume_wm)
    payload = trainer.load(wm_path)
    print(
      f"[stage3.1] resumed WM from {wm_path} "
      f"iter={payload.get('iteration')} best_h={payload.get('best_h_rmse')}"
    )

  writer = SummaryWriter(log_dir=str(log_dir), flush_secs=10)
  writer.add_text(
    "config/stage3_him_inherit",
    json.dumps(
      {
        "stage": "3.2",
        "stage2": str(ckpt),
        "wm_window": cfg.wm_window,
        "num_envs": cfg.num_envs,
        "body_noise": cfg.body_action_noise_std,
        "presence": cfg.presence_prob,
      },
      indent=2,
    ),
    0,
  )

  # Warmup collect (actor frozen — HIM only).
  warm_steps = max(1, int(cfg.wm_warmup_steps) // max(cfg.num_envs, 1))
  print(f"[stage3.1] warmup collect {warm_steps} steps/env ...")
  cstats = collector.collect(replay, warm_steps)
  print(f"[stage3.1] warmup done: {cstats}")

  t0 = time.time()
  for it in range(int(cfg.max_iterations)):
    cstats = collector.collect(replay, int(cfg.collect_steps_per_iter))
    metrics: dict[str, float] = dict(cstats)
    for _ in range(int(cfg.wm_updates_per_iter)):
      metrics.update(trainer.update(replay))

    for k, v in metrics.items():
      if isinstance(v, (int, float)):
        writer.add_scalar(f"stage31/{k}", float(v), trainer.iteration)

    if it % 10 == 0 or it + 1 == cfg.max_iterations:
      ready = "READY" if metrics.get("wm_ready", 0.0) >= 0.5 else "not-ready"
      pose = "pose" if metrics.get("wm_ready_pose", 0.0) >= 0.5 else "-"
      dyn = "dyn" if metrics.get("wm_ready_dyn", 0.0) >= 0.5 else "-"
      print(
        f"[stage3.1] iter={it} loss={metrics.get('wm_loss', float('nan')):.4f} "
        f"pose1={metrics.get('wm_rmse_pose_1', float('nan')):.4f} "
        f"dynh={metrics.get('wm_rmse_dyn_h', float('nan')):.4f} "
        f"lin={metrics.get('wm_rmse_lin', float('nan')):.4f} "
        f"ang={metrics.get('wm_rmse_ang', float('nan')):.4f} "
        f"h={metrics.get('wm_rmse_height', float('nan')):.4f} "
        f"palm={metrics.get('wm_rmse_palm', float('nan')):.4f} "
        f"ep={metrics.get('mean_ep_len', float('nan')):.0f} "
        f"streak={int(metrics.get('wm_pose_streak', 0))} "
        f"[{ready}|{pose}|{dyn}]"
      )

    if (it + 1) % int(args.save_interval) == 0 or it + 1 == cfg.max_iterations:
      out = log_dir / f"wm_{trainer.iteration}.pt"
      trainer.save(
        out,
        extras={
          "metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
          "elapsed_s": time.time() - t0,
        },
      )
      trainer.save(log_dir / "wm_latest.pt", extras={"iteration": trainer.iteration})
      if collector.extended is not None:
        import torch

        torch.save(
          {
            "actor_type": "him_sdf_extended",
            "stage": "3.1",
            "model_state_dict": collector.extended.state_dict(),
            "stage2_checkpoint": str(ckpt),
          },
          log_dir / "him_sdf_extended.pt",
        )
      print(f"[stage3.1] saved {out}")

  writer.close()
  print(f"[stage3.1] done in {time.time() - t0:.1f}s → {log_dir}")
  return 0


def run_bptt_stage32(args: argparse.Namespace) -> int:
  """Stage-3.2: obstacle-free BPTT on inherited HIM + pretrained WM."""
  from torch.utils.tensorboard import SummaryWriter

  from homierl_mjlab.rl.stage3_him_inherit.bptt_trainer import HimBpttTrainer
  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector

  if not args.wm_checkpoint:
    print("--wm-checkpoint required for stage 3.2", file=sys.stderr)
    return 2
  ckpt = _resolve_ckpt(args.stage2_checkpoint)
  wm_path = _resolve_ckpt(args.wm_checkpoint)
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_name = (args.run_name or "stage3_him_bptt").strip() or "stage3_him_bptt"
  log_dir = Path(args.log_dir)
  if not log_dir.is_absolute():
    log_dir = _ROOT / log_dir
  log_dir = log_dir / f"{stamp}_{run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  _attach_run_train_log(log_dir)

  cfg = Stage3HimInheritCfg(
    device=args.device,
    stage2_checkpoint=str(ckpt),
    num_envs=int(args.num_envs),
    log_dir=str(log_dir),
    world_model_pretrain=False,
    wm_window=int(args.wm_window),
    wm_batch=int(args.wm_batch),
    wm_warmup_steps=int(args.warmup_collect),
    collect_steps_per_iter=int(args.collect_per_iter),
    max_iterations=int(args.max_iterations),
    body_action_noise_std=float(args.body_noise),
    presence_prob=float(args.presence_prob),
    arm_attractor=bool(args.arm_attractor),
    terminate_below_height=float(args.min_height),
    wm_standish_twist=not bool(args.full_twist),
    imagine_horizon=int(args.imagine_horizon),
    bptt_batch=int(args.bptt_batch),
    bptt_updates_per_iter=int(args.bptt_updates),
    freeze_wm_in_bptt=not bool(args.train_wm),
    seed=int(args.seed),
  )
  need = cfg.num_envs * max(cfg.wm_warmup_steps // max(cfg.num_envs, 1) + 64, 1000)
  cfg.replay_capacity = max(int(args.replay_capacity), need)

  print(
    f"[stage3.2] obstacle-free BPTT (capability preservation)\n"
    f"  stage2={ckpt}\n"
    f"  wm={wm_path}\n"
    f"  log_dir={log_dir}\n"
    f"  num_envs={cfg.num_envs} horizon={cfg.imagine_horizon} "
    f"noise={cfg.body_action_noise_std} freeze_wm={cfg.freeze_wm_in_bptt}"
  )

  collector = HimInheritCollector(
    cfg,
    stage2_checkpoint=str(ckpt),
    num_envs=cfg.num_envs,
    build_extended_actor=True,
  )
  if collector.extended is None:
    print("extended HIM actor required for 3.2", file=sys.stderr)
    return 1
  replay = collector.make_replay()
  trainer = HimBpttTrainer(
    cfg,
    actor=collector.extended,
    state_dim=collector.state_dim,
    control_dim=collector.control_dim,
    n_joints=collector.n_joints,
    loco_target_ids=collector.loco_target_ids,
    default_joint_pos=collector.default_joint_pos,
    goal_dim=collector.goal_dim,
    geom_dim=collector.geom_dim,
    one_step_obs=int(collector.one_step),
    hist_len=int(collector.hist_len),
  )
  payload = trainer.load_wm(wm_path)
  print(
    f"[stage3.2] loaded WM iter={payload.get('iteration')} "
    f"actor_lr={trainer.actor_lr:g}"
  )
  if args.resume_actor:
    trainer.load_actor(_resolve_ckpt(args.resume_actor))
    print(f"[stage3.2] loaded actor from {args.resume_actor}")

  writer = SummaryWriter(log_dir=str(log_dir), flush_secs=10)
  writer.add_text(
    "config/stage3_him_bptt",
    json.dumps(
      {
        "stage": "3.2",
        "stage2": str(ckpt),
        "wm": str(wm_path),
        "imagine_horizon": cfg.imagine_horizon,
        "actor_lr": trainer.actor_lr,
        "w_bc": cfg.w_bc_preserve,
        "bc_use_frozen_teacher": bool(cfg.bc_use_frozen_teacher),
        "bc_live_reward_weight": bool(cfg.bc_live_reward_weight),
        "w_stab": cfg.w_imag_stability,
      },
      indent=2,
    ),
    0,
  )

  warm_steps = max(1, int(cfg.wm_warmup_steps) // max(cfg.num_envs, 1))
  bc_mode = "frozen_teacher" if trainer.teacher is not None else "self"
  print(
    f"[stage3.2] warmup collect {warm_steps} steps/env "
    f"(bc={bc_mode}, w_bc={cfg.w_bc_preserve}) ..."
  )
  collector.extended.eval()
  cstats = collector.collect(replay, warm_steps)
  print(f"[stage3.2] warmup done: {cstats}")

  t0 = time.time()
  for it in range(int(cfg.max_iterations)):
    collector.extended.eval()
    cstats = collector.collect(replay, int(cfg.collect_steps_per_iter))
    metrics: dict[str, float] = dict(cstats)
    collector.extended.train()
    for _ in range(int(cfg.bptt_updates_per_iter)):
      metrics.update(trainer.update_actor_bptt(replay))
    if not cfg.freeze_wm_in_bptt:
      for _ in range(max(1, int(cfg.wm_updates_in_bptt))):
        metrics.update(trainer.update_wm_light(replay))

    for k, v in metrics.items():
      if isinstance(v, (int, float)):
        writer.add_scalar(f"stage32/{k}", float(v), trainer.iteration)

    if it % 10 == 0 or it + 1 == cfg.max_iterations:
      print(
        f"[stage3.2] iter={it} loss={metrics.get('actor_loss', float('nan')):.4f} "
        f"J={metrics.get('bptt_J', float('nan')):.4f} "
        f"bc={metrics.get('bptt_bc', float('nan')):.4f} "
        f"tmse={metrics.get('bptt_teacher_mse', float('nan')):.4f} "
        f"a_err={metrics.get('bptt_a_err', float('nan')):.4f} "
        f"ep={metrics.get('mean_ep_len', float('nan')):.0f} "
        f"an={metrics.get('bptt_a_norm', float('nan')):.2f} "
        f"trk={metrics.get('bptt_track_lin', float('nan')):.2f} "
        f"live={metrics.get('mean_live_r', metrics.get('bptt_live_r', float('nan'))):.2f} "
        f"gn={metrics.get('actor_grad_norm', float('nan')):.3f}"
      )

    if (it + 1) % int(args.save_interval) == 0 or it + 1 == cfg.max_iterations:
      out = log_dir / f"bptt_{trainer.iteration}.pt"
      trainer.save(
        out,
        extras={
          "metrics": {
            k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))
          },
          "elapsed_s": time.time() - t0,
        },
      )
      trainer.save(log_dir / "bptt_latest.pt")
      print(f"[stage3.2] saved {out}")

  writer.close()
  print(f"[stage3.2] done in {time.time() - t0:.1f}s → {log_dir}")
  return 0


def run_bptt_stage33(args: argparse.Namespace) -> int:
  """Stage-3.3: freeze HIM loco; SDF → EE residual + imag clearance."""
  import torch
  from torch.utils.tensorboard import SummaryWriter

  from homierl_mjlab.rl.stage3_him_inherit.bptt_trainer import HimBpttTrainer
  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector

  if not args.wm_checkpoint:
    print("--wm-checkpoint required for stage 3.3", file=sys.stderr)
    return 2
  if not args.resume_actor:
    print(
      "--resume-actor required for stage 3.3 (stable 3.2 bptt_*.pt)",
      file=sys.stderr,
    )
    return 2
  ckpt = _resolve_ckpt(args.stage2_checkpoint)
  wm_path = _resolve_ckpt(args.wm_checkpoint)
  actor_path = _resolve_ckpt(args.resume_actor)
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_name = (args.run_name or "stage3_him_sdf33").strip() or "stage3_him_sdf33"
  log_dir = Path(args.log_dir)
  if not log_dir.is_absolute():
    log_dir = _ROOT / log_dir
  log_dir = log_dir / f"{stamp}_{run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  _attach_run_train_log(log_dir)

  # Default 3.3: DLS first, crates later. ``--presence-prob >0`` opens crates now.
  # ``--no-boxes`` keeps crates off for the whole run.
  no_boxes = bool(getattr(args, "no_boxes", False))
  dls_first = (not no_boxes) and float(args.presence_prob) <= 0.0
  if no_boxes or dls_first:
    presence = 0.0
  else:
    presence = float(args.presence_prob)
  cfg = Stage3HimInheritCfg(
    device=args.device,
    stage2_checkpoint=str(ckpt),
    num_envs=int(args.num_envs),
    log_dir=str(log_dir),
    world_model_pretrain=False,
    wm_window=int(args.wm_window),
    wm_batch=int(args.wm_batch),
    wm_warmup_steps=int(args.warmup_collect),
    collect_steps_per_iter=int(args.collect_per_iter),
    max_iterations=int(args.max_iterations),
    body_action_noise_std=0.0,  # loco locked; do not noise body
    presence_prob=presence,
    arm_attractor=bool(args.arm_attractor),
    terminate_below_height=float(args.min_height),
    wm_standish_twist=not bool(args.full_twist),
    imagine_horizon=max(int(args.imagine_horizon), 8),
    bptt_batch=int(args.bptt_batch),
    bptt_updates_per_iter=int(args.bptt_updates),
    freeze_wm_in_bptt=not bool(args.train_wm),
    # 3.3: SDF → EE residual; loco = frozen HIM (no body inject).
    sdf_to_ee=True,
    freeze_him_trunk=True,
    freeze_sdf_in_bptt=False,
    freeze_old_actor=True,
    w_imag_track_lin=0.0,
    w_imag_track_ang=0.0,
    w_imag_track_height=0.0,
    # EE dual: reach on a curriculum fraction of envs; avoid only if a box
    # was sampled. Inside d_safe, reach is gated off so avoid wins.
    w_imag_ee_target=0.6,
    w_imag_ee_approach=0.2,
    w_imag_safe=1.2,
    w_imag_margin=0.0,
    w_ee_l2_absent=0.0,
    w_ee_l2_present=0.01,
    ee_raw_clip=1.0,
    stop_ep_len=200.0,
    w_bc_preserve=5.0,
    w_bc_when_present=5.0,  # body is forward_base; BC ~0 always
    body_trust_region=0.0,  # unused with sdf_to_ee
    arm_reach_when_present=False,
    arm_reach_always=False,
    reach_frac_start=0.25,
    reach_frac_end=1.0,
    reach_curriculum_iters=1000,
    dls_first=dls_first,
    presence_prob_stage33=0.35,
    bc_use_frozen_teacher=True,
    bc_live_reward_weight=False,
    use_geom_phi_in_imag=True,
    use_arm_proxy_clearance=True,
    live_pen_imag_boost=0.25,
    # EE/SDF trainable; slightly higher LR than 3.2 tiny HIM LR.
    actor_lr=float(Stage3HimInheritCfg.wm_lr) * 0.2,
    seed=int(args.seed),
  )
  need = cfg.num_envs * max(cfg.wm_warmup_steps // max(cfg.num_envs, 1) + 64, 1000)
  cfg.replay_capacity = max(int(args.replay_capacity), need)

  print(
    f"[stage3.3] SDF→EE avoidance BPTT (loco locked)\n"
    f"  stage2={ckpt}\n"
    f"  wm={wm_path}\n"
    f"  actor={actor_path}\n"
    f"  log_dir={log_dir}\n"
    f"  num_envs={cfg.num_envs} presence={cfg.presence_prob} "
    f"horizon={cfg.imagine_horizon} freeze_him=1 sdf_to_ee=1 "
    f"imag_dls=1 blend={cfg.joint_target_blend:g} "
    f"err_clip={cfg.ee_error_clip:g} lift={cfg.avoid_lift_margin:g} "
    f"hang=1 residual_after_clip=1 "
    f"w_safe={cfg.w_imag_safe} w_margin={cfg.w_imag_margin} "
    f"reach={cfg.reach_frac_start:g}->{cfg.reach_frac_end:g}"
    f"/{cfg.reach_curriculum_iters}it "
    f"dls_first={int(cfg.dls_first)} "
    f"ee_clip={cfg.ee_raw_clip} stop_ep={cfg.stop_ep_len:g} "
    f"bc_pres={cfg.w_bc_when_present}"
  )

  collector = HimInheritCollector(
    cfg,
    stage2_checkpoint=str(ckpt),
    num_envs=cfg.num_envs,
    build_extended_actor=True,
  )
  if collector.extended is None:
    print("extended HIM actor required for 3.3", file=sys.stderr)
    return 1
  collector.set_presence_prob(cfg.presence_prob)
  collector.set_reach_frac(float(cfg.reach_frac_start))
  collector._resample_reach(
    torch.arange(collector.env.num_envs, device=collector.device)
  )
  replay = collector.make_replay()
  trainer = HimBpttTrainer(
    cfg,
    actor=collector.extended,
    state_dim=collector.state_dim,
    control_dim=collector.control_dim,
    n_joints=collector.n_joints,
    loco_target_ids=collector.loco_target_ids,
    default_joint_pos=collector.default_joint_pos,
    goal_dim=collector.goal_dim,
    geom_dim=collector.geom_dim,
    one_step_obs=int(collector.one_step),
    hist_len=int(collector.hist_len),
  )
  payload = trainer.load_wm(wm_path)
  # Teacher always frozen 3.2 loco. Student may resume a mid-3.3 SDF ckpt.
  teacher_path = (
    _resolve_ckpt(args.teacher_actor)
    if getattr(args, "teacher_actor", None)
    else None
  )
  if teacher_path is not None and Path(teacher_path) != Path(actor_path):
    trainer.load_actor(teacher_path)
    trainer.snapshot_teacher()
    trainer.load_actor(actor_path)
    print(f"[stage3.3] teacher={teacher_path} student={actor_path}")
  else:
    trainer.load_actor(actor_path)
    trainer.snapshot_teacher()
  trainer._configure_trainable()
  n_train = sum(p.numel() for p in trainer.actor.parameters() if p.requires_grad)
  n_sdf = sum(p.numel() for p in trainer.actor.sdf_parameters())
  print(
    f"[stage3.3] loaded WM iter={payload.get('iteration')} "
    f"actor_lr={trainer.actor_lr:g} trainable={n_train} sdf_params={n_sdf}"
  )

  writer = SummaryWriter(log_dir=str(log_dir), flush_secs=10)
  writer.add_text(
    "config/stage3_him_sdf33",
    json.dumps(
      {
        "stage": "3.3",
        "sdf_to_ee": True,
        "stage2": str(ckpt),
        "wm": str(wm_path),
        "resume_actor": str(actor_path),
        "presence_prob": cfg.presence_prob,
        "w_safe": cfg.w_imag_safe,
        "w_margin": cfg.w_imag_margin,
        "w_bc": cfg.w_bc_preserve,
        "w_bc_when_present": cfg.w_bc_when_present,
        "arm_reach_when_present": cfg.arm_reach_when_present,
        "arm_reach_always": cfg.arm_reach_always,
        "reach_frac_start": cfg.reach_frac_start,
        "reach_frac_end": cfg.reach_frac_end,
        "reach_curriculum_iters": cfg.reach_curriculum_iters,
        "dls_first": cfg.dls_first,
        "presence_end": cfg.presence_prob_stage33,
        "ee_raw_clip": cfg.ee_raw_clip,
        "stop_ep_len": cfg.stop_ep_len,
        "w_ee_target": cfg.w_imag_ee_target,
        "freeze_him_trunk": True,
      },
      indent=2,
    ),
    0,
  )

  warm_steps = max(1, int(cfg.wm_warmup_steps) // max(cfg.num_envs, 1))
  print(
    f"[stage3.3] warmup collect {warm_steps} steps/env "
    f"(presence={cfg.presence_prob}, bc=frozen_teacher) ..."
  )
  collector.extended.eval()
  cstats = collector.collect(replay, warm_steps)
  print(f"[stage3.3] warmup done: {cstats}")

  t0 = time.time()
  stable_eps: list[float] = []
  box_ramp_it: int | None = None
  presence_now = float(cfg.presence_prob)
  recovered_last = False
  for it in range(int(cfg.max_iterations)):
    n_ramp = max(1, int(cfg.reach_curriculum_iters))
    alpha = min(1.0, float(it) / float(n_ramp))
    reach_frac = float(cfg.reach_frac_start) + alpha * (
      float(cfg.reach_frac_end) - float(cfg.reach_frac_start)
    )
    collector.set_reach_frac(reach_frac)
    if bool(cfg.dls_first) and box_ramp_it is not None:
      n_box = max(1, int(cfg.presence_curriculum_iters))
      box_a = min(1.0, float(it - box_ramp_it) / float(n_box))
      presence_now = box_a * float(cfg.presence_prob_stage33)
      collector.set_presence_prob(presence_now)
    collector.extended.eval()
    cstats = collector.collect(replay, int(cfg.collect_steps_per_iter))
    metrics: dict[str, float] = dict(cstats)
    metrics["reach_frac_target"] = float(reach_frac)
    metrics["presence_prob"] = float(presence_now)
    stop_ep = float(getattr(cfg, "stop_ep_len", 0.0))
    ep_now = float(cstats.get("mean_ep_len", 0.0))
    done_n = float(cstats.get("done_count", 0.0))
    fall_now = float(cstats.get("fall_frac", 0.0))
    ep_samples = float(cstats.get("ep_samples", 0.0))
    min_ep_samples = float(getattr(cfg, "stop_ep_min_samples", 32))
    collapsed = (
      stop_ep > 0.0
      and it >= 30
      and ep_samples >= min_ep_samples
      and 0.0 < ep_now < stop_ep
    )
    skip_bptt = False
    if collapsed:
      print(
        f"[stage3.3] iter={it} mass-fall: ep={ep_now:.0f} fall={fall_now:.2f} "
        f"done={done_n:.0f} samples={ep_samples:.0f} "
        f"live={cstats.get('mean_live_r', float('nan')):.2f}"
      )
      if recovered_last:
        print(
          f"[stage3.3] stop: ep={ep_now:.0f} < {stop_ep:g} at iter={it} "
          f"after recover (loco collapsed; do not resume this ckpt)"
        )
        trainer.save(log_dir / "bptt_collapsed.pt", stage="3.3")
        break
      collector.recover_envs()
      recovered_last = True
      skip_bptt = True
      print(
        "[stage3.3] hard-reset collect after mass fall; skip BPTT this iter; "
        "stop only if the next window is still short"
      )
    else:
      recovered_last = False
    if bool(cfg.dls_first) and box_ramp_it is None and not collapsed:
      done_n = float(cstats.get("ep_samples", cstats.get("done_count", 0.0)))
      ep_now = float(cstats.get("mean_ep_len", 0.0))
      if (
        reach_frac >= float(cfg.presence_open_reach_frac)
        and done_n >= float(cfg.dls_stable_min_done)
        and ep_now > 0.0
      ):
        stable_eps.append(ep_now)
        stable_eps = stable_eps[-int(cfg.dls_stable_windows) :]
      if (
        reach_frac >= float(cfg.presence_open_reach_frac)
        and len(stable_eps) >= int(cfg.dls_stable_windows)
        and min(stable_eps) >= float(cfg.dls_stable_ep)
      ):
        box_ramp_it = it + 1
        print(
          f"[stage3.3] DLS stable (ep>={cfg.dls_stable_ep:g} x"
          f"{cfg.dls_stable_windows}); opening crates → "
          f"{cfg.presence_prob_stage33:g} over {cfg.presence_curriculum_iters} it"
        )
    if not skip_bptt:
      collector.extended.train()
      for _ in range(int(cfg.bptt_updates_per_iter)):
        metrics.update(trainer.update_actor_bptt(replay))
      if not cfg.freeze_wm_in_bptt:
        for _ in range(max(1, int(cfg.wm_updates_in_bptt))):
          metrics.update(trainer.update_wm_light(replay))

    for k, v in metrics.items():
      if isinstance(v, (int, float)):
        writer.add_scalar(f"stage33/{k}", float(v), trainer.iteration)

    if it % 10 == 0 or it + 1 == cfg.max_iterations:
      print(
        f"[stage3.3] iter={it} loss={metrics.get('actor_loss', float('nan')):.4f} "
        f"J={metrics.get('bptt_J', float('nan')):.4f} "
        f"bc={metrics.get('bptt_bc', float('nan')):.4f} "
        f"tgt={metrics.get('bptt_ee_target', float('nan')):.3f} "
        f"safe={metrics.get('bptt_safe', float('nan')):.3f} "
        f"clr={metrics.get('bptt_clr_min', float('nan')):.3f} "
        f"ep={metrics.get('mean_ep_len', float('nan')):.0f} "
        f"fall={metrics.get('fall_frac', float('nan')):.2f} "
        f"done={metrics.get('done_count', float('nan')):.0f} "
        f"pres={metrics.get('present_frac', metrics.get('bptt_present_frac', float('nan'))):.2f}"
        f"/{metrics.get('presence_prob', float('nan')):.2f} "
        f"rch={metrics.get('reach_frac', float('nan')):.2f}"
        f"/{metrics.get('reach_frac_target', float('nan')):.2f} "
        f"negc={metrics.get('neg_clearance_frac', float('nan')):.3f} "
        f"act={metrics.get('neg_clearance_active', float('nan')):.3f} "
        f"idle={metrics.get('neg_clearance_idle', float('nan')):.3f} "
        f"pdst={metrics.get('palm_goal', float('nan')):.3f} "
        f"lift={metrics.get('crate_lift_frac', float('nan')):.2f} "
        f"hov={metrics.get('crate_hover_frac', float('nan')):.2f} "
        f"dsc={metrics.get('crate_descend_frac', float('nan')):.2f} "
        f"ee={metrics.get('bptt_ee_norm', float('nan')):.3f} "
        f"an={metrics.get('bptt_a_norm', float('nan')):.2f} "
        f"live={metrics.get('mean_live_r', float('nan')):.2f} "
        f"gn={metrics.get('actor_grad_norm', float('nan')):.3f}"
      )

    if (not skip_bptt) and (
      (it + 1) % int(args.save_interval) == 0 or it + 1 == cfg.max_iterations
    ):
      out = log_dir / f"bptt_{trainer.iteration}.pt"
      trainer.save(
        out,
        stage="3.3",
        extras={
          "metrics": {
            k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))
          },
          "elapsed_s": time.time() - t0,
        },
      )
      trainer.save(log_dir / "bptt_latest.pt", stage="3.3")
      print(f"[stage3.3] saved {out}")

  writer.close()
  print(f"[stage3.3] done in {time.time() - t0:.1f}s → {log_dir}")
  return 0


def run_wm_heldout(args: argparse.Namespace) -> int:
  """Fresh-collect held-out eval of a frozen WM ckpt (no optimizer steps)."""
  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector
  from homierl_mjlab.rl.stage3_him_inherit.wm_trainer import HimWorldModelTrainer

  ckpt = _resolve_ckpt(args.stage2_checkpoint)
  wm_path = _resolve_ckpt(args.eval_wm)
  cfg = Stage3HimInheritCfg(
    device=args.device,
    stage2_checkpoint=str(ckpt),
    num_envs=int(args.num_envs),
    world_model_pretrain=True,
    wm_window=int(args.wm_window),
    wm_batch=int(args.wm_batch),
    body_action_noise_std=float(args.body_noise),
    presence_prob=float(args.presence_prob),
    arm_attractor=bool(args.arm_attractor),
    terminate_below_height=float(args.min_height),
    wm_standish_twist=not bool(args.full_twist),
    wm_pose_ready_streak=int(args.pose_streak),
    seed=int(args.seed),
  )
  need = cfg.num_envs * max(int(args.warmup_collect) // max(cfg.num_envs, 1) + 64, 256)
  cfg.replay_capacity = max(int(args.replay_capacity), need)

  print(
    f"[stage3.1-eval] held-out WM\n"
    f"  wm={wm_path}\n"
    f"  stage2={ckpt}\n"
    f"  num_envs={cfg.num_envs} seed={cfg.seed} noise={cfg.body_action_noise_std} "
    f"attractor={cfg.arm_attractor}"
  )
  collector = HimInheritCollector(
    cfg,
    stage2_checkpoint=str(ckpt),
    num_envs=cfg.num_envs,
    build_extended_actor=True,
  )
  replay = collector.make_replay()
  trainer = HimWorldModelTrainer(
    cfg,
    state_dim=collector.state_dim,
    control_dim=collector.control_dim,
    goal_dim=collector.goal_dim,
    geom_dim=collector.geom_dim,
    n_joints=collector.n_joints,
  )
  payload = trainer.load(wm_path)
  print(
    f"[stage3.1-eval] loaded iter={payload.get('iteration')} "
    f"best_h_rmse={payload.get('best_h_rmse')}"
  )

  warm_steps = max(1, int(args.warmup_collect) // max(cfg.num_envs, 1))
  print(f"[stage3.1-eval] collect {warm_steps} steps/env (matched train noise) ...")
  cstats = collector.collect(replay, warm_steps)
  print(f"[stage3.1-eval] collect: {json.dumps(cstats, indent=2)}")

  metrics = trainer.evaluate(
    replay, num_batches=int(args.eval_batches), batch=int(args.wm_batch)
  )
  print("[stage3.1-eval] WM metrics:")
  print(json.dumps(metrics, indent=2))

  strict = metrics.get("wm_ready_rate", 0.0)
  loose = metrics.get("wm_ready_loose_rate", 0.0)
  pose = metrics.get("wm_ready_pose_rate", 0.0)
  dyn = metrics.get("wm_ready_dyn_rate", 0.0)
  both = metrics.get("wm_ready_rate", 0.0)
  print(
    f"[stage3.1-eval] gate rates: strict={strict:.2%} "
    f"loose={loose:.2%} pose={pose:.2%} dyn={dyn:.2%} ready={both:.2%}"
  )
  print(
    f"[stage3.1-eval] dyn rmse: lin={metrics.get('wm_rmse_lin', float('nan')):.4f} "
    f"ang={metrics.get('wm_rmse_ang', float('nan')):.4f} "
    f"height={metrics.get('wm_rmse_height', float('nan')):.4f} "
    f"quat={metrics.get('wm_rmse_quat', float('nan')):.4f} "
    f"dyn_h={metrics.get('wm_rmse_dyn_h', float('nan')):.4f}"
  )
  print(
    f"[stage3.1-eval] ep_len={cstats.get('mean_ep_len', 0):.1f} "
    f"fall_frac={cstats.get('fall_frac', 0):.2%} "
    f"timeout_frac={cstats.get('timeout_frac', 0):.2%}"
  )

  # Noise ablation on the same envs (fresh short collect) to explain ep_len.
  if float(args.body_noise) > 0.0:
    prev = float(collector.cfg.body_action_noise_std)
    collector.cfg.body_action_noise_std = 0.0
    abl_steps = max(32, warm_steps // 2)
    print(f"[stage3.1-eval] noise=0 ablation collect {abl_steps} steps/env ...")
    abl = collector.collect(collector.make_replay(), abl_steps)
    collector.cfg.body_action_noise_std = prev
    print(
      f"[stage3.1-eval] noise=0 ep_len={abl.get('mean_ep_len', 0):.1f} "
      f"fall_frac={abl.get('fall_frac', 0):.2%} "
      f"timeout_frac={abl.get('timeout_frac', 0):.2%}"
    )
  return 0


def main() -> int:
  # Drop empty tokens from ``\ `` line-continuation typos.
  sys.argv = [a for a in sys.argv if a and str(a).strip()]
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--stage",
    choices=("3.1", "3.2", "3.3"),
    default="3.1",
    help="3.0 uses validate_stage3_0.py; 3.1 WM; 3.2 BPTT; 3.3 SDF avoidance",
  )
  p.add_argument("--synthetic-smoke", action="store_true")
  p.add_argument(
    "--eval-wm",
    type=str,
    default="",
    help="Path to wm_*.pt for held-out eval (no training)",
  )
  p.add_argument("--eval-batches", type=int, default=64)
  p.add_argument(
    "--stage2-checkpoint",
    type=str,
    default="logs/rsl_rl/homie_g1/phase2/model_18600.pt",
  )
  p.add_argument("--device", type=str, default="cuda:0")
  p.add_argument("--num-envs", type=int, default=64)
  p.add_argument(
    "--log-dir",
    type=str,
    default="logs/stage3_him_inherit",
    help="Run root under HomieRL_mjlab (relative → repo). Each run also writes train.log here.",
  )
  p.add_argument("--run-name", type=str, default="stage3_him_wm")
  p.add_argument("--wm-window", type=int, default=6)
  p.add_argument("--wm-batch", type=int, default=256)
  p.add_argument("--wm-updates", type=int, default=4)
  p.add_argument("--warmup-collect", type=int, default=2048)
  p.add_argument("--collect-per-iter", type=int, default=512)
  p.add_argument("--max-iterations", type=int, default=500)
  p.add_argument("--save-interval", type=int, default=50)
  p.add_argument("--replay-capacity", type=int, default=200_000)
  p.add_argument("--body-noise", type=float, default=0.01)
  p.add_argument("--presence-prob", type=float, default=0.0)
  p.add_argument(
    "--no-boxes",
    action="store_true",
    help="Stage 3.3: keep crates off for the whole run (DLS only)",
  )
  p.add_argument(
    "--min-height",
    type=float,
    default=0.0,
    help="Terminate when root z below this; 0 disables (default). "
    "Do not use 0.35 — squat targets reach ~0.25 and false-kill episodes.",
  )
  p.add_argument(
    "--full-twist",
    action="store_true",
    help="Use full phase-3 twist ranges (default: stand-ish narrow twist)",
  )
  p.add_argument(
    "--pose-streak",
    type=int,
    default=20,
    help="Consecutive pose-gate windows required for wm_ready",
  )
  p.add_argument(
    "--arm-attractor",
    action="store_true",
    help="Enable palm attractor during collect (off by default for cleaner WM)",
  )
  p.add_argument(
    "--no-arm-attractor",
    action="store_true",
    help=argparse.SUPPRESS,  # backwards compat; attractor already default-off
  )
  p.add_argument(
    "--resume-wm",
    type=str,
    default="",
    help="Resume WM weights/opt from wm_*.pt (new log dir; continue 3.1 only)",
  )
  p.add_argument(
    "--wm-checkpoint",
    type=str,
    default="",
    help="Pretrained WM (required for stage 3.2)",
  )
  p.add_argument(
    "--resume-actor",
    type=str,
    default="",
    help="Actor ckpt: optional for 3.2; required 3.2 bptt_*.pt for stage 3.3",
  )
  p.add_argument(
    "--teacher-actor",
    type=str,
    default="",
    help="Optional frozen BC teacher (3.3). Default: snapshot resume-actor. "
    "Use 3.2 bptt when resuming a mid-3.3 student.",
  )
  p.add_argument("--imagine-horizon", type=int, default=4)
  p.add_argument("--bptt-batch", type=int, default=64)
  p.add_argument("--bptt-updates", type=int, default=2)
  p.add_argument(
    "--train-wm",
    action="store_true",
    help="Also update WM during 3.2 (default: freeze WM)",
  )
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()

  if args.synthetic_smoke:
    return run_synthetic_smoke(args.device if args.device != "cuda:0" else "cpu")

  if args.eval_wm:
    return run_wm_heldout(args)

  if args.stage == "3.1":
    return run_wm_pretrain(args)
  if args.stage == "3.2":
    return run_bptt_stage32(args)
  if args.stage == "3.3":
    return run_bptt_stage33(args)
  print(f"unsupported stage {args.stage}", file=sys.stderr)
  return 2


if __name__ == "__main__":
  raise SystemExit(main())
