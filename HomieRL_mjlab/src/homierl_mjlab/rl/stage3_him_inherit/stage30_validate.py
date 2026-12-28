"""Stage-3.0 Policy Inheritance Validation (v2 §9.1).

Four gated tests — any failure blocks later stages. No BC, no teacher action
mix into executed controls.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from homierl_mjlab.mdp.observations import HOMIE_ONE_STEP_OBS
from homierl_mjlab.robot.g1_constants import HOMIE_ACTION_SCALE, LOCO_JOINT_NAMES
from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
from homierl_mjlab.rl.stage3_him_inherit.consistency import (
  ConsistencyResult,
  run_stage30_stage31_checks,
)
from homierl_mjlab.rl.stage3_him_inherit.curriculum import CurriculumCfg
from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor
from homierl_mjlab.rl.stage3_him_inherit.load_him import (
  coverage_summary,
  load_him_from_phase2,
)


@dataclass
class Stage30Report:
  ok: bool
  tests: list[dict[str, Any]] = field(default_factory=list)
  coverage: dict[str, str] = field(default_factory=dict)
  notes: list[str] = field(default_factory=list)
  unverified: list[str] = field(default_factory=list)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _result_dict(r: ConsistencyResult) -> dict[str, Any]:
  return {
    "name": r.name,
    "ok": r.ok,
    "max_abs": r.max_abs,
    "mean_abs": r.mean_abs,
    "detail": r.detail,
  }


def decode_joint_targets(
  a_body: torch.Tensor,
  default_q_loco: torch.Tensor,
  *,
  scale: float = HOMIE_ACTION_SCALE,
) -> torch.Tensor:
  """``q = q_default + scale * a`` on loco dims (Stage-2 semantics)."""
  return default_q_loco + float(scale) * a_body


def check_joint_target_identity(
  actor: HIMSdfExtendedActor,
  hist: torch.Tensor,
  *,
  default_q_loco: torch.Tensor,
  max_abs: float,
  seed: int = 0,
) -> ConsistencyResult:
  """Raw action identity implies joint-target identity under linear decode."""
  g = torch.Generator(device=hist.device)
  g.manual_seed(seed)
  with torch.no_grad():
    a0 = actor.forward_base(hist)
    phi = torch.randn(hist.shape[0], actor.sdf_in_dim, generator=g, device=hist.device)
    a1 = actor.act_inference(hist, phi)
    q0 = decode_joint_targets(a0, default_q_loco)
    q1 = decode_joint_targets(a1, default_q_loco)
  d = (q0 - q1).abs()
  mx, mn = float(d.max().item()), float(d.mean().item())
  return ConsistencyResult(
    name="joint_target_identity",
    max_abs=mx,
    mean_abs=mn,
    ok=mx <= max_abs,
    detail=f"q=q_default+{HOMIE_ACTION_SCALE}*a; gate max_abs<={max_abs}",
  )


def check_per_joint_mse(
  a_ref: torch.Tensor,
  a_ext: torch.Tensor,
  *,
  max_abs: float,
) -> ConsistencyResult:
  err = (a_ref - a_ext).abs()
  per = err.mean(dim=0)
  mx = float(err.max().item())
  detail = ", ".join(
    f"j{i}={float(per[i].item()):.2e}" for i in range(min(14, per.numel()))
  )
  return ConsistencyResult(
    name="per_joint_abs",
    max_abs=mx,
    mean_abs=float(err.mean().item()),
    ok=mx <= max_abs,
    detail=detail,
  )


def check_no_teacher_in_exec_path() -> ConsistencyResult:
  """Static audit: Stage-3.0 collector must not blend teacher into exec."""
  from pathlib import Path
  import inspect

  from homierl_mjlab.rl.stage3_him_inherit import collector_him

  src = Path(inspect.getfile(collector_him)).read_text(encoding="utf-8")
  banned = (
    "body_exec_mix",
    "safe_exec_body",
    "body_trust_region",
    "w_teacher",
    "teacher_exec",
  )
  hits = [b for b in banned if b in src]
  # Legacy BC symbols must not appear in the inherit collector.
  ok = len(hits) == 0
  return ConsistencyResult(
    name="no_teacher_exec_mix_in_collector",
    max_abs=float(len(hits)),
    mean_abs=float(len(hits)),
    ok=ok,
    detail=("clean" if ok else f"banned symbols present: {hits}"),
  )


def run_offline_stage30(
  cfg: Stage3HimInheritCfg | None = None,
  *,
  curr_cfg: CurriculumCfg | None = None,
) -> Stage30Report:
  """Tests 3 (identity) + static gates. Tests 1/2/4 need sim (see run_sim_*)."""
  cfg = cfg or Stage3HimInheritCfg()
  curr_cfg = curr_cfg or CurriculumCfg()
  max_abs = float(curr_cfg.action_max_abs_error)
  cfg.consistency_max_abs = max_abs
  report = Stage30Report(ok=True)

  # --- static: no teacher mix in inherit collector ---
  r_no_t = check_no_teacher_in_exec_path()
  report.tests.append(_result_dict(r_no_t))
  report.ok = report.ok and r_no_t.ok

  # --- offline remap + SDF identity (v2 test 3 core) ---
  out = run_stage30_stage31_checks(cfg)
  report.coverage = dict(out.get("coverage") or {})
  for r in out["results"]:
    # Rename legacy check names for v2 report clarity.
    d = _result_dict(r)
    if d["name"] == "sdf_identity":
      d["name"] = "test3_sdf_action_identity"
      d["ok"] = d["max_abs"] <= max_abs
    if d["name"] == "phase2_vs_remapped229":
      d["name"] = "test3_phase2_vs_remapped229"
    if d["name"] == "wrap_vs_him_act_inference":
      d["name"] = "test3_wrap_vs_base_him"
    report.tests.append(d)
    report.ok = report.ok and bool(d["ok"])

  # --- joint target identity ---
  ac, cov = load_him_from_phase2(
    cfg.stage2_checkpoint,
    one_step_obs=cfg.one_step_obs,
    num_actions=cfg.num_actions,
    actor_history_length=cfg.actor_history_length,
    device=cfg.device,
  )
  report.coverage["deploy"] = coverage_summary(cov)
  actor = HIMSdfExtendedActor(
    ac,
    sdf_in_dim=cfg.sdf_query_count,
    sdf_latent_dim=cfg.sdf_latent_dim,
    sdf_encoder_hidden=cfg.sdf_encoder_hidden,
    enable_sdf_extension=True,
  )
  actor.eval()
  g = torch.Generator(device=cfg.device)
  g.manual_seed(cfg.seed)
  hist = torch.randn(
    32, cfg.actor_history_length * cfg.one_step_obs, generator=g, device=cfg.device
  )
  # Synthetic default loco q (real env overrides in sim tests).
  default_q = torch.zeros(1, cfg.num_actions, device=cfg.device)
  r_jt = check_joint_target_identity(
    actor, hist, default_q_loco=default_q, max_abs=max_abs, seed=cfg.seed + 3
  )
  report.tests.append(_result_dict(r_jt))
  report.ok = report.ok and r_jt.ok

  with torch.no_grad():
    a_base = actor.forward_base(hist)
    a_ext = actor.act_inference(
      hist, torch.randn(32, actor.sdf_in_dim, generator=g, device=cfg.device)
    )
  r_pj = check_per_joint_mse(a_base, a_ext, max_abs=max_abs)
  report.tests.append(_result_dict(r_pj))
  report.ok = report.ok and r_pj.ok

  report.notes.append(
    "Stage-3.0 offline gates only. Sim tests 1/2/4 (phase-2 env baseline, "
    "phase-3 clean HIM, closed-loop extended HIM) require --sim."
  )
  report.notes.append(
    f"LOCO_JOINT_NAMES count={len(LOCO_JOINT_NAMES)} patterns; "
    f"action_scale={HOMIE_ACTION_SCALE}; one_step_phase3={HOMIE_ONE_STEP_OBS}; "
    "no obs normalizer in HIM ckpt."
  )
  report.unverified.extend(
    [
      "test1: Stage-2 env baseline metrics (needs Phase2 task + seed lock)",
      "test2: Stage-3 clean env HIM with IK on/off (needs play/eval loop)",
      "test4: multi-seed closed-loop stand/walk/squat fall_rate / ep_len",
      "Viser qualitative loco comparison vs Stage-2",
    ]
  )
  return report


def run_sim_closed_loop_eval(
  cfg: Stage3HimInheritCfg,
  *,
  num_envs: int = 4,
  steps: int = 200,
  enable_ik_attractor: bool = False,
  use_extended: bool = True,
  seeds: list[int] | None = None,
) -> dict[str, Any]:
  """Test 4 (and pieces of 2): extended/base HIM executes alone in Phase-3 clean.

  No teacher blend. Optional attractor for IK diversity (not required for stand).
  """
  from dataclasses import replace

  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector

  seeds = seeds or [int(cfg.seed)]
  all_stats: list[dict[str, float]] = []
  for seed in seeds:
    c = replace(
      cfg,
      seed=int(seed),
      num_envs=int(num_envs),
      body_action_noise_std=0.0,
      presence_prob=0.0,
      arm_attractor=bool(enable_ik_attractor),
      world_model_pretrain=False,
    )
    collector = HimInheritCollector(
      c,
      stage2_checkpoint=c.stage2_checkpoint,
      num_envs=num_envs,
      build_extended_actor=use_extended,
    )
    # Collect without writing large replay — use tiny buffer.
    replay = collector.make_replay(capacity=max(num_envs * (steps + 8), num_envs * 32))
    stats = collector.collect(replay, steps)
    # Fall proxy: count terminations written (non-timeout if available).
    term = float(replay.terminated[: replay.size].mean().item()) if replay.size else 0.0
    stats = dict(stats)
    stats["term_frac"] = term
    stats["seed"] = float(seed)
    all_stats.append(stats)
    # Free env if possible
    try:
      del collector
    except Exception:  # noqa: BLE001
      pass

  mean_ep = sum(s.get("mean_ep_len", 0.0) for s in all_stats) / max(1, len(all_stats))
  mean_term = sum(s.get("term_frac", 0.0) for s in all_stats) / max(1, len(all_stats))
  mean_body = sum(s.get("body_action_norm", 0.0) for s in all_stats) / max(
    1, len(all_stats)
  )
  return {
    "ok_ran": True,
    "use_extended": use_extended,
    "ik_attractor": enable_ik_attractor,
    "mean_ep_len": mean_ep,
    "mean_term_frac": mean_term,
    "mean_body_action_norm": mean_body,
    "per_seed": all_stats,
    "gate_note": (
      "Pass criteria vs Stage-2 baseline not auto-applied until test1 baseline "
      "is recorded; this run only proves independent HIM exec (no teacher mix)."
    ),
  }


def write_report(report: Stage30Report, path: str | Path) -> None:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
