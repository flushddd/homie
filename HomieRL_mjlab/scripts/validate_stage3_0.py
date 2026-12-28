#!/usr/bin/env python3
"""Stage-3.0 Policy Inheritance Validation (v2 curriculum).

Runs gated inheritance checks. Does **not** start WM / BPTT training.
Fails hard if action identity or teacher-mix audits fail — do not work around
with BC or teacher action takeover.

Examples::

  # Offline gates (CPU)
  .venv/bin/python scripts/validate_stage3_0.py \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt

  # + closed-loop sim (extended HIM alone, no teacher mix)
  .venv/bin/python scripts/validate_stage3_0.py --sim \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --num-envs 4 --steps 250 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(_ROOT / "src"))


def _resolve(path: str) -> Path:
  p = Path(path)
  if p.is_file():
    return p
  alt = _ROOT / path
  if alt.is_file():
    return alt
  raise FileNotFoundError(path)


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--checkpoint",
    type=str,
    default="logs/rsl_rl/homie_g1/phase2/model_18600.pt",
  )
  p.add_argument("--device", type=str, default="cpu")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--max-abs", type=float, default=1e-5)
  p.add_argument(
    "--report",
    type=str,
    default="logs/stage3_him_inherit/stage30_report.json",
  )
  p.add_argument(
    "--sim",
    action="store_true",
    help="Run closed-loop Phase-3 clean eval (test4 partial)",
  )
  p.add_argument("--num-envs", type=int, default=4)
  p.add_argument("--steps", type=int, default=250)
  p.add_argument(
    "--ik-attractor",
    action="store_true",
    help="Enable small palm attractor during sim (IK load); default OFF for stand",
  )
  p.add_argument(
    "--seeds",
    type=str,
    default="",
    help="Comma-separated seeds for sim (default: --seed only)",
  )
  args = p.parse_args()

  try:
    ckpt = _resolve(args.checkpoint)
  except FileNotFoundError:
    print(f"[fail] checkpoint not found: {args.checkpoint}", file=sys.stderr)
    return 2

  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.curriculum import (
    CurriculumCfg,
    CurriculumController,
  )
  from homierl_mjlab.rl.stage3_him_inherit.stage30_validate import (
    run_offline_stage30,
    run_sim_closed_loop_eval,
    write_report,
  )

  cfg = Stage3HimInheritCfg(
    stage2_checkpoint=str(ckpt),
    device=args.device if not args.sim else args.device,
    seed=args.seed,
    consistency_max_abs=float(args.max_abs),
    enable_teacher_bc=False,
    freeze_old_actor=True,
    world_model_pretrain=False,
  )
  curr_cfg = CurriculumCfg(
    start_phase="3.0",
    auto_advance=False,
    action_max_abs_error=float(args.max_abs),
  )
  ctrl = CurriculumController(curr_cfg)

  print("[stage3.0] Policy Inheritance Validation (v2)")
  print(f"  checkpoint: {ckpt}")
  print(f"  device={cfg.device} max_abs={args.max_abs} auto_advance=False")

  report = run_offline_stage30(cfg, curr_cfg=curr_cfg)
  for t in report.tests:
    flag = "PASS" if t["ok"] else "FAIL"
    print(
      f"  [{flag}] {t['name']}: max_abs={t.get('max_abs', float('nan')):.3e}"
      + (f"  ({t.get('detail')})" if t.get("detail") else "")
    )

  if args.sim:
    if args.device.startswith("cpu"):
      print(
        "[warn] --sim on cpu may be slow; prefer --device cuda:0",
        file=sys.stderr,
      )
    cfg.device = args.device
    seeds = (
      [int(x) for x in args.seeds.split(",") if x.strip()]
      if args.seeds.strip()
      else [int(args.seed)]
    )
    print(
      f"[stage3.0] sim closed-loop: envs={args.num_envs} steps={args.steps} "
      f"seeds={seeds} ik_attractor={args.ik_attractor}"
    )
    sim = run_sim_closed_loop_eval(
      cfg,
      num_envs=int(args.num_envs),
      steps=int(args.steps),
      enable_ik_attractor=bool(args.ik_attractor),
      use_extended=True,
      seeds=seeds,
    )
    report.tests.append(
      {
        "name": "test4_closed_loop_extended_him",
        "ok": bool(sim.get("ok_ran")),
        "max_abs": float(sim.get("mean_term_frac", 0.0)),
        "mean_abs": float(sim.get("mean_ep_len", 0.0)),
        "detail": json.dumps(
          {
            "mean_ep_len": sim.get("mean_ep_len"),
            "mean_term_frac": sim.get("mean_term_frac"),
            "mean_body_action_norm": sim.get("mean_body_action_norm"),
            "ik_attractor": sim.get("ik_attractor"),
          }
        ),
      }
    )
    report.notes.append(sim.get("gate_note", ""))
    # Remove corresponding unverified if sim ran.
    report.unverified = [
      u
      for u in report.unverified
      if not u.startswith("test4:")
    ]
    report.unverified.append(
      "test4 vs Stage-2 baseline thresholds (need test1 baseline metrics)"
    )
    print(
      f"  [SIM] mean_ep_len={sim['mean_ep_len']:.1f} "
      f"term_frac={sim['mean_term_frac']:.4f} "
      f"body_norm={sim['mean_body_action_norm']:.3f}"
    )

  report_path = _ROOT / args.report
  write_report(report, report_path)
  ctrl.record_eval(report.to_dict(), passed=bool(report.ok))
  ctrl.save(report_path.with_name("curriculum_state.pt"))
  print(f"[stage3.0] wrote {report_path}")

  if report.notes:
    print("\nnotes:")
    for n in report.notes:
      if n:
        print(f"  - {n}")
  if report.unverified:
    print("\nunverified:")
    for u in report.unverified:
      print(f"  - {u}")

  if not report.ok:
    print(
      "\n[fail] Stage-3.0 inheritance validation FAILED — "
      "do not open WM/BPTT; do not add BC/teacher takeover.",
      file=sys.stderr,
    )
    return 1
  print("\n[ok] Stage-3.0 offline inheritance gates passed")
  if not args.sim:
    print(
      "  (sim metrics partial — for visual tests 1/2/4 use play_stage3_0.py)"
    )
  print(
    "\nPlay (Viser) — Stage-3.0 tests 1 / 2 / 4:\n"
    "  .venv/bin/python scripts/play_stage3_0.py --test 1 "
    f"--checkpoint {ckpt}\n"
    "  .venv/bin/python scripts/play_stage3_0.py --test 2 "
    f"--checkpoint {ckpt}\n"
    "  .venv/bin/python scripts/play_stage3_0.py --test 4 "
    f"--checkpoint {ckpt} --device cuda:0"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
