#!/usr/bin/env python3
"""Stage-3.0 / 3.1 play: inherited HIM body actor + realtime DLS IK.

Stage-3.0 uses the same Phase-3 oracle play path as
``play_stage3_oracle_subgoal.py`` (remapped phase-2 HIM, container OFF, EE
residual ignored, DLS chases grasp). That is the clean-env baseline: **no**
random SuperMimic ``body_net``, **no** teacher+student dual inference at
deploy — the loaded HIM *is* the body policy.

Stage-3.1 adds an offline-verified SDF residual that is identity at init
(``check_stage3_him_inherit.py``). Until WM/BPTT wiring lands, interactive
play still runs the base HIM (SDF branch contributes 0). Use ``--export`` to
save the extended actor checkpoint for later train/play.

Examples::

  # Stage-3.0 interactive (Viser)
  .venv/bin/python scripts/play_stage3_him_inherit.py --mode 3.0 \\
    --checkpoint-file logs/rsl_rl/homie_g1/phase2/model_18600.pt

  # Stage-3.1: consistency + export extended actor
  .venv/bin/python scripts/play_stage3_him_inherit.py --mode 3.1 --export \\
    --checkpoint-file logs/rsl_rl/homie_g1/phase2/model_18600.pt
"""

from __future__ import annotations

import argparse
import os
import sys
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


def _export_extended(ckpt: Path, out: Path, device: str) -> None:
  import torch

  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor
  from homierl_mjlab.rl.stage3_him_inherit.load_him import (
    coverage_summary,
    load_him_from_phase2,
  )

  cfg = Stage3HimInheritCfg(stage2_checkpoint=str(ckpt), device=device)
  ac, cov = load_him_from_phase2(
    ckpt,
    one_step_obs=cfg.one_step_obs,
    num_actions=cfg.num_actions,
    actor_history_length=cfg.actor_history_length,
    device=device,
  )
  print(coverage_summary(cov))
  actor = HIMSdfExtendedActor(
    ac,
    sdf_in_dim=cfg.sdf_query_count,
    sdf_latent_dim=cfg.sdf_latent_dim,
    sdf_encoder_hidden=cfg.sdf_encoder_hidden,
    enable_sdf_extension=True,
  )
  if cfg.freeze_old_actor:
    actor.freeze_old_actor(True)
  out.parent.mkdir(parents=True, exist_ok=True)
  payload = {
    "actor_type": "him_sdf_extended",
    "stage": "3.1",
    "stage2_checkpoint": str(ckpt),
    "cfg": {
      "one_step_obs": cfg.one_step_obs,
      "num_actions": cfg.num_actions,
      "actor_history_length": cfg.actor_history_length,
      "sdf_query_count": cfg.sdf_query_count,
      "sdf_latent_dim": cfg.sdf_latent_dim,
      "sdf_encoder_hidden": list(cfg.sdf_encoder_hidden),
      "arm_control": cfg.arm_control,
    },
    "model_state_dict": actor.state_dict(),
    "him_base_state_dict": ac.state_dict(),
    "coverage": {
      "old_one_step": cov.old_one_step,
      "old_actions": cov.old_actions,
      "new_one_step": cov.new_one_step,
      "new_actions": cov.new_actions,
      "coverage": cov.coverage,
      "remapped_keys": cov.remapped_keys,
      "missing_keys": cov.missing_keys,
    },
  }
  torch.save(payload, out)
  print(f"[export] wrote {out}")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("3.0", "3.1"), default="3.0")
  parser.add_argument(
    "--checkpoint-file",
    type=str,
    default="logs/rsl_rl/homie_g1/phase2/model_18600.pt",
  )
  parser.add_argument(
    "--export",
    action="store_true",
    help="Stage-3.1: save him_sdf_extended checkpoint after checks",
  )
  parser.add_argument(
    "--export-path",
    type=str,
    default="logs/stage3_him_inherit/him_sdf_extended_init.pt",
  )
  parser.add_argument("--device", type=str, default="cpu")
  parser.add_argument(
    "--skip-check",
    action="store_true",
    help="Skip offline consistency (not recommended)",
  )
  args, passthrough = parser.parse_known_args()

  try:
    ckpt = _resolve_ckpt(args.checkpoint_file)
  except FileNotFoundError:
    print(f"[fail] checkpoint not found: {args.checkpoint_file}", file=sys.stderr)
    return 2

  if not args.skip_check:
    from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
    from homierl_mjlab.rl.stage3_him_inherit.consistency import (
      run_stage30_stage31_checks,
    )

    cfg = Stage3HimInheritCfg(
      stage2_checkpoint=str(ckpt),
      device=args.device,
      enable_sdf_extension=(args.mode == "3.1" or args.export),
    )
    out = run_stage30_stage31_checks(cfg)
    for r in out["results"]:
      flag = "PASS" if r.ok else "FAIL"
      print(f"  [{flag}] {r.name}: max_abs={r.max_abs:.3e}")
    if not out["ok"]:
      print("[fail] consistency checks failed — refusing play/export", file=sys.stderr)
      return 1
    print("[ok] consistency checks passed")

  if args.export or args.mode == "3.1":
    _export_extended(ckpt, _ROOT / args.export_path, args.device)

  if args.mode == "3.1" and not any(
    a in passthrough for a in ("--viewer", "Mjlab-", "--num-envs")
  ):
    print(
      "[stage3.1] SDF extension is identity at init; interactive play uses "
      "the same remapped HIM as Stage-3.0 (oracle). Re-run with viewer args "
      "to open Viser, or use the exported checkpoint for later BPTT wiring."
    )
    if not passthrough:
      return 0

  # Stage-3.0 (and 3.1+viewer): oracle play = inherited HIM + DLS.
  os.environ["HOMIE_PLAY_ORACLE_SUBGOAL"] = "1"
  import homierl_mjlab  # noqa: F401

  argv = list(passthrough)
  if "--checkpoint-file" not in argv:
    argv = ["--checkpoint-file", str(ckpt), *argv]
  if not any(a.startswith("Mjlab-") for a in argv):
    argv = [
      "Mjlab-Homie-Flat-Unitree-G1-Phase3",
      "--num-envs",
      "1",
      "--viewer",
      "viser",
      *argv,
    ]
  print(
    f"[stage3_him_inherit] mode={args.mode} oracle play (HIM body + DLS IK)\n"
    f"  ckpt={ckpt}\n"
    f"  argv={argv}"
  )
  sys.argv = ["mjlab.scripts.play", *argv]
  from mjlab.scripts.play import main as play_main

  play_main()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
