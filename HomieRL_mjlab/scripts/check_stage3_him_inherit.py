#!/usr/bin/env python3
"""Stage-3.0 / 3.1 consistency checks for HIM inheritance + SDF extension.

Does not require MuJoCo / GPU. Loads the phase-2 checkpoint, remaps to the
Phase-3 observation width, wraps with a zero-init SDF projection, and verifies
function preservation.

Example::

  cd HomieRL_mjlab
  .venv/bin/python scripts/check_stage3_him_inherit.py \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
  sys.path.insert(0, str(_ROOT / "src"))


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--checkpoint",
    type=str,
    default="logs/rsl_rl/homie_g1/phase2/model_18600.pt",
  )
  p.add_argument("--device", type=str, default="cpu")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument(
    "--max-abs",
    type=float,
    default=1e-5,
    help="SDF identity gate (FP32)",
  )
  p.add_argument(
    "--no-sdf",
    action="store_true",
    help="Stage-3.0 only: skip SDF extension checks",
  )
  args = p.parse_args()

  ckpt = Path(args.checkpoint)
  if not ckpt.is_file():
    # Allow cwd-relative from repo root or HomieRL_mjlab.
    alt = _ROOT / args.checkpoint
    if alt.is_file():
      ckpt = alt
    else:
      print(f"[fail] checkpoint not found: {args.checkpoint}", file=sys.stderr)
      return 2

  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.consistency import (
    run_stage30_stage31_checks,
  )

  cfg = Stage3HimInheritCfg(
    stage2_checkpoint=str(ckpt),
    device=args.device,
    seed=args.seed,
    consistency_max_abs=float(args.max_abs),
    enable_sdf_extension=not bool(args.no_sdf),
  )
  print("[stage3_him_inherit] running Stage-3.0 / 3.1 checks")
  print(f"  checkpoint: {cfg.stage2_checkpoint}")
  print(f"  device={cfg.device} sdf_ext={cfg.enable_sdf_extension}")

  out = run_stage30_stage31_checks(cfg)
  for name, text in out.get("coverage", {}).items():
    print(f"\n--- coverage:{name} ---")
    print(text)
  print("\n--- results ---")
  for r in out["results"]:
    flag = "PASS" if r.ok else "FAIL"
    print(
      f"  [{flag}] {r.name}: max_abs={r.max_abs:.3e} mean_abs={r.mean_abs:.3e}"
      + (f"  ({r.detail})" if r.detail else "")
    )

  if not out["ok"]:
    print("\n[fail] Stage-3.0/3.1 consistency checks failed", file=sys.stderr)
    return 1
  print("\n[ok] Stage-3.0/3.1 consistency checks passed")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
