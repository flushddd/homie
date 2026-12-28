#!/usr/bin/env python3
"""Play: verify Stage3 BPTT a_body(14) — EE Δp forced to 0.

Always sets ``HOMIE_PLAY_ORACLE_SUBGOAL=1`` (crate OFF, slow DLS, phase-3
remap). Twist velocity/height stay live in Viser; Enable waist target keeps
grasp goals (body mode no longer wipes them every step). Stage3 actor only
drives ``a_body``; ``a_ee`` is zeroed. Two modes:

  * ``body`` (default): ``a_ee=0``, arm chase OFF — loco / waist with twist +
    grasp goals from Viser.
  * ``body+ik``: ``p_sub:=p_goal``, Arm chase after waist target — whole-body
    quality of Stage3 a_body + DLS vs oracle (phase-2 loco + DLS).

Side-by-side Stage3 vs Stage2::

  .venv/bin/python scripts/play_stage3_abody_stability.py \\
    --bptt-checkpoint logs/.../model_10000.pt \\
    --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \\
    --compare-stage2 --mode body

  env0 = Stage3 a_body, env1 = Stage2 HIM teacher (same Viser cmds).

Examples::

  .venv/bin/python scripts/play_stage3_abody_stability.py \\
    --bptt-checkpoint logs/rsl_rl/homie_g1/phase3/model_200.pt

  # With arm IK (compare to play_stage3_oracle_subgoal.py):
  .venv/bin/python scripts/play_stage3_abody_stability.py \\
    --bptt-checkpoint logs/.../model_200.pt --mode body+ik

  # Teacher loco baseline under the same EE=0 setup:
  .venv/bin/python scripts/play_stage3_abody_stability.py \\
    --loco-source teacher --mode body+ik
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_BPTT = _ROOT / "logs/rsl_rl/homie_g1/phase3/model_200.pt"
_DEFAULT_STAGE2 = _ROOT / "logs/rsl_rl/homie_g1/phase2/model_18600.pt"


def _parse_wrapper(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
  p = argparse.ArgumentParser(
    description="Stage3 a_body stability play (wraps play_stage3_bptt.py)",
    allow_abbrev=False,
  )
  p.add_argument(
    "--mode",
    type=str,
    default="body",
    choices=("body", "body+ik"),
    help=(
      "body: a_ee=0, p_sub=palm, arm OFF (stability). "
      "body+ik: a_ee=0, p_sub=p_goal, Arm chase gated (vs oracle)."
    ),
  )
  p.add_argument(
    "--bptt-checkpoint",
    type=str,
    default="",
    help="Stage3 BPTT ckpt (default: logs/.../phase3/model_200.pt if present)",
  )
  p.add_argument(
    "--stage2-checkpoint",
    type=str,
    default="",
    help=(
      "Phase-2 HIM ckpt (teacher / env loco). Required with --compare-stage2; "
      f"default fallback {_DEFAULT_STAGE2.name}."
    ),
  )
  p.add_argument(
    "--compare-stage2",
    action="store_true",
    help=(
      "Two robots: env0=Stage3 (--bptt-checkpoint), "
      "env1=Stage2 (--stage2-checkpoint). Same standing/IK mode."
    ),
  )
  known, rest = p.parse_known_args(argv)
  return known, rest


def _has_flag(argv: list[str], name: str) -> bool:
  return name in argv or any(a.startswith(f"{name}=") for a in argv)


def main() -> int:
  # Must be set before play_stage3_bptt imports / builds Phase3 play_env_cfg.
  os.environ["HOMIE_PLAY_ORACLE_SUBGOAL"] = "1"

  known, rest = _parse_wrapper(sys.argv[1:])
  argv = list(rest)

  bptt = str(known.bptt_checkpoint or "").strip()
  if not bptt and not _has_flag(argv, "--bptt-checkpoint"):
    if "-h" not in argv and "--help" not in argv:
      if not _DEFAULT_BPTT.is_file():
        print(
          "usage: play_stage3_abody_stability.py "
          "--bptt-checkpoint <phase3/model_*.pt> "
          "[--stage2-checkpoint <phase2/model_*.pt>] "
          "[--compare-stage2] [--mode body|body+ik]\n"
          f"Missing default: {_DEFAULT_BPTT}",
          file=sys.stderr,
        )
        return 2
      bptt = str(_DEFAULT_BPTT)
  if bptt:
    argv = ["--bptt-checkpoint", bptt, *argv]

  stage2 = str(known.stage2_checkpoint or "").strip()
  if not stage2 and not _has_flag(argv, "--stage2-checkpoint"):
    if known.compare_stage2 or _DEFAULT_STAGE2.is_file():
      # Always useful; compare requires it. Single-robot play uses it as teacher.
      if _DEFAULT_STAGE2.is_file():
        stage2 = str(_DEFAULT_STAGE2)
      elif known.compare_stage2:
        print(
          "error: --compare-stage2 needs --stage2-checkpoint "
          f"(missing default {_DEFAULT_STAGE2})",
          file=sys.stderr,
        )
        return 2
  if stage2:
    argv = ["--stage2-checkpoint", stage2, *argv]

  if known.compare_stage2 and "--compare-stage2" not in argv:
    argv.append("--compare-stage2")

  if "--ee-mode" not in argv:
    argv.extend(["--ee-mode", "actor"])
  if "--loco-source" not in argv and not known.compare_stage2:
    argv.extend(["--loco-source", "actor"])
  if "--curriculum" not in argv:
    argv.extend(["--curriculum", "A"])

  mode = str(known.mode)
  # Strip conflicting flags if user passed them; wrapper owns EE pinning.
  strip = {"--body-only", "--zero-ee-delta"}
  cleaned: list[str] = []
  skip_next = False
  for i, a in enumerate(argv):
    if skip_next:
      skip_next = False
      continue
    if a in strip:
      continue
    if a == "--subgoal":
      skip_next = True
      continue
    if a.startswith("--subgoal="):
      continue
    cleaned.append(a)
  argv = cleaned

  if mode == "body":
    argv.append("--body-only")
    banner = (
      "[abody-play] mode=body | Stage3 a_body(14) | a_ee:=0 | arm chase OFF\n"
      "  Viser: twist (vx/vy/yaw/height) + Enable waist target (goals).\n"
      "  Crate OFF. Flies / banana ⇒ body head not ready.\n"
      "  Compare loco: --loco-source teacher  |  dual: --compare-stage2"
    )
  else:
    argv.extend(["--zero-ee-delta", "--subgoal", "goal"])
    banner = (
      "[abody-play] mode=body+ik | Stage3 a_body(14) | a_ee:=0 | p_sub:=p_goal\n"
      "  Viser: twist cmds + Enable waist → XYZ → Arm chase ON.\n"
      "  Expect quality near play_stage3_oracle_subgoal (phase-2 loco + DLS).\n"
      "  Teacher loco: --loco-source teacher  |  dual: --compare-stage2"
    )
  if known.compare_stage2:
    banner += (
      "\n  COMPARE: env0=S3(+trust) vs env1=S2 teacher; "
      "Twist cmds broadcast to both"
    )

  print(f"{banner}\n  → play_stage3_bptt.py {argv}")
  sys.argv = [str(_ROOT / "scripts/play_stage3_bptt.py"), *argv]
  runpy.run_path(str(_ROOT / "scripts/play_stage3_bptt.py"), run_name="__main__")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
