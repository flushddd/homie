#!/usr/bin/env python3
"""Stage-3.0 play: tests 1 / 2 / 4 (visual inheritance check).

v2 §9.1 — no BC, no teacher action mix. Open Viser and compare loco by eye.

  test1  Stage-2 env + native phase-2 HIM (baseline)
  test2  Stage-3 clean + remapped HIM; Arm chase OFF=no IK load, ON=IK
  test4  Stage-3 clean + **extended** HIM (SDF identity at init) alone

Examples::

  .venv/bin/python scripts/play_stage3_0.py --test 1 \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt

  .venv/bin/python scripts/play_stage3_0.py --test 2 \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt

  .venv/bin/python scripts/play_stage3_0.py --test 4 \\
    --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt --device cuda:0
"""

from __future__ import annotations

import argparse
import os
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


def _clean_extra(extra: list[str]) -> list[str]:
  """Drop empty tokens from line-continuation typos (e.g. ``\\␠--checkpoint``)."""
  return [a for a in extra if a and a.strip()]


def _mjlab_play(task: str, ckpt: Path, *, oracle: bool, extra: list[str]) -> int:
  if oracle:
    os.environ["HOMIE_PLAY_ORACLE_SUBGOAL"] = "1"
  else:
    os.environ.pop("HOMIE_PLAY_ORACLE_SUBGOAL", None)
  import homierl_mjlab  # noqa: F401

  argv = [
    task,
    "--num-envs",
    "1",
    "--viewer",
    "viser",
    "--checkpoint-file",
    str(ckpt),
    *_clean_extra(extra),
  ]
  print(f"[stage3.0-play] mjlab.play argv={argv}")
  sys.argv = ["mjlab.scripts.play", *argv]
  from mjlab.scripts.play import main as play_main

  play_main()
  return 0


def play_test1(ckpt: Path, extra: list[str]) -> int:
  print(
    "[stage3.0 test1] Phase-2 env + native HIM (99/14)\n"
    "  Baseline: stand / walk (Twist) / squat (height) / waist bend.\n"
    "  No remap, no SDF, no Phase-3 IK."
  )
  return _mjlab_play(
    "Mjlab-Homie-Flat-Unitree-G1-Phase2",
    ckpt,
    oracle=False,
    extra=extra,
  )


def play_test2(ckpt: Path, extra: list[str]) -> int:
  print(
    "[stage3.0 test2] Phase-3 clean + remapped HIM (229/14 via runner)\n"
    "  Container OFF (oracle). EE residual off.\n"
    "  IK load isolation:\n"
    "    • Arm chase OFF  → upper body ~held (closer to phase-2 arms)\n"
    "    • Enable waist target → set XYZ → Arm chase ON → DLS IK load\n"
    "  Walk: Twist Enable → lin_vel_x (keep Arm chase OFF first)."
  )
  return _mjlab_play(
    "Mjlab-Homie-Flat-Unitree-G1-Phase3",
    ckpt,
    oracle=True,
    extra=extra,
  )


def play_test4(
  ckpt: Path,
  *,
  device: str,
  extra: list[str],
  actor_checkpoint: Path | None = None,
) -> int:
  """Extended HIM executes alone (Viser). Identity to base at init.

  Optional ``actor_checkpoint``: Stage-3.2 ``bptt_*.pt`` (``actor_state_dict``)
  for sim2sim of the BPTT student (still obstacle-free / container OFF).
  """
  del extra  # mjlab flags unused; custom viewer
  os.environ["HOMIE_PLAY_ORACLE_SUBGOAL"] = "1"

  import torch
  from mjlab.viewer import ViserPlayViewer
  from mjlab.viewer.base import VerbosityLevel

  from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
  from homierl_mjlab.rl.stage3_him_inherit.collector_him import HimInheritCollector

  actor_tag = (
    f"loaded 3.2 actor={actor_checkpoint}"
    if actor_checkpoint is not None
    else "phase-2 init (SDF identity)"
  )
  print(
    "[stage3.0 test4] Phase-3 clean + **extended** HIMSdfExtendedActor\n"
    "  No teacher mix / no BC. Container OFF (no obstacle avoidance yet).\n"
    f"  {actor_tag}\n"
    f"  device={device}"
  )

  # Peek ckpt for sdf_to_ee before building env/actor.
  sdf_to_ee = False
  payload_peek = None
  if actor_checkpoint is not None:
    payload_peek = torch.load(
      actor_checkpoint, map_location=device, weights_only=False
    )
    sdf_to_ee = bool(payload_peek.get("sdf_to_ee", False))
    sd_peek = payload_peek.get("actor_state_dict") or payload_peek.get(
      "model_state_dict"
    )
    if sd_peek is not None and any(k.startswith("ee_head.") for k in sd_peek):
      sdf_to_ee = True

  cfg = Stage3HimInheritCfg(
    stage2_checkpoint=str(ckpt),
    device=device,
    num_envs=1,
    body_action_noise_std=0.0,
    presence_prob=0.0,
    arm_attractor=False,
    enable_teacher_bc=False,
    world_model_pretrain=False,
    sdf_to_ee=sdf_to_ee,
    arm_reach_when_present=False,
  )
  collector = HimInheritCollector(
    cfg,
    stage2_checkpoint=str(ckpt),
    num_envs=1,
    play=True,
    build_extended_actor=True,
  )
  assert collector.extended is not None, "extended actor required for test4"
  if actor_checkpoint is not None:
    payload = payload_peek or torch.load(
      actor_checkpoint, map_location=device, weights_only=False
    )
    sd = payload.get("actor_state_dict") or payload.get("model_state_dict")
    if sd is None:
      raise KeyError(f"no actor weights in {actor_checkpoint}")
    missing, unexpected = collector.extended.load_state_dict(sd, strict=False)
    collector.extended.eval()
    print(
      f"[test4] loaded actor iter={payload.get('iteration')} "
      f"sdf_to_ee={int(sdf_to_ee)} "
      f"missing={len(missing)} unexpected={len(unexpected)}"
    )
  # Play: Arm chase gated (same as oracle). EE residual on when sdf_to_ee.
  collector.env._homie_play_arm_chase = False
  ee = collector.env.action_manager.get_term("ee_residual")
  if hasattr(ee, "_require_play_arm_chase"):
    ee._require_play_arm_chase = True
  if hasattr(ee, "_use_policy_delta"):
    ee._use_policy_delta = bool(sdf_to_ee)

  class _Adapter:
    def __init__(self, c: HimInheritCollector):
      self.collector = c
      self.vec = c.vec

    @property
    def unwrapped(self):
      return self.vec.unwrapped

    @property
    def num_envs(self) -> int:
      return int(self.vec.num_envs)

    @property
    def device(self):
      return self.vec.device

    @property
    def cfg(self):
      return self.vec.cfg

    def close(self) -> None:
      return self.vec.close()

    def get_observations(self):
      return self.vec.get_observations()

    def __getattr__(self, name: str):
      return getattr(self.vec, name)

    def reset(self):
      out = self.vec.reset()
      c = self.collector
      c._loco_need_fill[:] = True
      c.loco_hist.zero_()
      if hasattr(c.policy, "reset"):
        c.policy.reset()
      return out

    def step(self, actions):
      obs, rew, dones, extras = self.vec.step(actions)
      c = self.collector
      done_mask = (
        dones.bool()
        if torch.is_tensor(dones)
        else torch.as_tensor(dones, device=c.device).bool()
      )
      if bool(done_mask.any()):
        ids = done_mask.nonzero(as_tuple=False).flatten()
        c._loco_need_fill[ids] = True
        if hasattr(c.policy, "reset"):
          c.policy.reset(ids)
      return obs, rew, dones, extras

  class _ExtendedHimPolicy:
    """PolicyProtocol: HIM body (+ SDF EE residual when ``sdf_to_ee``)."""

    def __init__(self, c: HimInheritCollector, *, log_every: int = 50):
      self.c = c
      self.log_every = log_every
      self._step = 0

    def get_initial_actions(self):
      n = self.c.env.num_envs
      d = int(self.c.env.action_manager.total_action_dim)
      return torch.zeros(n, d, device=self.c.device)

    def __call__(self, obs_td):
      a_body = self.c._body_action(obs_td)
      a_ee = self.c._last_ee if getattr(self.c, "sdf_to_ee", False) else None
      act = self.c._pad_env_action(a_body, a_ee)
      self._step += 1
      if self.log_every > 0 and self._step % self.log_every == 0:
        print(
          f"[test4] step={self._step} "
          f"|a_body|={float(a_body.norm(dim=-1).mean()):.3f} "
          f"(extended HIM, no teacher)"
        )
      return act

  play_env = _Adapter(collector)
  policy = _ExtendedHimPolicy(collector)
  viewer = ViserPlayViewer(play_env, policy, verbosity=VerbosityLevel.INFO)
  print(
    "[test4] open Viser URL from mjlab\n"
    "  Walk: Twist Enable → lin_vel (Arm chase OFF)\n"
    "  Reach: Enable waist → XYZ → Arm chase ON\n"
    "  Obstacle avoidance NOT trained yet — keep Show container OFF."
  )
  viewer.run()
  return 0


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--test",
    choices=("1", "2", "4", "test1", "test2", "test4"),
    required=True,
    help="Which Stage-3.0 play check to run",
  )
  p.add_argument(
    "--checkpoint",
    "--checkpoint-file",
    dest="checkpoint",
    type=str,
    default="logs/rsl_rl/homie_g1/phase2/model_18600.pt",
  )
  p.add_argument(
    "--actor-checkpoint",
    type=str,
    default="",
    help="Optional Stage-3.2 bptt_*.pt (actor_state_dict) for sim2sim play",
  )
  p.add_argument("--device", type=str, default="cuda:0")
  args, passthrough = p.parse_known_args()

  try:
    ckpt = _resolve(args.checkpoint)
  except FileNotFoundError:
    print(f"[fail] checkpoint not found: {args.checkpoint}", file=sys.stderr)
    return 2

  actor_ckpt = None
  if str(args.actor_checkpoint).strip():
    try:
      actor_ckpt = _resolve(args.actor_checkpoint)
    except FileNotFoundError:
      print(
        f"[fail] actor checkpoint not found: {args.actor_checkpoint}",
        file=sys.stderr,
      )
      return 2

  passthrough = _clean_extra(passthrough)
  t = args.test.replace("test", "")
  if t == "1":
    return play_test1(ckpt, passthrough)
  if t == "2":
    return play_test2(ckpt, passthrough)
  if t == "4":
    return play_test4(
      ckpt,
      device=args.device,
      extra=passthrough,
      actor_checkpoint=actor_ckpt,
    )
  return 2


if __name__ == "__main__":
  raise SystemExit(main())
