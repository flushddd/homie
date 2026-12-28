"""Stage-3.0 / 3.1 consistency checks (no env required)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from homierl_mjlab.mdp.observations import HOMIE_ONE_STEP_OBS
from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor
from homierl_mjlab.rl.stage3_him_inherit.load_him import (
  LoadCoverage,
  coverage_summary,
  infer_ckpt_dims,
  load_him_from_phase2,
  pack_phase2_history_into_phase3,
)


@dataclass
class ConsistencyResult:
  name: str
  max_abs: float
  mean_abs: float
  ok: bool
  detail: str = ""


def _stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
  d = (a - b).abs()
  return float(d.max().item()), float(d.mean().item())


def check_base_matches_him_act_inference(
  actor: HIMSdfExtendedActor,
  hist: torch.Tensor,
) -> ConsistencyResult:
  """Wrapper ``forward_base`` == ``HIMActorCritic.act_inference``."""
  with torch.no_grad():
    a_wrap = actor.forward_base(hist)
    a_him = actor.base.act_inference(hist)
  mx, mn = _stats(a_wrap, a_him)
  ok = mx <= 1e-6
  return ConsistencyResult(
    name="wrap_vs_him_act_inference",
    max_abs=mx,
    mean_abs=mn,
    ok=ok,
    detail="forward_base must match HIMActorCritic.act_inference",
  )


def check_sdf_extension_identity(
  actor: HIMSdfExtendedActor,
  hist: torch.Tensor,
  *,
  max_abs: float,
  n_sdf_trials: int = 8,
  seed: int = 0,
) -> ConsistencyResult:
  """Any finite SDF input must match base before training (zero proj)."""
  if not actor.enable_sdf_extension:
    return ConsistencyResult(
      name="sdf_identity",
      max_abs=0.0,
      mean_abs=0.0,
      ok=True,
      detail="sdf extension disabled",
    )
  g = torch.Generator(device=hist.device)
  g.manual_seed(seed)
  with torch.no_grad():
    a0 = actor.forward_base(hist)
    worst = 0.0
    mean_acc = 0.0
    for i in range(n_sdf_trials):
      phi = torch.randn(
        hist.shape[0], actor.sdf_in_dim, generator=g, device=hist.device
      )
      # Mix scales incl. large finite values.
      phi = phi * (10.0 ** (i % 3))
      a1 = actor.act_inference(hist, phi)
      mx, mn = _stats(a0, a1)
      worst = max(worst, mx)
      mean_acc += mn
  mean_acc /= max(1, n_sdf_trials)
  ok = worst <= max_abs
  return ConsistencyResult(
    name="sdf_identity",
    max_abs=worst,
    mean_abs=mean_acc,
    ok=ok,
    detail=f"gate max_abs<={max_abs}",
  )


def check_phase2_vs_remapped_phase3(
  ckpt: str | Path,
  *,
  device: str = "cpu",
  hist_len: int = 6,
  batch: int = 16,
  seed: int = 0,
  max_abs: float = 1e-4,
) -> tuple[ConsistencyResult, LoadCoverage, LoadCoverage]:
  """Native phase-2 HIM vs remapped 229/14 on packed history.

  Packing zeros SDF/clearance/ee and drops container — remapped encoder columns
  for those channels are zero, so actions should match closely.
  """
  payload = torch.load(ckpt, map_location="cpu", weights_only=False)
  raw = payload["model_state_dict"]
  old_one, old_act = infer_ckpt_dims(raw, hist=hist_len)

  ac99, cov99 = load_him_from_phase2(
    ckpt,
    one_step_obs=old_one,
    num_actions=old_act,
    actor_history_length=hist_len,
    device=device,
  )
  ac229, cov229 = load_him_from_phase2(
    ckpt,
    one_step_obs=HOMIE_ONE_STEP_OBS,
    num_actions=14,
    actor_history_length=hist_len,
    device=device,
  )

  g = torch.Generator(device=device)
  g.manual_seed(seed)
  hist99 = torch.randn(batch, hist_len * old_one, generator=g, device=device)
  # Remap 99→229 drops container(10). Zero that trail on the phase-2 hist so
  # both networks see the same shared columns (proprio|a|grasp).
  if old_one == 99:
    frames = hist99.view(batch, hist_len, old_one)
    frames = frames.clone()
    frames[:, :, -10:] = 0.0
    hist99 = frames.reshape(batch, hist_len * old_one)
  hist229 = pack_phase2_history_into_phase3(
    hist99, hist_len=hist_len, old_one=old_one, old_act=old_act
  )

  with torch.no_grad():
    a99 = ac99.act_inference(hist99)
    a229 = ac229.act_inference(hist229)
  mx, mn = _stats(a99, a229)
  # Remap is exact for shared columns; FP noise only. Allow slightly looser gate
  # than SDF identity because packing drops container(10).
  ok = mx <= max_abs
  result = ConsistencyResult(
    name="phase2_vs_remapped229",
    max_abs=mx,
    mean_abs=mn,
    ok=ok,
    detail=(
      f"packed hist drops container; gate max_abs<={max_abs}. "
      f"cov99={cov99.coverage:.3f} cov229={cov229.coverage:.3f}"
    ),
  )
  return result, cov99, cov229


def run_stage30_stage31_checks(
  cfg: Stage3HimInheritCfg | None = None,
) -> dict:
  """Run Stage-3.0 remap + Stage-3.1 SDF identity checks."""
  cfg = cfg or Stage3HimInheritCfg()
  device = cfg.device
  ckpt = cfg.stage2_checkpoint

  out: dict = {"ok": True, "results": [], "coverage": {}}

  r_remap, cov99, cov229 = check_phase2_vs_remapped_phase3(
    ckpt,
    device=device,
    hist_len=cfg.actor_history_length,
    seed=cfg.seed,
  )
  out["results"].append(r_remap)
  out["coverage"]["phase2"] = coverage_summary(cov99)
  out["coverage"]["phase3_remap"] = coverage_summary(cov229)
  out["ok"] = out["ok"] and r_remap.ok

  ac, cov = load_him_from_phase2(
    ckpt,
    one_step_obs=cfg.one_step_obs,
    num_actions=cfg.num_actions,
    actor_history_length=cfg.actor_history_length,
    device=device,
  )
  out["coverage"]["deploy"] = coverage_summary(cov)

  actor = HIMSdfExtendedActor(
    ac,
    sdf_in_dim=cfg.sdf_query_count,
    sdf_latent_dim=cfg.sdf_latent_dim,
    sdf_encoder_hidden=cfg.sdf_encoder_hidden,
    enable_sdf_extension=cfg.enable_sdf_extension,
    sdf_to_ee=bool(getattr(cfg, "sdf_to_ee", False)),
    ee_dim=int(getattr(cfg, "ee_dim", 3)),
  )
  if cfg.freeze_old_actor:
    actor.freeze_old_actor(True)

  g = torch.Generator(device=device)
  g.manual_seed(cfg.seed + 1)
  hist = torch.randn(
    32,
    cfg.actor_history_length * cfg.one_step_obs,
    generator=g,
    device=device,
  )

  r_wrap = check_base_matches_him_act_inference(actor, hist)
  r_sdf = check_sdf_extension_identity(
    actor, hist, max_abs=float(cfg.consistency_max_abs), seed=cfg.seed + 2
  )
  out["results"].extend([r_wrap, r_sdf])
  out["ok"] = out["ok"] and r_wrap.ok and r_sdf.ok

  # Grad smoke: SDF branch must get non-zero grad (body proj or EE head).
  if actor.enable_sdf_extension and actor.sdf_encoder is not None:
    actor.train()
    hist_g = hist[:4].detach().requires_grad_(False)
    phi = torch.randn(4, actor.sdf_in_dim, device=device, requires_grad=False)
    if actor.sdf_to_ee and actor.ee_head is not None:
      # Zero-init EE → a_ee=0; use nonzero target so ∂L/∂W = (a-tgt)*z ≠ 0.
      a_ee = actor.forward_ee(phi)
      loss = ((a_ee - torch.ones_like(a_ee)) ** 2).mean()
      # goal_err path must also be wired (zeros is valid).
      _ = actor.forward_ee(phi, torch.zeros(phi.shape[0], 3, device=device))
      loss.backward()
      gnorm = (
        float(actor.ee_head.weight.grad.norm().item())
        if actor.ee_head.weight.grad is not None
        else 0.0
      )
      grad_name = "ee_head_grad_nonzero"
    else:
      a = actor(hist_g, phi)
      loss = (a**2).mean()
      loss.backward()
      gnorm = (
        float(actor.sdf_proj.weight.grad.norm().item())
        if actor.sdf_proj is not None and actor.sdf_proj.weight.grad is not None
        else 0.0
      )
      grad_name = "sdf_proj_grad_nonzero"
    grad_ok = gnorm > 0.0
    out["results"].append(
      ConsistencyResult(
        name=grad_name,
        max_abs=gnorm,
        mean_abs=gnorm,
        ok=grad_ok,
        detail="SDF/EE branch gradient should be non-zero",
      )
    )
    out["ok"] = out["ok"] and grad_ok
    actor.zero_grad(set_to_none=True)
    actor.eval()

  return out
