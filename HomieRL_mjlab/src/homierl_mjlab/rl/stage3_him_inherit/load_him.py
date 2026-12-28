"""Load Stage-2 HIM into a Stage-3-shaped ``HIMActorCritic`` with coverage report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from homierl_mjlab.mdp.observations import (
  HOMIE_ACTION_OBS_DIM,
  HOMIE_CLEARANCE_DIM,
  HOMIE_EE_ERR_DIM,
  HOMIE_GRASP_DIM,
  HOMIE_ONE_STEP_OBS,
  HOMIE_PROPRIO_DIM,
  HOMIE_SDF_DIM,
)
from homierl_mjlab.rl.him.him_actor_critic import HIMActorCritic
from homierl_mjlab.rl.him_runner import HomieOnPolicyRunner


@dataclass
class LoadCoverage:
  """Explicit remap / load accounting (never silent)."""

  checkpoint: str
  old_one_step: int
  old_actions: int
  new_one_step: int
  new_actions: int
  loaded_keys: list[str]
  missing_keys: list[str]
  unexpected_keys: list[str]
  remapped_keys: list[str]
  coverage: float  # loaded / target param tensors

  def assert_ok(self, *, min_coverage: float = 0.95) -> None:
    if self.missing_keys:
      raise RuntimeError(
        "HIM load missing keys (refusing silent skip):\n  "
        + "\n  ".join(self.missing_keys)
      )
    if self.coverage < min_coverage:
      raise RuntimeError(
        f"HIM load coverage {self.coverage:.3f} < {min_coverage} "
        f"(loaded={len(self.loaded_keys)}, target params incomplete)"
      )


def infer_ckpt_dims(state_dict: dict[str, torch.Tensor], *, hist: int = 6) -> tuple[int, int]:
  """Return ``(one_step_obs, num_actions)`` from a phase-1/2 HIM state dict."""
  if "std" not in state_dict:
    raise KeyError("checkpoint model_state_dict missing 'std'")
  num_actions = int(state_dict["std"].shape[0])
  enc = state_dict.get("estimator.encoder.0.weight")
  if enc is None or enc.ndim != 2:
    raise KeyError("checkpoint missing estimator.encoder.0.weight")
  if hist <= 0 or enc.shape[1] % hist != 0:
    raise ValueError(f"cannot infer one_step from encoder in={enc.shape[1]} hist={hist}")
  return int(enc.shape[1] // hist), num_actions


def build_him_actor_critic(
  *,
  one_step_obs: int,
  num_actions: int,
  actor_history_length: int = 6,
  one_step_critic_obs: int | None = None,
  critic_history_length: int = 1,
  actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
  critic_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
  device: str | torch.device = "cpu",
) -> HIMActorCritic:
  """Construct an empty HIM matching target obs/action widths."""
  hist_a = int(actor_history_length)
  hist_c = int(critic_history_length)
  one_c = int(one_step_critic_obs if one_step_critic_obs is not None else one_step_obs + 3)
  ac = HIMActorCritic(
    num_actor_obs=one_step_obs * hist_a,
    num_critic_obs=one_c * hist_c,
    num_one_step_obs=one_step_obs,
    num_one_step_critic_obs=one_c,
    actor_history_length=hist_a,
    critic_history_length=hist_c,
    num_actions=num_actions,
    actor_hidden_dims=list(actor_hidden_dims),
    critic_hidden_dims=list(critic_hidden_dims),
  )
  return ac.to(device)


def _remap_helper(ac: HIMActorCritic) -> HomieOnPolicyRunner:
  """Bind remap methods without constructing a full runner / env."""
  helper = HomieOnPolicyRunner.__new__(HomieOnPolicyRunner)
  helper.alg = SimpleNamespace(actor_critic=ac)
  helper.cfg = {"him": {"phase": 3}}
  helper.device = next(ac.parameters()).device
  return helper


def infer_hidden_dims_from_ckpt(
  state_dict: dict[str, torch.Tensor],
  *,
  prefix: str = "actor",
) -> list[int]:
  """Infer MLP hidden sizes from ``{prefix}.{i}.weight`` Linear stack."""
  # Indices of Linear modules in Sequential(Linear, Act, Linear, Act, ..., Linear).
  idxs = sorted(
    int(k.split(".")[1])
    for k in state_dict
    if k.startswith(f"{prefix}.") and k.endswith(".weight") and k.count(".") == 2
  )
  if len(idxs) < 2:
    raise KeyError(f"cannot infer {prefix} hidden dims from checkpoint")
  # All but last Linear are hidden layers; weight shape (out, in).
  hiddens: list[int] = []
  for i in idxs[:-1]:
    w = state_dict[f"{prefix}.{i}.weight"]
    hiddens.append(int(w.shape[0]))
  return hiddens


def load_him_from_phase2(
  checkpoint: str | Path,
  *,
  one_step_obs: int = HOMIE_ONE_STEP_OBS,
  num_actions: int = 14,
  actor_history_length: int = 6,
  one_step_critic_obs: int | None = None,
  actor_hidden_dims: tuple[int, ...] | list[int] | None = None,
  critic_hidden_dims: tuple[int, ...] | list[int] | None = None,
  device: str | torch.device = "cpu",
  min_coverage: float = 0.95,
) -> tuple[HIMActorCritic, LoadCoverage]:
  """Build target HIM, remap phase-2 weights, load with coverage report.

  When ``num_actions=14`` and ``one_step_obs=229``, EE action rows are not
  created; only the Stage-2 body head is inherited (README: no EE RL dims).
  """
  path = Path(checkpoint)
  if not path.is_file():
    raise FileNotFoundError(path)

  payload = torch.load(path, map_location="cpu", weights_only=False)
  if "model_state_dict" not in payload:
    raise KeyError(f"{path} missing model_state_dict")
  raw_sd: dict[str, torch.Tensor] = payload["model_state_dict"]
  old_one, old_act = infer_ckpt_dims(raw_sd, hist=actor_history_length)

  if actor_hidden_dims is None:
    actor_hidden_dims = infer_hidden_dims_from_ckpt(raw_sd, prefix="actor")
  if critic_hidden_dims is None:
    critic_hidden_dims = infer_hidden_dims_from_ckpt(raw_sd, prefix="critic")

  if one_step_critic_obs is None:
    # Prefer critic width from ckpt when staying on phase-2 dims.
    cw = raw_sd.get("critic.0.weight")
    if one_step_obs == old_one and cw is not None and cw.ndim == 2:
      one_step_critic_obs = int(cw.shape[1])
    else:
      one_step_critic_obs = int(one_step_obs + 3)

  ac = build_him_actor_critic(
    one_step_obs=one_step_obs,
    num_actions=num_actions,
    actor_history_length=actor_history_length,
    one_step_critic_obs=one_step_critic_obs,
    actor_hidden_dims=actor_hidden_dims,
    critic_hidden_dims=critic_hidden_dims,
    device=device,
  )
  target_sd = ac.state_dict()
  helper = _remap_helper(ac)

  remapped_keys: list[str] = []
  need_expand = any(
    k in raw_sd and raw_sd[k].shape != target_sd[k].shape for k in target_sd if k in raw_sd
  )
  if need_expand:
    mapped = helper._expand_phase1_to_phase2_state_dict(raw_sd)
    for k, v in mapped.items():
      if k in raw_sd and raw_sd[k].shape != v.shape:
        remapped_keys.append(k)
    load_sd = mapped
  else:
    load_sd = {k: v for k, v in raw_sd.items() if k in target_sd}

  # If target actions < ckpt actions (should not happen), truncate heads.
  # If target actions == old but expand created 17-wide tensors elsewhere, trim.
  trimmed: dict[str, torch.Tensor] = {}
  for k, v in load_sd.items():
    if k not in target_sd:
      continue
    dst = target_sd[k]
    if v.shape == dst.shape:
      trimmed[k] = v
      continue
    # Action-head / std trim when building 14-act net from a 17-expand path.
    if k == "std" and v.ndim == 1 and v.shape[0] > dst.shape[0]:
      trimmed[k] = v[: dst.shape[0]].clone()
      remapped_keys.append(k)
      continue
    if (
      k.startswith("actor.")
      and k.endswith("weight")
      and v.ndim == 2
      and v.shape[0] > dst.shape[0]
      and v.shape[1] == dst.shape[1]
    ):
      trimmed[k] = v[: dst.shape[0]].clone()
      remapped_keys.append(k)
      continue
    if (
      k.startswith("actor.")
      and k.endswith("bias")
      and v.ndim == 1
      and v.shape[0] > dst.shape[0]
    ):
      trimmed[k] = v[: dst.shape[0]].clone()
      remapped_keys.append(k)
      continue
    raise RuntimeError(
      f"unresolved shape for {k}: ckpt/remap {tuple(v.shape)} vs target {tuple(dst.shape)}"
    )

  # PyTorch: returns ``_IncompatibleKeys(missing_keys, unexpected_keys)``.
  result = ac.load_state_dict(trimmed, strict=False)
  missing_keys = list(result.missing_keys)
  unexpected_keys = list(result.unexpected_keys)

  loaded_keys = sorted(trimmed.keys())
  coverage = float(len(loaded_keys)) / max(1, len(target_sd))
  report = LoadCoverage(
    checkpoint=str(path),
    old_one_step=old_one,
    old_actions=old_act,
    new_one_step=int(one_step_obs),
    new_actions=int(num_actions),
    loaded_keys=loaded_keys,
    missing_keys=missing_keys,
    unexpected_keys=unexpected_keys,
    remapped_keys=sorted(set(remapped_keys)),
    coverage=coverage,
  )
  report.assert_ok(min_coverage=min_coverage)
  ac.eval()
  return ac, report


def phase3_obs_layout() -> dict[str, int]:
  """Documented Phase-3 one-step slices."""
  return {
    "proprio": HOMIE_PROPRIO_DIM,
    "actions": HOMIE_ACTION_OBS_DIM,
    "grasp": HOMIE_GRASP_DIM,
    "sdf": HOMIE_SDF_DIM,
    "clearance": HOMIE_CLEARANCE_DIM,
    "ee_err": HOMIE_EE_ERR_DIM,
    "one_step": HOMIE_ONE_STEP_OBS,
  }


def pack_phase2_frame_into_phase3(
  frame99: torch.Tensor,
  *,
  old_act: int = 14,
) -> torch.Tensor:
  """Embed a phase-2 one-step frame into a zero-padded phase-3 229-D frame.

  Copies proprio, overlapping actions, grasp; leaves SDF/clearance/ee_err = 0.
  Drops phase-2 container(10).
  """
  if frame99.shape[-1] != 99:
    raise ValueError(f"expected phase-2 frame dim 99, got {frame99.shape[-1]}")
  proprio = HOMIE_PROPRIO_DIM
  grasp = HOMIE_GRASP_DIM
  out = frame99.new_zeros(frame99.shape[:-1] + (HOMIE_ONE_STEP_OBS,))
  out[..., :proprio] = frame99[..., :proprio]
  a_copy = min(old_act, HOMIE_ACTION_OBS_DIM)
  out[..., proprio : proprio + a_copy] = frame99[..., proprio : proprio + a_copy]
  # phase-2: proprio | a14 | grasp7 | container10
  src_g = proprio + old_act
  dst_g = proprio + HOMIE_ACTION_OBS_DIM
  out[..., dst_g : dst_g + grasp] = frame99[..., src_g : src_g + grasp]
  return out


def pack_phase2_history_into_phase3(
  hist: torch.Tensor,
  *,
  hist_len: int = 6,
  old_one: int = 99,
  old_act: int = 14,
) -> torch.Tensor:
  """``(B, hist*99) → (B, hist*229)`` with per-frame packing."""
  if hist.shape[-1] != hist_len * old_one:
    raise ValueError(
      f"hist last dim {hist.shape[-1]} != {hist_len}*{old_one}"
    )
  frames = hist.reshape(hist.shape[0], hist_len, old_one)
  packed = [pack_phase2_frame_into_phase3(frames[:, t], old_act=old_act) for t in range(hist_len)]
  return torch.stack(packed, dim=1).reshape(hist.shape[0], hist_len * HOMIE_ONE_STEP_OBS)


def coverage_summary(report: LoadCoverage) -> str:
  lines = [
    f"checkpoint: {report.checkpoint}",
    f"dims: {report.old_one_step}/{report.old_actions} → "
    f"{report.new_one_step}/{report.new_actions}",
    f"coverage: {report.coverage:.4f} ({len(report.loaded_keys)} keys loaded)",
    f"remapped: {len(report.remapped_keys)}",
    f"missing: {report.missing_keys or '[]'}",
    f"unexpected: {report.unexpected_keys or '[]'}",
  ]
  return "\n".join(lines)
