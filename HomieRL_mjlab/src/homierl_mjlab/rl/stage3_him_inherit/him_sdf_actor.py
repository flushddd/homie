"""Function-preserving HIM Actor + SDF branch (Stage-3.1 / 3.3).

Two modes:

* **Body inject** (legacy 3.1–3.3 mis-wire)::

      h0 = actor[0](feat) + sdf_proj(sdf_encoder(phi))
      a_body = actor[1:](h0)

  Zero-init ``sdf_proj`` ⇒ ``pi_3(h, phi) = pi_2(h)`` before training.

* **EE-only** (correct 3.3 grasp reach + avoidance)::

      a_body = actor(feat)          # frozen HIM, ignores phi
      a_ee   = ee_head(encoder(phi) ‖ (goal−palm))

  Loco never sees SDF. EE sees SDF (dodge when a box is sampled) and the
  base-frame reach error (always try to arrive).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from homierl_mjlab.rl.him.him_actor_critic import HIMActorCritic


def _mlp(in_dim: int, hidden: Sequence[int], out_dim: int) -> nn.Sequential:
  layers: list[nn.Module] = []
  d = in_dim
  for h in hidden:
    layers += [nn.Linear(d, h), nn.ELU()]
    d = h
  layers.append(nn.Linear(d, out_dim))
  return nn.Sequential(*layers)


class HIMSdfExtendedActor(nn.Module):
  """Deployable Stage-3 actor: inherited HIM + SDF → body inject and/or EE."""

  def __init__(
    self,
    base: HIMActorCritic,
    *,
    sdf_in_dim: int = 64,
    sdf_latent_dim: int = 32,
    sdf_encoder_hidden: Sequence[int] = (64, 64),
    enable_sdf_extension: bool = True,
    sdf_to_ee: bool = False,
    ee_dim: int = 3,
  ):
    super().__init__()
    if not isinstance(base.actor, nn.Sequential) or len(base.actor) < 2:
      raise TypeError("expected HIMActorCritic.actor as Sequential with ≥2 modules")
    first = base.actor[0]
    if not isinstance(first, nn.Linear):
      raise TypeError(f"actor[0] must be Linear, got {type(first)}")

    self.base = base
    self.num_actions = int(base.num_actions)
    self.num_one_step_obs = int(base.num_one_step_obs)
    self.actor_history_length = int(base.actor_history_length)
    self.actor_proprioceptive_obs_length = int(base.actor_proprioceptive_obs_length)
    self.dynamic_latent_dim = int(base.dynamic_latent_dim)
    self.enable_sdf_extension = bool(enable_sdf_extension)
    self.sdf_to_ee = bool(sdf_to_ee)
    self.ee_dim = int(ee_dim)
    self.sdf_in_dim = int(sdf_in_dim)
    self.sdf_latent_dim = int(sdf_latent_dim)
    self._hidden0 = int(first.out_features)

    self.sdf_encoder: nn.Module | None = None
    self.sdf_proj: nn.Linear | None = None
    self.ee_head: nn.Linear | None = None
    if self.enable_sdf_extension:
      dev = next(base.parameters()).device
      dt = next(base.parameters()).dtype
      self.sdf_encoder = _mlp(
        self.sdf_in_dim, tuple(sdf_encoder_hidden), self.sdf_latent_dim
      ).to(device=dev, dtype=dt)
      # Legacy body inject (unused when sdf_to_ee, kept for ckpt compat).
      self.sdf_proj = nn.Linear(
        self.sdf_latent_dim, self._hidden0, bias=False, device=dev, dtype=dt
      )
      nn.init.zeros_(self.sdf_proj.weight)
      if self.sdf_to_ee:
        # SDF latent + base-frame (goal − palm) so reach is observable.
        self.ee_head = nn.Linear(
          self.sdf_latent_dim + 3, self.ee_dim, bias=True, device=dev, dtype=dt
        )
        nn.init.zeros_(self.ee_head.weight)
        nn.init.zeros_(self.ee_head.bias)

  def _estimator_latents(
    self, obs_history: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Vel + dynamic latent. Matches base inference (estimator detaches)."""
    with torch.no_grad():
      vel, dynamic_latent = self.base.estimator(
        obs_history[:, 0 : self.actor_proprioceptive_obs_length]
      )
    return vel, dynamic_latent

  def old_features(self, obs_history: torch.Tensor) -> torch.Tensor:
    """HIM actor MLP input: last one-step ‖ vel ‖ z (no height path)."""
    if bool(getattr(self.base, "actor_use_height", False)):
      raise NotImplementedError("height / terrain encoder path not used for Homie G1")
    vel, dynamic_latent = self._estimator_latents(obs_history)
    feat = torch.cat(
      (obs_history[:, -self.num_one_step_obs :], vel, dynamic_latent),
      dim=-1,
    )
    return torch.nan_to_num(feat, nan=0.0, posinf=1e2, neginf=-1e2)

  def _actor_from_h0(self, h0: torch.Tensor) -> torch.Tensor:
    """Apply actor[1:] by index (Homie reuses one ELU instance)."""
    x = h0
    actor = self.base.actor
    for i in range(1, len(actor)):
      x = actor[i](x)
    return self.base._sanitize_action_mean(x)

  def _encode_phi(self, sdf_obs: torch.Tensor) -> torch.Tensor:
    assert self.sdf_encoder is not None
    phi = torch.nan_to_num(sdf_obs, nan=0.0, posinf=1.0, neginf=-1.0)
    if phi.shape[-1] != self.sdf_in_dim:
      raise ValueError(
        f"sdf_obs last dim {phi.shape[-1]} != sdf_in_dim {self.sdf_in_dim}"
      )
    return self.sdf_encoder(phi)

  def forward_base(self, obs_history: torch.Tensor) -> torch.Tensor:
    """Inherited HIM body (SDF branch ignored)."""
    feat = self.old_features(obs_history)
    h0 = self.base.actor[0](feat)
    return self._actor_from_h0(h0)

  def forward_ee(
    self,
    sdf_obs: torch.Tensor,
    goal_err: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """EE residual raw ``(B, ee_dim)`` from SDF + reach error."""
    if (
      not self.sdf_to_ee
      or self.sdf_encoder is None
      or self.ee_head is None
      or sdf_obs is None
    ):
      b = sdf_obs.shape[0] if sdf_obs is not None else 1
      dev = next(self.parameters()).device
      dt = next(self.parameters()).dtype
      return torch.zeros(b, self.ee_dim, device=dev, dtype=dt)
    z = self._encode_phi(sdf_obs)
    if goal_err is None:
      err = torch.zeros(z.shape[0], 3, device=z.device, dtype=z.dtype)
    else:
      err = torch.nan_to_num(goal_err, nan=0.0, posinf=1.0, neginf=-1.0)
      if err.shape[-1] != 3:
        raise ValueError(f"goal_err last dim {err.shape[-1]} != 3")
      err = err.clamp(-1.0, 1.0)
    return self.ee_head(torch.cat((z, err), dim=-1))

  def forward(
    self,
    obs_history: torch.Tensor,
    sdf_obs: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Body actions ``(B, num_actions)``.

    ``sdf_to_ee``: always pure HIM body (phi ignored for loco).
    Legacy: optional SDF inject into h0.
    """
    feat = self.old_features(obs_history)
    h0 = self.base.actor[0](feat)
    if (
      (not self.sdf_to_ee)
      and self.enable_sdf_extension
      and self.sdf_encoder is not None
      and self.sdf_proj is not None
      and sdf_obs is not None
    ):
      z = self._encode_phi(sdf_obs)
      h0 = h0 + self.sdf_proj(z)
    return self._actor_from_h0(h0)

  def act_inference(
    self,
    obs_history: torch.Tensor,
    sdf_obs: torch.Tensor | None = None,
  ) -> torch.Tensor:
    return self.forward(obs_history, sdf_obs)

  def act_body_ee(
    self,
    obs_history: torch.Tensor,
    sdf_obs: torch.Tensor | None = None,
    goal_err: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a_body, a_ee_raw)`` for Stage-3.3 EE reach + avoidance."""
    body = self.forward(obs_history, sdf_obs)
    if sdf_obs is None:
      ee = torch.zeros(
        body.shape[0],
        self.ee_dim,
        device=body.device,
        dtype=body.dtype,
      )
    else:
      ee = self.forward_ee(sdf_obs, goal_err)
    return body, ee

  def freeze_old_actor(self, freeze: bool = True) -> None:
    """Freeze inherited HIM trunk; keep SDF/EE branch trainable when freezing."""
    for p in self.base.parameters():
      p.requires_grad = not freeze
    if self.sdf_to_ee and self.sdf_proj is not None:
      # Unused body inject must stay frozen so it cannot steal grads.
      for p in self.sdf_proj.parameters():
        p.requires_grad = False
    if freeze:
      for p in self.sdf_parameters():
        p.requires_grad = True
    elif self.sdf_to_ee and self.sdf_proj is not None:
      for p in self.sdf_proj.parameters():
        p.requires_grad = False

  def sdf_parameters(self):
    """Trainable SDF params (encoder + EE head, or legacy body proj)."""
    if self.sdf_encoder is not None:
      yield from self.sdf_encoder.parameters()
    if self.sdf_to_ee:
      if self.ee_head is not None:
        yield from self.ee_head.parameters()
      # Do not train unused body inject when EE-only.
      return
    if self.sdf_proj is not None:
      yield from self.sdf_proj.parameters()

  def old_parameters(self):
    yield from self.base.parameters()
