"""Stage-3.1 world-model pretrainer (actor frozen).

Reuses ``WorldModel`` + ``EpisodeReplay`` from ``stage3_bptt`` without opening
actor / critic BPTT. Pose-primary gates (q/root/palm); qd down-weighted in loss.
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from homierl_mjlab.rl.stage3_bptt.networks import WorldModel
from homierl_mjlab.rl.stage3_bptt.replay import EpisodeReplay
from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg


def _finite(t: torch.Tensor) -> bool:
  return bool(torch.isfinite(t).all().item())


def _params_finite(module: nn.Module) -> bool:
  for p in module.parameters():
    if not torch.isfinite(p).all():
      return False
  return True


def _math_isfinite(x: float) -> bool:
  return bool(math.isfinite(x))


class HimWorldModelTrainer:
  """WM-only optimizer for Stage-3.1."""

  def __init__(
    self,
    cfg: Stage3HimInheritCfg,
    *,
    state_dim: int,
    control_dim: int,
    goal_dim: int = 3,
    geom_dim: int = 10,
    n_joints: int | None = None,
  ):
    self.cfg = cfg
    self.device = torch.device(cfg.device)
    self.state_dim = int(state_dim)
    self.control_dim = int(control_dim)
    self.goal_dim = int(goal_dim)
    self.geom_dim = int(geom_dim)
    self.ctx_dim = self.goal_dim + self.geom_dim
    # Packed state: q|qd|root_pos3|quat4|lin3|ang3|palm3
    self.n_joints = int(n_joints) if n_joints is not None else (self.state_dim - 16) // 2
    self.wm = WorldModel(
      self.state_dim,
      self.control_dim,
      ctx_dim=self.ctx_dim,
      hidden=tuple(cfg.wm_hidden),
      residual_clip=float(cfg.wm_residual_clip),
    ).to(self.device)
    self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=float(cfg.wm_lr))
    self.iteration = 0
    self.best_h_rmse = float("inf")
    self.best_pose_h_rmse = float("inf")
    self.best_dyn_h_rmse = float("inf")
    self.pose_streak = 0
    self._state_weight = self._build_state_weight()

  def _build_state_weight(self) -> torch.Tensor:
    """Per-dim weights matching ``pack_robot_state`` layout."""
    cfg = self.cfg
    nj = self.n_joints
    w = torch.ones(self.state_dim, device=self.device)
    # q | qd | root_pos3 | quat4 | lin3 | ang3 | palm3
    i = 0
    w[i : i + nj] = float(cfg.wm_w_q)
    i += nj
    w[i : i + nj] = float(cfg.wm_w_qd)
    i += nj
    w[i : i + 3] = float(cfg.wm_w_root)
    w[i + 2] = float(cfg.wm_w_root_z)  # height channel
    i += 3
    w[i : i + 4] = float(cfg.wm_w_quat)
    i += 4
    w[i : i + 3] = float(cfg.wm_w_lin)
    i += 3
    w[i : i + 3] = float(cfg.wm_w_ang)
    i += 3
    w[i : i + 3] = float(cfg.wm_w_palm)
    return w

  def _pose_slices(self, err: torch.Tensor) -> torch.Tensor:
    """Concatenate q | root_pos | palm error channels."""
    nj = self.n_joints
    q_e = err[..., :nj]
    root_e = err[..., 2 * nj : 2 * nj + 3]
    palm_e = err[..., -3:]
    return torch.cat((q_e, root_e, palm_e), dim=-1)

  def _dyn_slices(self, err: torch.Tensor) -> torch.Tensor:
    """Vel / height / quat errors for track-ready dynamics."""
    nj = self.n_joints
    root_z = err[..., 2 * nj + 2 : 2 * nj + 3]
    quat = err[..., 2 * nj + 3 : 2 * nj + 7]
    lin = err[..., 2 * nj + 7 : 2 * nj + 10]
    ang = err[..., 2 * nj + 10 : 2 * nj + 13]
    return torch.cat((lin, ang, root_z, quat), dim=-1)

  def _horizon_weights(self, horizon: int) -> torch.Tensor:
    """Linear ramp so late multi-step errors dominate (matches 3.2 imag use)."""
    h = max(1, int(horizon))
    boost = max(float(self.cfg.wm_horizon_late_boost), 1.0)
    if h == 1:
      return torch.ones(1, device=self.device)
    t = torch.linspace(0.0, 1.0, h, device=self.device)
    w = 1.0 + (boost - 1.0) * t
    return w / w.mean().clamp_min(1e-6)

  def _weighted_huber(
    self, pred_s: torch.Tensor, target: torch.Tensor
  ) -> torch.Tensor:
    cfg = self.cfg
    raw = F.huber_loss(
      pred_s, target, delta=float(cfg.wm_huber_delta), reduction="none"
    )
    w = self._state_weight.view(1, 1, -1)
    step_w = self._horizon_weights(raw.shape[1]).view(1, -1, 1)
    return (raw * w * step_w).mean()

  def _rollout_pred(
    self, replay: EpisodeReplay, *, batch: int | None = None
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample windows and roll WM; returns ``pred_s, target, ctx``."""
    cfg = self.cfg
    b = int(batch if batch is not None else cfg.wm_batch)
    windows = replay.sample_contiguous_windows(
      b, cfg.wm_window, num_envs_hint=replay.num_envs
    )
    states, controls, *_rest = windows
    goals = windows[5]
    geoms = windows[6]
    states = torch.nan_to_num(states)
    controls = torch.nan_to_num(controls)
    goals = torch.nan_to_num(goals)
    geoms = torch.nan_to_num(geoms)
    ctx = torch.cat((goals, geoms), dim=-1)
    pred = []
    s = states[:, 0]
    for t in range(cfg.wm_window):
      s = self.wm(s, controls[:, t], ctx)
      pred.append(s)
    pred_s = torch.stack(pred, dim=1)
    target = states[:, 1:]
    return pred_s, target, ctx

  def _metrics_from_pred(
    self, pred_s: torch.Tensor, target: torch.Tensor, *, update_streak: bool = False
  ) -> dict[str, float]:
    cfg = self.cfg
    loss = self._weighted_huber(pred_s, target)
    metrics: dict[str, float] = {"wm_loss": float(loss.detach().item())}
    metrics.update(self._error_breakdown(pred_s, target))

    err = pred_s - target
    e1 = err[:, :1].pow(2).mean().sqrt()
    eh = err.pow(2).mean().sqrt()
    metrics["wm_rmse_1"] = float(e1.item())
    metrics["wm_rmse_h"] = float(eh.item())

    pose_err = self._pose_slices(err)
    pose_e1 = pose_err[:, :1].pow(2).mean().sqrt()
    pose_eh = pose_err.pow(2).mean().sqrt()
    metrics["wm_rmse_pose_1"] = float(pose_e1.item())
    metrics["wm_rmse_pose_h"] = float(pose_eh.item())

    dyn_err = self._dyn_slices(err)
    dyn_e1 = dyn_err[:, :1].pow(2).mean().sqrt()
    dyn_eh = dyn_err.pow(2).mean().sqrt()
    metrics["wm_rmse_dyn_1"] = float(dyn_e1.item())
    metrics["wm_rmse_dyn_h"] = float(dyn_eh.item())

    # Pose gate (geometry) + dyn gate (vel/height/quat for track BPTT).
    pose_ok = (
      metrics["wm_rmse_q"] <= cfg.wm_max_q_rmse
      and metrics["wm_rmse_root"] <= cfg.wm_max_root_rmse
      and metrics["wm_rmse_palm"] <= cfg.wm_max_palm_rmse
      and metrics["wm_rmse_pose_1"] <= cfg.wm_max_pose_step_rmse
      and metrics["wm_rmse_pose_h"] <= cfg.wm_max_pose_h_rmse
    )
    dyn_ok = (
      metrics["wm_rmse_lin"] <= cfg.wm_max_lin_rmse
      and metrics["wm_rmse_ang"] <= cfg.wm_max_ang_rmse
      and metrics["wm_rmse_height"] <= cfg.wm_max_height_rmse
      and metrics["wm_rmse_quat"] <= cfg.wm_max_quat_rmse
      and metrics["wm_rmse_dyn_1"] <= cfg.wm_max_dyn_step_rmse
      and metrics["wm_rmse_dyn_h"] <= cfg.wm_max_dyn_h_rmse
    )
    ready_ok = pose_ok and dyn_ok
    metrics["wm_ready_pose"] = float(pose_ok)
    metrics["wm_ready_dyn"] = float(dyn_ok)

    # Legacy full-state monitors only.
    metrics["wm_ready_strict"] = float(
      metrics["wm_rmse_1"] <= cfg.wm_max_step_rmse
      and metrics["wm_rmse_h"] <= cfg.wm_max_h_rmse
    )
    metrics["wm_ready_loose"] = float(
      metrics["wm_rmse_1"] <= cfg.wm_max_step_rmse_loose
      and metrics["wm_rmse_h"] <= cfg.wm_max_h_rmse
    )

    if update_streak:
      if ready_ok:
        self.pose_streak += 1
      else:
        self.pose_streak = 0
    metrics["wm_pose_streak"] = float(self.pose_streak)
    # Primary READY for opening 3.2: consecutive pose+dyn windows.
    metrics["wm_ready"] = float(
      self.pose_streak >= int(cfg.wm_pose_ready_streak)
    )
    return metrics

  def update(self, replay: EpisodeReplay) -> dict[str, float]:
    pred_s, target, _ctx = self._rollout_pred(replay)
    loss = self._weighted_huber(pred_s, target)
    opt_metrics = self._step_or_skip(loss)
    with torch.no_grad():
      metrics = self._metrics_from_pred(
        pred_s.detach(), target.detach(), update_streak=True
      )
      metrics.update(opt_metrics)
      if metrics["wm_rmse_h"] < self.best_h_rmse and _math_isfinite(
        metrics["wm_rmse_h"]
      ):
        self.best_h_rmse = metrics["wm_rmse_h"]
      if metrics["wm_rmse_pose_h"] < self.best_pose_h_rmse and _math_isfinite(
        metrics["wm_rmse_pose_h"]
      ):
        self.best_pose_h_rmse = metrics["wm_rmse_pose_h"]
      if metrics["wm_rmse_dyn_h"] < self.best_dyn_h_rmse and _math_isfinite(
        metrics["wm_rmse_dyn_h"]
      ):
        self.best_dyn_h_rmse = metrics["wm_rmse_dyn_h"]
    self.iteration += 1
    return metrics

  @torch.no_grad()
  def evaluate(
    self, replay: EpisodeReplay, *, num_batches: int = 32, batch: int | None = None
  ) -> dict[str, float]:
    """Held-out / frozen WM metrics (no optimizer step; streak not mutated)."""
    acc: dict[str, list[float]] = {}
    for _ in range(max(1, int(num_batches))):
      pred_s, target, _ = self._rollout_pred(replay, batch=batch)
      m = self._metrics_from_pred(pred_s, target, update_streak=False)
      for k, v in m.items():
        acc.setdefault(k, []).append(float(v))
    out = {k: float(sum(vs) / len(vs)) for k, vs in acc.items()}
    out["wm_ready_pose_rate"] = float(
      sum(1 for v in acc.get("wm_ready_pose", []) if v >= 0.5)
      / max(1, len(acc.get("wm_ready_pose", [0])))
    )
    out["wm_ready_dyn_rate"] = float(
      sum(1 for v in acc.get("wm_ready_dyn", []) if v >= 0.5)
      / max(1, len(acc.get("wm_ready_dyn", [0])))
    )
    out["wm_ready_rate"] = float(
      sum(
        1
        for p, d in zip(
          acc.get("wm_ready_pose", []), acc.get("wm_ready_dyn", []), strict=False
        )
        if p >= 0.5 and d >= 0.5
      )
      / max(1, min(len(acc.get("wm_ready_pose", [0])), len(acc.get("wm_ready_dyn", [0]))))
    )
    out["wm_ready_strict_rate"] = float(
      sum(1 for v in acc.get("wm_ready_strict", []) if v >= 0.5)
      / max(1, len(acc.get("wm_ready_strict", [0])))
    )
    out["wm_ready_loose_rate"] = float(
      sum(1 for v in acc.get("wm_ready_loose", []) if v >= 0.5)
      / max(1, len(acc.get("wm_ready_loose", [0])))
    )
    return out

  def _error_breakdown(
    self, pred: torch.Tensor, target: torch.Tensor
  ) -> dict[str, float]:
    """Component RMSE on packed state layout."""
    nj = self.n_joints
    err = pred - target
    q_e = err[..., :nj]
    qd_e = err[..., nj : 2 * nj]
    root_e = err[..., 2 * nj : 2 * nj + 3]
    height_e = err[..., 2 * nj + 2]
    quat_e = err[..., 2 * nj + 3 : 2 * nj + 7]
    lin_e = err[..., 2 * nj + 7 : 2 * nj + 10]
    ang_e = err[..., 2 * nj + 10 : 2 * nj + 13]
    palm_e = err[..., -3:]
    rmse = lambda t: float(t.pow(2).mean().sqrt().item())
    return {
      "wm_rmse_q": rmse(q_e),
      "wm_rmse_qd": rmse(qd_e),
      "wm_rmse_root": rmse(root_e),
      "wm_rmse_height": rmse(height_e),
      "wm_rmse_quat": rmse(quat_e),
      "wm_rmse_lin": rmse(lin_e),
      "wm_rmse_ang": rmse(ang_e),
      "wm_rmse_palm": rmse(palm_e),
    }

  def _step_or_skip(self, loss: torch.Tensor) -> dict[str, float]:
    cfg = self.cfg
    if not _finite(loss):
      self.opt_wm.zero_grad(set_to_none=True)
      return {"wm_loss": float("nan"), "wm_loss_skipped": 1.0}
    before = deepcopy(self.wm.state_dict()) if cfg.nan_guard else None
    self.opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(nn.utils.clip_grad_norm_(self.wm.parameters(), cfg.grad_clip))
    if cfg.nan_guard and not _math_isfinite(gn):
      self.opt_wm.zero_grad(set_to_none=True)
      return {
        "wm_loss": float(loss.detach().item()),
        "wm_loss_skipped": 1.0,
        "wm_grad_norm": gn,
      }
    self.opt_wm.step()
    if cfg.nan_guard and not _params_finite(self.wm):
      assert before is not None
      self.wm.load_state_dict(before)
      self.opt_wm.zero_grad(set_to_none=True)
      return {"wm_loss": float("nan"), "wm_loss_restored": 1.0}
    return {"wm_loss": float(loss.detach().item()), "wm_grad_norm": gn}

  def save(self, path: str | Path, *, extras: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
      "stage": "3.1",
      "actor_type": self.cfg.actor_type,
      "iteration": self.iteration,
      "wm_state_dict": self.wm.state_dict(),
      "opt_wm_state_dict": self.opt_wm.state_dict(),
      "best_h_rmse": self.best_h_rmse,
      "best_pose_h_rmse": self.best_pose_h_rmse,
      "best_dyn_h_rmse": self.best_dyn_h_rmse,
      "pose_streak": self.pose_streak,
      "cfg": {
        "state_dim": self.state_dim,
        "control_dim": self.control_dim,
        "goal_dim": self.goal_dim,
        "geom_dim": self.geom_dim,
        "n_joints": self.n_joints,
        "wm_window": self.cfg.wm_window,
        "wm_hidden": list(self.cfg.wm_hidden),
        "stage2_checkpoint": self.cfg.stage2_checkpoint,
        "wm_w_qd": self.cfg.wm_w_qd,
        "wm_pose_ready_streak": self.cfg.wm_pose_ready_streak,
      },
      "extras": extras or {},
    }
    torch.save(payload, path)

  def load(self, path: str | Path) -> dict:
    payload = torch.load(path, map_location=self.device, weights_only=False)
    self.wm.load_state_dict(payload["wm_state_dict"])
    if "opt_wm_state_dict" in payload:
      self.opt_wm.load_state_dict(payload["opt_wm_state_dict"])
    self.iteration = int(payload.get("iteration", 0))
    self.best_h_rmse = float(payload.get("best_h_rmse", float("inf")))
    self.best_pose_h_rmse = float(payload.get("best_pose_h_rmse", float("inf")))
    self.best_dyn_h_rmse = float(payload.get("best_dyn_h_rmse", float("inf")))
    self.pose_streak = int(payload.get("pose_streak", 0))
    return payload


def synthetic_wm_smoke(device: str = "cpu") -> dict[str, float]:
  """Offline WM train smoke without MuJoCo."""
  cfg = Stage3HimInheritCfg(
    device=device,
    wm_batch=32,
    wm_window=4,
    wm_updates_per_iter=2,
    replay_capacity=4096,
    num_envs=8,
  )
  state_dim, control_dim = 40, 29
  goal_dim, geom_dim = 3, 10
  n_envs = 8
  replay = EpisodeReplay(
    capacity=4096,
    state_dim=state_dim,
    control_dim=control_dim,
    goal_dim=goal_dim,
    geom_dim=geom_dim,
    device=torch.device(device),
    num_envs=n_envs,
  )
  # Fake integrable dynamics: s' = s + 0.01 * tanh(u_pad)
  s = torch.randn(n_envs, state_dim, device=device)
  ep = torch.zeros(n_envs, dtype=torch.long, device=device)
  for _ in range(80):
    u = torch.randn(n_envs, control_dim, device=device) * 0.1
    u_pad = torch.zeros(n_envs, state_dim, device=device)
    u_pad[:, :control_dim] = u
    s2 = s + 0.01 * torch.tanh(u_pad)
    goal = torch.randn(n_envs, goal_dim, device=device)
    geom = torch.zeros(n_envs, geom_dim, device=device)
    replay.add_batch(
      state=s,
      control=u,
      next_state=s2,
      reward=torch.zeros(n_envs, device=device),
      terminated=torch.zeros(n_envs, device=device),
      truncated=torch.zeros(n_envs, device=device),
      goal=goal,
      geom=geom,
      present=torch.zeros(n_envs, device=device),
      env_id=torch.arange(n_envs, device=device),
      episode_id=ep,
    )
    s = s2
  trainer = HimWorldModelTrainer(
    cfg,
    state_dim=state_dim,
    control_dim=control_dim,
    goal_dim=goal_dim,
    geom_dim=geom_dim,
    n_joints=12,
  )
  last: dict[str, float] = {}
  for _ in range(20):
    last = trainer.update(replay)
  assert math.isfinite(last.get("wm_loss", float("nan")))
  assert last.get("wm_grad_norm", 0.0) >= 0.0
  return last
