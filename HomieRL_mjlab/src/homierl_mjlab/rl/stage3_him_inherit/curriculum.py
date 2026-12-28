"""v2 curriculum state machine (auto-advance OFF by default).

Formal phases (Stage3_HIM_BPTT_SDF_Curriculum_v2.md §9):

  3.0 Policy Inheritance Validation
  3.1 World Model Pretraining
  3.2 BPTT Capability Preservation (obstacle-free)
  3.3 SDF Obstacle Avoidance
  3.4 Adaptive Obstacle Curriculum
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


PHASES = ("3.0", "3.1", "3.2", "3.3", "3.4")


@dataclass
class CurriculumCfg:
  start_phase: str = "3.0"
  auto_advance: bool = False
  required_pass_windows: int = 3
  min_episode_length_ratio: float = 0.95
  max_clean_success_drop_pp: float = 5.0
  min_collision_free_reach_rate: float = 0.85
  action_max_abs_error: float = 1.0e-5
  difficulty_step: float = 0.05
  rollback_on_regression: bool = True
  # WM gates filled after real baseline (3.1); unset → no auto advance.
  wm_max_rmse_1: float | None = None
  wm_max_rmse_4: float | None = None
  wm_max_rmse_8: float | None = None


@dataclass
class CurriculumState:
  phase: str = "3.0"
  eta: float = 0.0
  pass_windows: int = 0
  last_report: dict[str, Any] = field(default_factory=dict)
  baseline: dict[str, Any] = field(default_factory=dict)
  accepted_checkpoint: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> CurriculumState:
    return cls(
      phase=str(d.get("phase", "3.0")),
      eta=float(d.get("eta", 0.0)),
      pass_windows=int(d.get("pass_windows", 0)),
      last_report=dict(d.get("last_report") or {}),
      baseline=dict(d.get("baseline") or {}),
      accepted_checkpoint=str(d.get("accepted_checkpoint") or ""),
    )


class CurriculumController:
  """Manual-first curriculum; never silently skips failed gates."""

  def __init__(self, cfg: CurriculumCfg | None = None):
    self.cfg = cfg or CurriculumCfg()
    phase = str(self.cfg.start_phase)
    if phase not in PHASES:
      raise ValueError(f"unknown start_phase {phase}; expected one of {PHASES}")
    self.state = CurriculumState(phase=phase)

  def save(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
      {"curriculum_cfg": asdict(self.cfg), "curriculum_state": self.state.to_dict()},
      path,
    )

  def load(self, path: str | Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    st = payload.get("curriculum_state") or {}
    self.state = CurriculumState.from_dict(st)
    # Keep current cfg; do not silently reset phase on resume.
    if self.state.phase not in PHASES:
      raise RuntimeError(f"corrupt curriculum phase {self.state.phase}")

  def record_eval(self, report: dict[str, Any], *, passed: bool) -> None:
    self.state.last_report = dict(report)
    if passed:
      self.state.pass_windows += 1
    else:
      self.state.pass_windows = 0

  def try_advance(self) -> bool:
    """Advance only if auto_advance and pass_windows met. Returns whether advanced."""
    if not self.cfg.auto_advance:
      return False
    if self.state.pass_windows < int(self.cfg.required_pass_windows):
      return False
    idx = PHASES.index(self.state.phase)
    if idx >= len(PHASES) - 1:
      return False
    self.state.phase = PHASES[idx + 1]
    self.state.pass_windows = 0
    return True

  def force_phase(self, phase: str) -> None:
    if phase not in PHASES:
      raise ValueError(phase)
    self.state.phase = phase
    self.state.pass_windows = 0
