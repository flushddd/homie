"""Stage-3 HIM inheritance (v2 curriculum).

Formal phases: 3.0 inherit → 3.1 WM → 3.2 BPTT → 3.3/3.4 SDF.
Independent of legacy ``stage3_bptt`` BC student.
"""

from homierl_mjlab.rl.stage3_him_inherit.cfg import Stage3HimInheritCfg
from homierl_mjlab.rl.stage3_him_inherit.consistency import run_stage30_stage31_checks
from homierl_mjlab.rl.stage3_him_inherit.curriculum import (
  CurriculumCfg,
  CurriculumController,
)
from homierl_mjlab.rl.stage3_him_inherit.him_sdf_actor import HIMSdfExtendedActor
from homierl_mjlab.rl.stage3_him_inherit.load_him import (
  LoadCoverage,
  load_him_from_phase2,
)
from homierl_mjlab.rl.stage3_him_inherit.stage30_validate import run_offline_stage30
from homierl_mjlab.rl.stage3_him_inherit.bptt_trainer import HimBpttTrainer
from homierl_mjlab.rl.stage3_him_inherit.wm_trainer import (
  HimWorldModelTrainer,
  synthetic_wm_smoke,
)

__all__ = [
  "Stage3HimInheritCfg",
  "CurriculumCfg",
  "CurriculumController",
  "HIMSdfExtendedActor",
  "HimBpttTrainer",
  "LoadCoverage",
  "load_him_from_phase2",
  "run_stage30_stage31_checks",
  "run_offline_stage30",
  "HimWorldModelTrainer",
  "synthetic_wm_smoke",
]
