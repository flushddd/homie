# Stage-3 HIM inherit + SuperMimic BPTT — source audit

Audit date: 2026-12-07 (updated for **v2 curriculum**). Verified against
`HomieRL_mjlab` source and `logs/rsl_rl/homie_g1/phase2/model_18600.pt`.
Design reference: `Stage3_HIM_BPTT_SDF_Curriculum_v2.md`.

Existing `rl/stage3_bptt` (random `Stage3Actor` + teacher BC) is **kept**.
New work: `rl/stage3_him_inherit/`.

### Formal curriculum (v2) — unique numbering

| Phase | Name | Status |
|-------|------|--------|
| **3.0** | Policy Inheritance Validation | **current priority** |
| **3.1** | World Model Pretraining | implemented; blocked until 3.0 pass |
| **3.2** | Obstacle-free BPTT | not opened |
| **3.3** | SDF Obstacle Avoidance | not opened |
| **3.4** | Adaptive Obstacle Curriculum | not opened |

Legacy internal naming (pre-v2): old “3.1 SDF wrap” ⊂ v2 **3.0**; old “3.2 WM” = v2 **3.1**.

---

## 1. File / function map

| Role | Path |
|------|------|
| HIM policy | `rl/him/him_actor_critic.py` (`HIMActorCritic`, `_actor_forward`, `act_inference`) |
| HIM estimator | `rl/him/him_estimator.py` (`HIMEstimator.forward` detaches vel/z) |
| History | `rl/history_adapter.py` (`HomieHistoryAdapter`, hist=6, reset warm-fill) |
| Runner / ckpt / remap | `rl/him_runner.py` (`load`, `_expand_to_phase3_state_dict`, `get_inference_policy`) |
| Phase env obs | `env_cfgs.py`, `mdp/observations.py` |
| Stage3 BPTT (legacy) | `rl/stage3_bptt/{cfg,networks,collector,trainer,replay,dls,geom_clearance}.py` |
| Oracle play (≈ Stage-3.0) | `scripts/play_stage3_oracle_subgoal.py` |
| New inherit path | `rl/stage3_him_inherit/` |

---

## 2. Stage-2 checkpoint (verified)

Path: `HomieRL_mjlab/logs/rsl_rl/homie_g1/phase2/model_18600.pt`

Payload keys: `model_state_dict`, `optimizer_state_dict`,
`estimator_optimizer_state_dict`, `iter`, `infos`.

| Key | Shape | Meaning |
|-----|-------|---------|
| `std` | `(14,)` | `num_actions` |
| `estimator.encoder.0.weight` | `(256, 594)` | `6 × 99` |
| `estimator.target.0.weight` | `(256, 99)` | one-step |
| `estimator.proto.weight` | `(64, 32)` | prototypes |
| `actor.0.weight` | `(512, 134)` | `99 + vel3 + z32` |
| `actor.6.weight` | `(14, 128)` | action head |
| `critic.0.weight` | `(512, 102)` | critic hist=1 |

**No observation normalizer** is saved. `Normalization` / `RunningMeanStd` in
`him_actor_critic.py` are unused dead code.

Load path: `HomieOnPolicyRunner.load` → on shape mismatch, remap then
`load_state_dict(..., strict=False)`. Optimizer skipped after expand.

---

## 3. Observation layouts

| Phase | One-step actor | Dim | Actions |
|-------|----------------|-----|---------|
| 2 | `proprio68 \| a14 \| grasp7 \| container10` | **99** | **14** |
| 3 (env) | `proprio68 \| a17 \| grasp7 \| sdf128 \| clr6 \| ee_err3` | **229** | **17** |

Proprio 68 = twist(3)+height(1)+ang_vel(3)+gravity(3)+q_rel(29)+qd(29).

Constants: `mdp/observations.py` (`HOMIE_ONE_STEP_OBS=229`, …).

**Doc drift:** `__init__.py` / `rl_cfg.py` still mention phase-3 as 99/14; live
`env_cfgs` phase≥3 builds **229/17**.

History: `actor_history_length=6`, step-major flat `6 × one_step`. Reset fills
all frames with the reset step (`HomieHistoryAdapter.reset`,
`HomieInferencePolicy` warm-start).

HIM actor input (no height): `last_one_step ‖ vel(3) ‖ dynamic_latent(32)`.

---

## 4. Actions / control

| Item | Value |
|------|-------|
| Body joints | `LOCO_JOINT_NAMES` = 12 legs + `waist_roll` + `waist_pitch` |
| Held | `waist_yaw` at default PD |
| Scale | `HOMIE_ACTION_SCALE = 0.25` → `q = q_default + 0.25 * a` |
| Clip | raw means ±100 (`clip_actions`); **no tanh** on actor mean |
| Phase-3 EE | 3 residual slots → DLS; Stage3 BPTT / oracle set `use_policy_delta=False` |
| Inherit design | **body 14 only**; arms = realtime DLS IK; no EE RL head |

---

## 5. Estimator / gradient facts (critical for later BPTT)

```210:240:HomieRL_mjlab/src/homierl_mjlab/rl/him/him_actor_critic.py
# _actor_forward wraps estimator in torch.no_grad()
```

```67:71:HomieRL_mjlab/src/homierl_mjlab/rl/him/him_estimator.py
# forward: obs_history.detach(); returns vel.detach(), z.detach()
```

Implication: **state gradients do not flow through the HIM estimator into the
actor MLP** today. Function-preserving SDF injection at the first actor layer
still receives grads w.r.t. SDF inputs and (via last-frame features) w.r.t.
obs that enter `actor.0` directly. Full imagined history→latent BPTT needs an
explicit train-time path without detach (Stage-3.2+, not 3.0/3.1).

---

## 6. Legacy Stage-3 BPTT vs README target

| Topic | Current `stage3_bptt` | README target |
|-------|----------------------|---------------|
| Body policy | Random `Stage3Actor.body_net` on flat `6×229` | Inherited HIM + SDF extend |
| Teacher | Frozen remapped HIM; BC / DAgger / trust | Optional weak regularizer only; **not in deploy** |
| α / trust | Cap mix 0.6 + trust 0.2 | N/A once HIM is the actor |
| Imag history | Frozen `loco0`; last-frame proprio splice | Shift+append each imagined step |
| Imag `u` | `cart_to_joint` (not DLS) | Body + DLS (or documented truncation) |
| Palm | `palm_step` bypass FK | FK / IK-consistent |
| Deploy | Teacher + student conceptually | **One** extended HIM Actor + IK |

Real collect already logs full joint targets (loco+IK) and episode-safe replay
windows — good for Stage-3.2 WM pretrain once the actor swap lands.

---

## 7. SDF / IK (existing primitives)

| Piece | Location | Differentiable? |
|-------|----------|-----------------|
| Analytic open-box SDF | `mdp/sdf_geometry`, `geom_clearance.py` | Torch yes |
| Env SDF obs | `sdf_query_field` (64 φ + 64 valid = 128) | Sim path |
| Arm clearance spheres | `sdf_observations._ARM_SPHERES` | Sim |
| DLS | `stage3_bptt/dls.py` | Torch; **unused on imag path** |
| Env IK | Phase-3 `EeResidualIkAction` | Not autodiff through MuJoCo |

d_max=0.40, d_safe=0.05 are cfg defaults (not proven optima).

---

## 8. Function-preserving inject point (chosen)

Inject **after** the first actor `Linear` via split form (README §4.1):

```text
h0 = actor[0](last_obs ‖ vel ‖ z) + sdf_proj(sdf_encoder(φ))
a  = actor[1:](h0)
```

- `sdf_proj`: `Linear(latent→512, bias=False)`, **weight = 0**
- Encoder: normal init (e.g. 64→64→32); not zeroed
- Old HIM weights loaded first; extension added second
- At φ any finite: `a ≡ act_inference_base(hist)` before any training

Prefer **229-D hist + 14 actions** for Stage-3 env: remap phase-2 → 229 obs,
keep action head at 14 (do not rely on padded EE action rows).

---

## 9. Stage-3.0 / 3.1 acceptance

| ID | Check | Status |
|----|-------|--------|
| 3.0-A | Remapped HIM in Phase-3 clean env (oracle play) | Play path wired (`play_stage3_him_inherit.py --mode 3.0`); qualitative loco vs Stage-2 **not re-run in this session** |
| 3.0-B | phase-2 native vs remapped 229/14 (container zeroed) | **PASS** `max_abs≈7.6e-6` on `model_18600.pt` |
| 3.1-A | SDF wrap identity vs base | **PASS** `max_abs=0` |
| 3.1-B | Load coverage 1.0; missing/unexpected reported | **PASS** (30/30 keys; remapped 4 on 99→229) |
| 3.1-C | `sdf_proj` initial grad nonzero | **PASS** |

**Pitfall:** Homie `HIMActorCritic` reuses one `ELU` instance in the Sequential.
`Module.children()` de-duplicates — SDF wrap must index `actor[i]`, not iterate
`children()`.

---

## 10. Stage-3.2 status

Implemented under `rl/stage3_him_inherit/`:

| Piece | Path |
|-------|------|
| Collector (HIM + DLS `u`) | `collector_him.py` |
| WM trainer | `wm_trainer.py` |
| Train entry | `scripts/train_stage3_him_inherit.py --stage 3.2` |

Actor stays frozen. Synthetic WM smoke verified offline; **real GPU collect** must be run by the user.

## 11. Gaps deferred past 3.2

1. Estimator detach / `no_grad` blocks full hist BPTT.
2. Imagined rollout history roll + differentiable DLS `u` + FK palm (3.3 BPTT).
3. IK internal state in replay / imagined rollout.
4. Interactive play still uses oracle HIM path; SDF branch is identity until obstacle training.
5. Curriculum gates for obstacle training (3.3+).
6. Stale phase-3=99/14 docs in `__init__.py` / `rl_cfg.py`.
7. Hidden dims must be inferred from ckpt (`512,256,128`); class default `512,256,256` is wrong for `model_18600.pt`.
8. Real-sim multi-step WM error on pelvis / EE / termination **not yet measured** in this session.

---

## 11. Canonical artifacts

| Item | Path |
|------|------|
| Phase-2 ckpt | `logs/rsl_rl/homie_g1/phase2/model_18600.pt` |
| New package | `src/homierl_mjlab/rl/stage3_him_inherit/` |
| Consistency script | `scripts/check_stage3_him_inherit.py` |
| Play (3.0/3.1) | `scripts/play_stage3_him_inherit.py` |
| Legacy BPTT | `scripts/train_stage3_bptt.py` (unchanged defaults) |
