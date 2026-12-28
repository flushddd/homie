# Stage-3 HIM inherit (v2 curriculum)

Independent of legacy `stage3_bptt` (random SuperMimic body_net + BC).

| Phase | Meaning | Open params |
|-------|---------|-------------|
| **3.0** | Policy inheritance validation | none |
| **3.1** | World-model pretrain | WM only |
| **3.2** | Obstacle-free BPTT | small HIM LR + frozen WM imagination |
| **3.3** | Simple SDF avoidance | SDF branch |
| **3.4** | Adaptive obstacles | thaw as needed |

`auto_advance=false`. Fail 3.0 → do not open 3.1+.

Audit: `docs/STAGE3_INTEGRATION_AUDIT.md`.

**Logs stay under the repo:** TensorBoard/ckpts in `logs/stage3_him_inherit/<run>/`,
and console output is also mirrored to that run’s `train.log`. Prefer launching
with redirects under the project too, e.g. `logs/console/<name>.log` (not `/tmp`).

## Stage-3.0 (do this first)

```bash
# Offline identity + no-teacher-mix audit
.venv/bin/python scripts/validate_stage3_0.py \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt

# Play / visual checks (recommended)
.venv/bin/python scripts/play_stage3_0.py --test 1 \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt   # Phase-2 baseline
.venv/bin/python scripts/play_stage3_0.py --test 2 \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt   # Phase-3 remapped HIM
.venv/bin/python scripts/play_stage3_0.py --test 4 \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt --device cuda:0  # extended HIM

# Headless closed-loop metrics (optional)
.venv/bin/python scripts/validate_stage3_0.py --sim \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 4 --steps 250 --device cuda:0
```

## Stage-3.1 (only after 3.0 passes)

```bash
.venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 --synthetic-smoke
.venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 \
  --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 2048 --device cuda:0 --warmup-collect 16384 --body-noise 0.02

# Held-out WM eval (fresh collect, frozen ckpt; no Actor BPTT)
.venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 \
  --eval-wm logs/stage3_him_inherit/<run>/wm_14800.pt \
  --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 256 --seed 1 --warmup-collect 102400 --device cuda:0

# Resume WM-only (still 3.1; auto_advance stays off)
.venv/bin/python scripts/train_stage3_him_inherit.py --stage 3.1 \
  --resume-wm logs/stage3_him_inherit/<run>/wm_14800.pt \
  --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 2048 --device cuda:0 --body-noise 0.02
```

Collect: push off, waist/target-distance posture on, attractor off,
`body-noise=0.01`, **no `root_too_low`**. Twist uses a **gentle vel curriculum**
(standish → mild → mid; replaces phase-3’s abrupt 250k jump to ±1.0/1.5).
Loss **upweights** `lin/ang/root_z/quat/palm`, late multi-step (`wm_window=6`).
**READY = (pose ∧ dyn) streak ≥20**; ang gate looser (`≤0.18`).
Held-out: aim `wm_ready_rate` (pose∧dyn) ≳ 85–90% before Actor BPTT.

## Stage-3.2 (after 3.1 poseGate)

Obstacle-free capability preservation: **frozen-teacher BC** + weak stab/survive/
action-scale. **Imag track OFF** (WM Jacobian destroyed loco). WM frozen; SDF frozen.

```bash
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/train_stage3_him_inherit.py --stage 3.2 \
  --wm-checkpoint logs/stage3_him_inherit/.../wm_5000.pt \
  --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 1024 --device cuda:0 --body-noise 0.01 --min-height 0 \
  --warmup-collect 16384 --max-iterations 2000 --run-name stage3_him_bptt32_noImagTrack
```

## Stage-3.3 (after stable 3.2)

Freeze HIM **loco**; train **EE residual** (DLS arms). Body never sees SDF.
EE head sees SDF **and** `(goal − palm)`. DLS chases the sampled grasp goal;
the residual is a clipped palm delta on that IK error, not a rewritten target.
Default is **DLS-first**: crates stay off while reach ramps ~25%→100%.
Crates open to `presence=0.35` only after reach is full and timeout-scale `ep`
stays ≥800. Pass `--presence-prob 0.35` to spawn crates immediately, or
`--no-boxes` to keep them off.
Dodge only if that env sampled a box. Inside `d_safe`, reach is gated off so
avoid wins. EE raw clipped. Idle / non-reach arms tuck with shoulder pitch
`0.40` and elbow `1.00` (not the raised all-zero pose). Active-arm IK follows
lift above the rim, translate above the grasp goal, then descend. Avoidance
queries shoulder, elbow, and palm. Residual is added **after** the 8 cm chase
clip so a saturated lift waypoint cannot swallow the policy correction.
Imagination uses the same DLS palm step as collect, then `blend=0.28`.
Collect always rolls HIM history, then warm-fills reset envs. A short `ep`
window hard-resets collect once; stop only if the next window is still below
200.
Resume a clean **3.2** actor so the EE head starts at 0. Do not resume a 3.3
ckpt trained with the old `palm += delta` imagination plant.

```bash
# SDF→EE; loco locked. Resume stable 3.2 (e.g. noImagTrack / trustArm bptt_400).
PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/train_stage3_him_inherit.py --stage 3.3 \
  --wm-checkpoint logs/stage3_him_inherit/.../wm_5000.pt \
  --resume-actor logs/stage3_him_inherit/.../bptt_latest.pt \
  --stage2-checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --num-envs 1024 --device cuda:0 --min-height 0 \
  --warmup-collect 16384 \
  --collect-per-iter 256 --bptt-updates 4 --max-iterations 4000 \
  --imagine-horizon 8 --run-name stage3_him_sdf33_ee
```


Play (container still manual in Viser):

```bash
.venv/bin/python scripts/play_stage3_0.py --test 4 \
  --checkpoint logs/rsl_rl/homie_g1/phase2/model_18600.pt \
  --actor-checkpoint logs/stage3_him_inherit/.../bptt_latest.pt \
  --device cuda:0
```

Legacy BC path (unchanged): `scripts/train_stage3_bptt.py`.
