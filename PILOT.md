# Pilot log

Everything here runs on **calibration seeds** (episode seeds 900000+). The confirmatory run uses
other seeds and starts only after `PREREG.md` is frozen with a git tag. This file records what the
pilot changed and why, so that no design choice is hidden.

## 2026-11-29

### Literature check, before any code
The original LAGGY question ("at what latency does a policy break") is largely answered by
VLALagBench (arXiv 2611.03103). It sweeps latency and target speed for three VLAs on moving
targets in LIBERO, compares sync with lazy and continuous async execution, and fits a per-policy
effective-speed model. What it does not do:
- compare the published fixes (RTC, BID, temporal ensembling, state forwarding) under one protocol;
- test a scaling variable that holds across tasks and tolerances;
- use small policies.
LAGGY v2 is scoped to those gaps.

### Bugs found and fixed (with no confirmatory data at stake)
1. **Expert lead.** The conveyor expert aimed 6 cm/s x 0.06 s ahead of the cube *and* used velocity
   feed-forward. It double-counted the motion, so the gripper sat 1 cm ahead of the cube and the
   grasp trigger never fired. Expert success at 0.16 m/s went from 40-80% to 100% with `lead = 0`.
2. **Belt yaw damping.** The anti-spin torque gain (0.02 N m s) was unstable against the cube's yaw
   inertia (~1e-5 kg m^2) at the 2 ms physics step (MuJoCo warned about NaN in QACC). Now 2e-4.
3. **Scheduler (important).** When the execution horizon equals the delay (s == d), the next model
   call and the arrival of the previous chunk fall on the same step. The call was issued first and
   overwrote the arriving chunk, so `naive`, `rtc`, `bid` and `fwd` held still forever at d >= 8
   (0% even on a static target). The fix activates first, then calls. It is covered by
   `test_async_chunks_actually_arrive`. All affected pilot rows were deleted and rerun.

### Finding that reshaped the design
With constant-velocity targets and the velocity in the observation, latency barely hurts the
asynchronous methods. Tag, eps = 1.8 cm, 20 episodes:

| method | d=12 (240 ms), v=0.08 | d=12, v=0.16 |
|---|---|---|
| naive | 0.90 | 0.90 |
| fwd | 1.00 | 0.95 |
| rtc | 0.90 | 0.70 |
| sync | 0.65 | 0.35 |
| expert (reactive, stale obs) | 0.15 | 0.40 |

The target moves v*tau = 3.8 cm during the delay, twice the tolerance, yet `naive` keeps 90%. A
chunk already extrapolates predictable motion. So the kinematic ratio v*tau/eps cannot be the
whole story. On the conveyor (constant belt), async methods still lose 25-50% at 240 ms. Speed
does not drive it: v = 0.08 is no easier than 0.16. The likely cause is the grasp itself, an event
the policy cannot predict from a stale observation.

**Design change:** a surprise-rate knob `turn` (Poisson, per second). On tag the disc turns to a new
heading; on the conveyor the belt jumps to a new speed. Demos were re-collected with
turn ~ U[0, 4] /s and the policies retrained. The candidate scaling variables now include the
*unpredictable* displacement during the delay, not just v*tau.

### Pilot 2: surprise rate x delay x method (336 cells, 20 episodes each, policy seed 0)
Grid: both tasks, d in {0, 4, 8, 12}, v in {0.08, 0.16}, eps = 1.0 cm, turn in {0, 1, 3} /s,
`s_min = 8` for every method, no tuning. Raw cells: `results/pilot2/cells.jsonl`.

**The surprise hypothesis from pilot 1 did not survive.** Surprise rate barely matters: on tag, `naive`
at d = 12, v = 0.16 is 0.50 / 0.50 / 0.65 at turn = 0 / 1 / 3. A single monotone curve in
Pi_v = v tau / eps predicts held-out turn levels better than one in Pi_s (the surprise-weighted
variable) for all 14 method-task pairs (leave-one-group-out RMSE, e.g. tag `naive` 0.10 vs 0.26).
Also, the policy retrained on demos with surprises lost the latency tolerance the first policy had
on constant-velocity targets (tag d = 8, v = 0.16: 0.45 now vs 1.00 then). A plausible reading: once
velocity stops being a reliable predictor in the training data, the chunk stops extrapolating it.
This is exploratory, from one policy seed each.

Other pilot-2 observations, all untuned and to be rechecked after tuning:
- `rtc` and `te` lose to `naive` even at d = 0 on fast tag (0.80 and 0.40 vs 1.00). Both pull the new
  plan towards older plans, and that is lag.
- `fwd` is near perfect on tag and the worst async method on the conveyor at d >= 8.
- The reactive expert with stale observations collapses at d >= 8 on the conveyor even at 0.08 m/s,
  while chunked execution keeps 50-95%.

### Bug 4: cube ejected by the floor contact
Tracing conveyor failures found a cube leaving at 6 m/s, with no MuJoCo warning. An explicit
`<contact><pair>` does not inherit the geoms' `solref`, so cube-floor used the soft default (0.02).
A finger pressing the cube down sank it 7.6 mm (now `test_cube_floor_contact_is_stiff`), and the cube then sprang out.
With `solref="0.005 1"` on the pair, the sink is 0.4 mm and the traced episode no longer ejects.
The env now flags `glitch` (cube faster than 2 m/s or below the floor) in `info`, and the runner
records it per episode. Conveyor demos were re-collected (expert 99.7%) and the policy retrained.

### Tuning protocol (before freezing)
Every method gets its best hyperparameters on calibration seeds 800000+, over d in {0, 4, 8, 12},
v in {0.08, 0.16}, eps = 1.8 cm, turn = 1 /s, both tasks, 20 episodes per cell. Candidates:
`s_min` in {4, 8, 16} for sync / naive / fwd / bid / rtc, `rtc_beta` in {1, 5}, `te_k` in
{0.01, 0.1, 0.5}. Selection: the highest mean success over the 16 tuning cells, with ties going to
the paper default.
