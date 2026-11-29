# LAGGY pre-registration

Frozen before the confirmatory run, by the git tag `prereg` on the commit that adds this file. The
confirmatory analysis is `scripts/confirm.py` at that tag and is not edited afterwards. Everything
learned before this point is in `PILOT.md`, which also explains each design change.

## Question
Robot policies run late: by the time a chunk of actions comes back, the world has moved. Several
fixes exist (asynchronous execution, temporal ensembling, real-time chunking, bidirectional decoding,
forwarding the observation), but each paper tests itself on its own benchmark. On one protocol, with
moving targets:
1. which fix actually works, and
2. what combination of speed, delay and tolerance predicts how much latency hurts?

## Setup (fixed)
- **Tasks** (MuJoCo, SPUD / ARMageddon 7-DoF arm, 50 Hz Cartesian velocity actions, `laggy/envs.py`):
  - `conveyor`: pick a cube off a moving belt;
  - `tag`: touch a moving disc.
  - Tolerance eps is the lateral slack: 4 cm minus the cube half-size on the conveyor, the touch radius on tag.
  - Surprise rate `turn` (Poisson, /s): the disc turns to a random heading, or the belt jumps to a new speed in [0.25, 1.75] x v.
- **Policy:** flow-matching MLP (4 x 512), chunk H = 32 (0.64 s), 10 Euler steps, state observation including the target's velocity.
  - Trained on 600 scripted-expert demos per task (DART noise 0.1, zero delay, v ~ U[0, 0.18], eps ~ U[0.008, 0.027], turn ~ U[0, 4]).
  - 30k steps, batch 512.
  - Three training seeds per task (0, 1, 2), the same demos.
  - BID's weak model is the same run's checkpoint at 5% of training.
- **Delay model** (`laggy/runtime.py`): simulated time, one model call in flight, a call at step t returns at t + d.
- **Methods and their hyperparameters**, selected on calibration seeds by the rule in `PILOT.md`, values in `grids/selected.json`:
  - `sync` (s = max(d, 8))
  - `naive` (s = max(d, 8))
  - `te` (ACT weights, k = 0.01, a call every max(d, 1) steps)
  - `rtc` (s = max(d, 8), beta = 1; the paper's beta = 5 lost in tuning)
  - `bid` (s = max(d, 8), N = 16, rho = 0.9)
  - `fwd` (s = max(d, 8))
  - control `expert`: the scripted expert acting on d-step-old observations.
- **Grid** (`grids/confirm.json`): 2 tasks x 7 methods x d in {0, 2, 4, 6, 8, 12} steps (0-240 ms) x v in {0.04, 0.10, 0.16} m/s x eps in {1.0, 1.8, 2.5} cm x turn in {0, 3} /s x 3 policy seeds.
  - 20 episodes per cell, episode seeds 100000-100019, the same in every cell, so comparisons are paired.
  - The expert runs once (it has no policy seed).
  - 4104 cells, 82,080 episodes.
- **Outcome:** episode success (conveyor: cube lifted 6 cm and held 10 steps before it leaves the workspace or 8 s pass; tag: gripper within eps of the disc centre and below 3 cm within 6 s).
  - Episodes the env flags as `glitch` (cube faster than 2 m/s or below the floor) count as failures. Their number is reported.

## Hypotheses (14 tests, Holm-Bonferroni at alpha = 0.05 over all of them)
Blind time tau = mean staleness of executed actions: (d + (s - 1)/2) x 20 ms for chunked methods, ((s - 1)/2) x 20 ms for `fwd`, d x 20 ms for the expert (exact formulas in `scripts/analyze.py`).

- **H1, tolerance collapse.** For each of the 12 (task, chunked method) pairs, fit success as one decreasing isotonic function of Pi_v = v tau / eps. Score it by leave-one-eps-level-out RMSE, and do the same for v tau (tolerance ignored).
  - Supported if Pi_v has the lower error in at least 10 of 12 pairs (one-sided sign test, p = 0.019 at 10).
  - Prediction: supported.
- **H2, surprises do not matter (equivalence), per task.** For naive, rtc, bid and fwd pooled, d >= 4: success(turn = 0) - success(turn = 3) lies within +-0.05.
  - TOST, p = the larger one-sided p, reported with a 90% CI.
  - Prediction: supported. This is the reversal of the pilot-1 idea, which pilot 2 rejected.
- **H3, chunking buffers latency, per task.** naive > expert at d = 12. Prediction: supported.
- **H4, forwarding wins in free space.** On tag at d >= 8: fwd > naive. Prediction: supported.
- **H5, consistency fixes do not beat plain async, per task and method (6 tests).** naive > te, naive > rtc and naive > bid at d >= 2. Prediction: all supported.
- **H6, stopping to think loses on fast targets, per task.** naive > sync at v = 0.16, d >= 4. Prediction: supported.

Each one-sided test is the mean paired difference over matched episodes. Its uncertainty comes from a hierarchical Poisson bootstrap: 10,000 draws, policy seeds then episodes, RNG seed 0. p is the share of draws with a difference <= 0. Per-seed differences are reported next to every test.

## What would change the conclusions
- If H5 fails for rtc or bid, the claim "consistency costs reactivity on moving targets" is dropped for that method.
- If H1 fails, the paper says latency does not reduce to one dimensionless number here, and reports the fitted curves per tolerance.

## Exploratory (no claims)
- fwd vs naive on the conveyor, where tuning was mixed (fwd worse at d = 8, better at d = 12).
- Per-cell tables and collapse plots.
- Per-seed consistency.
- Glitch-excluded sensitivity.
- The pilot observation that the policy trained with surprises extrapolates constant velocity less; that needs a second training distribution and is not part of this run.

## Limitations known in advance
- Small state-based policies, not VLAs: the policy sees the target's velocity, which a single-image VLA does not.
- Two tasks, one arm, simulated delay without jitter.
- The reimplementations of RTC and BID follow the papers' algorithms. RTC's beta and every method's execution horizon were tuned on calibration seeds, but they are not the authors' code.
