# LAGGY

**Your robot policy thinks for 200 ms. The cube does not wait. Which fix actually works?**

LAGGY is a pre-registered, head-to-head test of the published fixes for robot inference latency,
on one protocol, with moving targets:

- `sync`: stop and think
- `naive`: asynchronous chunk execution
- `te`: temporal ensembling (ACT)
- `rtc`: real-time chunking
- `bid`: bidirectional decoding
- `fwd`: forward the observation by the delay
- `expert`: a reactive controller with stale observations, as a control

It also tests whether one dimensionless number (speed x blind time / tolerance) predicts how much
latency hurts across tasks and tolerances.

Status: **pre-registered, confirmatory run in progress.** Hypotheses, grid and analysis are frozen in
[PREREG.md](PREREG.md) at the git tag `prereg`. Everything that happened before (four bugs, one
falsified idea, tuning) is in [PILOT.md](PILOT.md).

Related: [VLALagBench](https://arxiv.org/abs/2611.03103) measures how latency hurts big VLAs on moving
targets. LAGGY asks the next question: what to do about it, and what law it follows.

## Reproduce

```bash
pip install -e ".[dev]"
python scripts/collect.py 600            # expert demos, both tasks
python scripts/train.py tag 0            # and conveyor, seeds 0-2
python scripts/run.py grids/confirm.json 4
python scripts/confirm.py
```

## License

[MIT](LICENSE)
