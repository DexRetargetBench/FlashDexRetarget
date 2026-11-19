# flashdex_h2r: FlashDexRetarget on H2R benchmark tasks

Runs the native FlashDexRetarget recipe on sealed `h2r-task-v1` task directories and serves the trained
policy to the H2R evaluator (`h2r-evaluation-v2`). Usage, evaluation commands and the interpretation of
results are documented on the benchmark side (`docs/methods/flashdexretarget.md` in h2r_bench).
What differs from upstream and what is kept is listed in [docs/upstream-differences.md](../../docs/upstream-differences.md).

| Module | Role |
| --- | --- |
| `robot` | benchmark Sharpa Wave robot with the native names, sites and contact links |
| `inputs`, `ik`, `prepare` | per task: MANO reference, native object assignment extended to body sets, native MuJoCo physics IK (6 attempts) -> `prepared/` |
| `pack` | one dataset's prepared tasks -> native `motion.pt` + per-body references, meshes, SDF grids (`group.json`) |
| `mjwarp/` | MuJoCo-Warp counterpart of the Isaac adapter: per-task models (`sim`), entity views and per-link contact forces (`views`), composite-object terms (`terms`), env assembly (`create`) |
| `train` | the native FlashSAC runner on one group (native evaluation, success archive, stop when all solved) |
| `frames`, `controller`, `evaluate` | closed-loop client: the training views and managers fed by evaluator frames |
| `replay` | open-loop client: the native success archive's joint targets |
| `method_rollout` | either deployment rolled out in the training simulation, exported as the benchmark's method rollout (`method-sim`) |

Configuration: `config/envs/robot/sharpa_h2r.yaml`, `config/envs/simulator/mjwarp.yaml`, `config/h2r/default.yaml`
on top of the native `config/flashdexretarget.yaml`. Environment: `requirements/h2r.lock`; tasks are read by the benchmark's loader
`h2r_io` from the package `h2r-io`, pinned there to the h2r_bench tag `h2r-io-v1`.

Tests (CUDA, a packed group; `FDR_H2R_RUN` adds the deployment and method rollout tests; the name mapping
and package tests of the method rollout run without either):

```bash
FDR_H2R_GROUP=<group> FDR_H2R_RUN=<run> python -m pytest tests/h2r -q
```

## Method rollout (method-sim)

Next to its independent evaluation the benchmark reports each method in its own simulator, self-reported.
One task of a finished run, for either deployment:

```bash
python -m flashdex_h2r.method_rollout --deployment policy|replay --run RUN --task TASK --output PACKAGE
```

The package (`h2r-method-rollout-v1`) is imported and scored by `h2r-bench import-method-rollout`. Its method
identity, controller record (`sha256` of the final checkpoint, or `archive_sha256` of the archived rollout)
and initial pose are those of the corresponding client's start request. The rollout runs in the training
simulation (MJWarp, the run's `resolved_config.yaml`, 240 Hz physics and 60 Hz control) in the native
evaluation mode: reference from frame 0 at its own rate, deterministic actions, no object assist, no
terminations, no curriculum, no noise. Only the start differs from the native evaluation: the robot at the
client's initial pose, every object at the task's start state and all velocities zero, where the native reset
(and therefore the success archive) starts with the reference velocities. Ten worlds run from that state
because MJWarp is not bitwise reproducible; the state after every physics step is recorded, mapped to the
task's joints and objects by name. Each world's verdict is the native pass rule (object error averaged over
the control steps after the first 15, at most 3 cm and 30 deg for each hand); an archived rollout replayed
from rest may fail it. A world whose simulation diverges ends at its last finite state and fails.
