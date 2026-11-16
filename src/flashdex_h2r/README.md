# flashdex_h2r: FlashDexRetarget on H2R benchmark tasks

Runs the native FlashDexRetarget recipe on sealed `h2r-task-v1` task directories and serves the trained
policy to the H2R evaluator (`h2r-evaluation-v2`). Usage, evaluation commands and the interpretation of
results are documented on the benchmark side (`docs/methods/flashdexretarget.md` in h2r_bench).
What differs from upstream and what is kept is listed in [docs/upstream-differences.md](../../docs/upstream-differences.md).

| Module | Role |
| --- | --- |
| `h2r_io/` | the benchmark's task loader (exported copy, `SOURCE.json` records its commit) |
| `robot` | benchmark Sharpa Wave robot with the native names, sites and contact links |
| `inputs`, `ik`, `prepare` | per task: MANO reference, native object assignment extended to body sets, native MuJoCo physics IK (6 attempts) -> `prepared/` |
| `pack` | one dataset's prepared tasks -> native `motion.pt` + per-body references, meshes, SDF grids (`group.json`) |
| `mjwarp/` | MuJoCo-Warp counterpart of the Isaac adapter: per-task models (`sim`), entity views and per-link contact forces (`views`), composite-object terms (`terms`), env assembly (`create`) |
| `train` | the native FlashSAC runner on one group (native evaluation, success archive, stop when all solved) |
| `frames`, `controller`, `evaluate` | closed-loop client: the training views and managers fed by evaluator frames |
| `replay` | open-loop client: the native success archive's joint targets |

Configuration: `config/envs/robot/sharpa_h2r.yaml`, `config/envs/simulator/mjwarp.yaml`, `config/h2r/default.yaml`
on top of the native `config/flashdexretarget.yaml`. Environment: `requirements/h2r.lock`.

Tests (CUDA, a packed group; `FDR_H2R_RUN` adds the deployment test):

```bash
FDR_H2R_GROUP=<group> FDR_H2R_RUN=<run> python -m pytest tests/h2r -q
```
