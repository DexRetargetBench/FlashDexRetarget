# 在 DexRetargetBench 上运行 FlashDexRetarget

H2R 适配在 `src/flashdex_h2r/`，相对原生配方的差异见 [upstream-differences.md](upstream-differences.md)。当前对应 suite v0.4（机器人包 `vw_free_sharpa_wave-left-right`）。

流程：每个 task 目录 → 原生 MuJoCo 物理 IK（6 次尝试）→ `prepared/` → 按数据集打包为一个训练组 → 一组一个 FlashSAC 策略（MJWarp，500M 环境步）→ 两种部署：闭环最终 checkpoint（`flashdexretarget`）与开环回放原生成功归档（`flashdexretarget-replay`）→ bench 共同指标。

## 1. 环境

`FLASHDEX_ROOT` 是本仓库的 checkout（含 git 子模块 `third_party/rsl_rl_flashsac`），`FLASHDEX_ENV` 是方法的独立环境，不安装 bench。用 Python 3.11 创建，按锁文件安装依赖（`-e` 行由第三条命令按本机 checkout 安装；`torch==2.9.0+cu128` 来自 PyTorch 的 CUDA 12.8 索引）：

```bash
uv venv --python 3.11 "$FLASHDEX_ENV"
uv pip install --python "$FLASHDEX_ENV/bin/python" -r <(grep -v '^-e ' "$FLASHDEX_ROOT/requirements/h2r.lock") \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python "$FLASHDEX_ENV/bin/python" --no-deps -e "$FLASHDEX_ROOT" -e "$FLASHDEX_ROOT/third_party/rsl_rl_flashsac"
```

以下命令在同一 Bash 会话中运行。`BENCH` 是 bench 的 checkout（自带 `.venv`），`SUITE` 是 `h2r-bench prepare-suite` 输出的 suite 目录，`OUT` 是输出根目录，`MANO_ROOT` 是 MANO 模型目录（原生人手参考需要）：

```bash
set -euo pipefail
ROBOT="$SUITE/robots/vw_free_sharpa_wave-left-right"
M="$OUT/methods/flashdexretarget-<suite>-seed42-<date>"
PY="$FLASHDEX_ENV/bin/python"
export MUJOCO_GL=disabled PYTHONPATH="$FLASHDEX_ROOT/src" MANO_ROOT
bench() { "$BENCH/.venv/bin/h2r-bench" "$@"; }
name() { echo "$1" | sed 's#/#-#g; s#+#_#g'; }   # case_id -> 与 declare-evaluation --suite 相同的名称
mkdir -p "$M"/{prepared,build,groups,runs,logs}
```

## 2. 逐 task 准备

每个 task 单独运行原生 IK 配方（无须 GPU），计入该 case 的构建记录：

```bash
bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do
  N=$(name "$CASE")
  CUDA_VISIBLE_DEVICES= bench time-stage --record "$M/build/$N.jsonl" --stage prepare \
    --artifact "$M/prepared/$N/prepared.json" -- \
    "$PY" -m flashdex_h2r.prepare --task "$TASK" --output "$M/prepared/$N" --workers 6 \
    > "$M/logs/prepare-$N.log" 2>&1
done
```

`prepared/<name>/`（`flashdex-h2r-prepared-v2`）含 60 Hz 的腕部世界位姿与手指关节轨迹、各手的物体集合与参考状态、物体网格和 IK 质量记录；`prepared.json` 绑定 `task_id` 与源文件 hash，并记录腕坐标的基准朝向与奇异方向余量。

## 3. 打包与训练（每个数据集一次）

打包和训练服务该数据集的全部 case，计入该组的共享构建记录（`--cases`）。`--wrist-base` 选择腕坐标基准朝向的粒度：`reference`（默认，每条参考每只手一个）或 `side`（每侧一个）。

```bash
for D in hot3d taco oakink2 arctic dexterhand; do
  mapfile -t CASES < <(bench list-suite "$SUITE" | awk -F'\t' -v d="$D" 'index($1, d "/") == 1 {print $1}')
  PREPARED=(); for C in "${CASES[@]}"; do PREPARED+=("$M/prepared/$(name "$C")"); done
  mkdir -p "$M/runs/$D"
  bench time-stage --record "$M/runs/$D/build.jsonl" --stage prepare --artifact "$M/groups/$D/motion.pt" \
    --cases "${CASES[@]}" -- "$PY" -m flashdex_h2r.pack --prepared "${PREPARED[@]}" --robot "$ROBOT" \
    --output "$M/groups/$D" > "$M/logs/pack-$D.log" 2>&1
done

D=arctic GPU=0   # 每组一张 GPU，长训练使用持久会话
mapfile -t CASES < <(bench list-suite "$SUITE" | awk -F'\t' -v d="$D" 'index($1, d "/") == 1 {print $1}')
CUDA_VISIBLE_DEVICES="$GPU" bench time-stage --record "$M/runs/$D/build.jsonl" --stage train \
  --artifact "$M/runs/$D/run/train/final/flashsac.pt" --cases "${CASES[@]}" -- \
  "$PY" -m flashdex_h2r.train --group "$M/groups/$D" --output "$M/runs/$D/run" > "$M/logs/train-$D.log" 2>&1
```

默认配置：2048 个环境、训练 seed 42、上限 500M 环境步、每 20M 步原生评估，全部 clip 进入成功归档即停。50M 行的回放缓冲（约 88 GB）放在锁页主机内存，每个训练约占 130 GB 主机内存。每 20M 步的 checkpoint 全部保留在 `run/train/step<N>/`（每个约 1.2 GB）。`run/h2r_training.json` 记录组与 motion 的 hash、实际配置、停止原因、完成的环境步数、最终 checkpoint 及其 hash；`run/train/success/` 是原生成功归档。只为检查链路的短训练须显式覆盖预算，例如 `num_envs=256 num_env_steps=3000000 eval.interval=1000000 runner.agent.buffer_max_length=4000000`，其 checkpoint 不是正式结果。

## 4. 评估

| 方式 | `--method` | 客户端 | 绑定上报 |
| --- | --- | --- | --- |
| 闭环最终 checkpoint | `flashdexretarget` | `flashdex_h2r.evaluate --run RUN` | checkpoint 路径与 sha256、完成的交互步数 |
| 开环回放成功归档 | `flashdexretarget-replay` | `flashdex_h2r.replay --run RUN` | 归档 rollout 路径与 `archive_sha256`、归档时的交互步数 |

两种客户端都以 `task_id` 在训练组中查找 case；腕部目标与初始姿态以 7 数世界位姿提交，控制周期 1/60 s。闭环客户端默认在 CPU 上运行，不需要 GPU（`--device cuda:0` 可改用 GPU）。启动时编译控制步，需要 C++ 编译器，新的张量形状约需 1 分钟，结果缓存在 `TORCHINDUCTOR_CACHE_DIR`（默认 `/tmp/torchinductor_<用户>`）；`--no-compile` 跳过编译，但每步更慢。它要求 `robot-all-v1` 接触覆盖，评估服务须加 `contact_sensing.include_robot_robot=true`。回放客户端在没有归档的 task 上拒绝 start，按失败计分。

逐 case 声明。复合物体 task（ARCTIC 10 个、OakInk2 2 个）是适配变体，须单独成组：

```bash
BATCH=$(bench create-evaluation-batch --root "$OUT/evaluation" --label flashdexretarget)
bench list-suite "$SUITE" | while IFS=$'\t' read -r CASE TASK; do
  N=$(name "$CASE") D=${CASE%%/*}
  bench prepare-metrics task="$TASK" batch="$BATCH" name="$N"
  VARIANT=(); "$BENCH/.venv/bin/python" -c 'import json, sys; c = next(c for c in json.load(open(sys.argv[1]))["cases"]
if c["case_id"] == sys.argv[2]); sys.exit(max(len(s["mjcf"]) for s in c["bodies"].values()) == 1)' \
    "$M/groups/$D/group.json" "$CASE" && VARIANT=(--variant composite-object --group-prefix composite-object)
  for METHOD in flashdexretarget flashdexretarget-replay; do
    bench declare-evaluation --batch "$BATCH" --method "$METHOD" --case "$CASE" --task "$TASK" \
      --spec "inputs/metric-specs/$N" --run-prefix "$METHOD-$N" --backend mujoco \
      --training-seed 42 --training-backend mjwarp "${VARIANT[@]}" \
      --build-record "$M/build/$N.jsonl" --shared-build-record "$M/runs/$D/build.jsonl"
  done
done
```

每个 case、每种方式、每个模式启动一次评估服务并连接对应客户端（`RUN=$M/runs/<dataset>/run`）：

```bash
MODE=sim   # 或 sim-dr
SOCKET="/tmp/h2r-fdr-$$.sock"
CUDA_VISIBLE_DEVICES="$GPU" bench evaluate-server task="$TASK" spec="$BATCH/inputs/metric-specs/$N" \
  mode="$MODE" backend=mujoco training_seed=42 training_backend=mjwarp contact_sensing.include_robot_robot=true \
  socket="$SOCKET" batch="$BATCH" name="$METHOD-$N-$MODE" timeout_s=900 video.enabled=false \
  > "$BATCH/logs/server-$METHOD-$N-$MODE.log" 2>&1 &
until [ -S "$SOCKET" ]; do sleep 1; done
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m flashdex_h2r.evaluate --socket "$SOCKET" --run "$RUN" \
  --output "$BATCH/controllers/$METHOD-$N-$MODE"     # 回放：flashdex_h2r.replay，参数相同
wait
```

客户端输出目录保存 hello、上报的 binding 与逐步记录，仅供方法诊断。以 controller 镜像参加 leaderboard 的 Bench-evaluated 档时，同样须让评估服务打开 `contact_sensing.include_robot_robot`（bench 的 `examples/submission/evaluate_image.sh --server-option`）。

### 方法内 rollout（method-sim，自报）

`method-sim` 须在导入之前声明（`declare-evaluation --modes method-sim --method-sim-trajectories 10`，其余参数同上），导入名为 `<run-prefix>-method-sim`：

```bash
PKG="$M/method-rollouts/$METHOD-$N"   # policy 对应 flashdexretarget，replay 对应 flashdexretarget-replay
CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m flashdex_h2r.method_rollout --deployment policy --run "$RUN" --task "$TASK" --output "$PKG"
bench import-method-rollout --package "$PKG" --task "$TASK" --spec "$BATCH/inputs/metric-specs/$N" \
  --batch "$BATCH" --name "$METHOD-$N-method-sim"
bench summarize-evaluations --batch "$BATCH"
```

rollout 的条件与判定见 [upstream-differences.md](upstream-differences.md#方法内-rollout-的导出)。

## 已知限制

- TACO `seq_20230930_121` 的 IK 首帧中，右手拇指掌骨插入桌面 22.65 mm，超过 bench 的 2 cm 初态规则，评估会拒绝该初态。
- 原生训练在随机参考帧 reset、物体带参考速度；原生评估与成功归档从第 0 帧开始、带参考速度。bench 从第 0 帧、零速度开始，没有 warm-up，这一差异不作修正。
- 开环回放在 bench 物理中没有反馈修正，`sim-dr` 下预期明显变差，这是有效结果。保留原生“全部通过即停”，最终 checkpoint 对较早通过的参考可能已经退化；两种方式不逐任务取较好者。
- suite v0.4 上目前只验证了链路（3M 步调试策略），没有正式训练结果。
