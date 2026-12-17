# 相对 original FlashDexRetarget 的 H2R 适配

本文记录当前 H2R 实现相对 original 的差异，对照核对于 2026-11-17。H2R 使用 bench 的统一 task 包（`h2r-task-v1`）与在线协议 `h2r-evaluation-v2`。

| 对照对象 | 版本与范围 |
| --- | --- |
| original | `Holiday-Robot/FlashDexRetarget@6f95e133aa4b7ca6a784eac93725df3de4d41509`（remote `upstream`） |
| H2R 兼容版 | `dex-synth/FlashDexRetarget` 的 `main` 分支；H2R 代码在 `src/flashdex_h2r/`，配方标识 `flashdex-h2r-train-v1`，产物格式 `flashdex-h2r-prepared-v1`／`flashdex-h2r-group-v1`／`flashdex-h2r-training-v1` |
| 共同评估 | `h2r_bench` 封存的 task 包与独立 physical rollout；bench 侧说明见 h2r_bench 的 `docs/methods/flashdexretarget.md` |

选定的上游流水线是 `scripts/retarget/<dataset>.sh`（导入 → 物理 IK → 打包 `motion.pt`）→ `train.py`（Isaac Sim／PhysX 上的 FlashSAC）→ 原生评估与成功归档。
H2R 保留其 IK 配方、`motion.pt` 结构、FlashSAC 学习器与超参数、观测／奖励／终止、物体辅助课程、原生评估、成功归档与“全部通过即停”。原生 Isaac 后端被替换为 MuJoCo-Warp，部署分为两种方式：**闭环最终 checkpoint**（`flashdexretarget`）和**开环回放成功归档**（`flashdexretarget-replay`）。
因此，这不是论文 Isaac 结果的复现：物理后端、机器人模型、场景几何和评估初态都服从共同任务。

## 实现与接口改动

| 项目 | original | H2R 兼容版 |
| --- | --- | --- |
| 任务输入 | `import_human_demo.py` 从原始数据集（TACO、OakInk2、HOT3D）现拟合 MANO，经过滤器得到 clip | `flashdex_h2r.prepare --task` 经 bench 加载器 `h2r_io`（依赖包 `h2r-io`）读取一个 task 目录，使用已解码的 MANO 关节、顶点与世界系腕部旋转；ARCTIC 和 DexterHand 也使用这一入口 |
| 每只手的物体 | 按数据集规则给每只手指派一个刚体（TACO 腕心、OakInk2 接触计数、HOT3D 单物体） | 先用相同的原生规则指派（ARCTIC 和 DexterHand 按单物体规则），再扩展为一组 body：铰接物体的全部部件，以及被手中物体带动、却没有手负责的物体（OakInk2 夹子任务）。扩展后分成两个集合：运动集合（点云、奖励、辅助、成功判据）与接触集合（SDF、指尖距离、接触），被带动的物体不进入接触集合 |
| 机器人 | 自带 `assets/robot/sharpa/bimanual.xml` | bench 的 Sharpa Wave 机器人包（`sharpa_wave-left-right`）；`flashdex_h2r.robot` 在私有副本中按 body 注入原生的掌心、指尖、接触站点，并按原生命名规则重命名碰撞几何 |
| 机器人命名 | 腕部关节（`R_forearm_*`）和掌心 body 名写死在 IK、质量判据与 command 中 | 新增 `common/robot_naming.py`，默认值仍是原生名称；H2R 安装 bench 机器人的腕部关节与掌心 body。改动只涉及名称查找 |
| 单手 task | 只建所在一侧的手 | 统一按双手训练：缺失的一侧作为占位手停放在场景外（腕部抬高 2 m，其余关节为 0），目标恒为停放姿态 |
| 分组 | 一个数据集的全部 clip 打成一个 `motion.pt` | 一个数据集的 10 个 task 打成一个训练组：`flashdex_h2r.pack` 调用原生 `build()`，附加逐 body 参考、物体参考状态、点云网格和 SDF（`group.json`） |
| 训练入口 | `train.py` + Isaac Sim | `flashdex_h2r.train`：用 Hydra 组合原生 `flashdexretarget.yaml` 和 `envs/robot=sharpa_h2r`、`envs/simulator=mjwarp`、`h2r=default` 三个 override，再交给原生 `OffPolicyRunner`；`h2r_training.json` 记录组与 motion 的 hash、停止原因、完成步数和最终 checkpoint 的 hash |
| 物理后端 | `simulator/isaacsim`（PhysX） | `flashdex_h2r/mjwarp`：每个 task 一个 MJWarp 模型（来自 task 的 `scene.xml`），按 CUDA graph 推进；每个 task 一条 clip，环境在各 task 间均分，余数逐个分配。原生 Isaac 适配层的 env、command、sensor adapter 与 per-env-object 分配照常复用 |
| 部署 | 无评估客户端，只有仿真内的原生评估 | `flashdex_h2r.evaluate`：不创建物理，用评估帧（关节、物体 body、接触记录）驱动同一组 views 和 managers，输出解码、滤波后的具名关节目标。`flashdex_h2r.replay`：不读观测，提交成功归档中逐步记录的关节目标 |
| 成功归档 | `RolloutRecord` 保存关节、动作、根部与物体位姿 | `H2RRolloutRecord` 在此基础上增加 reset 时的关节状态和逐步实际施加的关节位置目标，供回放使用；归档的选取规则不变 |
| 环境 | `requirements/isaac_cu128.txt`（Isaac Sim／Lab） | `requirements/h2r.lock`：Torch 2.9.0、MuJoCo 4.0.1、mujoco-warp 4.0.1、Warp 1.16.0；SciPy、trimesh、fast_simplification 固定为原生版本；bench 加载器 `h2r-io` 固定为 h2r_bench 的 tag `h2r-io-v1`。原生导入的对照环境另见 `requirements/h2r-native-import.txt` |

控制器不能提交物体状态、辅助力、reset 或提前终止。训练 seed（42）与评估 seed 分开；同一 task 的 `sim`、`sim-dr` 使用同一 checkpoint 或归档。
方法私有仿真中的状态只用于训练和诊断，实际成绩来自 bench 的 physical rollout。

## 保留的算法与默认参数

### 物理 IK

H2R 直接调用原生 `_ik_model`、`_track`、`best_run`、`_ik_dynamics`；参数读取原生 `config/retarget/kinematic_retargeting.yaml` 的 `retarget` 段，不做 override。

| 参数／步骤 | original 与 H2R 共用值 |
| --- | --- |
| 目标与约束 | 掌心 weld（`torque=10`），指尖 connect（`torque=1`，ring／pinky 的 solimp 宽度 ×3），物体 weld（`torque=10`，solref `0.002`） |
| IK 动力学 | `armature=1`，无阻尼；PD 取临界阻尼 `kv = 2·sqrt(kp·M_ii)`，区分腕部与手指的 `kp` |
| 推进 | 参考 60 Hz，`sim_dt=0.002083 s`；每帧后 settle 80 步：放开指尖约束，关节按 IK 角度 PD 保持，由接触推出穿透 |
| 初始化与恢复 | 首帧 48 次随机初值、各 30 步（指尖 jitter 2 mm），再收敛 60 步；最近 15 帧平均指尖误差超过 45 mm 时重启，冷却 30 帧；`approach` 关闭 |
| 选优与平滑 | 6 次 attempt，取“平均指尖误差 + 0.5 × 最大手物穿透”最小者；3 帧均值平滑并丢弃前 3 帧 |
| 人手参考 | 原生 `clips.mano_reference`；指尖为 MANO 顶点（与 `import_human_demo.yaml` 相同）；原生 30→60 Hz 重采样（位置线性，旋转 slerp） |
| contact pair | 手–静态物、手–物体、不同物体之间、指尖 link 自碰撞的原生规则 |
| 质量判据 | 原生 `palm_acc_spike`、`tip_tracking`、`hand_obj_penetration`、`hand_desk_penetration`；只记录不剔除，与原生一致 |

### 打包与训练

| 项 | original 与 H2R 共用值 |
| --- | --- |
| `motion.pt` | 原生 `build()`，物体速度平滑 `vel_sigma=2`，接触阈值 0.015 m，SDF 网格 128³ |
| 时钟 | 物理 240 Hz（`dt=0.0041666667`），`decimation=4`，控制 60 Hz；episode 20 s |
| 学习器 | FlashSAC（`config/runner/flashsac.yaml` 不变）：2048 个环境，回放缓冲 5000 万行（float16、compact obs），`buffer_min_length=1e5`，seed 42 |
| 观测、奖励、终止 | 原生 `config/envs/flashdexretarget` 的全部 term 和权重；残差动作、低通滤波与限幅 |
| 课程 | xfrc 物体辅助的自适应课程；重力课程与 Isaac 路径一样不作用于物理 |
| reset | 沿参考随机起始帧，物体带参考速度；`ref_noise`、`static_offset`、`perturb` 在原生配方中本就关闭（H2R 遇到开启会报错） |
| 评估与归档 | 每 20M 环境步从第 0 帧做一次确定性 rollout，每条参考保留首次通过（物体 3 cm／30°）的 rollout；全部参考进入归档即停 |

**单刚体等价性**：只有一个 body 的 slot（28 个刚体任务）中，点云采样、观测、奖励、SDF、辅助力、掉落终止和成功判据都退化为原生表达式，点云沿用原生 `obj_surface_keypoints`。

## 明确不同的参数与时间边界

| 项目 | original | H2R 处理与原因 |
| --- | --- | --- |
| 训练预算 | `num_env_steps=500M` | 每组上限 400M（项目决定），仍保留全部通过即停 |
| checkpoint 保留 | `runner.keep_last_checkpoint_only=true`，只留最新的 `step<N>/` | `false`：保留每 20M 步的 `step<N>/`（不含回放缓冲时每个约 1.3 GB，400M 约 26 GB），以便评估最终以外的 checkpoint；不影响训练过程 |
| 回放缓冲位置 | `buffer_device_type: cuda` | `cpu`：使用锁页主机内存并映射给 GPU 直接读写（原生已有的开关）。5000 万行约 88 GB，放不进 80 GB 的 GPU |
| 物理引擎 | PhysX（位置迭代 8），`friction=2.0` | MuJoCo-Warp，solver、cone、impratio、摩擦（2.0）、惯量、碰撞凸包全部取自 task 的 `scene.xml`；只把步长改为 240 Hz（task 名义步长为 300 Hz） |
| 机器人执行器与重力补偿 | 原生 MJCF：腕部平移 `kp=350, kv=15`、旋转 `kp=60, kv=3`，力限 ±100，armature 0.1；训练中 `robot_gravcomp=0.0` | 取 bench 机器人包：腕部平移 `kp=300`、旋转 `kp=100`，`kv` 与 armature（1.0）由机器人包给定；手指 `kp`／`kv` 与原生相同，力限 ±0.638 改由关节 actuator-force 限位实现；机器人 body 的重力补偿取 task 的 gravcomp（1.0） |
| 场景几何 | 每只手只放被指派的物体，碰撞几何为 CoACD 凸分解；静态支撑为从数据拟合的圆盘 | task 的全部物体（含被动物体与铰接部件）、桌面、支撑和固定网格；碰撞几何为 task 的凸包。IK 场景同样如此，因此原生 `hand_far_below_desk` 判据不计算 |
| 原生预处理 | desk 拟合、悬空物体检测等过滤器可以剔除 clip | 不剔除：bench 的任务集合固定，每个 task 都要准备 |
| 接触观测 | PhysX 接触传感器：每个 link 的净接触力 | 复用原生 sensor adapter，净力改由 MJWarp 的逐接触力计算：沿 body 树把接触归到 link（固定子 body 计入所属 link），body2 加力、body1 减力，取最后一次求解的结果；reset 后清零。SDF 门控 margin 为 body 包围半径 + 0.015 m，与原生相同 |
| 复合物体（适配变体） | 每只手一个刚体 | ARCTIC 10 个、OakInk2 2 个 task：几何类 term 逐 body 计算（每手 128 个点按 bench 计分采样方式在 body 间均分，奖励半径按 body 归一化，SDF 取接触集合中最近的 body，成功判据按误差最大的 body，任一 body 掉落即终止）；位姿类观测保留一个主部件；辅助力施加到运动集合中的每个 body；reset 写入全部物体关节 |
| 参考时间对齐 | 原生 clip 从第 0 帧开始 | 参考开头复制 3 帧首帧，IK 平滑丢掉 3 帧后，第 k 帧正好对应共同时间 k/60 s |
| 评估初态 | 原生评估从第 0 帧开始，带参考速度 | bench 从参考第 0 帧、零速度开始，没有 warm-up；不作修正。机器人初态取 IK 首帧（回放取归档 reset 状态），并裁剪到关节范围：IK 首帧会在手指关节上越限约 3e-4 rad，而 bench 拒绝越限初态 |
| 部署时钟 | 无 | 客户端在 start 中声明 1/60 s 的控制周期；评估物理步长由 bench 决定（当前 300 Hz，每个控制步 5 个物理步）。闭环第 k 帧观测对应参考第 k+1 帧，与原生 reset 后的推进一致 |
| 接触覆盖 | 无 | 闭环客户端要求 `robot-all-v1`（含手内与双手之间的接触），评估服务须设 `contact_sensing.include_robot_robot=true`，否则拒绝 start |
| 回放身份 | 无 | 回放绑定上报归档文件的 `archive_sha256`；没有归档的 task 拒绝 start，按失败计分，不回退到闭环 |
| 日志 | W&B online | `logger.wandb.mode=offline` |

因此，当前结果不能称为与原生 Isaac 训练逐值等价。保留的是 IK、学习与评估配方；物理、机器人与场景服从共同任务。

## 工程范围与验证边界

对原生文件的修改只限于名称查找和 IK 的列映射：

- `retarget/robot_hand/ik.py`：`_Solver`／`_track` 新增可选参数 `columns`、`objects`，用来按名称定位参考列、支持任意数量的物体；默认值的行为与原生相同。
- `scene.py`、`quality.py`、`motion_tracking_base.py`：腕部关节和掌心 body 名改从 `common/robot_naming.py` 读取。
- `pyproject.toml`：包含 `flashdex_h2r`。

其余功能都在新增的 `src/flashdex_h2r/` 和 `config/envs/robot/sharpa_h2r.yaml`、`config/envs/simulator/mjwarp.yaml`、`config/h2r/default.yaml` 中。原生 Isaac 训练、原生导入与原生 IK 入口的逻辑未改动；其中原生导入与原生 IK 在本机运行过，Isaac 训练没有重新运行。

方法侧测试 `tests/h2r/test_mjwarp_backend.py`（需要 CUDA 和打包好的组；提供训练 run 时运行部署测试）覆盖：

- MJWarp 的 body／站点位置、速度与 CPU MuJoCo 一致。
- 逐 link 接触净力，在两个引擎找到相同接触对的状态上与 CPU `mj_contactForce` 一致（差值 ≤0.014 N，最大力 446 N）。
- reset 写入全部物体关节的参考状态；占位手保持停放。
- 把训练环境的状态作为评估帧送入闭环客户端时，24 个控制步内输出的关节目标与训练环境一致（三个调试任务最大差 3.4e-5 rad）。
- 成功归档记录的目标与重放所得一致。

对照记录位于 bench 的 `runs/checks/20261116-flashdexretarget/`：

- TACO `seq_20231002_063` 上，原生导入 + 原生 Sharpa IK 的指尖误差为 130.8 mm（被标记）；本适配约 20 mm。两者的机器人模型、世界坐标和物体几何不同，只说明 IK 链路可用。
- 3M 步调试策略在 TACO、ARCTIC box、OakInk2 夹子三个任务上，经 bench MuJoCo `sim` 走通闭环与回放两种方式；回放命令连续、落在控制网格上，初态与归档一致。调试 checkpoint 不代表方法成绩。

## 方法内 rollout 的导出

bench 在独立评估之外，还报告方法在自己的仿真里的表现（`method-sim`，自报）。`flashdex_h2r.method_rollout` 对两种部署各导出一个 task 的 rollout：

```bash
python -m flashdex_h2r.method_rollout --deployment policy|replay --run RUN --task TASK --output PACKAGE
```

| 项目 | 原生评估 | 导出的 rollout |
| --- | --- | --- |
| 仿真 | 训练环境（MJWarp，240 Hz × 4） | 相同：按训练 run 的 `resolved_config.yaml` 只为该 task 建 10 个 world（MJWarp 不逐位可复现） |
| 部署产物 | 当时的策略 | `policy`：最终 checkpoint 的确定性动作，观测为训练环境的原生观测；`replay`：归档 rollout 的逐步关节目标。方法身份、controller 记录与初始姿态同对应评估客户端的 start |
| 初态 | 参考第 0 帧，带参考速度 | 评估初态：客户端提出的机器人姿态、task 的物体首帧状态、全部速度为零，按名称写入；没有 warm-up |
| 辅助与随机 | 无物体辅助、无终止、无课程、无噪声 | 相同；结束时核对没有施加外力 |
| 记录 | 每个控制步 | 每个物理步后的广义坐标，按名称映射到 task 的关节、物体根与物体关节 |
| 判定 | 物体误差的时间平均（前 15 个控制步不计）不超过 3 cm／30° | 相同的 `TrackingPerformance`，逐 world 给出 |

成功归档产生于带参考速度的原生评估，从静止开始回放时可能不再通过原生判定，这是如实结果，判定标准的说明里写明了这一差别。导出只读取训练产物，不改变训练、评估客户端和已有 checkpoint 的格式。包由 bench 的 `import-method-rollout` 导入并用共同指标计分。

正式运行与评估范围见 h2r_bench 的方法页。
