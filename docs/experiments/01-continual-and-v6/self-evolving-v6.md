# PoU 顶树突选择性解锁与外部三轨扩展（`self-evolving-v6` / `2026-11-30`）

## 1. 实验定位、研究问题与源码/证据映射

`self-evolving-v6` 是无梯度/无反向传播持续学习手工模块化谱系（`self-evolving-v1 ~ v6`）的终结版本，针对前序 `v5` 与 [`continual-standard-v1`](continual-standard-v1.md) 暴露出的两大核心痛点展开受控验证：

1. **Part I（`TransferA8World` 选择性分支解锁，`n=20` 共 `320` 次运行）**：在 `v5` 中，旧任务积累的高强度正交锁定导致新规则出现局部冲突时产生严重掌握期负迁移死锁（`v5_a8_mirror_related` 需要 `978.0 / 1173.0` 回合才达 70% 且终局停滞在 `0.7160 / 0.7000`）。`v6` 设计 **Partition-of-Unity（PoU）互补顶树突门控**与**无 `era_id` 负惊奇局部招募/二阶矩衰减解锁**，检验能否在不损伤旧独有规则（`ret_era0_unique_acc`）的前提下彻底打破掌握死锁。
2. **Part II（`continual-standard-v1` 第 9 臂 `local_pou_dendrite` 外部三轨 9 臂同台，`n=20` 共 `540` 次运行）**：针对 `continual-standard-v1` 中 `seq_fashion_delay` 触发消融反超与 `seq_rotmnist` 严重压制单任务即时塑料性（`DIAG_ACC`）的问题，将零额外参数的**胞体-树突联结读出交互**、**读出零空间混合反馈**与**层级软化正交投影**（`build_hier_orth_projectors`）注入同一双隔室网络，在零额外参数下与原锁定 8 臂同台校验能否消除 `ablation_beats_primary` 并缩小与全反传天际线 `bptt_agi_orth` 的差距。

### 源码与冻结证据映射表

| 部分 / 文件 | 路径 / 档案归属 | 职责与状态说明 |
|---|---|---|
| Part I 实验代码（已历史封存） | Git Tag `archive/pre-v3-2026-12-01`（原路径 `experiments/pulse_game/self_evolving_v6_selective_unlock.py` 与 `test_self_evolving_v6_selective_unlock.py`） | 2026-12-01 目录精简时已随 `pulse_game/` 封存；本地保留完整冻结结果与指标汇总 |
| Part I 冻结证据 JSON | [`a8_selective_unlock_20seed.json`](../../evidence/self-evolving-v6/a8_selective_unlock_20seed.json) | `2 variants × 8 arms × 20 eval_seeds (4601..4620) = 320` 次运行结果（`SHA-256: 25ad127eff258314cd2d3c28b93ab621c3f1c4b731c0b443a9d9fa0636bd6b7c`） |
| Part II 现行核心模型 | [`models.py`](../../../experiments/continual_benchmark/models.py) | `pou_conj_rollout_train`、`pou_conj_eval_rollout`、`pou_eval_with_traj`、FP64 `_cap_eigs_f64` 与 `build_hier_orth_projectors` |
| Part II 现行运行与标定器 | [`runner.py`](../../../experiments/continual_benchmark/runner.py) | `local_pou_dendrite` 臂（`LOCKED_HPARAMS_V1`、`conj_alpha = 0.55`、`B_eff` 零空间混合反馈与 `m=5` 开发标定网格） |
| Part II 统计与单测 | [`stats.py`](../../../experiments/continual_benchmark/stats.py) · [`test_continual_benchmark.py`](../../../experiments/continual_benchmark/tests/test_continual_benchmark.py) | `continual-stats-v1` 全量 $2^{20}$ 置换检验与 `local_pou_dendrite` 零 `Tensor.backward()` 断言 |
| Part II 冻结证据 JSON | [`continual_standard_v1_9arms_20seed.json`](../../evidence/self-evolving-v6/continual_standard_v1_9arms_20seed.json) | 将只读基线 `480` 次与 `local_pou_dendrite` `60` 次按统一排序合并的 `540` 次同台数据（`SHA-256: 72f7e511be4978daaed216c785429d32aaba332955b61c2ddc394fe528838e0d`） |
| 官方证据总报告 | [`docs/evidence/self-evolving-v6/README.md`](../../evidence/self-evolving-v6/README.md) · [`continual-standard-v1.md`](continual-standard-v1.md) | 两部分完整统计表、`audit_flags` 披露与基线关联 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 Part I：`TransferA8World` 选择性分支解锁协议

- **世界结构**：输入端口维数 `P = 24`、动作维数 `A = 8`、无 `era_id` 与端口切片，由 `4D` 共有非线性流形 `u_shared`、`10D` 高方差干扰子空间与 `4D` 无关前史子空间组成，全生命不重置连续运行 `3,200` 次访问（`visits_executed = 3200`）。设立两套分布变体 `standard` 与 `holdout`。
- **种子严格隔离**：开发调优限定于 `dev_seeds = (4551, 4552, 4553, 4554, 4555)`（`m = 5`）；留出盲测限定于 `eval_seeds = (4601, ..., 4620)`（`n = 20`），每组 `8` 臂 × `2` 变体 × `20` 种子 = **`320` 次正式运行**。
- **8 个实验臂定位**：
  - `pou_related`（`6,792` 参数）：先经历共享流形相关的 Era 0，再无提示切换至冲突/拓展的 Era 1（含全套 PoU 门控 + 负惊奇招募 + 截断正交保护）。
  - `pou_unrelated`（`6,792` 参数）：等经历但前史规则与 Era 1 无关的对照臂。
  - `pou_cold`（`6,792` 参数）：无先验历史直接从零开始学习 Era 1 的冷启动基准。
  - `pou_no_surprise`（`6,792` 参数）：因果消融 1 — 关闭 `use_surprise`，不再触发负惊奇招募、学习率提升与 Adam 二阶矩衰减。
  - `pou_no_orth`（`6,792` 参数）：因果消融 2 — 关闭任务间协方差正交投影（`post_life_cov_h = 0.0`）。
  - `pou_dual_perm`（`6,792` 参数）：结构校验组 — 同步对感官端口与动作通道执行随机置换验证双端等变性。
  - `pou_shuffled_reward`（`6,792` 参数）：阴性对照 — 随机洗牌每拍外部奖赏信号破坏因果信用。
  - `v5_a8_mirror_related`（`4,168` 参数）：前序 V5 单一读出正交基准（验证 V6 相对 V5 负迁移死锁的改进）。
- **预设指标口径**：主指标 `era1_ep_to_70`（**越低越好**，到达 Era 1 70% 准确率所需回合数，上限封顶 `1600.0`）；辅助指标 `era1_early_acc`（前 12 块热启动准确率）、`era1_final_acc`、`ret_era0_unique_acc`（Era 1 末对 Era 0 独有规则保持率）、`zF_era1_acc` 与 `zF_era0_unique_acc`（关闭快权重后的纯慢系统准确率）、`cos_wm_align`（权重镜像余弦对齐度）及 `post_life_cov_h`。

### 2.2 Part II：`continual-standard-v1` 9 臂外部三轨扩展协议

严格沿用 [`continual-standard-v1`](continual-standard-v1.md) 的三条外部公开序列轨道（`seq_fashion_delay`、`seq_pmnist_delay`、`seq_rotmnist`）、`DEV_SEEDS_V1 (1901..1905)` 3 点开发网格校准、`EVAL_SEEDS_V1 (2001..2020)` 20 种子盲测、`epochs = 6, batch_size = 500, lr = 7.0e-3` 与单共享头零回放约束。仅新增第 9 臂 `local_pou_dendrite`（`60` 次评测运行），在**精确同参数量**（Fashion `26,498` / MNIST `27,530`）下与冻结 8 臂（`480` 次）合表分析，报告分别以 `local_pou_dendrite` 与原基线 `local_wm_dendrite` 为参照的双重配对统计及 `audit_flags`。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下 Part I 公式核验自冻结证据报告 [`self-evolving-v6/README.md`](../../evidence/self-evolving-v6/README.md) 第 1 节记录的已封存源码机制；Part II 公式则逐行核验自现行源码 [`models.py`](../../../experiments/continual_benchmark/models.py) 与 [`runner.py`](../../../experiments/continual_benchmark/runner.py)。

### 3.1 Part I：PoU 顶树突互补读出与无 `era_id` 负惊奇选择性解锁

在 `4×16=64` 模块化胞体读出 $\mathbf{h}_{\text{dec}} \in \mathbb{R}^{64}$ 之上，慢顶树突产生上下文门控 $\mathbf{g}_{\text{ctx}}$，构造维度翻倍但形成单位分解（Partition of Unity）互补加权的 `128` 维读出特征向量（前 `64` 维承载共享先验支路，后 `64` 维由负偏移 $b_d = -1.15$ 初始压抑而作保留支路）：

$$
\mathbf{g}_{\text{ctx}} = \sigma\!\Big(2.5 \cdot \left(U_d \mathbf{x} + \mathbf{b}_d\right)\Big) \in (0, 1)^{64}, \qquad \mathbf{z}_{\text{dec}} = \begin{bmatrix} \mathbf{h}_{\text{dec}} \odot (\mathbf{1} - \mathbf{g}_{\text{ctx}}) \\ \mathbf{h}_{\text{dec}} \odot \mathbf{g}_{\text{ctx}} \end{bmatrix} \in \mathbb{R}^{128}
$$

仅依据慢系统预期价值 $r_{\text{slow, exp}}$ 与外部真实奖赏 $r_{\text{ext}}$ 的单边负向落差在线更新平滑惊奇度 `surprise_ema`，当存在已巩固先验且开启惊奇解锁时，按 `surp_level` 同步调高探索率、阻断快权重掩盖冲突、并在单块平均惊奇度超过阈值 `0.20` 时定向衰减保留支路二阶矩缓存（释放重塑自由度）：

$$
\text{neg\_surp} = \max\!\left(0,\; r_{\text{slow, exp}} - r_{\text{ext}}\right), \qquad \text{surp\_level} = \min\!\left(1,\; \frac{\text{surprise\_ema}}{0.24}\right), \qquad \epsilon_{\text{explore}} = 0.05 + 0.22 \cdot \text{surp\_level}
$$

$$
r_{\text{fast}} = r_{\text{ext}} - 0.90 \cdot \text{neg\_surp}, \qquad \text{surp\_boost} = 1 + 2.6 \cdot \min\!\left(1,\; \frac{\text{surprise\_ema}}{0.25}\right), \qquad \mathbf{v}_{\text{Adam}}\!\left[U_d;\; W_{\text{out}, :, 64:128}\right] \leftarrow 0.82\, \mathbf{v}_{\text{Adam}}\!\left[U_d;\; W_{\text{out}, :, 64:128}\right] \;\; (\text{if } \overline{\text{surp}} > 0.20)
$$

### 3.2 Part II：零额外参数联结胞体-树突读出与本地链式反传分解（`models.py` / `runner.py`）

在保持 `continual-standard-v1` 前向状态方程 $\mathbf{h}_t, \mathbf{d}_t$ 与对角资格迹完全不变的前提下，`pou_conj_rollout_train` / `pou_conj_eval_rollout` 将序列末态拼接向量改写为含二阶乘积交互 $\mathbf{h}_{T} \odot \mathbf{d}_{T}$ 的零额外参数联结形式（`conj_alpha` $\alpha = 0.55$）：

$$
\mathbf{z}_{\text{final}} = \begin{bmatrix} \mathbf{h}_{T} \\ \mathbf{d}_{T} + \alpha\, (\mathbf{h}_{T} \odot \mathbf{d}_{T}) \end{bmatrix} \in \mathbb{R}^{128}, \qquad \boldsymbol{\ell} = W_{\text{out}}\, \mathbf{z}_{\text{final}} + \mathbf{b}_{\text{out}}
$$

在 `torch.no_grad()` 内，收到后半支路反传误差切片 $\mathbf{f}_{z_1}$ 后，由代码第 449–451 行显式执行局部乘积链式法则分解回胞体与树突各自的误差信号 $\mathbf{f}_h, \mathbf{f}_d$，驱动各自对角资格迹：

$$
\begin{bmatrix} \mathbf{f}_{z_0} & \mathbf{f}_{z_1} \end{bmatrix} = \mathbf{e}_{\text{out}}\, B_{\text{eff}}^\top, \qquad \mathbf{f}_h = \mathbf{f}_{z_0} + \alpha\, \mathbf{f}_{z_1} \odot \mathbf{d}_{T}, \qquad \mathbf{f}_d = \mathbf{f}_{z_1} \odot (\mathbf{1} + \alpha\, \mathbf{h}_{T})
$$

### 3.3 正交零空间混合反馈矩阵与 FP64 特征值截断层级正交投影（`runner.py` / `models.py`）

为防止任务切换后由权重镜像更新的 $B_{\text{wm}}$ 与新任务读出投影子空间过度锁定导致隐层“死锁”，`local_pou_dendrite` 额外维护一张独立于 `seed` 采样（`seed_null = 65000 + seed`）的固定正态基矩阵 $B_{\text{null}} \sim \mathcal{N}(0, 1/A)$，并在任务 $t \ge 1$ 时将其经当前读出投影 $P_z$ 过滤至未占用零空间后混入有效反馈通道：

$$
B_{\text{eff}} = \begin{cases} 0.70\, B_{\text{wm}} + 0.30\, B_{\text{null}}, & t = 0 \text{ 或 } P_z \text{ 尚未构建} \\ 0.70\, B_{\text{wm}} + 0.55\, \left(P_{z, 0:128, 0:128}\, B_{\text{null}}\right), & t \ge 1 \end{cases}
$$

同时，`build_hier_orth_projectors` 首先使用 FP64 对称特征分解（`_cap_eigs_f64`，规避单精度 MKL `syevd` 简并奇异故障）对 $C_m, C_h, C_z$ 执行 $\lambda_{\max} = 4.0$ 上限截断；随后将**读出端保护维持全强度 $\beta_z = \beta_{\text{orth}}$**，而对**全部隐层投影（特征 $P_m$、块内 $P_{\text{loc}}$、跨块 $P_{\text{cross}}$）施行层级软化**，显著释放隐层在新任务几何流形上的即时可塑性：

$$
\beta_z = \beta_{\text{orth}}, \qquad \beta_m = \max(1.5,\; 0.40\, \beta_z), \qquad P_z = (I_{129} + \beta_z C_z)^{-1}, \qquad P_{\{m,\text{loc},\text{cross}\}} = (I + \beta_m C_{\{m,\text{loc},\text{cross}\}})^{-1}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 Part I：`TransferA8World` 网络与 PoU 解锁超参数全表（源自 [`a8_selective_unlock_20seed.json`](../../evidence/self-evolving-v6/a8_selective_unlock_20seed.json) 与 [`self-evolving-v6/README.md`](../../evidence/self-evolving-v6/README.md)）

| 组件 / 超参数符号 | 维度 / 锁定数值 | 功能与精确机制说明 |
|---|---|---|
| 网络主体与总可训/镜像参数 | `N = 64 (4×16)`, `P = 24, A = 8`, 共 **`6,792`** 参（vs V5 `4,168` 参） | 含 `W_loc, W_cross, U_h, b_h, U_d, b_d, W_out, b_a, B_eff`（读出翻倍至 `128×8`） |
| `b_d` 默认初值 / `g_ctx` 斜率 | `b_d = -1.15`，斜率 `2.5` | 使先验阶段默认占用前 64 维共享支路，后 64 维保留作冲突解锁分支 |
| `surprise_ema` 与招募触发阈值 | 尺度分母 `0.24` / `0.25`，块均惊奇阈值 `mean_surp > 0.20` | 触发 `eps_explore = 0.05 + 0.22 * surp_level`、抑制快矩阵目标 `0.90 * neg_surp`、步长增益 `1 + 2.6 * min(1, surp/0.25)` 与 `v_buf` 衰减 `×0.82` |
| 命中块协方差巩固门限与强度 | `acc_blk >= 0.55` 触发收集；`β_Uh = 2.0`, `β_Ud = 48.0`, `β_h_loc = 3.5`, `β_z = 48.0` | 允许 `U_h` 复用共有流形（软正则 `2.0`），强锁定已学门控 `U_d` 与读出 `W_out`（`48.0`） |
| 权重镜像与寿命预算 | `B_eff` 维度 `128×8`，全生命 `3,200` 次访问 | 零梯度前向高斯差分更新（`test_v6_mirror_probe_opaque_no_autograd` `cos > 0.85`）；`era1_ep_to_70` 截断上限 `1600.0` |

### 4.2 Part II：`local_pou_dendrite` 全部参数、固定常数与 3 点标定锁定表（源自 [`models.py`](../../../experiments/continual_benchmark/models.py) 与 [`runner.py`](../../../experiments/continual_benchmark/runner.py)）

`local_pou_dendrite` **100% 复用** [`continual-standard-v1`](continual-standard-v1.md#41-统一网络固定结构常数与可训练参数明细表源自-modelspy) 的全部 `26,498`（Fashion）/ `27,530`（MNIST）可训练参数与固定 Buffer，新增结构零额外可训练参数，专属超参数与 3 轨标定结果如下：

| 参数 / 常数名 | 数值 / 搜索网格 / 形状 | 解码与轨道锁定值（`DEV_SEEDS_V1 = 1901..1905`） |
|---|---|---|
| `conj_alpha` ($\alpha$) | 固定标量 `0.55` | 控制联结二阶交互项 $\mathbf{d} + \alpha(\mathbf{h}\odot\mathbf{d})$ 与局部链式分解强度 |
| `b_null` | `(128, n_classes)` 固定随机 Buffer | `torch.Generator('cpu').manual_seed(65000 + seed)` 生成 $\mathcal{N}(0, 1/n_{\text{classes}})$ |
| `B_eff` 混合权重 | 任务 0 `(0.70, 0.30)`；任务 `t>=1` `(0.70, 0.55)` | 在任务 0 混入未投影 `b_null`，任务 `t>=1` 混入读出零空间投影 `P_z[:-1, :-1] @ b_null` |
| `eta_wm`, `max_eig`, `lr` | `eta_wm = 0.10`, `max_eig = 4.0`, `lr = 0.007` | 与 8 臂基线严格拉平；特征值上限截断在 `build_hier_orth_projectors` 强制走 FP64 `_cap_eigs_f64` |
| `beta_orth`（3 点开发网格） | 网格 `{6.0, 24.0, 75.0}`（隐层软化 $\beta_m = \max(1.5, 0.40\,\beta_{\text{orth}})$） | `seq_fashion_delay`: 选 **`75.0`** (`β_m=30.0`, Dev `ACC=0.8938 / BWT=-0.0090`)<br>`seq_pmnist_delay`: 选 **`6.0`** (`β_m=2.4`, Dev `ACC=0.4567 / BWT=-0.0846`)<br>`seq_rotmnist`: 选 **`24.0`** (`β_m=9.6`, Dev `ACC=0.5760 / BWT=-0.0804`) |

---

## 5. 核心实测结果、消融控制与诚实边界

以下所有数值分别核验自 [`a8_selective_unlock_20seed.json`](../../evidence/self-evolving-v6/a8_selective_unlock_20seed.json)（`320` 次运行）与 [`continual_standard_v1_9arms_20seed.json`](../../evidence/self-evolving-v6/continual_standard_v1_9arms_20seed.json)（`540` 次运行），全部 `860` 次运行零 NaN/Inf。

### 5.1 Part I：`TransferA8World` 选择性分支解锁实测与失败边界（`n=20`，`eval_seeds = 4601..4620`）

- **`audit_flags`**（`standard` 与 `holdout` 完全一致）：`ablation_beats_primary = []` · `plasticity_stability_tradeoff = False` · **`positive_transfer_vs_cold_holm = False`** · **`positive_transfer_vs_unrelated_holm = False`** · `beats_v5_mirror_related_holm = True`。

| 变体与实验臂（参数） | `era1_ep_to_70` (主指标, 越低越快) | `era1_early_acc` (前 12 块) | `era1_final_acc` | `ret_era0_unique_acc` | `zF_era1_acc` / `zF_era0_unique_acc` | 相对 `pou_related` `Δep_to_70` (`p_exact` / `p_holm`) |
|---|---|---|---|---|---|---|
| **`standard` — `pou_related`** (`6792`) | `397.0 ± 63.5045` | `0.4777 ± 0.0208` | **`0.9854 ± 0.0120`** | `0.9320 ± 0.0332` | `0.9766` / `0.8381` | 基线 |
| `standard` — `pou_unrelated` (`6792`) | `374.0 ± 56.5789` | `0.3333 ± 0.0363` | `0.9850 ± 0.0158` | `0.0381 ± 0.0213` | `0.9811` / `0.0252` | `-23.0` (`0.592796` / `1.000000`) |
| `standard` — `pou_cold` (`6792`) | `399.0 ± 41.9128` | `0.3108 ± 0.0230` | `0.9799 ± 0.0041` | `0.0266 ± 0.0119` | `0.9654` / `0.0170` | `+2.0` (`0.977013` / `1.000000`) |
| `standard` — `pou_no_surprise` (`6792`) | `600.0 ± 147.3121` | `0.4988 ± 0.0160` | `0.7641 ± 0.0383` | `0.9563 ± 0.0184` | `0.7500` / `0.8594` | `+203.0` (`0.011307` / **`0.045227`**) |
| `standard` — `pou_no_orth` (`6792`) | `695.0 ± 113.7867` | `0.4990 ± 0.0162` | `0.8824 ± 0.0427` | `0.2149 ± 0.0771` | `0.8818` / `0.2023` | `+298.0` (`0.000607` / **`0.003033`**) |
| `standard` — `pou_dual_perm` (`6792`) | `397.0 ± 63.5045` | `0.4777 ± 0.0208` | `0.9854 ± 0.0120` | `0.9313 ± 0.0330` | `0.9772` / `0.8361` | `+0.0` (`1.000000` / `1.000000`) |
| `standard` — `pou_shuffled_reward` (`6792`) | `1600.0 ± 0.0000` | `0.1062 ± 0.0250` | `0.1465 ± 0.0247` | `0.1645 ± 0.0566` | `0.1293` / `0.1230` | `+1203.0` (`0.000002` / **`0.000013`**) |
| `standard` — `v5_a8_mirror_related` (`4168`) | `978.0 ± 135.1974` | `0.4867 ± 0.0128` | `0.7160 ± 0.0294` | `0.5643 ± 0.0768` | `0.7063` / `0.4852` | `+581.0` (`0.000008` / **`0.000046`**) |
| **`holdout` — `pou_related`** (`6792`) | `399.0 ± 64.6702` | `0.4585 ± 0.0204` | `0.9508 ± 0.0268` | `0.9436 ± 0.0173` | `0.9420` / `0.8521` | 基线 |
| `holdout` — `pou_unrelated` (`6792`) | `391.0 ± 58.9244` | `0.3090 ± 0.0366` | **`0.9961 ± 0.0024`** | `0.0127 ± 0.0088` | `0.9897` / `0.0094` | `-8.0` (`0.832359` / `1.000000`) |
| `holdout` — `pou_cold` (`6792`) | `466.0 ± 50.0026` | `0.2958 ± 0.0261` | `0.9828 ± 0.0055` | `0.0244 ± 0.0100` | `0.9653` / `0.0142` | `+67.0` (`0.113602` / `0.340805`) |
| `holdout` — `pou_no_surprise` (`6792`) | `738.0 ± 126.0908` | `0.4835 ± 0.0132` | `0.7633 ± 0.0276` | `0.9635 ± 0.0098` | `0.7408` / `0.8619` | `+339.0` (`0.000046` / **`0.000183`**) |
| `holdout` — `pou_no_orth` (`6792`) | `745.0 ± 119.1322` | `0.4854 ± 0.0151` | `0.8942 ± 0.0425` | `0.1990 ± 0.0694` | `0.8807` / `0.1762` | `+346.0` (`0.000023` / **`0.000114`**) |
| `holdout` — `pou_dual_perm` (`6792`) | `399.0 ± 64.6702` | `0.4585 ± 0.0204` | `0.9508 ± 0.0268` | `0.9436 ± 0.0173` | `0.9420` / `0.8521` | `+0.0` (`1.000000` / `1.000000`) |
| `holdout` — `pou_shuffled_reward` (`6792`) | `1600.0 ± 0.0000` | `0.1123 ± 0.0182` | `0.1371 ± 0.0240` | `0.1449 ± 0.0347` | `0.1262` / `0.1240` | `+1201.0` (`0.000002` / **`0.000013`**) |
| `holdout` — `v5_a8_mirror_related` (`4168`) | `1173.0 ± 140.6267` | `0.4838 ± 0.0133` | `0.7000 ± 0.0302` | `0.6229 ± 0.0595` | `0.6842` / `0.5721` | `+774.0` (`0.000002` / **`0.000013`**) |

### 5.2 Part II：外部三轨 9 臂全量同台对照汇总（`n=20`，`eval_seeds = 2001..2020`）

下表汇总 `local_pou_dendrite` 在三条轨道相对全部 8 个锁定对照臂的统计结果（差值定义为 `arm - local_pou_dendrite`，即负差代表 `local_pou_dendrite` 更高，正差代表对照臂反超）：

| 轨道（`audit_flags` 以 `local_pou_dendrite` 为基线） | `local_pou_dendrite` 绝对表现 (`ACC`, `BWT`, `DIAG`, `MIN`, `OOD12`) | vs V5 `local_wm_dendrite` (`ACC` / `ΔACC`, `p_holm`) | vs 简化/固定局部最高臂 (`ACC` / `ΔACC`, `p_holm`) | vs 全反传天际线 `bptt_agi_orth` (`ACC` / `ΔACC`, `p_holm`) |
|---|---|---|---|---|
| `seq_fashion_delay` (`26,498` 参)<br>`ablation_beats_primary = []`<br>**`plasticity_stability_tradeoff = True`** | `ACC = 0.8942 ± 0.0139` (ci `0.0065`)<br>`BWT = -0.0246`, `DIAG = 0.9139`, `MIN = 0.7629`, `OOD12 = 0.8660` | 胜过 `0.8607`<br>(`-0.0335`, `p_holm = 0.000015`, $d_z = -1.2311$) | 与 `local_dfa_dendrite` (`0.8981`, `+0.0039`, `0.475864`) 及 `local_wm_soma_only` (`0.8958`, `+0.0017`, `0.785135`) **统计持平** | 胜过 `0.8357`<br>(`-0.0585`, `p_holm = 0.000015`, $d_z = -2.2413$) |
| `seq_pmnist_delay` (`27,530` 参)<br>`ablation_beats_primary = []`<br>`plasticity_stability_tradeoff = False` | **`ACC = 0.4510 ± 0.0271`** (ci `0.0127`)<br>`BWT = -0.0824`, `DIAG = 0.5169`, `MIN = 0.3062`, `OOD12 = 0.3068` | 胜过 `0.4266`<br>(`-0.0244`, `p_holm = 0.001297`, $d_z = -0.9147$) | 胜过 `local_dfa_dendrite` (`0.4356`, `-0.0154`, `p_holm = 0.005571`, $d_z = -0.6818$)，居 9 臂第一 | 胜过 `0.4095` (`-0.0415`, `p_holm = 0.001688`, $d_z = -0.9700$) 及 `bptt_owm` (`0.4189`, `p_holm = 0.002731`) |
| `seq_rotmnist` (`27,530` 参)<br>`ablation_beats_primary = []`<br>`plasticity_stability_tradeoff = False` | `ACC = 0.5774 ± 0.0110` (ci `0.0051`)<br>`BWT = -0.0641`, `DIAG = 0.6287`, `MIN = 0.3415` | 胜过 `0.5552`<br>(`-0.0222`, `p_holm = 0.002312`, $d_z = -0.8849$) | 胜过 `local_dfa_dendrite` (`0.5544`, `-0.0230`, `p_holm = 0.000381`) 及 `local_wm_soma_only` (`0.4937`, `p_holm = 0.000015`) | **显著落后** `bptt_agi_orth` (`0.5989`, **`+0.0215`**, `p_holm = 0.006149`, $d_z = +0.7639$) 与 `bptt_owm` (`0.5909`, `+0.0135`, `p_holm = 0.049227`) |

*(注：若在 `summary_vs_local_wm_dendrite` 口径下以 V5 `local_wm_dendrite` 为基线重算，Fashion 仍报告 `ablation_beats_primary = ["local_dfa_dendrite", "local_wm_soma_only"]` 且 RotMNIST 报告 `plasticity_stability_tradeoff = True`；完整 8 臂基线绝对数值与配对明细均严格见 [`continual-standard-v1.md`](continual-standard-v1.md) 第 5 节。)*

### 5.3 诚实边界、负结果与路径转折

1. **Part I 并未证实相对冷启动的正向加速迁移（`positive_transfer_vs_cold_holm = False`）**：`pou_related` 虽然相对 V5（`978.0 / 1173.0`）将 `era1_ep_to_70` 大幅提速至 `397.0 / 399.0` 并把旧独有规则保持率拉升至 `93.20% / 94.36%`，但与从零冷启动 `pou_cold`（`399.0 / 466.0`, `p_holm = 1.000000 / 0.340805`）及无关前史 `pou_unrelated`（`374.0 / 391.0`, `p_holm = 1.000000`）相比，**达到 70% 掌握门槛的速度统计持平**，甚至 `holdout` 终局精度低于无历史约束的 `pou_unrelated`（`0.9508 vs 0.9961`, `p_exact = 0.000050`）。其真实价值仅在于“**前 12 块热启动优势（`47.77% / 45.85%` vs `~30%`）与 93%–94% 旧技能保持的双存**”。
2. **Part II 局部外推仍受制于对角资格迹天花板**：`local_pou_dendrite` 在全部 3 轨消除了 `ablation_beats_primary` 且在 `seq_pmnist_delay` 登顶，但：(a) 在 `seq_fashion_delay` 上触发 `plasticity_stability_tradeoff = True`（`DIAG_ACC = 0.9139` vs `no_orth 0.9593`），且仅与去树突/DFA 统计打平、`OOD_D12_ACC` 仍低于 `soma_only`（`0.8660 vs 0.8980`, `q_bh = 0.015417`）；(b) 在零延迟流形漂移 `seq_rotmnist` 上尽管将与 `bptt_agi_orth` 的差距由 `-4.37 pp` 收窄至 **`-2.15 pp`**，依然存在高置信度统计差距（`p_holm = 0.006149`, $d_z = +0.7639$），且单次运行耗时从 V5 的 `3.35–5.04 s` 翻倍至 `4.93–6.71 s`（Fashion/PMNIST）。
3. **转向基因发育稀疏图主线的直接动因**：手工逐点叠加 PoU 门控、负惊奇调制、层级软化与正交协方差不仅使模块日趋繁复，且受限于逐样本二阶协方差矩阵逆与跨节点时间伴随缺失，形成了明显的局部修补天花板——研究主线自 `2026-11-30` 起正式转向极简低维基因发育异构体（[`genomic-agent-v1`](../02-genomic-agent/genomic-agent-v1.md)）。

---

## 6. 完整可复现命令与验证门禁

1. **离线单测门禁（现行仓库 6 项单测，覆盖 `local_pou_dendrite` 无反传与统计检验）**：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/continual_benchmark/tests/test_continual_benchmark.py
```

2. **单独复现 `m=5` 开发标定 + `n=20` 留出评测 `local_pou_dendrite`（`60` 次正式运行）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --arms local_pou_dendrite --calibrate-dev --device cuda --output data/self-evolving-v6/local_pou_dendrite_raw_20seed.json
```

3. **完整复现 `continual-standard-v1` 全套 9 臂 `540` 次同台汇总（直接采用已锁定 `LOCKED_HPARAMS_V1`）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --device cuda --output data/self-evolving-v6/continual_standard_v1_9arms_eval20.json
```

4. **历史 Part I 源码检索入口（不从主仓直接执行，如需溯源须检出封存 Tag）与文档校验**：

```powershell
git show archive/pre-v3-2026-12-01:experiments/pulse_game/self_evolving_v6_selective_unlock.py | Out-Null
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence/self-evolving-v6/README.md
```
