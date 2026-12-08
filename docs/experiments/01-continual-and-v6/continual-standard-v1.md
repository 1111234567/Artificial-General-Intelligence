# 跨版本持续学习外部三轨基准与 8 臂统计基线（`continual-standard-v1` / `2026-11-30`）

## 1. 实验定位、研究问题与源码/证据映射

`continual-standard-v1` 是全仓首个**脱离手工封闭微世界、冻结于外部公开数据集**的持续学习统一评测基准与统计协议（详见[跨版本评测标准 v1](../../benchmark-standard-v1.md)）。早期迭代曾使用自造微世界同步验证算法，但容易引发“基准随模型一起修改”的循环自证隐患。本实验在同一套物理同构的双隔室模块化循环网络（总参数量：`seq_fashion_delay` 为 `26,498`，`seq_pmnist_delay` 与 `seq_rotmnist` 为 `27,530`）与零任务标签（Domain-IL、单共享输出头、零样本回放）条件下，系统回答四个核心问题：

1. **机制必要性**：在带噪声延迟的序列识别与高干扰排列任务中，慢顶树突隔室（`U_d, b_d`）与全轨迹协方差特征值截断正交投影（`P_m, P_loc, P_cross, P_z`）是否是不可替代的因果承重机制？
2. **局部反馈与权重镜像效力**：Akrout et al. (2019) 前向零均值差分权重镜像（`local_wm_dendrite`）在内部仍采用在线对角资格迹近似时，相比固定随机投影（`local_dfa_dendrite`）是否具备真实优势？
3. **无反传局部规则 vs 全反传天际线差距**：全程 `torch.no_grad()` 的在线对角资格迹 + 正交投影组合，与共享完全相同前向动力学的精确 BPTT 天际线（`bptt_agi_orth`、`bptt_owm`、`bptt_ewc`、`bptt_adam_naive`）相比究竟在哪些几何或时序流形上存在真实差距？
4. **反夸大统计审计**：能否通过预先登记单一主指标 `ACC`、严格物理隔离的 `m=5` 开发集（`1901..1905`）与 `n=20` 留出测试集（`2001..2020`）、全 $2^{20}$ 枚举精确置换检验与自动 `audit_flags`，正面暴露消融反超（`ablation_beats_primary`）与可塑性-稳定性权衡（`plasticity_stability_tradeoff`）？

### 源码与冻结证据映射表

| 模块 / 证据文件 | 路径 | 职责与核心内容 |
|---|---|---|
| 包入口 | [`__init__.py`](../../../experiments/continual_benchmark/__init__.py) | 导出任务构建器、统计常数与核心检验原语 |
| 外部序列任务构建器 | [`tasks.py`](../../../experiments/continual_benchmark/tasks.py) | 下载/解析 MNIST 与 Fashion-MNIST IDX 字节流，构建 `seq_fashion_delay`、`seq_pmnist_delay`、`seq_rotmnist` 及离线单测轨道 `synthetic_seq_delay` |
| 统一双隔室网络与算子 | [`models.py`](../../../experiments/continual_benchmark/models.py) | `init_organism_weights`、前向与 $O(1)$-in-$T$ 对角资格迹滚动 `jit_local_rollout_train`、零迹推理 `jit_local_eval_rollout`、轨迹协方差采集 `local_eval_with_traj`、等价可微封装 `DualCompartmentBPTTModel`、权重镜像 `akrout_weight_mirror_probe` 与正交投影 `build_orth_projectors` |
| 统计检验与自动审计引擎 | [`stats.py`](../../../experiments/continual_benchmark/stats.py) | 定义 `DEV_SEEDS_V1` / `EVAL_SEEDS_V1`、$2^{20}$ 精确配对符号置换 `exact_paired_sign_perm_pvalue`、4,000 次百分位 Bootstrap 95% CI、Cohen's $d_z$、Holm-Bonferroni 与 BH-FDR 校正及 `audit_flags` |
| 标定与多臂运行器 | [`runner.py`](../../../experiments/continual_benchmark/runner.py) | 实现 8 臂基准及后续 `v6` 第 9 臂的统一训练/评测流 `run_benchmark_arm`、开发集等宽网格校准 `calibrate_dev_track` 与锁定字典 `LOCKED_HPARAMS_V1` |
| 离线单测与等变门禁 | [`test_continual_benchmark.py`](../../../experiments/continual_benchmark/tests/test_continual_benchmark.py) | 验证统计下界精度、开发/评测种子隔离、`Tensor.backward()` 零调用、算子数值等价（`< 1e-5`）、双置换代数等变（`< 1e-5`）与合成任务分离 |
| 冻结证据报告 | [`docs/evidence/continual-standard-v1/README.md`](../../evidence/continual-standard-v1/README.md) | `n=20` 三轨 8 臂 `480` 次正式评估（含 `300` 次开发标定，共 `780` 次 GPU 运行）汇总报告 |
| 原始冻结数据 | [`continual_standard_v1_20seed.json`](../../evidence/continual-standard-v1/continual_standard_v1_20seed.json) | `514.0 KB` 原始逐运行与统计汇总 JSON（`SHA-256: aa5d353633ecdda93172162d43a9c8fb0dfd4d71299e04c47ba715e3436805ae`） |
| 设计规范与术语参考 | [`benchmark-standard-v1.md`](../../benchmark-standard-v1.md) · [`design.md`](../../design.md) · [`graph-parameter-terms.md`](../../graph-parameter-terms.md) | 外部基准制度冻结、五词原则及术语定义 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 三条外部公开序列轨道与离线单测轨道

所有外部轨道均直接解析本地缓存 `data/standard-cl/raw/{mnist,fashion}` 的原始 IDX 二进制图像（归一化至 `[0, 1]`）与标签，按严格均衡分层抽样构造 `5` 个连续任务（`K = 5`），训练全程**单共享线性分类头、无任务边界提示（无 `task_id` 输入）、零历史样本回放（Replay-Free）**。每张 `28×28 = 784` 像素图像按 `stim_steps = 14` 行步、每拍输入 `port_dim = 56` 维（即 `2` 行像素拼接）流式送入网络，随后附加 `delay_steps` 拍独立同分布高斯白噪声干扰 $\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0},\; 0.12^2 I_P)$，最终在 `T_tot = stim_steps + delay_steps` 拍末提取读出预测。

| 轨道标识符 | 原始数据集与任务划分 | 类别数 $A$ | 样本预算（每任务 Train / Test） | 时序长度 `(stim, delay)` | 抽样与变换种子公式 | 核心能力考察 |
|---|---|---|---|---|---|---|
| `seq_fashion_delay` | Fashion-MNIST 五组二分类对 `(0/1, 2/3, 4/5, 6/7, 8/9)` 重映射为 `{0, 1}` | `2` | `2,500` (`1,250/类`) / `1,000` (`500/类`) | `(14, 6)` -> `20` 拍 | `rng_sub = default_rng(3050 + seed)` | 跨类别二分类遗忘抑制、慢树突延迟保持与防过拟合稳定性 |
| `seq_pmnist_delay` | MNIST 10 分类 5 次像素置乱（`t=0` 恒等，`t=1..4` 独立随机置换 784 像素） | `10` | `2,500` (`250/类`) / `1,000` (`100/类`) | `(14, 6)` -> `20` 拍 | `rng_perm = default_rng(3000 + seed)`，`rng_sub = default_rng(3100 + seed)` | 高干扰全像素置换下的长期滞留记忆与正交子空间隔离 |
| `seq_rotmnist` | MNIST 10 分类 5 域逆时针双线性旋转（`0°, 25°, 50°, 75°, 100°`） | `10` | `2,500` (`250/类`) / `1,000` (`100/类`) | `(14, 0)` -> `14` 拍 | `rng_sub = default_rng(3200 + seed)`，`F.grid_sample(..., align_corners=False)` | 零延迟渐进几何流形漂移下的前向/后向迁移与可塑性权衡 |
| `synthetic_seq_delay` | CPU 单测合成正交特征序列（3 任务，每类随机线性可分 `z_early, z_late ∈ R^4`） | `4` | `256` / `128` | `(6, 3)` -> `9` 拍 | `rng = default_rng(seed)`（`z_early` 仅在 `t=0,1` 出现，`z_late` 在 `t=3,4` 出现） | 离线门禁快速验证时间延迟记忆与遗忘分离 |

### 2.2 训练预算、种子隔离与 8 臂同构对照矩阵

- **单任务序列优化预算**：三条外部轨道统一执行 `epochs = 6`、`batch_size = 500`（每任务共 `6 × 5 = 30` 个优化步，全序列 `150` 步；`synthetic_seq_delay` 为 `epochs = 12`、`batch_size = 32` 或 `64`）。噪声注入与权重镜像使用独立 `torch.Generator` 流（训练噪声 `40000 + seed`、测试噪声 `50000 + seed`、镜像 `60000 + seed`、协方差抽样 `70000 + seed`、Batch 洗牌 `71000 + seed`、DFA 反馈 `80000 + seed`）。
- **物理隔离种子池**：开发超参标定严格限定于 `DEV_SEEDS_V1 = (1901, 1902, 1903, 1904, 1905)`（`m = 5`）；正式盲测固定为 `EVAL_SEEDS_V1 = (2001, 2002, ..., 2020)`（`n = 20`），`runner.py` 在入口强制断言 `set(DEV_SEEDS_V1) & set(EVAL_SEEDS_V1) == ∅`。
- **8 个标准对比臂**（同一 `seed` 共享完全相同的初始化权重，后续 [`self-evolving-v6`](self-evolving-v6.md) 在同表追加第 9 臂 `local_pou_dendrite`）：
  1. `local_wm_dendrite`（主测局部有机体）：全开关开启（树突开启、在线对角资格迹、Akrout 权重镜像 `B_wm`、特征值截断正交投影）。
  2. `local_wm_soma_only`（因果消融 1 — 去树突）：设置 `use_dend = False`，关闭顶树突门控、`U_d/b_d` 更新与输出后半段树突表征（置零）。
  3. `local_wm_no_orth`（因果消融 2 — 去正交）：设置 `use_orth = False`，移除任务末协方差采集与正交投影。
  4. `local_dfa_dendrite`（反馈机制对照）：保持树突、对角迹与正交投影，用固定随机高斯矩阵 $B_{\text{wm}} \sim \mathcal{N}(0, 1/A)$ 替换权重镜像（关闭 `akrout_weight_mirror_probe`）。
  5. `bptt_adam_naive`（纯反传无约束下界）：对 `DualCompartmentBPTTModel` 运行精确时间反传 BPTT + Adam，无任务间保护。
  6. `bptt_ewc`（经典参数正则对照）：精确 BPTT + 任务末基于至多 `1,024` 条样本的对角 Fisher 矩阵二次惩罚。
  7. `bptt_owm`（经典 OWM 移植对照）：精确 BPTT + 无特征值截断（`max_eig = None`）的逆协方差正交投影（等价 $\beta_{\text{orth}} = 1 / \alpha_{\text{owm}}$）。
  8. `bptt_agi_orth`（等架构全反传天际线）：精确 BPTT + 与 `local_wm_dendrite` 完全同构的截断正交投影（`max_eig = 4.0`）。

### 2.3 评测指标与 `continual-stats-v1` 统计检验口径

设 $R \in \mathbb{R}^{K \times K}$ 为下三角评测矩阵，其中 $R_{t, k}$ 表示按顺序训练完第 $t$ 个任务（$t \in \{0, \dots, K-1\}$）后在第 $k \le t$ 个任务测试集上的分类准确率。`compute_sequence_metrics` 与 `stats.py` 严格定义如下指标（均保留 4 位小数后汇入统计汇总）：

- **唯一预设主指标 `ACC`**：序列终局平均准确率 $\text{ACC} = \frac{1}{K}\sum_{k=0}^{K-1} R_{K-1, k}$。
- **次要诊断指标**：
  - `BWT`（后向迁移）：$\frac{1}{K-1}\sum_{k=0}^{K-2}(R_{K-1, k} - R_{k, k})$（负值表示遗忘）。
  - `MIN_ACC`（最差保持）：$\min_{0 \le k < K} R_{K-1, k}$。
  - `DIAG_ACC`（即时可塑性）：$\frac{1}{K}\sum_{k=0}^{K-1} R_{k, k}$。
  - `FWT`（零样本前向迁移）：对 $t \in \{1, \dots, K-1\}$，在任务 $t$ 训练前即刻评测测试准确率并取均值。
  - `EARLY_ACC`（早期在线适应）：对 $t \in \{1, \dots, K-1\}$，汇总任务 $t$ 前 `5` 个训练 batch 在更新前的在线预测准确度均值。
  - `OOD_D12_ACC`（倍增延迟外推）：对 `delay_steps > 0` 的轨道，在序列结束后强制将 `delay_override = 12` 再评测全任务测试集平均准确率（`seq_rotmnist` 记为 `0.0`）。
- **统计检验与反夸大审计**：对 `n=20` 同种子差值 $\Delta_s = X_{\text{arm}, s} - X_{\text{base}, s}$，调用 `exact_paired_sign_perm_pvalue` 穷举全部 $2^{20} = 1,048,576$ 种符号翻转计算精确双侧 $p$ 值（`p_exact` 最小非零下界为 $2 / 2^{20} \approx 1.907\times 10^{-6}$，四舍五入显示为 `0.000002`）；同步计算 4,000 次确定性 Bootstrap（`seed=20261130`）95% CI、配对 Cohen's $d_z = \bar{\Delta} / s_{\Delta, \text{ddof}=1}$、主指标跨 7 个对照臂的 Holm-Bonferroni FWER 校正 `p_holm_primary`，以及全轨道 `(7 臂 × 8 指标 = 56 组)` 的 Benjamini-Hochberg FDR `q_bh_track`。自动审计标记 `ablation_beats_primary`（当任一消融臂 `local_wm_soma_only` / `local_wm_no_orth` / `local_dfa_dendrite` 主指标均值高于主臂且 `p_holm_primary < 0.05` 时触发）与 `plasticity_stability_tradeoff`（当 `local_wm_no_orth` 的 `DIAG_ACC` 显著高于主臂 `diff > 0, p_exact < 0.05` 且 `BWT` 差值为负时置 `True`）。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下所有方程均逐行核对自 [`models.py`](../../../experiments/continual_benchmark/models.py)（`_precompute_feedforward`、`_rollout_train_core`、`_rollout_eval_core`、`akrout_weight_mirror_probe`、`build_orth_projectors`）与 [`runner.py`](../../../experiments/continual_benchmark/runner.py)（`run_benchmark_arm`、`_project_grads`、`_apply_adam_step`）。

### 3.1 统一双隔室前向动力学（局部组与 BPTT 组 100% 数值等价）

在时刻 $t \in \{0, \dots, T_{\text{stim}} + T_{\text{delay}} - 1\}$，设输入序列拼合噪声尾部为 $\mathbf{x}_t$，阶段位置编码 $\mathbf{p}_t$ 在刺激期为可学习缓冲外的固定对角矩阵第 $t$ 行 $0.45\,\mathbf{e}_t$、延迟期为 $\mathbf{0}$。经固定随机投影 $W_{\text{rf}} \in \mathbb{R}^{192 \times (P + T_{\text{stim}})}$ 与偏置 $\mathbf{b}_{\text{rf}} = -0.15\cdot \mathbf{1}$ 提取皮层稀疏表征 $\mathbf{m}_t \in \mathbb{R}^{192}$，再同步驱动胞体隐状态 $\mathbf{h}_t \in \mathbb{R}^{64}$ 与慢顶树突隔室 $\mathbf{d}_t \in \mathbb{R}^{64}$（其中 `4` 个尺寸为 `16` 的局部块内循环矩阵为 $W_{\text{loc}}^{(b)} \in \mathbb{R}^{16 \times 16}$，跨块稀疏桥接索引为 $\text{idx}_{\text{cross}} \in \{0,\dots,63\}^{64 \times 8}$）：

$$
\mathbf{m}_t = \operatorname{ReLU}\!\left(W_{\text{rf}} \begin{bmatrix} \mathbf{x}_t \\ \mathbf{p}_t \end{bmatrix} + \mathbf{b}_{\text{rf}}\right), \qquad s_t = \sigma\!\left(14.0 \cdot \left(\frac{\|\mathbf{x}_t\|_2}{\sqrt{P}} - 0.18\right)\right), \qquad g_t = 0.22\, s_t
$$

$$
\mathbf{u}_{t,i} = \sum_{j \in \mathcal{B}(i)} W_{\text{loc}, i j}^{(b(i))}\, h_{t-1, j} + \sum_{k=1}^{8} W_{\text{cross}, i k}\, h_{t-1, \text{idx}_{\text{cross}}(i,k)} + \left(U_h \mathbf{m}_t + \mathbf{b}_h\right)_i + \mathbb{I}_{\text{dend}} \cdot \kappa_d\, d_{t-1, i}
$$

$$
\mathbf{h}_t = (\mathbf{1} - \boldsymbol{\tau}_h) \odot \mathbf{h}_{t-1} + \boldsymbol{\tau}_h \odot \tanh(\mathbf{u}_t), \qquad \mathbf{d}_t = \mathbb{I}_{\text{dend}} \cdot \Big((1 - \tau_d)(1 - g_t)\,\mathbf{d}_{t-1} + g_t \tanh(U_d \mathbf{m}_t + \mathbf{b}_d)\Big)
$$

其中 $\kappa_d = \text{CB\_KAPPA\_D} = 0.90$、$\tau_d = \text{CB\_TAU\_D} = 0.03$、$\boldsymbol{\tau}_h \in [0.32, 0.72]^{64}$ 为线性等差固定向量。在标准 8 臂设定（`conj_alpha = 0.0`）下，序列末态 $T_{\text{tot}}$ 的拼接读出向量与分类对数为：

$$
\mathbf{z}_{\text{final}} = \begin{bmatrix} \mathbf{h}_{T_{\text{tot}}} \\ \mathbb{I}_{\text{dend}} \cdot \mathbf{d}_{T_{\text{tot}}} \end{bmatrix} \in \mathbb{R}^{128}, \qquad \boldsymbol{\ell} = W_{\text{out}}\, \mathbf{z}_{\text{final}} + \mathbf{b}_{\text{out}} \in \mathbb{R}^{A}
$$

### 3.2 $O(1)$-in-$T$ 对角前向资格迹与无反传本地梯度合成

局部演化臂全程处于 `torch.no_grad()` 内，不保留时间展开计算图，而在时间步内原地递推各参数块的对角自衰减前向资格迹。定义胞体即时导数向量 $\boldsymbol{\phi}'_t = \boldsymbol{\tau}_h \odot (1 - \tanh^2(\mathbf{u}_t))$ 及忽略跨节点 Jacobian 的对角自衰减率 $\boldsymbol{\lambda}_{h, t} = (\mathbf{1} - \boldsymbol{\tau}_h) + \boldsymbol{\phi}'_t \odot \operatorname{diag}(W_{\text{loc}})$，以及树突保持系数 $k_{d, t} = (1 - \tau_d)(1 - g_t)$ 和激活导数 $\boldsymbol{\psi}'_t = g_t \odot (1 - \tanh^2(U_d \mathbf{m}_t + \mathbf{b}_d))$：

$$
e_{U_h}^{(t)} = \boldsymbol{\lambda}_{h, t} \odot e_{U_h}^{(t-1)} + \boldsymbol{\phi}'_t \otimes \mathbf{m}_t, \qquad e_{b_h}^{(t)} = \boldsymbol{\lambda}_{h, t} \odot e_{b_h}^{(t-1)} + \boldsymbol{\phi}'_t
$$

$$
e_{W_{\text{loc}}, b}^{(t)} = \boldsymbol{\lambda}_{h, t}^{(b)} \odot e_{W_{\text{loc}}, b}^{(t-1)} + \boldsymbol{\phi}'^{(b)}_t \otimes \mathbf{h}_{t-1}^{(b)}, \qquad e_{W_{\text{cross}}, i k}^{(t)} = \lambda_{h, t, i}\, e_{W_{\text{cross}}, i k}^{(t-1)} + \phi'_{t, i}\, h_{t-1, \text{idx}_{\text{cross}}(i, k)}
$$

$$
e_{U_d}^{(t)} = k_{d, t}\, e_{U_d}^{(t-1)} + \boldsymbol{\psi}'_t \otimes \mathbf{m}_t, \qquad e_{b_d}^{(t)} = k_{d, t}\, e_{b_d}^{(t-1)} + \boldsymbol{\psi}'_t
$$

设批次交叉熵平均误差为 $\mathbf{e}_{\text{out}} = (\operatorname{softmax}(\boldsymbol{\ell}) - \mathbf{y}_{\text{onehot}}) / B$。标准局部臂经本地反馈矩阵 $B_{\text{wm}} \in \mathbb{R}^{128 \times A}$ 映射后拆分为胞体信号 $\mathbf{f}_h = (\mathbf{e}_{\text{out}} B_{\text{wm}}^\top)_{:, 0:64}$ 与树突信号 $\mathbf{f}_d = (\mathbf{e}_{\text{out}} B_{\text{wm}}^\top)_{:, 64:128}$，按批次缩并合成局域伪梯度（对 `bptt_*` 臂则直接取 `loss.backward()` 精确梯度）：

$$
\nabla_{\theta_{\text{readout}}} = \begin{pmatrix} \mathbf{e}_{\text{out}}^\top \mathbf{z}_{\text{final}}, & \sum_{b=1}^B \mathbf{e}_{\text{out}, b} \end{pmatrix}, \qquad \mathbf{g}_{U_h} = \sum_{b=1}^B \mathbf{f}_{h,b} \otimes e_{U_h, b}^{(T_{\text{tot}})}, \qquad \mathbf{g}_{U_d} = \sum_{b=1}^B \mathbf{f}_{d,b} \otimes e_{U_d, b}^{(T_{\text{tot}})}
$$

### 3.3 Akrout 权重镜像（WM）本地反馈学习律

在 `local_wm_*` 臂中，禁止任何显式读取 $W_{\text{out}}^\top$ 的操作。初始化、每次任务切换后及训练期每 2 个 batch，仅使用零均值高斯微扰 $\boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0},\; \sigma^2 I_{128})$（批大小 `64`、$\sigma = 0.25$）对线性读出头执行前向差分探测并更新反馈矩阵 $B_{\text{wm}}$（`local_dfa_dendrite` 不执行此步）：

$$
\Delta \mathbf{y}(\boldsymbol{\xi}) = \left(W_{\text{out}}\, \boldsymbol{\xi} + \mathbf{b}_{\text{out}}\right) - \left(W_{\text{out}}\, \mathbf{0} + \mathbf{b}_{\text{out}}\right), \qquad B_{\text{wm}} \leftarrow (1 - \eta_{\text{wm}}) B_{\text{wm}} + \frac{\eta_{\text{wm}}}{64\, \sigma^2}\, \boldsymbol{\xi}^\top \Delta \mathbf{y}(\boldsymbol{\xi})
$$

### 3.4 全轨迹特征值截断协方差累积与双向正交 Adam 投影（以及 EWC / OWM 对照）

每个任务结束时（`use_orth = True`），从训练集随机抽取最多 `600` 条样本运行零迹前向推理，采集**全时间步胞体轨迹** $\mathbf{h}_{\text{traj}}$、刺激期皮层特征增广向量 $\tilde{\mathbf{m}}_{\text{stim}} = [\mathbf{m}_{\text{stim}}; 1]$ 以及终末读出增广向量 $\tilde{\mathbf{z}} = [\mathbf{z}_{\text{final}}; 1]$，累积二阶非中心协方差矩并对称特征值上限截断 $\Pi_{[0, \lambda_{\max}]}$（标准与 `bptt_agi_orth` 设定 $\lambda_{\max} = 4.0$，`bptt_owm` 不截断 $\lambda_{\max} = \text{None}$ 并将 $\beta_{\text{orth}} = 1 / \alpha_{\text{owm}}$）：

$$
C_m \leftarrow \Pi_{[0, \lambda_{\max}]}\!\left(C_m + \frac{1}{N_m}\tilde{M}_{\text{stim}}^\top \tilde{M}_{\text{stim}}\right), \qquad C_h \leftarrow \Pi_{[0, \lambda_{\max}]}\!\left(C_h + \frac{1}{N_h}H_{\text{traj}}^\top H_{\text{traj}}\right), \qquad C_z \leftarrow \Pi_{[0, \lambda_{\max}]}\!\left(C_z + \frac{1}{N_z}\tilde{Z}^\top \tilde{Z}\right)
$$

由此求逆构造四个块对应的正交投影矩阵（其中 $C_{h,b}$ 为 $C_h$ 的 4 个 $16\times 16$ 对角块，$C_{h,\text{cross},i}$ 为神经元 $i$ 的 8 个跨块邻居索引子矩阵）：

$$
P_m = (I_{193} + \beta_{\text{orth}} C_m)^{-1}, \qquad P_{\text{loc}}^{(b)} = (I_{16} + \beta_{\text{orth}} C_{h, b})^{-1}, \qquad P_{\text{cross}}^{(i)} = (I_8 + \beta_{\text{orth}} C_{h, \text{cross}, i})^{-1}, \qquad P_z = (I_{129} + \beta_{\text{orth}} C_z)^{-1}
$$

在任务 $t \ge 1$ 的每次更新中，`_apply_adam_step` 施行**Pre-Adam 梯度投影 + Adam 动量标准化 + Post-Adam 步长重投影**（确保各向异性自适应步长仍完全位于旧任务子空间的正则化正交补内）：

$$
\tilde{\mathbf{g}} = \operatorname{Proj}_{\mathcal{P}}(\mathbf{g}), \qquad \boldsymbol{\delta} = \eta_{\text{lr}} \frac{\hat{\mathbf{m}}(\tilde{\mathbf{g}})}{\sqrt{\hat{\mathbf{v}}(\tilde{\mathbf{g}})} + 10^{-8}}, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \operatorname{Proj}_{\mathcal{P}}(\boldsymbol{\delta})
$$

对于 `bptt_ewc` 对照臂，则在每任务末额外基于至多 `1,024` 条样本累积对角经验 Fisher 信息 $F^{(k)}$ 与锚点权重 $\boldsymbol{\theta}^{*(k)}$，在后续任务损失中加入二次惩罚 $\frac{1}{2}\lambda_{\text{ewc}}\sum_{\theta} F_{\theta}\,(\theta - \theta^*)^2$。

---

## 4. 完整基因 / 超参数编码解码全表

本实验不是低维进化基因代理，而是固定高维连接组网络 + 离散超参标定网格（无连续基因向量）。下表严格按照源码逐项列出**全部可训练权重参数、出生固化拓扑/动力学常数、以及标定超参数全集**。

### 4.1 统一网络固定结构常数与可训练参数明细表（源自 [`models.py`](../../../experiments/continual_benchmark/models.py)）

| 符号 / 变量名 | 维度 / 数值 | 类型与可塑性 | 初始化规则 / 精确构造公式 | 参数量（Fashion `A=2` / MNIST `A=10`） |
|---|---|---|---|---|
| `CB_N_BLOCKS` | `4` | 不可训练固定常数 | 胞体模块划分块数 | — |
| `CB_BLOCK_SIZE` | `16` | 不可训练固定常数 | 每块内全连接胞体数 | — |
| `CB_H_DIM` | `64` | 不可训练固定常数 | `CB_N_BLOCKS * CB_BLOCK_SIZE` | — |
| `CB_D_CROSS` | `8` | 不可训练固定常数 | 每个胞体的跨块异组入边扇入数 | — |
| `CB_M_FEAT` | `192` | 不可训练固定常数 | 皮层随机投影特征维数 | — |
| `CB_TAU_D` | `0.03` | 不可训练固定常数 | 顶树突基准漏率 $\tau_d$ | — |
| `CB_KAPPA_D` | `0.90` | 不可训练固定常数 | 顶树突向胞体耦合强度 $\kappa_d$ | — |
| `tau_h` | `(64,)` | 出生固化 Buffer | `torch.linspace(0.32, 0.72, 64)` | `64` (不计入可训练) |
| `W_rf` | `(192, P + T_stim)` | 出生固化 Buffer | $\mathcal{N}(0,\; 0.95^2 / (P + T_{\text{stim}}))$（外部轨道 `P=56, T_stim=14`） | `13,440` (不计入可训练) |
| `b_rf` | `(192,)` | 出生固化 Buffer | 常数填充 `-0.15` | `192` (不计入可训练) |
| `phase_bank` | `(T_stim, T_stim)` | 出生固化 Buffer | `0.45 * I_{T_stim}` | `196` (不计入可训练) |
| `idx_cross` | `(64, 8)` | 出生固化索引 Buffer | 每节点从其余 `48` 个跨块节点无放回随机采样 `8` 源索引 | `512` (整数索引) |
| `W_loc` | `(4, 16, 16)` | **可训练参数** | 4 块独立高斯矩阵 QR 分解正交阵 $0.34\, Q_b$ | `1,024` |
| `W_cross` | `(64, 8)` | **可训练参数** | $\mathcal{N}(0,\; 0.22^2 / 8)$ | `512` |
| `U_h` | `(64, 192)` | **可训练参数** | $\mathcal{N}(0,\; 0.55^2 / 192)$ | `12,288` |
| `b_h` | `(64,)` | **可训练参数** | 全 `0` 初始化 | `64` |
| `U_d` | `(64, 192)` | **可训练参数** | $\mathcal{N}(0,\; 0.75^2 / 192)$（`soma_only` 停用） | `12,288` |
| `b_d` | `(64,)` | **可训练参数** | 全 `0` 初始化（`soma_only` 停用） | `64` |
| `W_out` | `(A, 128)` | **可训练参数** | $\mathcal{N}(0,\; 0.12^2 / 128)$ | `256` / `1,280` |
| `b_out` | `(A,)` | **可训练参数** | 全 `0` 初始化 | `2` / `10` |
| **可训练参数总计** | — | **`trainable_keys` 全和** | `W_loc + W_cross + U_h + b_h + U_d + b_d + W_out + b_out` | **`26,498`** / **`27,530`** |
| `B_wm` | `(128, A)` | 本地镜像 / 固定随机 | 初始全 `0`；`local_wm_*` 由差分探测更新（初始 `64` 扫，切换 `16` 扫，每 2 batch `2` 扫）；`local_dfa_dendrite` 固定为 $\mathcal{N}(0, 1/A)$ | `256` / `1,280` (局部反馈矩阵) |

### 4.2 优化与正则超参数解码与 `m=5` 开发集锁定表（源自 [`runner.py`](../../../experiments/continual_benchmark/runner.py)）

所有臂均固定共享 Adam 参数：基础学习率 `lr = 7.0e-3`（即 `0.007`）、$\beta_1 = 0.9$、$\beta_2 = 0.999$、$\varepsilon = 10^{-8}$；正交投影与镜像参数：`max_eig = 4.0`（`bptt_owm` 为 `None`）、`eta_wm = 0.10`、探测微扰 $\sigma = 0.25$（批量 `64`）；树突显著性门控固定系数：`14.0`（斜率）、`0.18`（中心偏移）、`0.22`（最大门幅）。各含稳定性系数臂在 `DEV_SEEDS_V1 (1901..1905)` 上的 **3 点等宽网格**与锁定胜出值（以及开发集 `ACC / BWT`）如下：

| 对比臂 | 开发集搜索网格（严格 3 点） | `seq_fashion_delay` 锁定值（Dev `ACC / BWT`） | `seq_pmnist_delay` 锁定值（Dev `ACC / BWT`） | `seq_rotmnist` 锁定值（Dev `ACC / BWT`） |
|---|---|---|---|---|
| `local_wm_dendrite` | `beta_orth ∈ {3.0, 18.0, 60.0}` | `β_orth = 3.0` (`0.8593 / -0.1355`) | `β_orth = 18.0` (`0.4324 / -0.0309`) | `β_orth = 60.0` (`0.5688 / +0.0478`) |
| `local_wm_soma_only` | `beta_orth ∈ {3.0, 18.0, 60.0}` | `β_orth = 3.0` (`0.8941 / -0.0700`) | `β_orth = 18.0` (`0.2623 / -0.0143`) | `β_orth = 18.0` (`0.4862 / -0.1003`) |
| `local_wm_no_orth` | 无可调稳定正则（仅固定 `lr=0.007`） | `lr = 0.007` (`0.8883 / -0.0887`) | `lr = 0.007` (`0.3578 / -0.0962`) | `lr = 0.007` (`0.4058 / -0.3016`) |
| `local_dfa_dendrite` | `beta_orth ∈ {3.0, 18.0, 60.0}` | `β_orth = 60.0` (`0.8952 / -0.0024`) | `β_orth = 3.0` (`0.4391 / -0.0489`) | `β_orth = 18.0` (`0.5567 / +0.0473`) |
| `bptt_adam_naive` | 无可调稳定正则（仅固定 `lr=0.007`） | `lr = 0.007` (`0.7284 / -0.3085`) | `lr = 0.007` (`0.3190 / -0.2450`) | `lr = 0.007` (`0.5141 / -0.3910`) |
| `bptt_ewc` | `lambda_ewc ∈ {200.0, 1500.0, 8000.0}` | `λ_ewc = 8000.0` (`0.8280 / -0.1831`) | `λ_ewc = 1500.0` (`0.3727 / -0.1551`) | `λ_ewc = 1500.0` (`0.5588 / -0.3097`) |
| `bptt_owm` | `alpha_owm ∈ {0.015, 0.06, 0.25}` | `α_owm = 0.015` (`0.8461 / -0.1568`) | `α_owm = 0.06` (`0.4353 / -0.1093`) | `α_owm = 0.015` (`0.6134 / -0.0074`) |
| `bptt_agi_orth` | `beta_orth ∈ {3.0, 18.0, 60.0}` | `β_orth = 60.0` (`0.8360 / -0.1722`) | `β_orth = 18.0` (`0.4217 / -0.1226`) | `β_orth = 60.0` (`0.6180 / -0.0264`) |

---

## 5. 核心实测结果、消融控制与诚实边界

以下全部数值直接核验自 [`continual_standard_v1_20seed.json`](../../evidence/continual-standard-v1/continual_standard_v1_20seed.json)（`480` 次留出评估，0 非有限值），所有配对检验均以 `local_wm_dendrite` 为基线执行 `arm - baseline`。

### 5.1 轨道一：`seq_fashion_delay`（`n=20`，`26,498` 参数）— 触发 `ablation_beats_primary`

- **自动审计旗标**：`ablation_beats_primary = ["local_dfa_dendrite", "local_wm_soma_only"]` · `plasticity_stability_tradeoff = False`。

| 对比臂 | `ACC` (`mean ± std`, `ci95_half`) | `ACC` Boot 95% CI | `BWT` | `MIN_ACC` | `DIAG_ACC` | `OOD_D12_ACC` | `ΔACC` vs 主臂 (`p_exact` / `p_holm`) |
|---|---|---|---|---|---|---|---|
| `local_wm_dendrite` (基线) | `0.8607 ± 0.0294` (`0.0138`) | `[0.8479, 0.8730]` | `-0.1356` | `0.6084` | `0.9692` | `0.8448` | — |
| `local_wm_soma_only` (消融反超) | **`0.8958 ± 0.0280`** (`0.0131`) | `[0.8835, 0.9066]` | `-0.0612` | `0.7704` | `0.9448` | **`0.8980`** | **`+0.0351`** (`0.001183` / **`0.004730`**) |
| `local_wm_no_orth` | `0.8716 ± 0.0228` (`0.0107`) | `[0.8621, 0.8810]` | `-0.1095` | `0.6445` | `0.9593` | `0.8795` | `+0.0109` (`0.120268` / `0.120268`) |
| `local_dfa_dendrite` (反馈反超) | **`0.8981 ± 0.0123`** (`0.0058`) | `[0.8931, 0.9036]` | **`-0.0014`** | **`0.8014`** | `0.8993` | `0.8492` | **`+0.0374`** (`0.000044` / **`0.000263`**) |
| `bptt_adam_naive` | `0.7519 ± 0.0661` (`0.0310`) | `[0.7246, 0.7799]` | `-0.2800` | `0.5333` | `0.9759` | `0.6592` | `-0.1088` (`0.000011` / `0.000080`) |
| `bptt_ewc` | `0.8096 ± 0.0453` (`0.0212`) | `[0.7906, 0.8285]` | `-0.2082` | `0.5358` | **`0.9761`** | `0.7927` | `-0.0511` (`0.000231` / `0.001154`) |
| `bptt_owm` | `0.8469 ± 0.0222` (`0.0104`) | `[0.8374, 0.8564]` | `-0.1564` | `0.6837` | `0.9721` | `0.7993` | `-0.0138` (`0.028818` / `0.057636`) |
| `bptt_agi_orth` | `0.8357 ± 0.0238` (`0.0111`) | `[0.8260, 0.8463]` | `-0.1732` | `0.6436` | `0.9743` | `0.7984` | `-0.0250` (`0.001247` / `0.004730`) |

### 5.2 轨道二：`seq_pmnist_delay`（`n=20`，`27,530` 参数）— 树突与正交双重因果刚需

- **自动审计旗标**：`ablation_beats_primary = []` · `plasticity_stability_tradeoff = False`。

| 对比臂 | `ACC` (`mean ± std`, `ci95_half`) | `ACC` Boot 95% CI | `BWT` | `MIN_ACC` | `DIAG_ACC` | `OOD_D12_ACC` | `ΔACC` vs 主臂 (`p_exact` / `p_holm`) |
|---|---|---|---|---|---|---|---|
| `local_wm_dendrite` (基线) | `0.4266 ± 0.0336` (`0.0157`) | `[0.4129, 0.4411]` | `-0.0409` | `0.3300` | `0.4593` | **`0.2978`** | — |
| `local_wm_soma_only` | `0.2602 ± 0.0238` (`0.0112`) | `[0.2499, 0.2702]` | **`-0.0196`** | `0.2025` | `0.2759` | `0.1854` | **`-0.1664`** (`0.000002` / **`0.000013`**) |
| `local_wm_no_orth` | `0.3484 ± 0.0244` (`0.0114`) | `[0.3386, 0.3592]` | `-0.1120` | `0.2207` | `0.4380` | `0.2583` | **`-0.0782`** (`0.000002` / **`0.000013`**) |
| `local_dfa_dendrite` | **`0.4356 ± 0.0281`** (`0.0131`) | `[0.4241, 0.4481]` | `-0.0557` | **`0.3356`** | `0.4802` | `0.2822` | `+0.0090` (`0.097633` / `0.292900`) |
| `bptt_adam_naive` | `0.3303 ± 0.0319` (`0.0149`) | `[0.3166, 0.3438]` | `-0.2137` | `0.1940` | `0.5013` | `0.2249` | `-0.0962` (`0.000002` / `0.000013`) |
| `bptt_ewc` | `0.3664 ± 0.0348` (`0.0163`) | `[0.3513, 0.3813]` | `-0.1416` | `0.2542` | `0.4797` | `0.2568` | `-0.0601` (`0.000015` / `0.000061`) |
| `bptt_owm` | `0.4189 ± 0.0395` (`0.0185`) | `[0.4023, 0.4358]` | `-0.1131` | `0.3092` | **`0.5094`** | `0.2924` | `-0.0077` (`0.472717` / `0.472717`) |
| `bptt_agi_orth` | `0.4095 ± 0.0417` (`0.0195`) | `[0.3913, 0.4270]` | `-0.1193` | `0.2954` | `0.5049` | `0.2848` | `-0.0171` (`0.144941` / `0.292900`) |

### 5.3 轨道三：`seq_rotmnist`（`n=20`，`27,530` 参数）— 显著落后全反传且触发 `plasticity_stability_tradeoff`

- **自动审计旗标**：`ablation_beats_primary = []` · **`plasticity_stability_tradeoff = True`**。

| 对比臂 | `ACC` (`mean ± std`, `ci95_half`) | `ACC` Boot 95% CI | `BWT` | `MIN_ACC` | `DIAG_ACC` | `FWT` / `EARLY_ACC` | `ΔACC` vs 主臂 (`p_exact` / `p_holm`) |
|---|---|---|---|---|---|---|---|
| `local_wm_dendrite` (基线) | `0.5552 ± 0.0203` (`0.0095`) | `[0.5464, 0.5633]` | `+0.0291` | `0.4690` | `0.5319` | `0.3301 / 0.3309` | — |
| `local_wm_soma_only` | `0.4937 ± 0.0232` (`0.0109`) | `[0.4838, 0.5036]` | `-0.0912` | `0.2752` | `0.5666` | `0.3585 / 0.3622` | `-0.0615` (`0.000002` / `0.000013`) |
| `local_wm_no_orth` | `0.4042 ± 0.0262` (`0.0123`) | `[0.3921, 0.4144]` | `-0.2820` | `0.1562` | `0.6299` | `0.4228 / 0.4390` | `-0.1509` (`0.000002` / `0.000013`) |
| `local_dfa_dendrite` | `0.5544 ± 0.0173` (`0.0081`) | `[0.5470, 0.5616]` | **`+0.0437`** | `0.4820` | `0.5195` | `0.3174 / 0.3200` | `-0.0008` (`0.828934` / `1.000000`) |
| `bptt_adam_naive` | `0.5149 ± 0.0194` (`0.0091`) | `[0.5066, 0.5230]` | `-0.3770` | `0.1469` | **`0.8165`** | **`0.5721 / 0.6076`** | `-0.0402` (`0.000004` / `0.000013`) |
| `bptt_ewc` | `0.5536 ± 0.0140` (`0.0066`) | `[0.5481, 0.5598]` | `-0.2999` | `0.1604` | `0.7935` | `0.5313 / 0.5686` | `-0.0016` (`0.703959` / `1.000000`) |
| `bptt_owm` | `0.5909 ± 0.0245` (`0.0115`) | `[0.5806, 0.6015]` | `-0.0107` | `0.5000` | `0.5995` | `0.3643 / 0.3635` | **`+0.0358`** (`0.000002` / **`0.000013`**) |
| `bptt_agi_orth` (天际线) | **`0.5989 ± 0.0240`** (`0.0112`) | `[0.5889, 0.6092]` | `-0.0215` | **`0.5117`** | `0.6161` | `0.3734 / 0.3723` | **`+0.0437`** (`0.000002` / **`0.000013`**) |

### 5.4 核心诊断结论与诚实边界

1. **三轨道无一统帅，`seq_fashion_delay` 反被两项简化/固定反馈臂显著击败**：`local_wm_dendrite` 虽在 `seq_pmnist_delay` 以 `0.4266` 验证树突（`-16.64 pp`, $d_z = -4.368$）与正交保护（`-7.82 pp`, $d_z = -2.601$）均不可或缺，但在共享二维特征流形的 `seq_fashion_delay` 上被去树突 `local_wm_soma_only`（`0.8958`, `p_holm = 0.004730`）与 `local_dfa_dendrite`（`0.8981`, `p_holm = 0.000263`）反超——说明高维慢树突在简单二分类流上引发了早期过拟合（`DIAG_ACC = 0.9692` 伴随 `BWT = -0.1356`）。
2. **零延迟旋转流形仍显着落后精确 BPTT**：在 `seq_rotmnist` 上，全反传天际线 `bptt_agi_orth`（`0.5989`）与 `bptt_owm`（`0.5909`）分别领先 `local_wm_dendrite`（`0.5552`）`+4.37 pp` 与 `+3.58 pp`（$d_z = +1.9855 / +1.7084$, `p_holm = 0.000013`），且 `local_wm_dendrite` 的高 `β_orth = 60.0` 将单任务即时准确率 `DIAG_ACC` 压低至 `0.5319`（vs `no_orth 0.6299` / `bptt_adam_naive 0.8165`）。
3. **Akrout 权重镜像未能优于随机 DFA**：`local_wm_dendrite` vs `local_dfa_dendrite` 跨三轨呈 **0 胜 1 负 2 平**（Fashion 负 `3.74 pp`，PMNIST 与 RotMNIST 无显著差异）。根因在于局部组仍缺失跨神经元与跨隔室的时间伴随（Adjoint）传播，只把最后一层线性读出矩阵对齐转置并不足以逼近 BPTT 的时序特征重组能力。该局限直接催生了 [`self-evolving-v6`](self-evolving-v6.md) 的 PoU 联结读出与层级软化正交改造。

---

## 6. 完整可复现命令与验证门禁

1. **运行全部 6 项 CPU 离线单测与反作弊门禁**（验证 $2^{20}$ 精确检验下限、`DEV/EVAL` 零交集、`monkeypatch` 禁用 `Tensor.backward()`、算子等价 `< 1e-5` 及 `S_P × S_A` 双端排列等变 `< 1e-5`）：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/continual_benchmark/tests/test_continual_benchmark.py
```

2. **完整复现 `m=5` 开发集网格标定 + `n=20` 三轨留出测试（共 `780` 次 GPU 运行，注意默认 `BENCHMARK_ARMS` 现含后续加入的第 9 臂 `local_pou_dendrite`，显式指定 8 臂可精确对齐本基线）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --arms local_wm_dendrite,local_wm_soma_only,local_wm_no_orth,local_dfa_dendrite,bptt_adam_naive,bptt_ewc,bptt_owm,bptt_agi_orth --calibrate-dev --device cuda --output data/continual-standard-v1/continual_standard_v1_20seed.json
```

3. **单臂快速校验与文档断链门禁**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_pmnist_delay --arms local_wm_dendrite,local_wm_soma_only --seeds 2001,2002 --device cpu
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence/continual-standard-v1/README.md
```
