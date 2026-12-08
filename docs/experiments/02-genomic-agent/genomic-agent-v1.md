# 基因发育异构体原型（`genomic-agent-v1` / `2026-11-30`）

## 1. 实验定位、研究问题与源码/证据映射

`genomic-agent-v1` 是全仓从手工拼装局部规则转向**“压缩发育基因组 -> 出生重抽稀疏连接 -> 成年无反传自修改”**研究路线的首轮原型系统。面向传统手写局部规则在跨任务切换与主动试探上的死锁问题，本实验围绕连续不断电的组合因果世界 `CompositionalCausalWorld` 提出三个核心研究问题：

1. **压缩基因瓶颈可行性**：当基因组彻底禁止存储具体任务连接权重、仅编码极少数细胞类型法则（`K=6` 共 `674` 参 vs 成年期每次出生重抽的 `7,100` 条突触参数）并在成年期全程禁用梯度反向传播（`torch.no_grad()`）时，能否驱动神经图自发在连续生命流中完成跨规则自适应与旧机制回访？
2. **细胞异构分化 vs 同质与手工基线**：`K=6` 异构基因组能否分化出真实的时间常数与 E/I 极性功能亚群，并在同等开发训练预算下优于 `K=1` 同质单原型对照（`genomic_homogeneous_k1`，`69` 参）、断奶冻结可塑性对照（`genomic_frozen_plasticity`）以及固定超参三因子基线（`handcrafted_local_baseline`）？
3. **显式感官世界预测分支的作用与代价**：把下一拍感官预测残差 $\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_{t-1}$ 经 `W_err_init` 直接注入循环膜驱动 `i_err` 与调质放送 `m_t`，在欠收敛状态与高维稀疏探查下究竟带来收益还是噪声干扰（`genomic_no_world_pred`）？

### 源码与冻结证据映射表

| 模块 / 证据文件 | 路径 | 职责与核心内容 |
|---|---|---|
| 包公共出口 | [`__init__.py`](../../../experiments/genomic_agent/__init__.py) | 导出 `CompositionalCausalWorld`、`DevelopmentalGenome`、`run_adult_life`、`run_embryonic_rollout` 等核心接口 |
| 组合因果世界 | [`world.py`](../../../experiments/genomic_agent/world.py) | 实现 `P=12, A=5, T=400` 连续四时代因果流、32 条规则奇偶拆分、`Probe` 物理状态揭露与逐世界随机端口/动作置换 |
| 压缩发育基因组 | [`genome.py`](../../../experiments/genomic_agent/genome.py) | 定义 `DevelopmentalGenome`（`K=6` 实含 **54 组张量共 `674` 参**， 注：模块头部旧注释写作 `644`；`K=1` 为 `69` 参）、最大余数细胞配比与 `birth_seed` 重抽 `7,100` 突触矩阵 |
| 有机体前向与局部可塑性 | [`organism.py`](../../../experiments/genomic_agent/organism.py) | 定义 `OrganismState`、单步动力学与快慢三因子/Oja/Delta 规则 `step_organism`、`HandcraftedLocalOrganism`、胚胎展开 `run_embryonic_rollout` 与无反传 `run_adult_life` |
| 混合胚胎发育器 | [`evolve.py`](../../../experiments/genomic_agent/evolve.py) | 实现等预算 `NES` 种群演化 + 截断 `Meta-TBPTT` 混合开发训练器 `train_embryonic_arm`（严格隔离 `DEV_WORLD_SEEDS = 5101..5105`） |
| 盲测与统计引擎 | [`evaluate.py`](../../../experiments/genomic_agent/evaluate.py) | 统筹 5 主臂 + 2 对照在 `EVAL_WORLD_SEEDS = 5201..5220`（`n=20`）的盲测、双置换等变检验及 `continual-stats-v1` 审计 |
| 离线单测门禁 | [`test_genomic_agent.py`](../../../experiments/genomic_agent/tests/test_genomic_agent.py) | `6` 项离线 CPU 单测：基因组压缩与出生独立性、成年禁 `Tensor.backward()`、双置换等变 `< 1e-5`、6 类异构分化、统计下界与主动探查机制 |
| 冻结证据报告与 JSON | [`docs/evidence/genomic-agent-v1/README.md`](../../evidence/genomic-agent-v1/README.md) · [`genomic_agent_v1_20seed.json`](../../evidence/genomic-agent-v1/genomic_agent_v1_20seed.json) | `140` 次正式评估全表、`cell_type_anatomy` 解剖与 `audit_flags` 原样归档（`SHA-256: eae1e827fd41add78205e3130d0d04c8796b5025f50cd1089a7d24eab7b1c29d`） |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `CompositionalCausalWorld`（`P=12, A=5, T=400` 连续流协议）

智能体在连续不断电、不重置状态 `h` / 突触痕、且零 `era_id` 输入的 `T_life = 400` 拍流中运行，按 `era_lengths = (140, 100, 100, 60)` 依次经历四段规则 `(Era0: 0..139, Era1: 140..239, Era2: 240..339, Era3: 340..399)`：

- **规则空间与奇偶严格拆分**：由 `(swap_s, swap_p, rot, sign)` $\in \{0,1\}\times\{0,1\}\times\{0,1,2,3\}\times\{+1,-1\}$ 构成 `32` 条组合规则，按 $(ss + sp + rot + \mathbb{I}[sgn=-1]) \bmod 2$ 严格对半分入 `16` 条开发规则 `DEV_NOVEL_RULES` 与 `16` 条留出未见规则 `EVAL_UNSEEN_RULES`。对任意世界种子：Era 0 取 `DEV_NOVEL_RULES` 作为基础规则 $r_0$；Era 1 在 `dev/eval` 各自池中取新规则 $r_1 \neq r_0$；Era 2 取与 $r_1$ 极性相反（$sgn_2 = -sgn_1$）的规则 $r_2$；Era 3 无提示突袭回访 $r_0$。
- **12 维规范感官端口与主动探查机制**：
  - 端口 `0..3`：正交 2-bit 刺激表征，$s=0 \mapsto [1,1,0,0]$，$s=1 \mapsto [0,0,1,1]$（以概率 `0.75` 翻转，概率 `0.25` 随机跳变）。
  - 端口 `4..5`：极性线索位；在 `ambiguous_prob = 0.45` 的歧义试次初始状态下若未探查则屏蔽为 `[0.5, 0.5]`，明确或已探查后显露独热编码。
  - 端口 `6..9`：物理回声探针（仅当 `probed == True` 时激活），在位置 $\text{echo\_idx} = (2(s \oplus ss) + (p \oplus sp) + rot) \bmod 4$ 输出符号 $sgn \in \{+1, -1\}$，其余为 `0`。
  - 端口 `10..11`：机械探查状态锁存位（未探查 `[1, 0]`，已探查 `[0, 1]`）。
  - 以上规范向量叠加逐拍高斯观测噪声 $\mathcal{N}(0, 0.025^2)$ 后，再按每世界独立采样的 `port_perm` 重排至智能体感官接口；同样动作空间 `A=5`（`0..3` 为提交动作，规范 `CANONICAL_PROBE_ACTION = 4` 为探查动作）经 `action_perm` 映射后与环境交互。
- **非对称奖惩与试次推进规则**：真实目标提交索引为 $\text{target} = (\text{echo\_idx} + \mathbb{I}[sgn < 0]\cdot 2) \bmod 4$。执行首次 `Probe` 维持当前刺激与极性不变并翻转 `probed = True`（得 `-0.05`）；重复 `Probe` 罚 `-0.30` 并推进至下一试次；提交命中奖 `+1.0`；清晰期/已探查误投罚 `-0.80`（`clear_miss_penalty`）；**未探查歧义试次盲猜错罚 `-1.25`（`blind_miss_penalty`）**。

### 2.2 发育/留出隔离、五主臂两对照与核心指标口径

- **严格种子隔离**：开发训练仅允许使用 `DEV_WORLD_SEEDS = (5101, 5102, 5103, 5104, 5105)`；留出盲测固定于 `EVAL_WORLD_SEEDS = (5201..5220)`（`n = 20`），每次生命按 `birth_seed = world_seed * 10 + 3` 重新采样连接拓扑与初值权重。
- **5 主臂 + 2 对照（每臂 `n=20` 共 `140` 次正式运行）**：
  1. `genomic_hetero_full`（主测，`K=6` 共 `674` 参，启用全部可塑性与世界预测）。
  2. `genomic_homogeneous_k1`（同质对照，`K=1` 共 `69` 参，同等开发训练预算）。
  3. `genomic_no_world_pred`（去感官预测消融，`K=6` 共 `674` 参，置 `use_world_pred = False`）。
  4. `genomic_frozen_plasticity`（冻结可塑性对照，加载 `full` 基因组但置 `plastic = False`）。
  5. `handcrafted_local_baseline`（手工固定三因子局部基线，`0` 基因参数，同为 `7,100` 条成年突触）。
  6. `dual_perm`（双置换等变检验，对 `full` 同步重排世界与接口并测最大绝对偏差 `dual_perm_max_diff`）。
  7. `shuffled_feedback`（阴性对照，逐拍随机翻转输入奖赏符号 $\pm 1$ 并逐拍随机置换 `pred_err` 端口）。
- **核心指标**：预设唯一主指标 **`novel_steps_to_mastery`**（**越低越好**，取 Era 1 与 Era 2 分别到达连续 `8` 次提交命中率 $\ge 0.875$ 所需步数的均值，未达标按 Era 长度 `100.0` 封顶）；辅以 `post_switch_return`（Era 1+2 均奖）、`probe_efficiency`（Era 1–3 歧义探查精度与召回率 $F_1$）、`old_return_first3_acc`（Era 3 前 3 次提交准确率）、`pred_mse_drop`（各阶段末 20 拍相对初期感官预测 MSE 降幅）、`era0_late_acc`（Era 0 末 40 拍提交准确率）、`post_probe_commit_acc` 及 `overall_return`。统计沿用 `continual-stats-v1`（$2^{20}$ 精确配对置换 + Holm + BH-FDR）。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下公式逐行核对自 [`genome.py`](../../../experiments/genomic_agent/genome.py)、[`organism.py`](../../../experiments/genomic_agent/organism.py) 与 [`evolve.py`](../../../experiments/genomic_agent/evolve.py)。

### 3.1 出生形态发生：细胞分化与 $\mu$P 扇入缩尺稀疏连接（`genome.py`）

根据类型逻辑率 $\boldsymbol{\pi} = \operatorname{softmax}(\text{type\_logits})$ 与最大余数整数分配（`allocate_type_counts`）将 $N=64$ 神经元分派至类型 $c_i \in \{0, \dots, K-1\}$。由 `birth_seed` 生成均匀随机数 $u_{ij} \sim U(0,1)$ 与标准正态随机阵 $Z$，结合基因型间连接概率 $p_{c_i c_j}$、期望扇入 $d_{\text{exp}, i} = \sqrt{\max(1, \sum_j p_{c_i c_j})}$ 及直通梯度估算器（STE，仅开发期开启，成年 `straight_through_mask=False`）构造稀疏去自环初值图（`7,100` 个突触）：

$$
M_{ij}^{\text{hard}} = \mathbb{I}(u_{ij} < p_{c_i c_j})(1 - \delta_{ij}), \qquad W_{\text{rec}, ij}^{(0)} = \frac{\mu_{\text{mag}, c_j}\,\text{ei}_{c_j} + \sigma_{\text{init}, c_i c_j}\, Z_{\text{rec}, ij}}{d_{\text{exp}, i}}\, M_{ij}
$$

$$
W_{\text{in}}^{(0)} = \frac{s_{\text{in}}}{\sqrt{P}}\, g_{\text{sens}, i}\, Z_{\text{in}}, \quad W_{\text{err}}^{(0)} = \frac{s_{\text{err}}}{\sqrt{P}}\, g_{\text{err}, i}\, Z_{\text{err}}, \quad W_{\text{pred}}^{(0)} = \frac{s_{\text{pred}}}{\sqrt{N}}\, g_{\text{pred}, j}\, Z_{\text{pred}}, \quad W_{\text{act}}^{(0)} = \frac{s_{\text{act}}}{\sqrt{N}}\, g_{\text{mot}, j}\, Z_{\text{act}}, \quad W_{\text{eff}}^{(0)} = \frac{s_{\text{eff}}}{\sqrt{A}}\, g_{\text{eff}, i}\, Z_{\text{eff}}
$$

### 3.2 胞体异构整合、均值-标准差侧向抑制竞争与稳态偏置（`organism.py`）

记光滑饱和算子 $\Phi_C(w) = \operatorname{sign}(w)(C + \tanh(|w| - C))$（当 $|w| > C$；否则恒等，$C=2.5$ 或 $1.5$）。在时刻 $t$，当 $t > 0$ 且启用世界预测时计算感官预测误差 $\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_{t-1}$ 及其标量范数 $\|\mathbf{e}_t\|_{\text{rms}} = s_{\text{err,scale}}\sqrt{\frac{1}{P}\|\mathbf{e}_t\|_2^2 + 10^{-8}}$；汇集感官、循环、误差、传出副本、奖赏与 2D 调质 $\mathbf{m}_{t-1}$ 六路驱动后，施加跨神经元均值与标准差侧抑制并按个体时间常数 $\tau_i \in (0.03, 0.92)$ 整合激活：

$$
W_{\text{rec}}^{\text{eff}} = W_{\text{rec}}^{(0)} + f_{\text{fast}}\odot W_{\text{rec}}^{\text{fast}} + (1 - f_{\text{fast}})\odot W_{\text{rec}}^{\text{slow}}, \qquad \mathbf{d}_t = \mathbf{g} \odot \left(W_{\text{rec}}^{\text{eff}}\mathbf{h}_{t-1} + W_{\text{in}}^{\text{eff}}\mathbf{x}_t + W_{\text{err}}^{(0)}\mathbf{e}_t + W_{\text{eff}}^{(0)}\mathbf{a}_{t-1} + r_{t-1}\mathbf{g}_{\text{rew}} + Q_{\text{mem}}\mathbf{m}_{t-1} + \mathbf{b}_{\text{init}} + \mathbf{b}_{\text{homeo}}\right)
$$

$$
\mathbf{z}_{\text{thr}} = \mathbf{d}_t - \gamma_{\text{inh}}\bar{d}_t\mathbf{1} - \gamma_{\text{std}}\sqrt{\overline{(d_t - \bar{d}_t)^2} + 10^{-6}}\mathbf{1}, \qquad \mathbf{h}_t = \boldsymbol{\tau} \odot \mathbf{h}_{t-1} + (\mathbf{1} - \boldsymbol{\tau}) \odot \tanh(\operatorname{ReLU}(\mathbf{z}_{\text{thr}}))
$$

$$
\bar{\mathbf{h}}_t = 0.95\,\bar{\mathbf{h}}_{t-1} + 0.05\,\mathbf{h}_t, \qquad \mathbf{b}_{\text{homeo}} \leftarrow \Phi_{1.5}\!\Big(\mathbf{b}_{\text{homeo}} + \boldsymbol{\eta}_{\text{homeo}}\odot (\mathbf{h}_{\text{target}} - \bar{\mathbf{h}}_t)\Big)
$$

### 3.3 2D 群体调质放送网络与 TD 奖赏惊奇（`organism.py`）

利用更新后的行为头权重 $W_{\text{act}}^{\text{cur}} = W_{\text{act}}^{(0)} + W_{\text{act}}^{\text{fast}} + W_{\text{act}}^{\text{slow}}$ 估算最大未来动作价值 $V_{\text{next}} = \max_a (W_{\text{act}}^{\text{cur}}\mathbf{h}_t)_a$，结合细胞群体发射投影 $\frac{1}{\sqrt{N}}Q_{\text{emit}}^\top \mathbf{h}_t$、折扣 TD 目标与预测误差范数驱动 2D 神经调质 $\mathbf{m}_t \in (-1, 1)^2$：

$$
\text{td\_col} = r_{t-1} + \gamma_{\text{td}} V_{\text{next}}, \qquad \text{rpe} = \text{td\_col} - \bar{r}_{t-1}, \qquad \bar{r}_t = (1 - \rho_r)\bar{r}_{t-1} + \rho_r\, r_{t-1}
$$

$$
\mathbf{m}_t = (\mathbf{1} - \boldsymbol{\alpha}_m)\odot \mathbf{m}_{t-1} + \boldsymbol{\alpha}_m \odot \tanh\!\left(\frac{1}{\sqrt{N}}Q_{\text{emit}}^\top \mathbf{h}_t + \text{td\_col}\,\mathbf{w}_r + \text{rpe}\,\mathbf{w}_{\text{rpe}} + \|\mathbf{e}_t\|_{\text{rms}}\,\mathbf{w}_e + \mathbf{b}_m\right)
$$

### 3.4 局部快慢双迹三因子可塑性、动作误差校正与感官预测 Delta 律（`organism.py`）

当 `plastic=True` 且 `t > 0` 时，全部突触均在纯局部信息内执行原地自修改（无任何自动求导）：

1. **内部循环双迹可塑性（受 $K \times K$ 异构法则与 Oja 稳态衰变调控）**：

$$
E_{\text{rec}} \leftarrow \Big(\lambda_{ij} E_{\text{rec}, ij} + (1 - \lambda_{ij})(h_{t, i} h_{t-1, j} - \theta_{ij})\Big) M_{ij}, \qquad \text{oja}_i = \eta_{\text{oja}, ij}\, h_{t,i}^2
$$

$$
W_{\text{rec}}^{\text{fast}} \leftarrow \Phi_{2.5}\!\Big(d^{\text{fast}}_{ij} W_{\text{rec}}^{\text{fast}} + \eta^{\text{fast}}_{ij}\tanh(\mathbf{m}_t^\top \mathbf{g}^{\text{fast}}_{ij}) E_{\text{rec}} - \text{oja}_i W_{\text{rec}}^{\text{fast}}\Big) M_{ij}, \qquad W_{\text{rec}}^{\text{slow}} \leftarrow \Phi_{2.5}\!\Big(d^{\text{slow}}_{ij} W_{\text{rec}}^{\text{slow}} + \eta^{\text{slow}}_{ij}\tanh(\mathbf{m}_t^\top \mathbf{g}^{\text{slow}}_{ij}) E_{\text{rec}} - 0.25\,\text{oja}_i W_{\text{rec}}^{\text{slow}}\Big) M_{ij}
$$

2. **动作读出三因子误差校正、感官 Oja 与下一步感官 Delta 预测（受 $\max(1, \|\mathbf{h}_{t-1}\|_2^2)$ 归一化）**：

$$
E_{\text{act}} \leftarrow \lambda_{\text{act}}\, E_{\text{act}} + \mathbf{a}_{t-1} \otimes \mathbf{h}_{t-1}, \qquad m_{\text{act}}^{(f/s)} = Q_{\text{act}}^{(f/s)}\mathbf{m}_t - c_{\text{damp}}\, \ell_{t-1, a_{t-1}}\mathbf{1}, \qquad W_{\text{act}}^{(f/s)} \leftarrow \Phi_{2.5}\!\left(d_{\text{act}}^{(f/s)} W_{\text{act}}^{(f/s)} + \frac{\eta_{\text{act}}^{(f/s)} m_{\text{act}}^{(f/s)}}{\max(1, \|\mathbf{h}_{t-1}\|_2^2)}\otimes E_{\text{act}}\right)
$$

$$
W_{\text{in},\Delta} \leftarrow \Phi_{2.5}\!\Big(d_{\text{in}} W_{\text{in},\Delta} + \eta_{\text{in}}(\mathbf{h}_t \mathbf{x}_t^\top - \mathbf{h}_t^2 \odot W_{\text{in},\Delta})\Big), \qquad W_{\text{pred},\Delta} \leftarrow \Phi_{2.5}\!\left(d_{\text{pred}} W_{\text{pred},\Delta} + \frac{\eta_{\text{pred}}}{\max(1, \|\mathbf{h}_{t-1}\|_2^2)}\mathbf{e}_t \mathbf{h}_{t-1}^\top\right)
$$

随后由当前总动作权 $W_{\text{act}}^{\text{eff}}$ 经温度缩放 Softmax + Gumbel-Max 采样 $\mathbf{a}_t$，并输出下一拍感官预测 $\hat{\mathbf{x}}_{t+1} = (W_{\text{pred}}^{(0)} + W_{\text{pred},\Delta})\mathbf{h}_t + W_{\text{pred\_act}}\mathbf{a}_t$。

### 3.5 开发期混合目标与进化策略（`evolve.py`）

开发期对 5 个 `DEV_WORLD_SEEDS` 运行等预算“34 代 NES -> 10 步 Meta-TBPTT（截断窗 `46`，`γ=0.75`）-> 16 代 NES”，统一最大化复合发育适应度 `compute_dev_fitness`：

$$
\mathcal{F}_{\text{dev}} = 1.6\, R_{\text{switch}} + 0.9\, \text{Acc}_{\text{old3}} + 0.8\, F_{1,\text{probe}} + 0.6\, \text{Acc}_{\text{e0}} - 0.020\, S_{\text{novel}} + \mathbb{I}_{\text{pred}} \cdot 0.45\, \Delta\text{MSE}_{\text{pred}}
$$

其中 NES 使用 `pop_pairs = 24` 对偶正反扰动与中心秩效用塑造（`sigma` 从 `0.20 -> 0.07 -> 0.025`，Adam `evo_lr = 0.065` 带 `1e-4` 权重衰减）；Meta-TBPTT 对截断窗内的留一法优势 REINFORCE、`-0.015 * entropy` 与 `0.025 * pred_mse` 求和反传（梯度裁剪 `2.0`）。

---

## 4. 完整基因 / 超参数编码解码全表

经实测核验代码[`genome.py`](../../../experiments/genomic_agent/genome.py)，`DevelopmentalGenome` 含 **54 个可学习参数张量**：当 `K = 6, mod_dim = 2` 时精确合计 **`674` 维**，当 `K = 1, mod_dim = 2` 时精确合计 **`69` 维**。*(诚实注记：`genome.py` 第 4 行文件docstring旧注释误写为 `644 parameters total`，以实际初始化属性和 `param_count()` 返回的 `674` 为唯一真实值，与 JSON 中 `genome_param_count = 674` 完全一致。)*

### 4.1 `DevelopmentalGenome` 全部 54 个参数张量编码解码全表

#### A. 细胞类型内在与接口参数组（共 24 组张量：`K=6` 占 `168` 参；`K=1` 占 `28` 参）

| 序号 | 参数变量名 | 形状 (`K=6`/`K=1`) | 精确初值中心与分布 (`init_seed`) | 源码解码公式（`decoded_cell_params`）与物理值域 |
|---|---|---|---|---|
| 1 | `type_logits` | `(K,)` (`6`/`1`) | 全 `0` 初始化 | $\operatorname{softmax}(\text{type\_logits})$ -> 最大余数分配 `N` 个细胞比例 |
| 2 | `tau_logit` | `(K,)` (`6`/`1`) | `K>1`: `linspace(-2.2, 2.2, K)`；`K=1`: `[0.0]` | $\tau = 0.03 + 0.89\,\sigma(\cdot) \in (0.03, 0.92)$（胞体膜时间常数） |
| 3 | `ei_logit` | `(K,)` (`6`/`1`) | `K>1`: 前 $\lfloor 2K/3 \rfloor$ 设为 `+0.9` 后设为 `-0.9`；`K=1`: `0.3` | $\text{ei\_sign} = \tanh(2.5\cdot (\cdot)) \in (-1, 1)$（突触前出边极性符号） |
| 4 | `homeo_target` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.0, 0.15^2)$ | $0.7\tanh(\cdot) \in (-0.7, 0.7)$（稳态平均活跃目标） |
| 5 | `homeo_rate_logit` | `(K,)` (`6`/`1`) | $\mathcal{N}(-2.0, 0.25^2)$ | $0.10\,\sigma(\cdot) \in (0, 0.10)$（稳态偏置调节速率） |
| 6 | `intrinsic_bias` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.0, 0.10^2)$ | 恒等映射 $\in \mathbb{R}$（细胞固有偏置） |
| 7 | `act_gain` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.9, 0.20^2)$ | $\operatorname{softplus}(\cdot) + 0.1 \in (0.1, +\infty)$（总膜驱动前级增益） |
| 8 | `mod_emit_proj` | `(K, 2)` (`12`/`2`) | $\mathcal{N}(0.0, 0.08^2)$ | 恒等映射 $\in \mathbb{R}$（向 2D 全局调质发射权重） |
| 9 | `mod_mem_gain` | `(K, 2)` (`12`/`2`) | $\mathcal{N}(0.0, 0.12^2)$ | 恒等映射 $\in \mathbb{R}$（接收 2D 调质调节膜电位权重） |
| 10 | `sensory_read_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.4, 0.20^2)$ | $\operatorname{softplus}(\cdot) \in (0, +\infty)$（缩尺 $W_{\text{in}}^{(0)}$） |
| 11 | `err_read_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.3, 0.20^2)$ | $\operatorname{softplus}(\cdot) \in (0, +\infty)$（缩尺 $W_{\text{err}}^{(0)}$） |
| 12 | `pred_write_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.3, 0.20^2)$ | $\operatorname{softplus}(\cdot) \in (0, +\infty)$（缩尺 $W_{\text{pred}}^{(0)}$） |
| 13 | `motor_read_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.4, 0.20^2)$ | $\operatorname{softplus}(\cdot) \in (0, +\infty)$（缩尺 $W_{\text{act}}^{(0)}$） |
| 14 | `efference_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.2, 0.20^2)$ | $\operatorname{softplus}(\cdot) \in (0, +\infty)$（缩尺传出副本 $W_{\text{eff}}^{(0)}$） |
| 15 | `reward_gate` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.0, 0.25^2)$ | 恒等映射 $\in \mathbb{R}$（上一拍奖赏直连膜电流门） |
| 16 | `in_lr_raw` | `(K,)` (`6`/`1`) | $\mathcal{N}(-2.2, 0.25^2)$ | $0.15\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（感官 Oja 学率） |
| 17 | `pred_lr_raw` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.4, 0.25^2)$ | $0.50\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（感官预测学率） |
| 18 | `act_lr_fast_raw` | `(K,)` (`6`/`1`) | $\mathcal{N}(1.0, 0.25^2)$ | $0.80\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（动作快权重学率） |
| 19 | `act_lr_slow_raw` | `(K,)` (`6`/`1`) | $\mathcal{N}(-1.0, 0.25^2)$ | $0.25\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（动作慢权重学率） |
| 20 | `act_elig_decay_logit` | `(K,)` (`6`/`1`) | $\mathcal{N}(-1.2, 0.30^2)$ | $0.95\,\sigma(\cdot) \in (0, 0.95)$（动作资格迹衰减） |
| 21 | `act_fast_decay_logit` | `(K,)` (`6`/`1`) | $\mathcal{N}(3.8, 0.30^2)$ | $0.45 + 0.545\,\sigma(\cdot) \in (0.45, 0.995)$（动作快权保留率） |
| 22 | `act_slow_decay_logit` | `(K,)` (`6`/`1`) | $\mathcal{N}(5.2, 0.25^2)$ | $0.92 + 0.0799\,\sigma(\cdot) \in (0.92, 0.9999)$（动作慢权保留率） |
| 23 | `act_mod_fast` | `(K, 2)` (`12`/`2`) | 均值 `[0.85, 0.0]` $+\,\mathcal{N}(0, 0.08^2)$ | 恒等映射 $\in \mathbb{R}$（动作快写 2D 调质增益） |
| 24 | `act_mod_slow` | `(K, 2)` (`12`/`2`) | 均值 `[0.55, 0.0]` $+\,\mathcal{N}(0, 0.08^2)$ | 恒等映射 $\in \mathbb{R}$（动作慢写 2D 调质增益） |

#### B. $K \times K$ 类间发育连接与突触可塑性法则组（共 13 组张量：`K=6` 占 `480` 参；`K=1` 占 `15` 参）

| 序号 | 参数变量名 | 形状 (`K=6`/`K=1`) | 精确初值中心与分布 | 源码解码公式与物理值域 |
|---|---|---|---|---|
| 25 | `conn_prob_logit` | `(K, K)` (`36`/`1`) | $\mathcal{N}(-0.6, 0.30^2)$ | $0.06 + 0.88\,\sigma(\cdot) \in (0.06, 0.94)$（`post <- pre` 连边概率） |
| 26 | `init_weight_log_std` | `(K, K)` (`36`/`1`) | $\mathcal{N}(-1.6, 0.25^2)$ | $0.02 + 0.50\,\sigma(\cdot) \in (0.02, 0.52)$（循环初权噪声标准差） |
| 27 | `init_weight_mag` | `(K,)` (`6`/`1`) | $\mathcal{N}(-1.8, 0.25^2)$ | $0.35\,\sigma(\cdot) \in (0, 0.35)$（按突触前类型调制的基线极性权幅） |
| 28 | `fast_frac_logit` | `(K, K)` (`36`/`1`) | $\mathcal{N}(0.0, 0.35^2)$ | $\sigma(\cdot) \in (0, 1)$（$W_{\text{rec}}$ 中快/慢权重合成混合比） |
| 29 | `elig_lambda_logit` | `(K, K)` (`36`/`1`) | $\mathcal{N}(0.6, 0.35^2)$ | $0.96\,\sigma(\cdot) \in (0, 0.96)$（循环资格迹指数保留率） |
| 30 | `fast_decay_logit` | `(K, K)` (`36`/`1`) | $\mathcal{N}(1.2, 0.30^2)$ | $0.40 + 0.595\,\sigma(\cdot) \in (0.40, 0.995)$（循环快权保留率） |
| 31 | `slow_decay_logit` | `(K, K)` (`36`/`1`) | $\mathcal{N}(4.0, 0.30^2)$ | $0.90 + 0.0998\,\sigma(\cdot) \in (0.90, 0.9998)$（循环慢权保留率） |
| 32 | `lr_fast_raw` | `(K, K)` (`36`/`1`) | $\mathcal{N}(-2.5, 0.30^2)$ | $0.40\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（循环快权学率） |
| 33 | `lr_slow_raw` | `(K, K)` (`36`/`1`) | $\mathcal{N}(-3.8, 0.30^2)$ | $0.15\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（循环慢权学率） |
| 34 | `mod_gain_fast` | `(K, K, 2)` (`72`/`2`) | $\mathcal{N}(0.0, 0.35^2)$ | 恒等映射 $\in \mathbb{R}$（循环快权受 2D 调质增益矩阵） |
| 35 | `mod_gain_slow` | `(K, K, 2)` (`72`/`2`) | $\mathcal{N}(0.0, 0.35^2)$ | 恒等映射 $\in \mathbb{R}$（循环慢权受 2D 调质增益矩阵） |
| 36 | `act_thresh_ab` | `(K,)` (`6`/`1`) | $\mathcal{N}(0.0, 0.15^2)$ | 先编码 $0.5\tanh(\cdot) \in (-0.5, 0.5)$，发育时对称和 $\frac{1}{2}(\theta_{c_i} + \theta_{c_j})$ 作 Hebb 基线扣减 |
| 37 | `oja_decay_raw` | `(K, K)` (`36`/`1`) | $\mathcal{N}(-3.2, 0.30^2)$ | $0.15\,\operatorname{softplus}(\cdot) \in (0, +\infty)$（循环 Oja 遗忘系数） |

#### C. 全局端口/动作对称神经调质与接口参数组（共 17 组张量：固定占 `26` 参）

| 序号 | 参数变量名 | 形状 | 精确初值 | 源码解码公式与物理值域 |
|---|---|---|---|---|
| 38 | `mod_tau_logit` | `(2,)` | `[2.2, 0.4]` | $\alpha_m = 0.10 + 0.85\,\sigma(\cdot) \in (0.10, 0.95)$ |
| 39 | `mod_from_reward` | `(2,)` | `[1.4, -0.3]` | 恒等映射（`td_col` 投向 2D 调质） |
| 40 | `mod_from_rpe` | `(2,)` | `[0.6, 0.2]` | 恒等映射（`rpe` 投向 2D 调质） |
| 41 | `mod_from_pred_err` | `(2,)` | `[0.2, 1.8]` | 恒等映射（感官预测误差范数投向 2D 调质） |
| 42 | `mod_bias` | `(2,)` | `[0.0, 0.0]` | 恒等映射（2D 调质基线偏置） |
| 43 | `reward_pred_decay_logit` | `(1,)` | `[-2.0]` | $\rho_r = 0.02 + 0.40\,\sigma(\cdot) \in (0.02, 0.42)$（奖赏移动均值追踪率） |
| 44 | `action_temp_raw` | `(1,)` | `[-2.6]` | $T = 0.08 + 0.80\,\sigma(\cdot) \in (0.08, 0.88)$（Softmax 温度） |
| 45 | `init_interface_log_stds` | `(5,)` | `[2.4, 0.6, -1.2, -3.5, 0.2]` | $0.03 + 2.80\,\sigma(\cdot) \in (0.03, 2.83)$，依次解码 `(s_in, s_err, s_pred, s_act, s_eff)` |
| 46 | `in_decay_logit` | `(1,)` | `[2.8]` | $0.70 + 0.299\,\sigma(\cdot) \in (0.70, 0.999)$ |
| 47 | `pred_decay_logit` | `(1,)` | `[3.8]` | $0.85 + 0.1499\,\sigma(\cdot) \in (0.85, 0.9999)$ |
| 48 | `pred_act_lr_raw` | `(1,)` | `[0.2]` | $0.60\,\operatorname{softplus}(\cdot) \in (0, +\infty)$ |
| 49 | `pred_act_decay_logit` | `(1,)` | `[4.0]` | $0.85 + 0.1499\,\sigma(\cdot) \in (0.85, 0.9999)$ |
| 50 | `pred_err_scale_raw` | `(1,)` | `[0.4]` | $0.2 + 2.5\,\sigma(\cdot) \in (0.2, 2.7)$ |
| 51 | `lat_inh_gain_raw` | `(1,)` | `[1.5]` | $1.4\,\sigma(\cdot) \in (0, 1.4)$（侧抑制均值扣减系数） |
| 52 | `lat_std_gain_raw` | `(1,)` | `[1.2]` | $1.6\,\sigma(\cdot) \in (0, 1.6)$（侧抑制标准差扣减系数） |
| 53 | `act_val_damp_raw` | `(1,)` | `[-0.6]` | $1.5\,\sigma(\cdot) \in (0, 1.5)$（动作价值防饱和负阻尼） |
| 54 | `td_gamma_logit` | `(1,)` | `[-0.4]` | $\gamma_{\text{td}} = 0.80\,\sigma(\cdot) \in (0, 0.80)$（一步价值折扣） |

### 4.2 不可演化固定结构常数与手工基线标量（`genome.py` / `organism.py` / `evolve.py`）

- **结构与容量常数**：`num_neurons = 64`、`port_dim = 12`、`action_dim = 5`、`mod_dim = 2`、`weight_bound = 3.0`（实际核心平滑截断壁 `core = 2.5`，稳态 `core = 1.5`）；每次出生总计重抽 `7,100` 个突触槽位（$W_{\text{rec}}: 4,096$ + $W_{\text{in}}: 768$ + $W_{\text{err}}: 768$ + $W_{\text{pred}}: 768$ + $W_{\text{act}}: 320$ + $W_{\text{eff}}: 320$ + $W_{\text{pred\_act}}: 60$），`W_pred_act_init` 固定缩放为 $0.05 / \sqrt{A}$。
- **`HandcraftedLocalOrganism`（`0` 基因参数，固定常标量）**：`p_conn = 0.25`、前后半数神经元 E/I 为 `+1/-1`、`tau = 0.45`、`gain = 1.2`、`lat_inh_gain = 1.0`、`lat_std_gain = 0.9`、`action_temp = 0.14`、`td_gamma = 0.25`、`lr_fast = 0.03`、`lr_slow = 0.005`、`fast_frac = 0.60`、`elig_lambda = 0.65`、`fast_decay = 0.90`、`slow_decay = 0.995`、`act_lr_fast = 0.75`、`act_lr_slow = 0.12`、`pred_lr = 0.35`、`in_lr = 0.02`。
- **`HybridTrainConfig` 固定训练调度**：`meta_steps_p1 = 10`（`lr = 0.006`, `reps = 4`, `trunc_len = 46`, `gamma = 0.75`）、`meta_steps_p2 = 0`、`evo_gens_p1 = 34`（`sigma: 0.20 -> 0.07`）、`evo_gens_p2 = 16`（`sigma: 0.07 -> 0.025`, `evo_lr: 0.065 -> 0.039`）、`evo_pop_pairs = 24`（`49` 候选/代）、5 个检查点（`evo_p1_best`, `evo_p1_center`, `tbptt_end`, `evo_p2_best`, `evo_p2_center`）按 `dev_eval_birth_reps = 3` 择优。

---

## 5. 核心实测结果、消融控制与诚实边界

以下数值均直接核验自 [`genomic_agent_v1_20seed.json`](../../evidence/genomic-agent-v1/genomic_agent_v1_20seed.json)（`140` 次留出评估，0 非有限值）。

### 5.1 解剖分化结果（`cell_type_anatomy`）

`genomic_hetero_full`（`K=6, 674` 参）发育出全部 `6` 类非退化细胞（`active_type_count = 6`, `tau_span_active = 0.7374`）：`Type 0`（`34` 颗 `53.12%`, E `+0.9946`, $\tau=0.0559$, `pred_write=1.0214, mot=1.0842`）、`Type 1`（`9` 颗 `14.06%`, E `+0.9989`, $\tau=0.1247$, `sens=1.3270`）、`Type 2`（`5` 颗 `7.81%`, E `+0.9995`, $\tau=0.4453$, `err_gate=0.9990, act_lr_fast=1.74167`）、`Type 3`（`9` 颗 `14.06%`, E `+0.9875`, $\tau=0.5203$, `pred_lr=0.85200`）、`Type 4`（`3` 颗 `4.69%`, **I** `-0.7904`, $\tau=0.7933$, `mod_emit_q=[-0.8129,-0.0415]`）、`Type 5`（`4` 颗 `6.25%`, **I** `-0.9971`, $\tau=0.7829$, `mod_emit_q=[-0.1684,-0.9070]`）。

### 5.2 `n=20` 五主臂及双对照留出盲测汇总（`EVAL_WORLD_SEEDS = 5201..5220`）

- **`audit_flags`**：`ablation_beats_primary = ["genomic_homogeneous_k1"]` · `nominally_better_primary = ["genomic_homogeneous_k1", "genomic_no_world_pred"]` · **`beats_homogeneous_k1 = False`** · **`beats_no_world_pred = False`** · `beats_frozen_plasticity = True` · `beats_handcrafted_baseline = True` · `dual_perm_max_diff = 0.0` · `dual_perm_equivariance_pass = True` · `shuffled_feedback_degrades = True`。

| 实验臂（基因参 / 突触槽） | Dev 用时 / Dev 适应度 | `novel_steps_to_mastery` ↓ (`mean ± ci95`, std) | `post_switch_return` ↑ | `probe_efficiency` ↑ | `old_return_first3_acc` ↑ | `pred_mse_drop` ↑ | `era0_late_acc` ↑ | `post_probe_commit_acc` ↑ | `overall_return` ↑ | 相对 `full` 主指标差 (`p_exact` / `p_holm`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `genomic_hetero_full` (`674` / `7100`) | `184.661s` / `0.7696` (`evo_p2_center`) | `57.25 ± 7.9368` (`16.9585`) | `0.1081` | `0.2403` | `0.2833` | `0.3952` | `0.7207` | `0.6353` | `0.0978` | 基线 |
| **`genomic_homogeneous_k1`** (`69` / `7100`) | `184.448s` / **`1.7894`** (`evo_p2_best`) | **`44.80 ± 7.4568`** (`15.9328`) | **`0.2434`** | **`0.4545`** | **`0.5500`** | **`0.4097`** | **`0.9233`** | **`0.8218`** | **`0.2458`** | **`-12.45`** (`0.004202` / **`0.008404`**) |
| `genomic_no_world_pred` (`674` / `7100`) | `162.580s` / `1.0522` (`evo_p2_best`) | `51.075 ± 9.5303` (`20.3633`) | `0.1592` | `0.3498` | `0.3333` | `0.0000` | `0.8100` | `0.7267` | `0.1646` | `-6.175` (`0.228357` / `0.228357`) |
| `genomic_frozen_plasticity` (`674` / `7100`) | `0s` / — | `100.00 ± 0.0000` (`0.0`) | `-0.3882` | `0.0552` | `0.1833` | `0.0037` | `0.2564` | `0.2340` | `-0.4030` | `+42.75` (`4e-06` / `1.5e-05`) |
| `handcrafted_local_baseline` (`0` / `7100`) | `0s` / — | `96.925 ± 3.7212` (`7.9510`) | `-0.1214` | `0.1329` | `0.2000` | `0.1685` | `0.4382` | `0.4783` | `-0.1434` | `+39.675` (`4e-06` / `1.5e-05`) |
| `dual_perm` (双置换校验) | — | `57.25 ± 7.9368` (`max_diff = 0.0`) | `0.1081` | `0.2403` | `0.2833` | `0.3952` | `0.7207` | `0.6353` | `0.0978` | `0.0` (`1.000000`) |
| `shuffled_feedback` (阴性对照) | `0s` / — | `98.00 ± 4.1860` (`8.9443`) | `-0.4214` | `0.0339` | `0.2667` | `-0.6373` | `0.2694` | `0.2496` | `-0.4231` | `+40.75` (`8e-06`) |

### 5.3 诚实边界、反超归因与下一版演进动因

1. **已证实的能力**：仅靠压缩发育基因组 + 生内无反传局部自修改即以 `p_holm = 1.5e-05` 显著碾压冻结模型（`100.0` 步 / `-0.4030` 收益）与手工三因子基线（`96.925` 步 / `-0.1434` 收益），严格通过 `dual_perm = 0.0` 与 `shuffled_feedback` 崩盘校验。
2. **两大反超/失败根因暴露**：
   - **参数量不对等与维度搜索诅咒**：`K=6`（`674` 参）与 `K=1`（`69` 参）存在近 `10×` 搜寻维度差；在相同 50 代 NES + 10 步 Meta-TBPTT 下，`K=1` 收敛至 `dev_fitness = 1.7894`（`novel_steps = 31.3667`），而 `K=6` 停在 `0.7696`（`40.2667`），导致在开发集已经欠收敛的前提下对比“异构 vs 同质”失去公平性。
   - **原始感官预测残差注入反伤策略**：`genomic_no_world_pred` 在 `probe_efficiency`（`0.3498` vs `0.2403`, `p_exact = 3.6e-05`）、`era0_late_acc`（`0.8100` vs `0.7207`, `p_exact = 0.006071`）与 `overall_return`（`0.1646` vs `0.0978`, `p_exact = 0.006027`）显著高于带直接误差注入的 `full` 组——证明欠校准的前向感官误差向量注入循环 `i_err` 反而淹没了稀疏试探线索。
   这两大教训直接催生了严格对齐 **`280` 基因参数、统一 `6,332` 突触槽、拆分预测梯度反传与细胞敲除检验**的 [`genomic-agent-v2`](genomic-agent-v2.md)。

---

## 6. 完整可复现命令与验证门禁

1. **运行 `genomic-agent-v1` 全套 6 项 CPU 离线单测**（基因组压缩与出生独立性、成年零 `Tensor.backward()`、`S_P × S_A` 双置换等变 `< 1e-5`、非退化 6 类分化、统计审查及主动探查）：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_genomic_agent.py
```

2. **完整复现 `genomic-agent-v1` 开发训练（`5101..5105`）与 `n=20` 隔离盲测（`5201..5220`，`140` 次运行）**：

```powershell
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.evaluate --device cuda --seed 0 --output data/genomic-agent-v1/genomic_agent_v1_20seed.json
```

3. **文档与链接校验门禁**：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence/genomic-agent-v1/README.md
```
