# 极简非对称 3D 层流矢量场与 18D 解耦演化实验（laminar-fluid-18d-v1 / 2026-12-05）

## 1. 实验定位、研究问题与源码/证据映射

`laminar-fluid-18d-v1` 是 `2026-12-05` 针对前序无界对称流场 [highres-fluid-3d.md](highres-fluid-3d.md) 所暴露的“多旋钮强耦合搜索低效、难任务双种子分化及密度与无向邻域冗余”而实施**彻底减法重构与演化系统升级**后诞生的极简纯三维层流矢量场实验。

本研究旨在回答四个递进问题：
1. **减法物理内核的有效性**：彻底剥除质量守恒标量密度 $\rho_i$、对称无向流体图 `fl_nb` 与硬下限 `0.05` 截断后，仅靠“有向稀疏突触几何 + 3D 层流矢量场 $\vec{v}_i$ + 正/负/零无界双极神经驱动 + 流速模长门控靶向可塑性”，是否反超前序 20D 对称流场及允许 `S -> M` 直连的 `true-step-act-wb-v1`？
2. **18D 三连锁块正交解耦 + Speciated SHADE + 动态隔离 `dev` 的工程效应**：将试次级衰减时间常数按微步深 $D_b$ 精确折算正交解耦，并在动态抽样的隔离 `dev` 流上以物种分化 SHADE 演化、独立 `VAL_DEV_SEEDS` 选冠，能否根除 `mirror_b4` 种子分化与静态过拟合作弊？
3. **跨物理硬件边界与可复现验证**：借助 `TPN=4` sub-warp 寄存器常驻 NVRTC 内核（`0B spill`）与双卡 LPT 动态工作窃取调度，验证长寿多 Era（`era_len = 2400, T = 7200`）训练-盲测双轨吞吐与因果稳健性。
4. **内部流场与深度传导的真实极限**：通过 3 维度收敛诊断与 $x \in [0, 1]$ 分层解剖，定位现行单向纯流场组织在深层（$x > 0.6$）及输出端的物理瓶颈，为下一代 MAC Navier-Stokes 闭环/封闭盒研究指明方向。

| 资产类型 | 仓库路径 / 校验摘要 | 作用说明 |
|---|---|---|
| **TPN=4 层流 NVRTC 内核** | [laminar_fluid_kernel.py](../../../experiments/genomic_agent/laminar_fluid_kernel.py) | `1272` 行：含单一有向邻域构建、PyTorch 精确参照步进、`short4` 动态 SMEM + 4 线程 sub-warp 蝴蝶归约 NVRTC 模板与自适应 WDDM 分块（复用 [kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) 几何边界原语） |
| **18D 解耦遗传学与双卡 SHADE** | [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py) | `2103` 行：含 18D 3-block 双射编解码、`dynamic_dev_seeds`、表型空间 Speciated SHADE、`VAL_DEV_SEEDS` 选冠、双轨 EVAL、5 项因果控制及双卡 LPT 调度（接入 [scripts/README.md](../../../scripts/README.md) 调度框架） |
| **CPU 离线回归全套单测** | [test_highres_fluid_genetics.py](../../../experiments/genomic_agent/tests/test_highres_fluid_genetics.py) | `555` 行共 `9` 项 CPU 单元测试：校验 18D 双射精确性、表型饱和不变性、动态 `dev` 隔离、Rosenbrock SHADE、致死哨兵、符号驱动/零速冻结/双极 Hebb 语义、双置换等变与 LPT 聚合架构 |
| **冻结证据报告与汇总 JSON** | [laminar-fluid-18d-v1/README.md](../../evidence/laminar-fluid-18d-v1/README.md) · [highres_laminar3d_genetics_20seed.json](../../evidence/laminar-fluid-18d-v1/highres_laminar3d_genetics_20seed.json) | JSON `59,288` 字节，SHA-256 `be01c31928f3f8c0dd8702eef49ee5b566efadebbe3c324b7b94b02f60dc04b1`；双卡 LPT 实测壁钟 `1475.66 s`（调度净 `1473.246 s`, `balance_efficiency = 0.8799`） |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 相对 `highres-fluid-v1` 的完整减法重构清单

在架构进入数学推导之前，明确本实验对 [highres_fluid_kernel.py](../../../experiments/genomic_agent/highres_fluid_kernel.py) 执行的 9 项逐一减法裁剪：

1. **移除标量浓度场 $\rho_i$ 及其全套维护**：砍掉 `rho` 状态张量与全组织质量守恒 `softmax` 平流步骤；
2. **移除对流压差与排斥梯度 $c_p$**：彻底取消 $\log\rho_i - \log\rho_k$ 压力项；
3. **移除密度阻滞闸门 `c_dam` 与密度前向增益 `c_rho`**：释放仅由 3D 矢量场直接调制局部连接；
4. **移除对称无向流体邻域 `fl_nb`（`adj | adj.T`）与第二核尺度 `l_field`**：全组织仅保留一套单一有向稀疏突触邻域 `syn_nb`（$K_{\text{SYN}}=32$）与单核尺度 $l_{\text{syn}}$；
5. **移除时间慢均值 $\bar{h}_i$、速率 $\lambda_{\text{bar}}$ 与混合比 `cov_mix`**：以单核内双极净激活 $s_{\text{trace},i} = h_i^+ - \beta_{\text{neg},i} h_i^-$ 直接替代经验去均值偏置；
6. **移除奖励基线人工截断 `r_floor`**：采用无下界自然滑动平均 $\bar{r}$ 产生 $\delta = r_{\text{eff}} - \bar{r}$；
7. **移除内步 Rademacher 白噪微扰 $\sigma_\varepsilon$ 与 `np_mix`**（已由 [highres-fluid-3d.md](highres-fluid-3d.md) 证伪有害）；
8. **移除 `0.05` 硬下限截断**：定向门控从 $\max(0.05, 1 + c_\alpha(\hat{v}\cdot\hat{u}))$ 改为纯无界正数指数 $\exp(c_\alpha(\hat{v}_i\cdot\hat{u}_{j\to i}))$；
9. **将耦合非正交基因重塑为正交 18D 三连锁块**：使 $D_b$ 与塑形时间常数（$\lambda_c, \lambda_e, \lambda_\theta, \eta_\theta$）以及初始尺度与饱和天花板（$\sigma_{w0}, \text{headroom}, \text{lr}_{\text{abs}}$）彼此数学解耦。

### 2.2 四重隔离数据集（`DYN_DEV` / `VAL_DEV` / `EVAL`）与双轨盲测协议

针对 [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py) 面对的 `mirror_b4` 与 `mirror_s_long`（$P=16, A=4$，严格无提示 3 Era `r0 -> r1 -> r0`），确立四层全隔离随机世界体系与双轨主从评估口径：

- **动态在线进化开发集（`DYN_DEV`）**：每代 `gen`、每条独立演化流 `train_seed` 在线生成互不重复的 `n_dev = 4` 个 `split="dev"` 世界种子，精确映射为：
  `seed(train_seed, gen, w) = 20000 + train_seed * 1_000_000 + gen * 32 + w`（$w \in \{0..3\}$），强制在各代对父代与子代在同一套 `dynamic_dev` 流上配对比较，彻底堵死背诵静态 5 个 `DEV` 世界的作弊路径。
- **固定参考开发集与独立选冠集**：静态参考种子 `DEV_WORLD_SEEDS = (5101..5105)` 与动态进化的 `20000+` 完全互斥；`80` 代 Speciated SHADE 结束之后，仅在独立的 `20` 个 `split="dev"` 选冠集 **`VAL_DEV_SEEDS = 10000..10019`**（`2` 出生副本）上，对“去重后的物种领袖前 6 + 名人堂前 6”最多 `12` 个终态候选评选最终冠军。
- **延寿主口径与规范对齐双轨盲测（`EVAL = 5201..5220`, $n=20, \text{eval\_reps}=4, \text{chunk\_trials}=600$）**：
  - **主评测口径**：进化与主盲测采用延长寿命 `era_len = 2400`（`3 × 2400 = 7200` 试次）；
  - **规范对齐口径**：复用同一冠军基因组零重训补测经典 `era_len = 1200`（`3 × 1200 = 3600` 试次），实现与 [highres-fluid-3d.md](highres-fluid-3d.md) 等历史基准的严格同寿命公平对比。
- **五项独立因果控制（`3×2400` 主口径）**：`no_plasticity`、`shuffled_reward`、`omit_sensory`、`tax_neg005`（每步叠加常数代谢税 `-0.05` 验证平移不变性，并输出加回 `+0.05` 后的 `adj_overall_return`）及 `random_rewire`（外部 `P=16` 与 `A=4` 端口联合随机置换验证无坐标泛化）。

---

## 3. 完整数学公式体系（严格对照源码核验）

依据 [laminar_fluid_kernel.py](../../../experiments/genomic_agent/laminar_fluid_kernel.py)（`init_laminar_fluid_batch`、`rollout_laminar_pytorch` 与 `_LAMINAR_CUDA_TEMPLATE`）及 [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py) 逐行核对以下方程与 GPU 内核布局。

### 3.1 单一有向三维稀疏几何与 `TPN=4` Sub-Warp 内核架构

所有节点嵌入三维环柱流形 $[0, 1]_x \times T^2$（`N_mid = 192`, `P = 16` 在 $x=0$, `A = 4` 在 $x=1$；`N_tis = 196`, `N_src = 212`）。每个组织节点 $i$ 按环面距离取最近 $K_{\text{SYN}} = 32$ 个无自环且禁 `S -> M` 1 跳直连（`s_to_m_shortcuts = 0`）的源节点 $j_m = \text{syn\_nb}[i, m]$，共享 L2 归一化突触核：

$$
\hat{K}_{\text{syn}}[i, m] = \frac{\exp\!\left(-\dfrac{d_{i, j_m}^2}{2\,l_{\text{syn}}^2}\right)}{\sqrt{\sum_{m'=0}^{31}\exp\!\left(-\dfrac{d_{i, j_{m'}}^2}{l_{\text{syn}}^2}\right) + 10^{-8}}}, \qquad W_{i, m}^{(0)} = w_{\text{scale}}\tanh\!\big(z_w[i, m]\cdot z_{\text{init\_std}}\big)
$$

为实现零本地溢出高吞吐（`T=7200` 与大 `D_b` 下的长程展开），NVRTC 内核采用 **`TPN=4` sub-warp 协同并行映射**与紧凑定点数存储：
- 每个组织节点 $i = \lfloor \text{tid}/4 \rfloor$ 分配连续 `4` 条线程（`lane4 = tid & 3`），块线程数对齐 32 的倍数 `bthreads = ceil(N_tis * 4 / 32) * 32 = 800`，附带 `__launch_bounds__(800, 1)` 编译约束；
- 每条线程仅负责 `EDGES_PER_T = 8` 条有向突触边（$4 \times 8 = 32$），将边缘权重、核权及双迹常驻片内 `float` 寄存器 `w_r[8], ks_r[8], cx_r[8], cy_r[8]`；
- 全有向图单位矢量与源索引量化打包为 **`short4(f2s16(ux), f2s16(uy), f2s16(uz), j)`**（以 `32767.0` 定点量化，`INV_S16 = 1/32767.0`，带来与纯 FP32 PyTorch 基准约 $5\times 10^{-5}$ 量级的可控微差）置入动态共享内存 `dyn_u4`（`51,200 B`）；
- 节点状态 `(vx, vy, vz, h)` 存放在双缓冲共享内存 `float4 sh_node[2][MAX_SRC]` 乒乓交替读写；4 线程通过 `__shfl_xor_sync(0xffffffff, val, 1)` 与 `2` 完成无锁 warp 内蝴蝶归约；通过 `#if PLASTIC` 与 `#if COLLECT_DIAG` 编译期隔离快速训练核与诊断核，全 4 核变体实测稳定保持 `num_regs = 72, local_spill_bytes = 0 B`；批前按 `d_ticks` 降序分块（自适应 WDDM chunk 上限 `min(chunk_trials, 4500000 // (B * d_mean), 60000 // d_max)`）。

### 3.2 Eq 1：指数矢量定向突触整合与双极胞体稳态

设上一微拍本地组织速度归一化方向为 $\hat{\mathbf{v}}_i = \vec{v}_i / \sqrt{\|\vec{v}_i\|_2^2 + 1}$。本核以平滑正指数定向门控 $\alpha_{j\to i} = \exp(c_\alpha(\hat{\mathbf{v}}_i \cdot \hat{\mathbf{u}}_{j\to i}))$（`c_alpha ∈ R` 可演化取正、负或零）替代旧版 `max(0.05, ...)` 截断；膜电位积分后经过可塑性自主动态阈值 $\theta_i$ 与双极分裂半波输出 $(h_i^+, h_i^-)$，**轴突前传严格非负单极 $h_i^+$，胞体抑制端 $h_i^-$ 则通过无界归因系数 $\beta_{\text{neg}} \in \mathbb{R}$ 参与双极负逻辑归因 $s_{\text{trace},i}$**，阈值自然衰减 $\lambda_\theta$ 与适应速率 $\eta_\theta$ 解耦：

$$
\hat{\mathbf{v}}_i = \frac{\vec{v}_i}{\sqrt{\|\vec{v}_i\|_2^2 + 1}}, \qquad \alpha_{j\to i} = \exp\!\big(c_\alpha (\hat{\mathbf{v}}_i \cdot \hat{\mathbf{u}}_{j\to i})\big), \qquad \text{syn}_i = \sum_{m=0}^{31}\hat{K}_{\text{syn}}[i, m]\,\alpha_{j_m\to i}\,W_{i, m}\,\text{src}_{j_m}
$$

$$
u_i \leftarrow (1 - \lambda_u)u_i + \lambda_u\,\text{syn}_i, \qquad u_{\text{eff},i} = u_i + \theta_i, \qquad \tilde{u}_i = \tanh(u_{\text{eff},i})
$$

$$
h_i^+ = \max(0, \tilde{u}_i), \qquad h_i^- = \max(0, -\tilde{u}_i), \qquad s_{\text{trace},i} = h_i^+ - \beta_{\text{neg}}\,h_i^-, \qquad \theta_i \leftarrow (1 - \lambda_\theta)\theta_i + \eta_\theta(h_{\text{target}} - h_i^+)
$$

其中本拍轴突对外释放 `src_next[P + i] = h_i^+`，运动动作提交读取 $\hat{a}_k = \arg\max_{m \in \{0..3\}} u_{\text{eff},\, N_{\text{mid}}+m}$。

### 3.3 Eq 2：有向层流黏性混合与正/抑无界非守恒矢量推进

与 `highres-fluid-v1` 的无向守恒平流完全不同，此处速度矢量 $\vec{v}_i$ 仅与自身非感官（`j_m >= P`）入边组织邻居进行有向黏性插值混合（设入边非感官核权总和 $S_{i}^{\text{tis}} = \sum_{j_m \ge P}\hat{K}_{\text{syn}}[i, m]$，当 $S_i^{\text{tis}} > 10^{-12}$ 时 $\text{self\_v}_i = 1 - \mu_{\text{visc}},\, \text{nb\_v}_i = \mu_{\text{visc}} / S_i^{\text{tis}}$；否则仅保留自态 `self_v_i = 1, nb_v_i = 0`）：

$$
\vec{v}_{\text{lam},i} = \text{self\_v}_i\,\vec{v}_i + \text{nb\_v}_i \sum_{j_m \ge P}\hat{K}_{\text{syn}}[i, m]\,\vec{v}_{j_m}
$$

局部神经正激活 $h_i^+$ 与抑激活 $h_i^-$ 由两个无界实轴基因 $(c_{f,\text{pos}}, c_{f,\text{neg}})$ 决定：正数部分分解为沿前向突触方向矢量加权总流 $\vec{d}_{\text{vec},i} = \sum_{m=0}^{31}\hat{K}_{\text{syn}}[i, m]\,|\text{src}_{j_m}|\,\hat{\mathbf{u}}_{j_m\to i}$ 的顺流推进 `push_i`，负数部分则转化为对旧流场强度的指数阻尼衰减 `exp(-damp_i)`，`0` 则对应无神经驱动纯被动层流：

$$
\text{push}_i = \max(0, c_{f,\text{pos}})\,h_i^+ + \max(0, c_{f,\text{neg}})\,h_i^-, \qquad \text{damp}_i = \max(0, -c_{f,\text{pos}})\,h_i^+ + \max(0, -c_{f,\text{neg}})\,h_i^-
$$

$$
\vec{v}_i^{\text{new}} = (1 - \nu)\,e^{-\text{damp}_i}\,\vec{v}_{\text{lam},i} + \text{push}_i \sum_{m=0}^{31}\hat{K}_{\text{syn}}[i, m]\,|\text{src}_{j_m}|\,\hat{\mathbf{u}}_{j_m\to i}
$$

（注：源码 `rollout_laminar_pytorch` 与 CUDA 核均直接以入边绝对活动 $|\text{src}_{j_m}|$ 乘方向矢量驱动 $\vec{d}_{\text{vec},i}$，不再耦合边权重 $|W_{im}|$。）

### 3.4 Eq 3：双时间常数因果迹与流速模长门控靶向可塑性

因果资格迹在每个微拍由快迹滤波常数 $\lambda_c$ 与慢迹滤波常数 $\lambda_e$ 解耦累积；到达试次末尾提交拍 $\tau = D_b - 1$ 且环境回报就绪时，无下界奖赏基准 $\delta = r_{\text{eff}} - \bar{r}$ 驱动更新，**并由神经元本地新层流速度模长 $\|\vec{v}_i^{\text{new}}\|_2$ 直接充当物理门控开关决定该节点可塑性步长（速度归零则突触完全冻结）**：

$$
q_{im} = \alpha_{j_m\to i}\,\text{src}_{j_m}, \qquad c_{im} \leftarrow (1 - \lambda_c)c_{im} + \lambda_c\big(s_{\text{trace},i}\,q_{im}\big), \qquad e_{im} \leftarrow (1 - \lambda_e)e_{im} + \lambda_e\,c_{im}
$$

$$
\delta = r_{\text{eff}} - \bar{r}, \qquad \bar{r} \leftarrow (1 - \lambda_r)\bar{r} + \lambda_r\,r_{\text{eff}}, \qquad \gamma_{im} = \eta_w\,\|\vec{v}_i^{\text{new}}\|_2\,|\delta\,e_{im}|
$$

$$
W_{im} \leftarrow W_{im}\,e^{-\gamma_{im}} + w_{\text{scale}}\operatorname{sign}(\delta\,e_{im})\big(1 - e^{-\gamma_{im}}\big) \qquad (\delta \neq 0 \text{ 且 } \tau = D_b - 1)
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 固定不可遗传结构常数与 Speciated SHADE 进化协议参数

| 常数 / 协议字段 | 源码取值 | 物理与进化含义 |
|---|---|---|
| `N_MID` / `PORT_DIM` / `ACTION_DIM` | `192` / `16` / `4` | 空间内部节点、感官端、运动端数（`N_tis = 196`, `N_src = 212`, `s_to_m_shortcuts = 0`） |
| `K_SYN` / `TPN` / `EDGES_PER_T` | `32` / `4` / `8` | 固定有向突触入边数与 4 线程 sub-warp 协同粒度（`block_threads = 800`, `dyn_shared = 51200 B`） |
| `era_len` / `total_trials` | `2400` / `7200`（主口径） | 单 Era `2400` 试 × `3` Era（另有 `3×1200` 规范对齐评估轨道） |
| `max_d_ticks_guard` | `96` | 硬件显存安全守护上限：训练或采样中任何 `d_ticks > 96` 个体跳过 CUDA 并直接判为 `-1e6` 致死哨兵 |
| Speciated SHADE 种群参数 | `n_pop=48, evo_gens=80, n_dev=4` | 初群扰动标准差 `0.45`；记忆表规模 `H = 6` 初值 `(M_F=0.50, M_CR=0.70)`；历史档案上限 `2 * n_pop = 96` |
| 表型空间动态物种分割 | `compat_thresh = 1.20` (自适应 `[0.15, 6.0]`) | 表型特征映射：`(0,1)` 比例量恒等；`exp` 正量用 $\tanh(0.5\ln x)$；实轴量用 $\tanh(0.5 x)$；欧氏距离目标维持 `3..8` 个物种（超出按 `×0.90` / `×1.12` 调整阈值） |
| 进化算子与精英机制 | `40%` 3-block 连锁交叉；`p ∈ [0.15, 0.35]` | 类内优先 `current-to-pbest/1`；同代同批动态 `dev` 1-on-1 配对；加权 Lehmer 均值更新 `(M_F, M_CR)`；`ema_scores` 平滑率 `0.5/0.5`（胜出）或 `0.7/0.3`（保留）；每 `8` 代在 top-4 精英附近加 `0.15` 噪回收 `-1e6` 致死槽；HOF 保留前 12（去重容差 `>1e-4`） |
| 选冠与评估超参 | `VAL_DEV_SEEDS = 10000..10019` (`2` reps) | 由去重后前 6 物种领袖 + 前 6 名人堂竞争冠军；留出盲测 `EVAL = 5201..5220`, `eval_reps = 4, chunk_trials = 600` |

### 4.2 完整 18D 三连锁块正交解耦基因组编码解码全表（`decode_decoupled_3d_genome`）

全部 `18` 个基因严格划分进 3 个物理功能正交的遗传连锁块（支撑 40% 概率整块交叉，保证快电传播、慢可塑性与三维层流分别作为功能模组遗传）。设 $\sigma(x) = 1/(1+e^{-x})$，并定义试次级概率衰减 $\lambda_{\text{trial}} \in (0, 1)$ 向单微拍步衰减率 $\lambda$ 的 $D_b$ 正交折算算子：

$$
\mathcal{T}_{D_b}(\lambda_{\text{trial}}) = 1 - \Big(1 - \operatorname{clip}\big(\lambda_{\text{trial}},\; 10^{-6},\; 1 - 10^{-6}\big)\Big)^{1 / D_b}
$$

| 连锁块 | 维度索引 | 基因变量名（解码产物） | 精确解码与正交耦合公式 | 自然值域 | 初始中心解码值 |
|---|---|---|---|---|---|
| **Block 0**<br>（快电传播与胞体稳态） | `0` | `d_ticks` | $D_{\text{raw}} = \max(1,\; \operatorname{round}(\exp(g[0]))),\;\; D_b = \min(10^6,\; D_{\text{raw}})$ | $\mathbb{Z}_{\ge 1}$（护栏 $\le 96$） | `20` |
| **Block 0** | `1` | `sigma_w0` | $\sigma_{w0} = \exp(g[1])$（控制初始权重真实幅度，与上限解耦） | $(0, +\infty)$ | `1.30` |
| **Block 0** | `2` | `lam_u` | $\lambda_u = \sigma(g[2])$ | $(0, 1)$ | `0.60` |
| **Block 0** | `3` | `h_target` | $h_{\text{target}} = \exp(g[3])$ | $(0, +\infty)$ | `0.05` |
| **Block 0** | `4` | `eta_th_trial` -> `eta_th` | $\eta_{\theta,\text{trial}} = \exp(g[4]),\;\; \eta_\theta = \eta_{\theta,\text{trial}} / D_b$ | $(0, +\infty)$ | `0.035` (`trial`) |
| **Block 0** | `5` | `lam_th_trial` -> `lam_th` | $\lambda_{\theta,\text{trial}} = \sigma(g[5]),\;\; \lambda_\theta = \mathcal{T}_{D_b}(\lambda_{\theta,\text{trial}})$ | $(0, 1)$ | `0.01` (`trial`) |
| **Block 0** | `6` | `l_syn` | $l_{\text{syn}} = \max(10^{-6},\; \exp(g[6]))$ | $[10^{-6}, +\infty)$ | `0.60` |
| **Block 1**<br>（试次塑性、归因与奖赏） | `7` | `headroom` -> `w_scale`, `z_init_std` | $\text{hr} = \max(10^{-12}, \exp(g[7])),\;\; w_{\text{scale}} = \sigma_{w0}(1 + \text{hr}),\;\; z_{\text{init\_std}} = \frac{1}{2}\ln\!\left(1 + \frac{2}{\text{hr}}\right)$（保证 $w_{\text{scale}}\tanh(z_{\text{init\_std}}) \equiv \sigma_{w0}$） | $\text{hr} \in (0, +\infty)$ | `3.00` (`headroom`) |
| **Block 1** | `8` | `lr_abs` -> `eta_w` | $\text{lr}_{\text{abs}} = \exp(g[8]),\;\; \eta_w = \text{lr}_{\text{abs}} / \max(10^{-20},\; w_{\text{scale}})$ | $(0, +\infty)$ | `0.50` (`lr_abs`) |
| **Block 1** | `9` | `lam_c_trial` -> `lam_c` | $\lambda_{c,\text{trial}} = \sigma(g[9]),\;\; \lambda_c = \mathcal{T}_{D_b}(\lambda_{c,\text{trial}})$ | $(0, 1)$ | `0.75` (`trial`) |
| **Block 1** | `10` | `lam_e_trial` -> `lam_e` | $\lambda_{e,\text{trial}} = \sigma(g[10]),\;\; \lambda_e = \mathcal{T}_{D_b}(\lambda_{e,\text{trial}})$ | $(0, 1)$ | `0.55` (`trial`) |
| **Block 1** | `11` | `beta_neg` | $\beta_{\text{neg}} = g[11]$（实轴恒等：负电激活逻辑归因系数） | $\mathbb{R}$ | `1.00` |
| **Block 1** | `12` | `lam_r` | $\lambda_r = \sigma(g[12])$ | $(0, 1)$ | `0.06` |
| **Block 2**<br>（3D 层流矢量场与定向） | `13` | `nu` | $\nu = \sigma(g[13])$（跨微拍速度自然衰减率） | $(0, 1)$ | `0.35` |
| **Block 2** | `14` | `mu_visc` | $\mu_{\text{visc}} = \sigma(g[14])$（有向邻域层流黏性混杂率） | $(0, 1)$ | `0.50` |
| **Block 2** | `15` | `c_f_pos_ss` -> `c_f_pos` | $c_{f,\text{pos,ss}} = g[15] \in \mathbb{R},\;\; c_{f,\text{pos}} = \nu\,c_{f,\text{pos,ss}}$（正激活顺流推力/指数阻尼/静止） | $\mathbb{R}$ | `1.50` (`ss`) |
| **Block 2** | `16` | `c_f_neg_ss` -> `c_f_neg` | $c_{f,\text{neg,ss}} = g[16] \in \mathbb{R},\;\; c_{f,\text{neg}} = \nu\,c_{f,\text{neg,ss}}$（抑激活顺流推力/指数阻尼/静止） | $\mathbb{R}$ | `0.00` (`ss`) |
| **Block 2** | `17` | `c_alpha` | $c_\alpha = g[17]$（实轴恒等：指数矢量定向门控强度） | $\mathbb{R}$ | `0.55` |

该 18D 编解码在 `test_18d_laminar_decoupled_bijection_and_extreme_finiteness` 中通过双向严格双射测试（正式预检实测最大反演误差 `bijection_max_err = 8.404e-06`），且在基因组坐标极端推至 $\pm 20$ 时仍可维持有限计算数值。

---

## 5. 核心实测结果、消融控制与诚实边界

主实测数据直接提取并核对自 [highres_laminar3d_genetics_20seed.json](../../evidence/laminar-fluid-18d-v1/highres_laminar3d_genetics_20seed.json)，后验诊断与深层补测严格引自 [laminar-fluid-18d-v1/README.md](../../evidence/laminar-fluid-18d-v1/README.md)。

### 5.1 硬件预检与双卡 LPT 动态工作窃取统计

- **预检全绿（`preflight`）**：`zero_banned_hits = True`；`bijection_max_err = 8.404e-06`；4 个 NVRTC 内核变体 `3D_Laminar_{Pl,NP}_{Fast,Diag}` 在 `sm_89 RTX 4060 Ti` 与 `sm_120 RTX 5070 Ti` 上全部达成 **`num_regs = 72, local_spill_bytes = 0 B`**（`shared_bytes = 17936..23088 B`, `dyn_shared_bytes = 51200 B`, `block_threads = 800`）；异质 `d_ticks` + 混合 `+/-/0` 符号输入等价检验 `hit_diff = 0`, `w_diff = 5.102e-05`, `vel_diff = 6.941e-05`, `diag_acc_diff = 6.104e-05`, `diag_max_w_diff = 4.8e-07`；双边联合置换 **`dual_perm_max_diff` 精确为 `w_diff = 0.0, vel_diff = 0.0`**；`omit_sensory_acc = 0.2487`；SHADE `T=7200` 本机冒烟 `4.72 s/gen`（单次完整冒烟总耗时 `12.98 s`）。
- **双卡 LPT 并行实测（`scheduler_stats`）**：共 `4` 个演化评估任务（2 世界 × 2 种子，`mirror_s_long` 权重估算 `1.05` vs `mirror_b4` `1.0`），实际总壁钟 **`1475.66 s`（`24.6 min`）**，调度层净耗时 `1473.246 s`，**`balance_efficiency = 0.8799`**（主机 2 任务耗时 `1473.239 s` 利用率 `1.0`，副机 2 任务耗时 `1119.361 s` 利用率 `0.7598`，尾等 `353.877 s`；按世界分别完成 `mirror_b4: 709.46 s` 与 `mirror_s_long: 762.13 s`，每世界均由双卡协同完成两个独立种子：`mirror_b4 s0=530.85s, s1=692.98s`; `mirror_s_long s0=744.33s, s1=517.15s`）。

### 5.2 双世界双轨（`3×2400` 主口径 + `3×1200` 规范对齐）盲测与五项因果控制

#### (A) `EVAL = 5201..5220` 双轨盲测结果（`n = 20, eval_reps = 4`）

| 世界 / 评测寿命 | `overall_return` [95% Boot CI] | `commit_acc` [95% Boot CI] | `era0_late_acc` | `era1_late_acc` | `post_switch_acc` | `rev4 / rev8` | 分种子准确率 `[s0, s1]`（回报 `[s0, s1]`） |
|---|---|---|---|---|---|---|---|
| **`mirror_b4` (`3×2400` 主口径)** | **`-0.37578`** `[-0.38340, -0.36818]` | **`0.31211`** `[0.30830, 0.31591]` | `0.34913` | `0.34288` | `0.31731` | `0.27031 / 0.26328` | `0.31563 / 0.30859` (`-0.36875 / -0.38282`) |
| `mirror_b4` (`3×1200` 规范对齐) | `-0.42830` `[-0.43445, -0.42206]` | `0.28585` `[0.28277, 0.28897]` | `0.30469` | `0.30850` | `0.28890` | `0.23438 / 0.25547` | （由上述同一冠军跑 3600 试） |
| `mirror_b4` 前序 `3D_Fluid_Matched` (`3×1200`) | `-0.47668` `[-0.48050, -0.47267]` | `0.26166` | `0.27119` | `0.26362` | `0.26127` | `0.23906 / 0.24219` | `[-0.49809, -0.45528]`（种子分化） |
| **`mirror_s_long` (`3×2400` 主口径)** | **`-0.15244`** `[-0.16708, -0.13807]` | **`0.42378`** `[0.41646, 0.43096]` | `0.45419` | `0.46513` | `0.44322` | `0.16562 / 0.17344` | `0.42398 / 0.42358` (`-0.15205 / -0.15283`) |
| `mirror_s_long` (`3×1200` 规范对齐) | `-0.24640` `[-0.25838, -0.23393]` | `0.37680` `[0.37081, 0.38304]` | `0.38681` | `0.42512` | `0.39660` | `0.21719 / 0.23672` | （由上述同一冠军跑 3600 试） |
| `mirror_s_long` 前序 `3D_Fluid_Matched` (`3×1200`) | `-0.34534` `[-0.35277, -0.33844]` | `0.32733` | `0.32413` | `0.34287` | `0.33290` | `0.25156 / 0.23828` | `[-0.36839, -0.32228]` |

关键突破汇总：
- 在同寿命 `3×1200` 规范口径下，18D 极简层流场全面大幅反超前序 20D `3D_Fluid_Matched`（`mirror_b4`: `-0.42830 vs -0.47668` 净涨 `+0.04838`；`mirror_s_long`: `-0.24640 vs -0.34534` 净涨 `+0.09894`）；在 `3×2400` 主口径下，两世界均已超过允许全连直达的 `true-step-act-wb-v1` 基线（`0.30004 / 0.40834`）；
- **双种子彻底零分化**：两独立种子在 `mirror_b4`（`-0.36875 / -0.38282`）与 `mirror_s_long`（`-0.15205 / -0.15283`）双双破局且 `s0/s1` 方差缩小至 `0.00995` 与 `0.00055`（同时全程 `sat90% = 0.00%`）。

#### (B) 五项独立因果控制结果（`3×2400`, `n = 20`）

| 控制组 | `mirror_b4` (`overall_return / commit_acc / diff_acc / p_exact`) | `mirror_s_long` (`overall_return / commit_acc / diff_acc / p_exact`) |
|---|---|---|
| **完整基线（`intact`）** | `-0.37578 / 0.31211` | `-0.15244 / 0.42378` |
| **`no_plasticity`** | `-0.49926 / 0.25037` (`+0.06174, dz=6.9286, p=2e-6`) | `-0.51332 / 0.24334` (`+0.18044, dz=7.5362, p=2e-6`) |
| **`shuffled_reward`** | `-0.50009 / 0.24995` (`+0.06215, dz=7.3034, p=2e-6`) | `-0.50183 / 0.24909` (`+0.17469, dz=8.4562, p=2e-6`) |
| **`omit_sensory`** | `-0.50059 / 0.24970` (`+0.06240, dz=7.4258, p=2e-6`) | `-0.50173 / 0.24914` (`+0.17464, dz=10.0181, p=2e-6`) |
| **`tax_neg005`** (`adj_ret`) | `-0.42555` (`adj -0.37555`) `/ 0.31223` (`+0.00012, p=0.946335`) | `-0.20088` (`adj -0.15088`) `/ 0.42456` (`+0.00078, p=0.839685`) |
| **`random_rewire`**（端口置换） | `-0.38744 / 0.30628` (`-0.00583, dz=-0.5238, p=0.028975`) | `-0.15533 / 0.42234` (`-0.00144, dz=-0.0818, p=0.716440`) |

### 5.3 4 个冠军解码物理基因、`3×3600` 探针与深度断流坍缩诊断

#### (A) 4 个演化冠军解码核心物理参数与诊断全表（`baseline_diagnostics` + `decoded_genomes`）

| 参数 / 诊断指标 | `mirror_b4 s0` | `mirror_b4 s1` | `mirror_s_long s0` | `mirror_s_long s1` |
|---|---:|---:|---:|---:|
| `d_ticks` | `94` | `42` | `55` | `79` |
| `sigma_w0` / `headroom` -> `w_scale` | `0.53027 / 435.97` -> `231.71` | `0.75495 / 335.86` -> `254.31` | `0.71226 / 138.32` -> `99.23` | `0.33093 / 777.29` -> `257.56` |
| `lr_abs` -> `eta_w` | `1.75845` -> `0.00759` | `0.43224` -> `0.00170` | `0.74097` -> `0.00747` | `2.76756` -> `0.01075` |
| `lam_u` / `l_syn` | `0.44587 / 4336.14` | `0.50641 / 0.54756` | `0.62587 / 2.35810` | `0.35214 / 0.43464` |
| `h_target` / `eta_th_trial` / `lam_th_trial` | `0.00024 / 0.02872 / 0.02528` | `0.01613 / 0.01575 / 0.00091` | `0.01625 / 0.03028 / 0.00119` | `0.00018 / 0.00660 / 0.00522` |
| `lam_c_trial` / `lam_e_trial` / `beta_neg` / `lam_r` | `0.99993 / 0.99823 / +0.45016 / 0.09607` | `0.92840 / 0.99281 / +1.09053 / 0.02098` | `0.97521 / 0.89026 / +2.36144 / 0.10068` | `0.90314 / 0.86719 / +0.42888 / 0.02206` |
| `nu` / `mu_visc` / `c_f_pos_ss` / `c_f_neg_ss` | `0.91365 / 0.02589 / +1.16374 / +0.60888` | `0.82985 / 0.08259 / +6.22449 / +1.17500` | `0.35975 / 0.45097 / +1.64688 / +0.07439` | `0.67461 / 0.28773 / +3.32578 / +0.58284` |
| `c_alpha` | `+0.43683` | `-0.17001` | `+1.58204` | `-0.17886` |
| 运行期均值诊断（世界平均） | `b4`: `d_ticks=68.0, dead_motor=3.926%, W_rms=5.414, vx_mean=0.1169, v_norm=0.1672` | （左同） | `s_long`: `d_ticks=67.0, dead_motor=1.757%, W_rms=7.821, vx_mean=0.0900, v_norm=0.1241` | （左同） |

关键演化共性：4 个冠军全部自发扩张时间步深 `d_ticks ∈ [42, 94]`、选出正双极系数 `beta_neg ∈ [0.43, 2.36]`、极大上界裕度 `headroom` 彻底杜绝权饱和（`sat90% = 0.00%`），并且 **4/4 全部采用正值 `(c_f_pos_ss, c_f_neg_ss) > 0`（纯推进而未取负阻尼）**、`mu_visc ∈ [0.026, 0.451]` 远低于旧版隐式混合以保住局部通道分化。

#### (B) 三维度收敛诊断、物理双通路拆解与 `O(h⁴)` 深度断流坍缩

严格依据 [laminar-fluid-18d-v1/README.md](../../evidence/laminar-fluid-18d-v1/README.md#42-三维度收敛实测诊断) 记录三维度探针与深度剖面实测：
1. **基因与寿命收敛**：SHADE 在 `80` 代末物种数维持 `[1, 10]`、`archive = 96` 满载且同世界存在双峰等效脊；在后置补测 `3×3600 = 10,800` 试次延长寿命探针中（`mirror_s_long s0` 在主测 E2 第 2100 试次窗口冲上 `0.5187`，在 E0/E1/E2 末期于 `1200 -> 2400 -> 3600` 分别收至 `0.4030 -> 0.4195 -> 0.4420`、`0.4768 -> 0.5032 -> 0.5402`、`0.4297 -> 0.5280 -> 0.4900`），确认 `era_len = 2400` 已跨过主学习拐点（除 `b4 s1` 因极低 `lam_th_trial = 0.00091` 呈慢漂微涨外均近饱和）；但 `rev4 = 0.1656` 与 `E0->E2` 权重余弦仅 `0.1162..0.3603` 表明旧知识记忆仍受跨阶段覆写制约。
2. **流场因果双通路（`c_alpha=0` 敲除与节点可塑性相关）**：200 试窗口平均骨架 $\mathbb{E}[\vec{v}(x)]$ 跨 Era 高度稳健（`E0->E1 cos = 0.6716..0.7657`, `E1->E2 cos = 0.7274..0.8437`, `E0->E2 cos = 0.7093..0.8056`），E2 末总流场能量含静态骨架 `39.7%–79.2%` 与动态刺激调制 `20.8%–60.3%`（`s_long s0` 动态改变中 `16.1%` 可由当前刺激类别解释）；但 **`c_alpha=0` 敲除探针**揭示仅 `mirror_s_long s0` 实际依赖矢量定向门控（敲除后盲测由 `0.4230` 暴跌至 `0.3898`，**`-3.32%`**；其余三冠则微升 `+0.45%..+0.94%`），而**流速模长门控可塑性通路**在全 4 冠普遍成立：196 组织节点上 $\|\vec{v}_i\|$ 与 Era 1 实际权增量 $\|\Delta W_i\|$ 相关高达 **`r = +0.8352..+0.8826`**。
3. **最核心结构瓶颈——沿深度 `x ∈ [0, 1]` 严重“深度断流坍缩”与 `O(h⁴)` 马太效应**：

对 E1 末（`k = 4700..4800`）分层测量的 `(||v|| / h_pos / dW_E1_rms)` 剖面如下：

| 深度区间 $x$ | `mirror_b4 s0` | `mirror_b4 s1` | `mirror_s_long s0` | `mirror_s_long s1` |
|---|---|---|---|---|
| **`mid [0.0, 0.2)`** | `0.4076 / 0.3037 / 12.103` | `1.0470 / 0.1948 / 9.357` | `0.1446 / 0.2043 / 7.434` | `0.6759 / 0.2926 / 24.774` |
| **`mid [0.2, 0.4)`** | `0.2308 / 0.1039 / 3.818` | `0.5216 / 0.0674 / 3.350` | `0.0901 / 0.0931 / 3.939` | `0.4297 / 0.1086 / 8.794` |
| `mid [0.4, 0.6)` | `0.0133 / 0.0174 / 0.066` | `0.0320 / 0.0187 / 0.086` | `0.0210 / 0.0250 / 0.464` | `0.0348 / 0.0119 / 0.259` |
| `mid [0.6, 0.8)` | `0.0007 / 0.0030 / 0.0006` | `0.0027 / 0.0155 / 0.0005` | `0.0043 / 0.0161 / 0.0093` | `0.0018 / 0.0014 / 0.0010` |
| `mid [0.8, 1.0)` | **`0.0000 / 0.0007 / 0.0000`** | **`0.0028 / 0.0153 / 0.0000`** | **`0.0017 / 0.0158 / 0.0002`** | **`0.0002 / 0.0003 / 0.0000`** |
| **`motor (x = 1.0)`** | **`0.0000 / 0.0004 / 0.0000`** | **`0.0044 / 0.0154 / 0.0000`** | **`0.0017 / 0.0158 / 0.0001`** | **`0.0001 / 0.0003 / 0.0000`** |

**根因机制解释**：半波整流 $h_i^+ = \max(0, \tanh(u_{\text{eff},i}))$ 配合初始小权 $\sigma_{w0} \in [0.33, 0.75]$ 与 L2 归一化核 $\hat{K}_{\text{syn}}$，导致神经活动每向深处传播一跳即指数衰减；当进一步将非线性流体驱动 $\vec{v}_i \propto \text{push}\cdot\vec{d}_{\text{vec}} \sim O(h^2)$ 与双阶 Hebb 资格迹 $e_{ij} \sim O(h^2)$ 相乘用于可塑性步长 $\gamma_{ij} \propto \|\vec{v}_i\|\cdot|e_{ij}|$ 时，形成强烈的 **`O(h⁴)` 四次方马太坍缩**——前 `40%` 浅层节点聚集了全脑最热 `10%` 节点所独占的 `45%–53%` 总流速与 `8–21` 级别权矩阵范数，而 $x > 0.6$ 深层中间区与全部 `motor` 动作输出层几乎退化冻结为接近初权的零更新状态（`dW ≈ 0.0000`）。该定位直接促成后续转向有长程不可压缩动量耦合的交错网格 `MAC Navier-Stokes` 与边界源汇路线。

---

## 6. 完整可复现命令与验证门禁

1. **硬件预检与 4 核 `0B spill` / 18D 双射 / 等价门禁**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
   ```

2. **从零完整复现双世界 80 代 Speciated SHADE + `VAL_DEV` 选冠 + 双轨盲测 + 5 项因果控制**：
   - 单卡本机全量运行：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers local --no-resume
     ```
   - 双卡 LPT 动态工作窃取协同运行（配置见 [scripts/README.md](../../../scripts/README.md)）：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume
     ```
   精确对应参数：`--worlds mirror_b4,mirror_s_long --seeds 0 1 --evo-gens 80 --era-len 2400 --n-pop 48 --n-dev 4 --n-mid 192 --chunk-trials 600 --max-d-ticks 96 --eval-reps 4`。

3. **纯 CPU 离线单元与不变量回归单测（共 `9` 项全过）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_highres_fluid_genetics.py
   ```
   预期归档产物：[highres_laminar3d_genetics_20seed.json](../../evidence/laminar-fluid-18d-v1/highres_laminar3d_genetics_20seed.json)（`59,288` 字节，SHA-256 `be01c31928f3f8c0dd8702eef49ee5b566efadebbe3c324b7b94b02f60dc04b1`）。
