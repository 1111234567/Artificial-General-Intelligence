# 无界高分辨率稀疏空间流场与动态步深演化实验（highres-fluid-v1 / 2026-12-05）

## 1. 实验定位、研究问题与源码/证据映射

`highres-fluid-v1` 是承接 Stage-1 固定步深原型 [kernel-fluid-prototype.md](kernel-fluid-prototype.md) 并全面升级至**高分辨率无直连双稀疏图（$N_{\text{mid}}=192,\; K_{\text{SYN}}=32,\; K_{\text{FL}} \le 32,\; \text{s\_to\_m\_shortcuts}=0$）**、**纯自然数学域无界基因编码（零人工上下界）**以及**个体动态演化展开微步深 $D_b \in \mathbb{Z}_{\ge 1}$** 的 5 臂双世界 20-seed 正式实验，归档于 `2026-12-05`。其后续极简减法与深层破局演化见 [laminar-fluid-18d.md](laminar-fluid-18d.md)。

> **实验臂命名严谨说明**：研究规划简记常以 `MultiNuclei_3D_Fluid` 指代空间多核团对照臂，但经核对真实源码 [highres_fluid_probe.py](../../../experiments/genomic_agent/highres_fluid_probe.py) 与冻结 JSON [highres_fluid_20seed.json](../../evidence/highres-fluid-v1/highres_fluid_20seed.json)，该 56 维多核团实验臂在代码与证据中的精确标识符为 **`2D_Fluid_MultiNuclei`**（`space_dim=2, multi_nuclei=True, dim=56`）；全部 5 支实测对照臂分别为 `2D_Fluid_HighRes`（20D）、`2D_NoFluid_HighRes`（13D）、`3D_Fluid_Matched`（20D）、`2D_Fluid_MultiNuclei`（56D）与 `2D_Fluid_EvolvedNoise`（22D）。

本研究重点回答四个问题：
1. **释放步深 $D_b$ 与参数上下界的自主演化效应**：取消固定 $D=8$ 与有界参数裁剪后，纯稀疏无直连组织能否自主演化出与多跳距离匹配的微步深 $D_b \ge 1$ 与有效时间尺度？
2. **三维流形 $[0,1]_x \times T^2$ vs 二维圆柱 $[0,1]_x \times S^1$（同 20D 严格配对）**：在严格相同的基因维数与超参初始化下，三维流场是否显著优于二维流场并攻克高噪声 `mirror_b4`？
3. **质流空间组织 vs 无流场同基线（`2D_Fluid_HighRes` vs `2D_NoFluid_HighRes`）**：双边稀疏流体平流是否显著提升规则切换后适应能力？
4. **结构复杂化与可演化白噪的实证边界**：对比 `G=3` 发育核团（56D `2D_Fluid_MultiNuclei`）与可演化 Rademacher 微扰噪声（22D `2D_Fluid_EvolvedNoise`）是否有效，还是退化为过拟合作弊或破坏性噪声。

| 资产类型 | 仓库路径 / 校验摘要 | 作用说明 |
|---|---|---|
| **高速 v2 NVRTC 内核** | [highres_fluid_kernel.py](../../../experiments/genomic_agent/highres_fluid_kernel.py) | `1805` 行：含双稀疏图构建、`init_highres_fluid_batch`、动态异质 `d_ticks_b` 按深度排序分组 NVRTC 滚动内核与 PyTorch 等价基准（复用 [kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) 几何原语） |
| **5 臂演化与双卡协议** | [highres_fluid_probe.py](../../../experiments/genomic_agent/highres_fluid_probe.py) | `1342` 行：含 `HighResArmSpec`、13D/20D/22D/56D 无界基因组编解码、`_make_multinuclei_node_fn`、Adam-NES、预检、因果控制与统计校验 |
| **离线回归单测** | [test_fluid_and_tissue_probes.py](../../../experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py) | CPU 回归校验：验证 JSON 存在与有限性、无界解码不变量及 CPU 双置换精确等变 |
| **冻结证据与双卡数据** | [highres-fluid-v1/README.md](../../evidence/highres-fluid-v1/README.md) · [highres_fluid_20seed.json](../../evidence/highres-fluid-v1/highres_fluid_20seed.json) | JSON `265,887` 字节，SHA-256 `4a5dc3fcc7f40ad789b95c9154c39379b23fbef195a939ab2fcc98e8bbd1d409`；双卡并行共耗时 `5960.56 s` |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 双基准连续不断电多时代世界（`mirror_b4` 与 `mirror_s_long`）

按 [world.py](../../../experiments/genomic_agent/world.py) 与 [spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py)，两世界均设定输入端口 $P = 16$、动作数 $A = 4$、`hit_reward = +1.0`、`miss_penalty = -1.0`、`noise_std = 0.05`（理论随机线命中率 `0.2500`，期望回报 `-0.5000`），每寿命共 `3` 个连续 Era `(1200, 1200, 1200)` 总计 `T = 3600` 试次，规则日程为 `r0 -> r1 -> r0`：

1. **`StructuredRevisitWorld`（`mirror_s_long`）**：`12` 个结构输入端口分成 3 组相关 4-元组 $(c_k, -c_k, c_k, -c_k)$（$k \in \{1, 2, 3\},\; c_k \in \{-1, +1\}$），叠加 `4` 个独立 Rademacher $\pm 1$ 干扰端口与全局 $\mathcal{N}(0, 0.05^2)$ 感官白噪，四分类目标 $\text{cls} = 2\cdot\mathbf{1}_{c_1 c_2 > 0} + \mathbf{1}_{c_2 c_3 > 0}$（线性岭回归上限 `~0.31`）。
2. **`RotatingSubspace4ClassWorld`（`mirror_b4`）**：全部 `16` 个输入端口均为等幅 i.i.d. Rademacher $\pm 1 + \mathcal{N}(0, 0.05^2)$；Era 0 与 Era 2 激活三元组 `S0 = perm[:3]`，Era 1 切换至互不相交的活跃三元组 `S1 = perm[3:6]`，其余 **`13/16`** 个端口在各 Era 均为全振幅混淆噪声，$\text{cls} = 2\cdot\mathbf{1}_{p_a p_b > 0} + \mathbf{1}_{p_b p_c > 0}$。
3. **规则错排与双集严格隔离**：每次世界构建均随机采样端口与动作独立置换 $(\pi_S, \pi_A)$；进化仅使用静态开发集 `DEV_WORLD_SEEDS = (5101..5105)`（$m=5$，切换期 `r1` 规则采自偶置换集 `DEV_PERMS_4`），留出盲测使用 `EVAL_WORLD_SEEDS = (5201..5220)`（$n=20$，`r1` 强制采自完全不相交的奇置换错排集 `EVAL_PERMS_4`），评价全程 `torch.no_grad()`，禁用 Era ID 与验证集回流调参。

### 2.2 5 臂实验结构与评测窗口指标

| 实验臂名称 | 空间维度 | 流场 | 核团发育 | 内步微扰噪声 | 基因维度 |
|---|---|---|---|---|---|
| `2D_Fluid_HighRes` | `2D` (`[0,1]_x x S^1`) | 有 | 无 (`uniform`) | 无 | `20` |
| `2D_NoFluid_HighRes` | `2D` (`[0,1]_x x S^1`) | 无 | 无 (`uniform`) | 无 | `13` |
| `3D_Fluid_Matched` | `3D` (`[0,1]_x x T^2`) | 有 | 无 (`uniform`) | 无 | `20` |
| `2D_Fluid_MultiNuclei` | `2D` (`[0,1]_x x S^1`) | 有 | `G=3` 核团调制度 | 无 | `56` |
| `2D_Fluid_EvolvedNoise` | `2D` (`[0,1]_x x S^1`) | 有 | 无 (`uniform`) | 可演化 (`sigma_eps, np_mix`) | `22` |

- **双卡分世界并行方案**：`RTX 5070 Ti`（副机）运行 `mirror_b4`，`RTX 4060 Ti`（主机）运行 `mirror_s_long`，最后原子合并为统一证据包；两机独立预检门禁均包含零溢出、逐拍 PyTorch 等价、双置换等变性与 `B=330` 冒烟基准。
- **核心统计指标与因果控制**：统计 `overall_return`、`commit_acc`、`era0_late_acc`（$[b_1-100, b_1)$）、`era1_late_acc`（$[b_2-100, b_2)$）、`post_switch_acc` / `post_switch_return`（Era 1+2 / Era 1）、`revisit_first4_acc` / `revisit_first8_acc`（Era 2 初期前 `4/8` 试）。四项因果控制包含 `no_plasticity`、`shuffled_reward`、`omit_sensory` 与 `random_rewire`（**代码实测口径注记**：`random_rewire` 对外部 $P=16$ 感官端口与 $A=4$ 动作端口施加联合置换，以检验无坐标外部映射能力）。

---

## 3. 完整数学公式体系（严格对照源码核验）

依据 [highres_fluid_kernel.py](../../../experiments/genomic_agent/highres_fluid_kernel.py)（`init_highres_fluid_batch`、`rollout_highres_pytorch` 与 `_HIGHRES_CUDA_TEMPLATE`）核验全部数学公式。

### 3.1 高分辨率双稀疏图构造与严格零直连拓扑

全系统拥有 $N_{\text{mid}} = 192$ 个在 $[0,1]^d$ 均匀采样的内部神经元，$P = 16$ 个位于 $x=0$ 的感官端口，与 $A = 4$ 个位于 $x=1$ 的动作端口（`N_tis = 196, N_src = 212`）。

1. **有向稀疏突触邻域 `syn_nb`（固定 $K_{\text{SYN}} = 32$）**：对每个组织节点 $i \in \{0, \dots, N_{\text{tis}}-1\}$ 剔除自身自环（`d2[:, ti, P + ti] = +inf`）并强制将动作层 $i \ge N_{\text{mid}}$ 指向全部感官 $j < P$ 距离置为 `+inf`（确保 `s_to_m_shortcuts = 0`），选取周期距离最近的 $32$ 个源节点 $j_m = \text{syn\_nb}[i, m]$，由逐节点突触尺度 $l_{\text{syn},i}$ 定义 L2 归一化突触核（注：分子指数含 $2 l_{\text{syn},i}^2$，分母平方求和对应 $l_{\text{syn},i}^2$）；初始权矩阵由高斯潜变量饱和映射生成：

$$
\hat{K}_{\text{syn}}[i, m] = \frac{\exp\!\left(-\dfrac{d_{i, j_m}^2}{2\,l_{\text{syn},i}^2}\right)}{\sqrt{\sum_{m'=0}^{31}\exp\!\left(-\dfrac{d_{i, j_{m'}}^2}{l_{\text{syn},i}^2}\right) + 10^{-8}}}, \qquad W_{i, m}^{(0)} = w_{\text{scale},i}\tanh\!\big(z_w[i, m]\cdot z_{\text{init\_std}}\big)
$$

2. **精确对称无向稀疏流场图 `fl_nb`（$K_{\text{FL}} \le 32$）**：首先以 `16`-最近邻构建邻接矩阵 `adj` 并对称化为 `adj | adj.T`；若任何节点无向度数超 $31$，则从最远邻居对称裁剪保持严格无向图对称性，且第 `0` 号槽位固定为自环 `ni`。由全局生物体标量核尺度 $l_{\text{field}}$ 构造行归一化热核 $\tilde{K}_{\text{fl}}$：

$$
\tilde{K}_{\text{fl}}[i, k] = \frac{\exp\!\left(-\dfrac{d_{ik}^2}{2\,l_{\text{field}}^2}\right)}{\sum_{m=0}^{\deg_i - 1}\exp\!\left(-\dfrac{d_{im}^2}{2\,l_{\text{field}}^2}\right) + 10^{-8}} \qquad \big(k \in \text{fl\_nb}[i]\big)
$$

### 3.2 Eq 1：双门控定向调制、试次相干微扰与动态阈值稳态

针对异质个体 $b$ 演化出的独立步深 $\tau \in \{0, \dots, D_b - 1\}$（CUDA 核内先按 `d_ticks` 排序并拆分为每组最多 `170` 体的子批以对齐 warp 退出边界），单拍内从上一拍速度 $\mathbf{v}_i$ 与密度 $\rho_i$ 计算带 `0.05` 下界截断的定向门控 $\alpha_{j\to i}$ 与密度增益 $g_{\rho,i}$（`NoFluid`  arm 中二者恒等 `1`）：

$$
\hat{\mathbf{v}}_i = \frac{\mathbf{v}_i}{\sqrt{\|\mathbf{v}_i\|_2^2 + 1}}, \qquad \alpha_{j\to i} = \max\!\big(0.05,\; 1 + c_\alpha(\hat{\mathbf{v}}_i \cdot \hat{\mathbf{u}}_{j\to i})\big), \qquad g_{\rho,i} = \max\!\big(0.05,\; 1 + c_\rho(\rho_i - 1)\big)
$$

随后整合 `32` 条突触入边并迭代膜电位 $u_i$，经动态稳态偏置 $\theta_i$ 与试次相干 Rademacher 噪声 $\sigma_\varepsilon \varepsilon_{b, k, i}$（仅 `EvolvedNoise` 臂生效，在试次 $k$ 的所有 $D_b$ 拍内符号保持不变）驱动双曲半波整流神经元 `PosTanh`：

$$
\text{syn}_i = g_{\rho,i}\sum_{m=0}^{31}\hat{K}_{\text{syn}}[i, m]\,\alpha_{j_m\to i}\,W_{i, m}\,\text{src}_{j_m}, \qquad u_i \leftarrow (1 - \lambda_{u,i})u_i + \lambda_{u,i}\,\text{syn}_i
$$

$$
u_{\text{eff},i} = u_i + \theta_i + \sigma_\varepsilon\,\varepsilon_{b,k,i}, \qquad \tilde{u}_i = \tanh(u_{\text{eff},i}), \qquad h_i = \max(0,\; \tilde{u}_i)
$$

内稳态阈值衰减硬编码与适应速率耦合系数 $0.25$，同步更新胞体滑动活性均值 $\bar{h}_i$（注意 `u_i` 与 $\theta_i, \bar{h}_i$ 跨试次连续保持）：

$$
\theta_i \leftarrow (1 - 0.25\,\eta_{\theta,i})\theta_i + \eta_{\theta,i}(h_{\text{target},i} - h_i), \qquad \bar{h}_i \leftarrow (1 - \lambda_{\text{bar},i})\bar{h}_i + \lambda_{\text{bar},i}\,h_i
$$

### 3.3 Eq 2：稀薄对称网络上的质量守恒热流平流与抑制阻滞闸门

仅当 `use_fluid = True` 时更新三维或二维流速矢量 $\mathbf{v}_i$ 与标量浓度 $\rho_i$。激活神经元产生的突触绝对流推力 $\mathbf{f}_i$ 与无向压力梯度排斥推动 $\mathbf{v}_i^{\text{new}}$；紧接着利用负电抑制信号 $\text{dam}_i = -c_{\text{dam}}\max(0, -\tilde{u}_i)$ 在每条邻域出边（按发送方列 $k$ 进行 $\operatorname{softmax}$ 归一化）重新分配质量，保证在稀薄图上 $\sum_i \rho_i \equiv N_{\text{tis}}$ 精确守恒：

$$
\mathbf{f}_i = c_{f,i}\,h_i \sum_{m=0}^{31}\hat{K}_{\text{syn}}[i, m]\,\alpha_{j_m\to i}\,|W_{i, m}|\,\text{src}_{j_m}\,\hat{\mathbf{u}}_{j_m\to i}
$$

$$
\mathbf{v}_i^{\text{new}} = (1 - \nu_i)\sum_{k \in \text{fl\_nb}[i]}\tilde{K}_{\text{fl}}[i, k]\,\mathbf{v}_k + \mathbf{f}_i + c_p\sum_{k \in \text{fl\_nb}[i]}\tilde{K}_{\text{fl}}[i, k]\big(\log\rho_i - \log\rho_k\big)\hat{\mathbf{u}}_{i\to k}
$$

$$
\hat{\mathbf{v}}_k^{\text{new}} = \frac{\mathbf{v}_k^{\text{new}}}{\sqrt{\|\mathbf{v}_k^{\text{new}}\|_2^2 + 1}}, \qquad \text{dam}_i = -c_{\text{dam}}\max(0, -\tilde{u}_i), \qquad s_{k\to i} = -\frac{d_{ki}^2}{2\,l_{\text{field}}^2} + \hat{\mathbf{v}}_k^{\text{new}}\cdot\hat{\mathbf{u}}_{k\to i} + \text{dam}_i
$$

$$
\rho_i^{\text{new}} = \sum_{k : i \in \text{fl\_nb}[k]} \frac{\exp(s_{k\to i})}{\sum_{i' \in \text{fl\_nb}[k]}\exp(s_{k\to i'})}\,\rho_k
$$

### 3.4 Eq 3：协方差去偏迹、双阶滤波资格迹与靶标吸引子更新

每一微拍计算去偏突触后信号 $h_{\text{cov},i} = h_i - \text{cov\_mix}_i\,\bar{h}_i$（在无噪组 $h_{\text{post},i} = h_{\text{cov},i}$；而在 `EvolvedNoise` 组按可演化比例 `np_mix` 混入局部微扰 $\varepsilon_{b,k,i}$ 与非负激活导数 $(1 - \tilde{u}_i^2)\mathbf{1}_{u_{\text{eff},i}>0 \lor i \ge N_{\text{mid}}}$），并由相同滤波常数 $\lambda_{e,i}$ 串联更新快慢两阶因果迹（`ce_mat_T` 交错浮点数组，流场组以定向前向活动 $q_{im} = \alpha_{j_m\to i}\text{src}_{j_m}$ 替代单纯 $\text{src}_{j_m}$）：

$$
h_{\text{post},i} = \begin{cases} h_{\text{cov},i} & (\text{无噪组}) \\ (1 - \text{np\_mix})\,h_{\text{cov},i} + \text{np\_mix}\cdot\varepsilon_{b,k,i}\big((1-\tilde{u}_i^2)\mathbf{1}_{u_{\text{eff},i}>0 \lor i \ge N_{\text{mid}}}\big) & (\text{EvolvedNoise}) \end{cases}
$$

$$
q_{im} = \begin{cases} \alpha_{j_m\to i}\,\text{src}_{j_m} & (\text{Fluid}) \\ \text{src}_{j_m} & (\text{NoFluid}) \end{cases}, \qquad c_{im} \leftarrow (1 - \lambda_{e,i})c_{im} + \lambda_{e,i}\big(h_{\text{post},i}\,q_{im}\big), \qquad e_{im} \leftarrow (1 - \lambda_{e,i})e_{im} + \lambda_{e,i}\,c_{im}
$$

仅当试次到达个人专属最后微拍 $\tau = D_b - 1$ 且环境输出就绪 `rdy = 1` 时，按动作 $\hat{a} = \arg\max_m u_{\text{eff}, N_{\text{mid}}+m}$ 获取外部回报 $r_{\text{eff}}$，经带演化截断下界 `r_floor` 的奖赏基线生成 $\delta$，驱动无硬边界指数饱和靶向可塑性（自动锁定在 $[-w_{\text{scale},i}, +w_{\text{scale},i}]$ 内平滑渐近收敛）：

$$
\delta = r_{\text{eff}} - \max(r_{\text{floor}},\; \bar{r}), \qquad \bar{r} \leftarrow (1 - \lambda_r)\bar{r} + \lambda_r\,r_{\text{eff}}
$$

$$
\gamma_{im} = \eta_{w,i}\,|\delta\,e_{im}|, \qquad W_{im} \leftarrow W_{im}\,e^{-\gamma_{im}} + w_{\text{scale},i}\operatorname{sign}(\delta\,e_{im})\big(1 - e^{-\gamma_{im}}\big) \qquad (\delta \neq 0 \text{ 时触发})
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 固定不可遗传结构与进化常量

| 常量标识符 | 取值 | 说明 |
|---|---|---|
| `N_MID` / `PORT_DIM` / `ACTION_DIM` | `192` / `16` / `4` | 内部空间神经元、感官端口与动作出口数（`N_tis = 196`, `N_src = 212`） |
| `K_SYN` / `K_FL` | `32` / `<= 32` | 固定有向突触入边数与对称流场图最大度数 |
| `S_TO_M_SHORTCUTS` | `0` | 感官至运动 1 跳直连严格为 0 |
| `MAX_SUBBATCH` / `BLOCK_THREADS` | `170` / `224` | NVRTC 分批上线（按 `d_ticks` 排序对齐）与线程块尺寸 |
| Adam-NES 训练配置 | `init_pop=64, evo_gens=40, pop_pairs=16, birth_reps=2` | 初群扰动标准差 `0.45`；NES `sigma_0 = 0.35`, `lr_mu = 0.085`, `lr_sigma = 0.055`, `sigma ∈ [1e-3, 3.0]`；`chunk_trials = 150, eval_reps = 4` |

### 4.2 全部 5 臂完整无界自然域基因编码表（`13D / 20D / 22D / 56D`）

所有参数彻底脱离有界人为区间，直接映射至其自然物理定义域 $(0, 1)$（`sigmoid`）、$(0, +\infty)$（`exp`）、$\mathbb{Z}_{\ge 1}$（`round(exp)`）或全体实轴 $\mathbb{R}$（恒等映射）；仅 `l_syn, l_field` 设数值极小正防零下限 `1e-6`：

1. **基础核心 `0..12` 维（5 臂共有；`2D_NoFluid_HighRes` 全部长度为 `13` 维）**：

| 维度索引 | 变量名 | 精确解码公式 | 自然值域 | 初始中心解码值 | 空间核团可调 |
|---|---|---|---|---|---|
| `0` | `z_init_std` | $\exp(g[0])$ | $(0, +\infty)$ | `0.55` | 否 |
| `1` | `lam_u` | $\sigma(g[1])$ | $(0, 1)$ | `0.50` | **是**（槽 0） |
| `2` | `lam_e` | $\sigma(g[2])$ | $(0, 1)$ | `0.30` | **是**（槽 1） |
| `3` | `lam_bar` | $\sigma(g[3])$ | $(0, 1)$ | `0.008` | 否 |
| `4` | `cov_mix` | $g[4]$（实轴恒等） | $\mathbb{R}$ | `0.50` | **是**（槽 3） |
| `5` | `eta_w` | $\exp(g[5])$ | $(0, +\infty)$ | `0.20` | **是**（槽 2） |
| `6` | `w_scale` | $\exp(g[6])$ | $(0, +\infty)$ | `2.50` | 否 |
| `7` | `h_target` | $\exp(g[7])$ | $(0, +\infty)$ | `0.06` | **是**（槽 4） |
| `8` | `eta_th` | $\exp(g[8])$ | $(0, +\infty)$ | `0.006` | **是**（槽 5） |
| `9` | `l_syn` | $\max(10^{-6},\; \exp(g[9]))$ | $[10^{-6}, +\infty)$ | `0.14` | 否 |
| `10` | `lam_r` | $\sigma(g[10])$ | $(0, 1)$ | `0.05` | 否 |
| `11` | `r_floor` | $g[11]$（实轴恒等） | $\mathbb{R}$ | `-0.15` | 否 |
| `12` | `d_ticks` | $\max(1,\; \operatorname{round}(\exp(g[12])))$ | $\mathbb{Z}_{\ge 1}$ | `20` | 否 |

2. **流场物理 `13..19` 维（除 `2D_NoFluid_HighRes` 外其余 4 臂均含此段；`2D_Fluid_HighRes` 与 `3D_Fluid_Matched` 全长为 `20` 维）**：

| 维度索引 | 变量名 | 精确解码公式 | `NoFluid` 固定值 | 初始中心解码值 | 空间核团可调 |
|---|---|---|---|---|---|
| `13` | `l_field` | $\max(10^{-6},\; \exp(g[13]))$ | `0.14` | `0.14` | 否 |
| `14` | `nu` | $\sigma(g[14])$ | `0.28` | `0.28` | **是**（槽 6） |
| `15` | `c_f` | $\exp(g[15])$ | `0.0` | `0.80` | **是**（槽 7） |
| `16` | `c_p` | $\exp(g[16])$ | `0.0` | `0.80` | 否 |
| `17` | `c_dam` | $\exp(g[17])$ | `0.0` | `0.60` | 否 |
| `18` | `c_alpha` | $\exp(g[18])$ | `0.0` | `0.60` | 否 |
| `19` | `c_rho` | $\exp(g[19])$ | `0.0` | `0.60` | 否 |

3. **可演化微扰分支 `20..21` 维（仅 `2D_Fluid_EvolvedNoise`, 全长 `22` 维）**：

| 维度索引 | 变量名 | 精确解码公式 | 初始中心解码值 |
|---|---|---|---|
| `20` | `sigma_eps` | $\exp(g[20])$ | `0.18`（其余臂 `0.0`） |
| `21` | `np_mix` | $\sigma(g[21])$ | `0.50`（其余臂 `0.0`） |

4. **多核团空间发育调制段 `20..55` 维（仅 `2D_Fluid_MultiNuclei`, 全长 `56` 维）**：

共 $G = 3$ 个二维高斯核团，每个核团占用 `12` 维（核团 $g \in \{0, 1, 2\}$ 起始偏移 $\text{off}_g = 20 + 12 g$，覆盖 `[20..31]`、`[32..43]`、`[44..55]`），通过 `_make_multinuclei_node_fn` 在每个节点 $\mathbf{x}_n$ 处对 `NUCLEUS_BASE_IDX = (1, 2, 5, 4, 7, 8, 14, 15)` 对应的 8 个原始基因 logit 执行先累加、再非线性解码的局域偏置合成：

$$
\phi_{ng} = w_{\text{mix},g}\exp\!\left(-\frac{d_{\text{wrap}}(\mathbf{x}_n, \boldsymbol{\mu}_g)^2}{2\,\sigma_g^2}\right), \qquad \text{eff\_raw}_{n,k} = g[\text{base\_idx}_k] + \sum_{g=0}^{2}\phi_{ng}\,\Delta_{g, k} \quad (k=0,\dots,7)
$$

| 块内偏移 | 全基因索引段（$g=0,1,2$） | 变量名 | 精确解码数学公式 | 初始中心解码值 |
|---|---|---|---|---|
| `0` | `20 / 32 / 44` | `mu_x` | $\sigma(g[\text{off}_g+0])$ | `(0.15, 0.50, 0.85)` |
| `1` | `21 / 33 / 45` | `mu_y` | $g[\text{off}_g+1] \bmod 1.0$（周向环绕） | `(0.20, 0.50, 0.80)` |
| `2` | `22 / 34 / 46` | `sigma_g` | $\max(10^{-6},\; \exp(g[\text{off}_g+2]))$ | `0.22` |
| `3` | `23 / 35 / 47` | `w_mix_g` | $\exp(g[\text{off}_g+3])$ | `0.35` |
| `4..11` | `24..31 / 36..43 / 48..55` | $\Delta_{g, 0..7}$ | 原值相加至 `base_raw` (`lam_u, lam_e, eta_w, cov_mix, h_target, eta_th, nu, c_f`)，再经各对应 `sig/exp/id` 解码 | 全 `0.0` |

> **摘要表口径勘误注记**：JSON 文件内 `_decode_summary_rows` 打印的 `peak_*` 字段（如 `peak_lam_u`）按单核中心叠加公式 `base_raw + w_mix_g * Delta_g` 统计单团独立峰偏置，实际组织前向评估遵循上述 `_make_multinuclei_node_fn` 对三团 $\sum_{g=0}^2 \phi_{ng}\Delta_{g,k}$ 的连续空间叠加。

---

## 5. 核心实测结果、消融控制与诚实边界

全部实测指标直接取自 [highres_fluid_20seed.json](../../evidence/highres-fluid-v1/highres_fluid_20seed.json)（双卡断点总耗时 `5960.56 s`，主机 `RTX 4060 Ti` 运行 `mirror_s_long` 耗时 `4475.01 s`，副机 `RTX 5070 Ti` 运行 `mirror_b4` 耗时 `1485.53 s`）。

### 5.1 双 GPU 硬件预检与内核门禁对比

| 预检项目 | 主机 `RTX 4060 Ti (sm_89)` (`mirror_s_long`) | 副机 `RTX 5070 Ti Laptop (sm_120)` (`mirror_b4`) |
|---|---|---|
| **8 内核寄存器与局部溢出** | `regs = 40..96`, `shmem = 1808..15252 B`, **`local_spill_bytes = 0 B`** | `regs = 56..115`, `shmem = 1808..15252 B`, **`local_spill_bytes = 0 B`** |
| **PyTorch vs CUDA 逐拍等价** | 5 臂异质 `d_ticks_batch` 全过 (`hit_diff=0, rew_diff=0.0, w<=3.70e-6, u<=9.94e-6, rho<=4.65e-6, mdrift<=6.02e-7`) | 5 臂异质 `d_ticks_batch` 全过 (`hit_diff=0, rew_diff=0.0, w<=3.70e-6, u<=9.94e-6, rho<=4.65e-6, mdrift<=6.02e-7`) |
| **`S+M` 双边联合置换等变** | 全员 `hit_diff=0, rew_diff=0.0, w_diff=0.0` | 全员 `hit_diff=0, rew_diff=0.0, w_diff=0.0` |
| **`omit_sensory_init` 与 `s_to_m_shortcuts`** | `0.2485..0.2524` (`s_to_m = 0`) | `0.2485..0.2524` (`s_to_m = 0`) |
| **`B=330` 冒烟速度 (`s/gen`)** | 总和 `56.16 s/gen`（`NoFl=3.53, 2D=11.21, MN=12.00, Noise=12.90, 3D=16.52`） | 总和 `45.47 s/gen`（`NoFl=2.85, 2D=9.79, MN=10.24, Noise=11.05, 3D=11.54`） |

### 5.2 双世界 20-World 留出盲测总表（`EVAL = 5201..5220`, `n = 20, eval_reps = 4`）

#### (A) `mirror_s_long` 主盲测表现与动力学解剖（壁钟 `4475.01 s`）

| 实验臂 (`dim`) | 演化 `D_b` `[s0, s1]` | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` 末期准确率 | `ps_acc` | `rev4 / rev8` | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|
| **`3D_Fluid_Matched`** (`20`) | `[26, 54]` | **`-0.34534`** `[-0.35277, -0.33844]` | **`0.32733`** | **`0.32413 / 0.34287`** | **`0.33290`** | **`0.25156 / 0.23828`** | `[-0.36839, -0.32228]` |
| `2D_Fluid_MultiNuclei` (`56`) | `[73, 90]` | `-0.39576` `[-0.40755, -0.38395]` | `0.30212` | `0.30975 / 0.30375` | `0.30231` | `0.21406 / 0.23516` | `[-0.39555, -0.39598]` |
| `2D_Fluid_HighRes` (`20`) | `[73, 60]` | `-0.39745` `[-0.40330, -0.39139]` | `0.30128` | `0.30431 / 0.32162` | `0.30796` | `0.19844 / 0.21641` | `[-0.40274, -0.39216]` |
| `2D_NoFluid_HighRes` (`13`) | `[27, 32]` | `-0.40700` `[-0.41523, -0.39882]` | `0.29650` | `0.30394 / 0.29794` | `0.29443` | `0.23594 / 0.23047` | `[-0.40644, -0.40756]` |
| `2D_Fluid_EvolvedNoise` (`22`) | `[9, 12]` | `-0.49900` `[-0.50135, -0.49673]` | `0.25050` | `0.24888 / 0.25131` | `0.25101` | `0.22187 / 0.22500` | `[-0.49974, -0.49826]` |

#### (B) `mirror_b4` 高噪声子空间盲测表现（壁钟 `1485.53 s`）

| 实验臂 (`dim`) | 演化 `D_b` `[s0, s1]` | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` 末期准确率 | `ps_acc` | `rev4 / rev8` | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|
| **`3D_Fluid_Matched`** (`20`) | `[18, 27]` | **`-0.47668`** `[-0.48050, -0.47267]` | **`0.26166`** | **`0.27119 / 0.26362`** | **`0.26127`** | `0.23906 / 0.24219` | `[-0.49809, -0.45528]` |
| `2D_NoFluid_HighRes` (`13`) | `[9, 43]` | `-0.49878` `[-0.50140, -0.49631]` | `0.25061` | `0.25150 / 0.25494` | `0.25048` | `0.24844 / 0.24375` | `[-0.49890, -0.49866]` |
| `2D_Fluid_EvolvedNoise` (`22`) | `[48, 9]` | `-0.49919` `[-0.50131, -0.49711]` | `0.25040` | `0.24525 / 0.24575` | `0.25135` | `0.24531 / 0.24219` | `[-0.49994, -0.49845]` |
| `2D_Fluid_MultiNuclei` (`56`) | `[31, 37]` | `-0.49948` `[-0.50642, -0.49297]` | `0.25026` | `0.24900 / 0.24100` | `0.24619` | `0.17500 / 0.18125` | `[-0.49951, -0.49945]` |
| `2D_Fluid_HighRes` (`20`) | `[33, 18]` | `-0.49980` `[-0.50144, -0.49814]` | `0.25010` | `0.25719 / 0.24962` | `0.25005` | `0.23906 / 0.23828` | `[-0.49974, -0.49986]` |

### 5.3 配对检验、4 项因果控制与失败/作弊解剖

1. **配对显著性对比（$n=20$）**：
   - **`3D_Fluid_Matched` 双世界均显著压倒 `2D_Fluid_HighRes`**：在 `mirror_s_long` 上 `2D - 3D = -0.05211`（即 3D 净高 `+0.05211`, `dz = -2.1686, p_exact = 4e-6, p_holm = 1.2e-5`），`post_switch_acc` 净高 `+0.02494`（`p_exact = 6e-6`），`revisit_first4_acc` 高 `+0.05312`（`p_exact = 0.011139`）；在 `mirror_b4` 上 `2D - 3D = -0.02312`（`dz = -2.1614, p_exact = 4e-6, p_holm = 2e-5`）。
   - **流场平流对规则切换期的因果贡献**：在 `mirror_s_long` 中，`2D_Fluid_HighRes` vs `2D_NoFluid_HighRes` 总回报名义领先 `+0.00956`（`p_exact = 0.061544, p_holm = 0.123088`），但在 Era 切换与反转自适应期高度显著领先（`era1_late_acc +0.02369, p_exact = 0.003256`; `post_switch_acc +0.01352, dz = +1.1211, p_exact = 0.000214`）。
   - **阴性对照与结构增容失效**：`2D_Fluid_EvolvedNoise` 相对 `2D_Fluid_HighRes` 与 `2D_NoFluid_HighRes` 在 `mirror_s_long` 上分别暴跌 `-0.10155`（`p_holm = 1e-5`）与 `-0.09200`（`p_holm = 1e-5`）；`2D_Fluid_MultiNuclei` 在 `mirror_s_long` 上与 `2D_Fluid_HighRes` 几乎持平（`diff = +0.00168, p_exact = 0.791227`），而在 `mirror_b4` 上彻底崩盘。

2. **四项因果控制汇总（`EVAL n = 20`）**：
   - `mirror_s_long`：`3D_Fluid_Matched`、`2D_Fluid_HighRes`、`2D_NoFluid_HighRes` 与 `2D_Fluid_MultiNuclei` 四组完整模型的 `no_plasticity`（`-0.50153..-0.49784`）、`shuffled_reward`（`-0.50031..-0.49839`）与 `omit_sensory`（`-0.49956..-0.49822`）全部显著跌落至随机线（`p_exact = 2e-6`），`2D_Fluid_EvolvedNoise` 本身就在随机基线（对照差 `p >= 0.5566`）；`random_rewire` 端口置换后 `3D_Fluid_Matched` 回报 `-0.34479`（`diff = +0.00055, p = 0.933571`）。
   - `mirror_b4`：**唯有 `3D_Fluid_Matched`** 通过 `no_plasticity`（`-0.49969, p=2e-6`）、`shuffled_reward`（`-0.50031, p=2e-6`）与 `omit_sensory`（`-0.50126, p=2e-6`）；其 `random_rewire` 回报为 `-0.48135`（`diff = -0.00467, p = 0.194603`）。

3. **三大反超与失败诊断边界**：
   - **失败臂 A — `2D_Fluid_EvolvedNoise`（噪声毒害与 $-\infty$ 零点死锁）**：演化出非零白噪（`mirror_s_long` `sigma_eps = 0.24177 / 0.18433`, `np_mix = 0.34429 / 0.37131`；`mirror_b4` `0.35103 / 0.10922`），导致动作失活比例升至 `6.317%–7.830%` 并将性能打回 `0.250` 随机猜测。因 $\exp(g[20])$ 的零点位于 $-\infty$，NES 小斜坡下有限代数无法将 `sigma_eps` 退化归零。
   - **失败/作弊臂 B — `2D_Fluid_MultiNuclei` 在 `mirror_b4` 的常输出作弊过拟合**：虽在 5 个静态 `DEV` 上抬到 `-0.478`（`seed 0/1: final_dev_score = -0.47833 / -0.47844`），盲测却坍缩至 `-0.49948`，且两种子在 `era0/1_late_acc` 与 `post_switch_acc` 逐位相等（`std = 0.0`），诊断表暴露权重近乎清零（`w_rms = 0.10288`）、4 动作出口全开死锁（`active_motor_mean = 3.999105`），`omit_sensory` 与原分准确率差精确为 `0.00000` (`p = 1.0`)，实为利用 56 维过度参数化背下静态 `DEV` 样本偏差的常输出作弊。
   - **现存物理与演化瓶颈（直接驱动向 `laminar-fluid-18d-v1` 减法重构）**：① 两世界重访期 `rev4` 仍只有 `0.239–0.252`，跨 Era 记忆保存未破；② `mirror_b4` 上存在严重双种子分化（`3D_Fluid_Matched` 仅 `seed=1` 达 `-0.45528`，`seed=0` 仅 `-0.49809`），且与允许直连基线 `true-step-act-wb-v1`（`0.30004 / 0.40834`）仍有绝对差距；③ `3D_Fluid_Matched` 在 `mirror_s_long s1` 的温和流场（`v_norm = 0.0614, min_rho = 0.2830, l_syn = 1.5372, w_scale = 11.643`）虽然证明了方向有效，但 `20` 个强耦合非正交物理超参（含 `rho, c_p, fl_nb, l_field, r_floor` 等冗余项）拖累了斜坡搜索效率。

---

## 6. 完整可复现命令与验证门禁

1. **硬件预检门禁（验证 8 核零溢出、异质 `d_ticks` 等价、双置换 `0.0` 与 `B=330` 烟雾基准）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
   ```

2. **双世界 5 臂 20-seed 完整复现（支持单卡或与归档一致的双卡分世界并跑）**：
   - 单卡完整复现：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --no-resume --out data/highres-fluid-probe/highres_fluid_20seed.json --ckpt data/highres-fluid-probe/highres_fluid_unbounded_ckpt.pt
     ```
   - 双卡分世界并行（对应本次归档双机配置）：
     ```powershell
     # 副机 RTX 5070 Ti 跑 mirror_b4：
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --worlds mirror_b4 --no-resume --ckpt data/highres-fluid-probe/highres_fluid_b4_ckpt.pt --out data/highres-fluid-probe/highres_fluid_b4_20seed.json
     # 主机 RTX 4060 Ti 跑 mirror_s_long：
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --worlds mirror_s_long --no-resume --ckpt data/highres-fluid-probe/highres_fluid_unbounded_s_long_ckpt.pt --out data/highres-fluid-probe/highres_fluid_s_long_20seed.json
     ```
   对应 CLI 参数默认：`--evo-gens 40 --init-pop 64 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --n-mid 192 --chunk-trials 150 --seeds 0 1`。

3. **纯 CPU 离线单元与不变量回归单测**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py
   ```
   预期归档产物：[highres_fluid_20seed.json](../../evidence/highres-fluid-v1/highres_fluid_20seed.json)（`265,887` 字节，SHA-256 `4a5dc3fcc7f40ad789b95c9154c39379b23fbef195a939ab2fcc98e8bbd1d409`）。
