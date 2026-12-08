# 无补丁三方程质量守恒空间流场玩具实验（minimal-flow-toy-v1 / 2026-12-04）

## 1. 实验定位、研究问题与源码/证据映射

`minimal-flow-toy-v1` 是 `f:\agi` 仓库中针对“**空间连续流场与局部可塑性能否在不借助任何历史工程补丁的前提下，纯无反传自组织解出延迟抑止-反转逻辑**”而构建的极简单文件对照原型，形成于 `2026-12-04`。其前序对照组为允许 `S -> M` 稠密直连的 `true-step-act-wb-v1`，后续正式演进线则依次升级至无界高分辨率稀疏流场 [highres-fluid-3d.md](highres-fluid-3d.md) 与极简 3D 层流矢量场 [laminar-fluid-18d.md](laminar-fluid-18d.md)。

本研究旨在受控检验两个核心科学问题：
1. **无补丁三方程流场的纯无反传信用分配能力**：若彻底移除外置固定读出权重、`rho_0` 衰减补丁、`gamma_inh` 侧抑制、`W_CAP` 硬权重截断、`h_ema` 基线中心化、`sigma_0 * eps` 外部节点白噪声注入及 `K_TARGET` 采样约束，仅依靠连续几何流形 $[0,1]_x \times S^1$（2D）或 $[0,1]_x \times T^2$（3D）上的质量守恒双核空间流体与 $\Delta\log\rho$ 潮汐差驱动局部资格迹学习，能否在零反向传播条件下学成跨越 2 拍全零延迟与规则反转的 `DelayedVetoRevisitWorld`？
2. **局部可塑性与出生前 BPTT 初始化引导（`BPTTBoot`）的因果剥离**：对比纯零反传局部进化（5 臂）与仅在出生前前 `40` 个试次微调初始突触骨架的 `BPTTBoot` 对照（4 臂），配合 `no_plasticity`、`shuffled_rewards`、`omit_sensory` 三大因果阴性控制，拆穿增益究竟源自在线流场潮汐学习还是源自与 `r0` 规则对齐的静态初权重先验。

| 资产类型 | 仓库路径 / 校验摘要 | 作用说明 |
|---|---|---|
| **主原型源码** | [minimal_flow_toy.py](../../../experiments/genomic_agent/minimal_flow_toy.py) | 单文件自包含实现（`2865` 行）：含 `DelayedVetoRevisitWorld`、48D/45D/9D 基因编解码、2D/3D 多核团发育、PyTorch 精确参照步进、NVRTC CUDA 内核、Adam-NES 训练、`BPTTBoot` 与统计门禁 |
| **离线回归单测** | [test_fluid_and_tissue_probes.py](../../../experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py) | CPU 回归校验：验证 `minimal_flow_toy_results.json` 存在性与数值有限性、解码器数学不变量及双端等变 |
| **冻结证据报告** | [minimal-flow-toy-v1/README.md](../../evidence/minimal-flow-toy-v1/README.md) | `minimal-flow-toy-v1` 实证摘要与复现清单 |
| **冻结实测数据** | [minimal_flow_toy_results.json](../../evidence/minimal-flow-toy-v1/minimal_flow_toy_results.json) | `79,197` 字节，SHA-256 `c61a284d6baec748b77e1c04702e2d96f1c13a39cdc206c10e28d4b28c57e190`，端到端全套实测总壁钟 `222.68 s` |
| **设计总览与术语表** | [design.md](../../design.md) · [graph-parameter-terms.md](../../graph-parameter-terms.md) | 全仓统一架构演化、符号与评测口径定义 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `DelayedVetoRevisitWorld`（4 端口 × 4 动作 × 延迟 2 拍回访任务）

世界类 `DelayedVetoRevisitWorld` 定义标准四通道输入 $[A, B, I_{\text{veto}}, \text{Distractor}]$（端口维度 $P=4$，动作维度 $A=4$），每个世界中通过 `world_seed` 独立采样感官端口置换 $\pi_S \in S_4$ 与动作标签置换 $\pi_A \in S_4$。四类试次在规范坐标系下的刺激模式与动作映射定义为：

| 试次类型 | 语义名称 | 规范感官向量 $[A, B, I_{\text{veto}}, D]$ | 规范动作标签 | 设计挑战 |
|---|---|---|---|---|
| `type 0` | `Pos_A` | $[1, 0, 0, \operatorname{Bern}(0.5)]$ | $\pi_{\text{era}}[0]$ | 基线正激活刺激 A，含 1 维无信息干扰位 `Bern(0.5)` |
| `type 1` | `Veto_A` | $[1, 0, 1, \operatorname{Bern}(0.5)]$ | $\pi_{\text{era}}[1]$ | 同激活 $A=1$ 但受 $I_{\text{veto}}=1$ 逻辑抑止，要求非单调/XOR 路由 |
| `type 2` | `Pos_B` | $[0, 1, 0, \operatorname{Bern}(0.5)]$ | $\pi_{\text{era}}[2]$ | 基线正激活刺激 B |
| `type 3` | `Veto_B` | $[0, 1, 1, \operatorname{Bern}(0.5)]$ | $\pi_{\text{era}}[3]$ | 同激活 $B=1$ 且受 $I_{\text{veto}}=1$ 逻辑抑止 |

每个时代固定 `TRIALS_PER_ERA = 150` 试次，连续经历 `N_ERAS = 3` 个时代 `r0 -> r1 -> r0`，总计 `N_TRIALS_TOTAL = 450` 试次。由于 $150 \bmod 4 = 2$，每个时代内部由 `37` 组完整四分类全排列加平衡余项 `[0, 1]` 或 `[2, 3]`（由 `(e_idx + world_seed) % 2` 交替抽取）并打乱组成。

每个试次内部包含 `D_TRIAL = 6` 个连续微步 $\tau \in \{0, 1, 2, 3, 4, 5\}$，全寿命共 `T_TOTAL = 2700` 拍，**跨试次与跨时代全程不断电**（神经状态 $u, h$、流体状态 $v, \rho$、奖赏基线 $\bar{r}$、双阶迹 $c, e$ 与突触潜变量 $z$ 全部连续保留），且外部输入中不包含任何 Era ID 或边界提示：

- $\tau \in \{0, 1\}$：感官呈递期，$x_t = \text{one-hot/vec}_{\text{perm}}$，惩罚反馈 $r_t = 0$（`rew_mask_t = 0`）。
- $\tau \in \{2, 3\}$：工作记忆推演期，$x_t = \mathbf{0}$，$r_t = 0$（强制跨过 2 拍零输入延迟）。
- $\tau = 4$：动作提交拍，$x_t = \mathbf{0}$，读取运动层膜电位选出 $\hat{a}_k = \arg\max_{m \in \{0..3\}} u_{M,m}(t)$；即时判分 `rew = +1.0`（命中 $\pi_{\text{era}}[\text{type}_k]$）或 `-1.0`（失误）并锁存至 `pending_rew` 计入试次回报统计，但本拍尚不向神经组织回传 `r_true`。
- $\tau = 5$：延迟奖励交付拍，$x_t = \mathbf{0}$，将锁存奖励 `r_true = pending_rew` 标定 `rew_mask_t = 1` 注入流场与可塑性系统（在 `shuffled_rewards` 控制下，改为独立打乱后注入的 `shuffled_rew`）。

### 2.2 奇偶置换隔离与 9 臂实验对照设计

1. **开发/盲测世界规则严格隔离**：
   - `r0` 规则均匀采样自 4 元偶置换集合 `DEV_PERMS_4`（12 个偶排列）；
   - `DEV_TOY_SEEDS = (101, 102, 103, 104)`（`4` 个开发世界）的 `r1` 规则亦仅从 `DEV_PERMS_4` 中采样与 `r0` 无不动点冲突的错排；
   - `EVAL_TOY_SEEDS = (201..212)`（`12` 个留出盲测世界）的 `r1` 规则强制采样自与 `DEV_PERMS_4` 完全不相交的奇置换错排集 `EVAL_PERMS_4`（确保反转期任务映射在进化阶段从未见过）。
2. **9 组对比臂结构**：
   - **5 支纯零反传局部演化臂**：`MultiNuclei_3D_Fluid_Full`（48D，`dam_only=False`）、`MultiNuclei_3D_Fluid_Dam`（48D，`dam_only=True`）、`MultiNuclei_2D_Fluid_Dam`（45D，`dam_only=True`）、`Uniform_3D_Fluid_Dam`（9D，无核团均匀参数，`dam_only=True`）与 `MultiNuclei_3D_NoFluid`（48D，关闭流场对照）。
   - **4 支 `BPTTBoot` 启动对照臂**：`MultiNuclei_3D_Fluid_Full_BPTTBoot`、`MultiNuclei_3D_Fluid_Dam_BPTTBoot`、`Uniform_3D_Fluid_Dam_BPTTBoot`、`MultiNuclei_3D_NoFluid_BPTTBoot`。它们直接复用对应演化冠军同一 `raw_genome`，但在评测前运行 `run_bptt_cold_start_boot`（前 `BPTT_BOOT_TRIALS = 40` 试次，$\tau=4$ 上以学习率 `0.10` 的 Adam 对 `z_boot` 跑 `25` 轮交叉熵梯度反传，每试次间截断 $u, h, \rho, v$ 梯度并将预热后的 `z_T, rho, vel` 接力送入其余连续评测）；统计指标按 `k_start_trial = 40` 剥离前 40 试次（即在试次 `40..449` 上计算 `overall_acc`、`pos_acc`、`veto_acc` 等，而 `overall_return_per_org` 按 `450` 归一化）。
   - **评测窗口定义**：`era0_late_acc`、`era1_late_acc`、`era2_late_acc` 分别取各时代最后 `50` 试次准确率；`rev4` 与 `rev8` 取 Era 2 重访初期第 `300..303` 与 `300..307` 试次准确率；`pos_acc_*` 与 `veto_acc_*` 分别聚合 `(type 0, 2)` 与 `(type 1, 3)` 表现。

---

## 3. 完整数学公式体系（严格对照源码核验）

按源码 `init_toy_batch` 与 `step_toy_tick_pytorch` / `_make_toy_flow_kernel_src` 逐行核对以下数学定义。

### 3.1 边界对称空间流形与多核团平滑发育插值

全网络共 $N_{\text{mid}} = 48$ 个内部中间神经元与 $A = 4$ 个动作输出神经元构成组织节点集（$N_{\text{tis}} = 52$），加上 $P = 4$ 个感官输入端口构成总源节点集（$N_{\text{src}} = 56$）。坐标嵌入 $[0,1]_x \times S^1$（`space_dim = 2`）或 $[0,1]_x \times T^2$（`space_dim = 3`）：感官固定于 $x=0$（2D 均布 $(0, (p+0.5)/4)$；3D 按 $g_s = \lceil\sqrt{4}\rceil = 2$ 网格排为 $(0, (\lfloor p/2\rfloor+0.5)/2, ((p \bmod 2)+0.5)/2)$），动作层对称安放于 $x=1$（同样 $g_m=2$ 规则网格）。对于两点位移差 $\Delta \mathbf{x} = \mathbf{x}_a - \mathbf{x}_b$，轴向直接作差 $\Delta x = x_a - x_b$，横向周期环面分量按最近环绕差 $\Delta x_{\perp} \leftarrow \Delta x_{\perp} - \operatorname{round}(\Delta x_{\perp})$，距离为 $d(\mathbf{x}_a, \mathbf{x}_b) = \|\Delta \mathbf{x}_{\text{wrap}}\|_2$。

当 `n_nuclei = 3` 时，内部神经元坐标从等权重加权高斯混合分布（背景权重 $w_0 = 1$ 的均匀分布 $[0,1]^d$ 与 $G=3$ 个中心 $\boldsymbol{\mu}_g$、宽度 $\sigma_g$ 的核团高斯，轴向 $x$ 经折返反射 `_reflect_x` 保存在 $[0,1]$、横向取模 $[0,1)$）生成。对全组织与全部 $N_{\text{src}} = 56$ 个节点计算非标准化核团隶属度并归一化为插值权 $\pi_{i,g}$，将背景与各核团的 8 项局部物理参量合成为逐节点连续分布：

$$
a_{i,0} = 1, \quad a_{i,g} = w_{\text{mix},g}\exp\!\left(-\frac{d(\mathbf{x}_i, \boldsymbol{\mu}_g)^2}{2\sigma_g^2}\right) \quad (g=1,\dots,G), \qquad \pi_{i,g} = \frac{a_{i,g}}{\sum_{g'=0}^G a_{i,g'}}, \qquad \theta_i = \sum_{g=0}^G \pi_{i,g}\,\theta^{(g)}
$$

由逐节点长度尺度 $l_{\text{syn},i}$ 与 $l_{\text{field},i}$ 构造非自环 L2 归一化突触核 $\hat{K}_{\text{syn}} \in \mathbb{R}^{N_{\text{tis}} \times N_{\text{src}}}$（主对角组织自环 $K_{\text{syn}}[i, P+i]=0$）以及严格对称的行归一化流体传输核 $\tilde{K}_{\text{fl}} \in \mathbb{R}^{N_{\text{tis}} \times N_{\text{tis}}}$：

$$
K_{\text{syn}}[i, j] = \exp\!\left(-\frac{d_{ij}^2}{2\,l_{\text{syn},i}\,l_{\text{syn},j}}\right)\mathbf{1}_{j \neq P+i}, \qquad \hat{K}_{\text{syn}}[i, j] = \frac{K_{\text{syn}}[i, j]}{\sqrt{\sum_{j'=0}^{N_{\text{src}}-1} K_{\text{syn}}[i, j']^2 + 10^{-8}}}
$$

$$
\log K_{\text{fl}}[i, k] = -\frac{d_{ik}^2}{2\,l_{\text{field},i}\,l_{\text{field},k}}, \qquad \tilde{K}_{\text{fl}}[i, k] = \frac{\exp(\log K_{\text{fl}}[i, k])}{\sum_{k'=0}^{N_{\text{tis}}-1} \exp(\log K_{\text{fl}}[i, k'])}
$$

同时，单位方向向量 $\hat{\mathbf{u}}_{j\to i} = \Delta\mathbf{x}_{\text{wrap}}(\mathbf{x}_i - \mathbf{x}_j) / \sqrt{d_{ij}^2 + 10^{-8}}$ 指向“从源 $j$ 到目标 $i$”，而 $\hat{\mathbf{u}}_{i\to k} = -\hat{\mathbf{u}}_{k\to i}$ 指向“从 $i$ 到邻域 $k$”。

### 3.2 Eq 1：流场定向调制与无特权 `PosTanh` 神经动力学

设上一拍组织速度场归一化方向为 $\hat{\mathbf{v}}_i = \mathbf{v}_i(t-1) / \sqrt{\|\mathbf{v}_i(t-1)\|_2^2 + 1}$。若启用流场（`use_fluid=True`），边调制因子 $\alpha_{j\to i} = 1 + \hat{\mathbf{v}}_i \cdot \hat{\mathbf{u}}_{j\to i}$、膜增益 $\text{gain}_i = \rho_i(t-1)$；若为 `NoFluid` 对照，则固定 $\alpha_{j\to i} = 1$、$\text{gain}_i = 1$。突触有效权由潜变量 $z_{ij}$ 经无界有界饱和映射 $W_{ij} = w_{\text{scale},i}\tanh(z_{ij})$ 给出，膜电位积分与全组织统一非负半波激活输出（无额外特权阈值或侧抑制）为：

$$
\hat{\mathbf{v}}_i = \frac{\mathbf{v}_i(t-1)}{\sqrt{\|\mathbf{v}_i(t-1)\|_2^2 + 1}}, \qquad \alpha_{j\to i} = \begin{cases} 1 + \hat{\mathbf{v}}_i \cdot \hat{\mathbf{u}}_{j\to i} & (\text{Fluid}) \\ 1 & (\text{NoFluid}) \end{cases}, \qquad W_{ij} = w_{\text{scale},i}\tanh(z_{ij})
$$

$$
u_i(t) = (1 - \lambda_{u,i})u_i(t-1) + \lambda_{u,i}\,\text{gain}_i\sum_{j=0}^{N_{\text{src}}-1}\hat{K}_{\text{syn}}[i, j]\,\alpha_{j\to i}\,W_{ij}\,\text{src}_{\text{prev},j}, \qquad h_i(t) = \max\!\big(0,\; \tanh(u_i(t))\big)
$$

其中源向量拼接为 $\text{src}_{\text{prev}} = [\mathbf{x}_t;\; \mathbf{h}(t-1)] \in \mathbb{R}^{N_{\text{src}}}$，同时以节点平均化速率追踪平滑活动 $\bar{h}_i$ 风格的慢迹 $m_i(t) = (1-\lambda_{e,i})m_i(t-1) + \lambda_{e,i} h_i(t)$，并将流场闸门取为 $\text{gate}_i = -\max(0, -\tanh(u_i(t)))$（`dam_only=True`）或 $\text{gate}_i = \tanh(u_i(t))$（`dam_only=False`）。

### 3.3 Eq 2：双向核流场速度演化与精确质量守恒平流

仅当 `use_fluid=True` 时，每微步基于突触绝对电流产生神经推力 $\mathbf{f}_i$，连同粘性扩散 $(1-\nu_i)\tilde{K}_{\text{fl}}\mathbf{v}(t-1)$ 及对数密度排斥压共同更新速度场 $\mathbf{v}_i(t)$（源码 `step_toy_tick_pytorch` 中使用与邻域指向向量 $\hat{\mathbf{u}}_{i\to k}$ 同号的 `+ k_fl_tilde * (log_rho_i - log_rho_k) * u_{i->k}`，即等效于从高密度向低密度排斥扩散的 $-\nabla_l\log\rho_i$ 项）：

$$
\mathbf{f}_i = h_i(t)\sum_{j=0}^{N_{\text{src}}-1}\hat{K}_{\text{syn}}[i, j]\,\alpha_{j\to i}\,|W_{ij}|\,\text{src}_{\text{prev},j}\,\hat{\mathbf{u}}_{j\to i}, \qquad \mathbf{v}_i(t) = (1-\nu_i)\sum_{k=0}^{N_{\text{tis}}-1}\tilde{K}_{\text{fl}}[i, k]\mathbf{v}_k(t-1) + \mathbf{f}_i + \sum_{k=0}^{N_{\text{tis}}-1}\tilde{K}_{\text{fl}}[i, k]\,\big(\log\rho_i(t-1) - \log\rho_k(t-1)\big)\hat{\mathbf{u}}_{i\to k}
$$

随后以新单位速度 $\hat{\mathbf{v}}_j^{\text{new}} = \mathbf{v}_j(t)/\sqrt{\|\mathbf{v}_j(t)\|_2^2 + 1}$ 计算发送端 $j$ 到接收端 $i$ 的列归一化 Markov 转移矩阵 $P_{j\to i}$，保证在任意时刻与任意步长下质量总和精确守恒 $\sum_i \rho_{\text{adv}}[i] \equiv \sum_j \rho_j(t-1) = N_{\text{tis}}$；仅在 $\tau=5$ 奖励就绪拍（`rew_mask_t = 1` 且 `plastic = True`）按奖赏预测误差 $\delta = r_{\text{mod}} - \bar{r}$ 施加保总质量软最大值密度潮汐重构：

$$
s_{j\to i} = \log K_{\text{fl}}[j, i] + \hat{\mathbf{v}}_j^{\text{new}}\cdot\hat{\mathbf{u}}_{j\to i} + \text{gate}_i, \qquad \rho_{\text{adv}}[i] = \sum_{j=0}^{N_{\text{tis}}-1}\frac{\exp(s_{j\to i})}{\sum_{i'=0}^{N_{\text{tis}}-1}\exp(s_{j\to i'})}\rho_j(t-1)
$$

$$
\delta = r_{\text{mod}} - \bar{r}, \qquad \bar{r} \leftarrow (1 - \bar{\lambda}_e)\bar{r} + \bar{\lambda}_e r_{\text{mod}}, \qquad \rho_i(t) = N_{\text{tis}}\frac{\exp(\log\rho_{\text{adv}}[i] + \eta_{\rho,i}\delta\,m_i(t))}{\sum_{k=0}^{N_{\text{tis}}-1}\exp(\log\rho_{\text{adv}}[k] + \eta_{\rho,k}\delta\,m_k(t))}
$$

其中平均滑动基线更新率为全组织均值 $\bar{\lambda}_e = \frac{1}{N_{\text{tis}}}\sum_i \lambda_{e,i}$；非奖励拍则直接保持 $\rho(t) = \rho_{\text{adv}}$。

### 3.4 Eq 3：流场潮汐驱动零补丁局部可塑性

每一个微步都持续更新双阶突触资格迹 $c_{ij}, e_{ij}$（`NoFluid` 下同样置 $\alpha_{j\to i}=1$）；仅当 `rew_mask_t = 1` 且 `plastic = True` 时，以流体局部相对对数密度膨胀差（或无流体极限的均值中心化激励信号）作为突触后调制场 $g_{\text{field},i}$，直接线性叠加更新潜变量 $z_{ij}$（无任何显式 $W_{\text{cap}}$ 或权重衰减补丁）：

$$
g_{\text{field},i} = \begin{cases} \Delta\log\rho_i - \sum_{k=0}^{N_{\text{tis}}-1}\tilde{K}_{\text{fl}}[i, k]\Delta\log\rho_k, \quad \Delta\log\rho_i = \log\rho_i(t) - \log\rho_{\text{adv}}[i] & (\text{Fluid}) \\ \eta_{\rho,i}\delta\,m_i(t) - \frac{1}{N_{\text{tis}}}\sum_{k=0}^{N_{\text{tis}}-1}\eta_{\rho,k}\delta\,m_k(t) & (\text{NoFluid 极限}) \end{cases}
$$

$$
c_{ij} \leftarrow (1 - \lambda_{e,i})c_{ij} + \lambda_{e,i}\,\alpha_{j\to i}\,\text{src}_{\text{prev},j}, \qquad e_{ij} \leftarrow (1 - \lambda_{e,i})e_{ij} + \lambda_{e,i}\,c_{ij}, \qquad z_{ij} \leftarrow z_{ij} + \eta_{w,i}\,g_{\text{field},i}\,e_{ij}\cdot\mathbf{1}_{\text{rew\_mask}_t = 1}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 固定不可遗传结构常数

| 常数标识符 | 取值 | 物理与协议含义 |
|---|---|---|
| `N_MID` | `48` | 内部空间神经元总数 |
| `ACTION_DIM` (`A`) | `4` | 输出层动作神经元数（`N_TIS = 52`, `N_SRC = 56`） |
| `PORT_DIM` (`P`) | `4` | 感官输入端口数 |
| `N_NUCLEI` (`G`) | `3` 或 `0` | 多核团臂为 `3`，`Uniform_3D_Fluid_Dam` 为 `0` |
| `D_TRIAL` | `6` | 固定单试次微步深度 |
| `TRIALS_PER_ERA` / `N_ERAS` | `150` / `3` | 单时代试次与 Era 数（总 `450` 试 / `2700` 拍） |
| `BPTT_BOOT_TRIALS` | `40` | `BPTTBoot` 组出生前冷启动反传引导试次数（`25` epochs, `lr = 0.10`） |
| Adam-NES 优化配置 | `init_pop=64, evo_gens=40, pop_pairs=16, birth_reps=2` | 初始群围绕中心加 `N(0, 0.30^2)` 扰动；NES 每代 `32` 个镜像候选配 `2` 个出生副本合计 `B = 264`；`sigma_0 = 0.28`, `lr_mu = 0.09`, `lr_sigma = 0.06`, `sigma ∈ [0.03, 1.25]` |

### 4.2 完整基因组逐维编解码明细（覆盖 `48D / 45D / 9D` 全维）

全基因组采用共享工具 `_decode_8_block(block)` 编码每个空间区域的 8 维局部物理量：设 $\sigma(x) = 1/(1+e^{-x})$，第 `0..7` 槽位先算基准 `l_syn`，再通过 `+ 0.02` 偏置严格保证流体核尺度满足数学约束 $l_{\text{field}} > l_{\text{syn}} + 0.02$。反推初始化中心 $\theta_{\text{init}}$ 由 `make_toy_init_center` 给出：

1. **共享全局底盘（第 `0..8` 维，所有实验臂共有；`Uniform_3D_Fluid_Dam` 全长为 `9` 维并在此终止）**：

| 维度索引 | 代码字段名 | 精确解码数学公式（`sig = sigmoid`） | 数值区间 | 初始中心解（解码值） |
|---|---|---|---|---|
| `0` | `z_init_std` | $0.10 + 1.40\,\sigma(g[0])$ | $(0.10, 1.50)$ | `0.50` |
| `1` | `bg.lam_u` | $0.05 + 0.90\,\sigma(g[1])$ | $(0.05, 0.95)$ | `0.65` |
| `2` | `bg.lam_e` | $0.05 + 0.65\,\sigma(g[2])$ | $(0.05, 0.70)$ | `0.28` |
| `3` | `bg.nu` | $0.05 + 0.75\,\sigma(g[3])$ | $(0.05, 0.80)$ | `0.30` |
| `4` | `bg.eta_w` | $0.02 \times 125^{\sigma(g[4])}$ | $(0.02, 2.50)$ | `0.50` |
| `5` | `bg.eta_rho` | $0.02 \times 125^{\sigma(g[5])}$ | $(0.02, 2.50)$ | `0.80` |
| `6` | `bg.l_syn` | $0.08 + 0.22\,\sigma(g[6])$ | $(0.08, 0.30)$ | `0.19` |
| `7` | `bg.l_field` | `bg.l_syn` $+ 0.02 + 0.38\,\sigma(g[7])$ | $(l_{\text{syn}}+0.02,\; l_{\text{syn}}+0.40)$ | `0.35` |
| `8` | `bg.w_scale` | $0.50 + 4.50\,\sigma(g[8])$ | $(0.50, 5.00)$ | `3.00` |

2. **多核团局部参数段（仅 `n_nuclei = 3` 臂拥有，按核团 $g \in \{1, 2, 3\}$ 连续排列；`3D` 每团步长 $13$ 维，共 `9 + 3×13 = 48` 维；`2D` 每团步长 $12$ 维，共 `9 + 3×12 = 45` 维）**：

设第 $g$ 核团起始偏移为 $\text{off}_g = 9 + (g - 1) \cdot (\text{space\_dim} + 10)$：

| 块内偏移 | 全基因索引（`3D` / `2D`） | 代码字段名 | 精确解码数学公式 | 数值区间 | 初始中心解（解码值） |
|---|---|---|---|---|---|
| `0` | $\text{off}_g + 0$ | `nuc[g].mu[0]` ($\mu_{g,x}$) | $\sigma(g[\text{off}_g+0])$ | $(0, 1)$ | `0.50`（`raw = 0.0`） |
| `1` | $\text{off}_g + 1$ | `nuc[g].mu[1]` ($\mu_{g,y}$) | $\sigma(g[\text{off}_g+1])$ | $(0, 1)$ | `0.50`（`raw = 0.0`） |
| `2`（仅 3D） | $\text{off}_g + 2$ | `nuc[g].mu[2]` ($\mu_{g,z}$) | $\sigma(g[\text{off}_g+2])$ | $(0, 1)$ | `0.50`（`raw = 0.0`） |
| $\text{sd}$ | `off+3` (`3D`) / `off+2` (`2D`) | `nuc[g].sigma` | $0.08 + 0.37\,\sigma(g[\text{off}_g+\text{sd}])$ | $(0.08, 0.45)$ | `0.20` |
| $\text{sd}+1$ | `off+4` (`3D`) / `off+3` (`2D`) | `nuc[g].w_mix` | $\exp(\operatorname{clamp}(g[\text{off}_g+\text{sd}+1], -4.0, 4.0))$ | $[e^{-4}, e^4]$ | `1.00`（`raw = 0.0`） |
| $\text{sd}+2$ | `off+5` / `off+4` | `nuc[g].lam_u` | $0.05 + 0.90\,\sigma(\cdot)$ | $(0.05, 0.95)$ | `0.65` |
| $\text{sd}+3$ | `off+6` / `off+5` | `nuc[g].lam_e` | $0.05 + 0.65\,\sigma(\cdot)$ | $(0.05, 0.70)$ | `0.28` |
| $\text{sd}+4$ | `off+7` / `off+6` | `nuc[g].nu` | $0.05 + 0.75\,\sigma(\cdot)$ | $(0.05, 0.80)$ | `0.30` |
| $\text{sd}+5$ | `off+8` / `off+7` | `nuc[g].eta_w` | $0.02 \times 125^{\sigma(\cdot)}$ | $(0.02, 2.50)$ | `0.50` |
| $\text{sd}+6$ | `off+9` / `off+8` | `nuc[g].eta_rho` | $0.02 \times 125^{\sigma(\cdot)}$ | $(0.02, 2.50)$ | `0.80` |
| $\text{sd}+7$ | `off+10` / `off+9` | `nuc[g].l_syn` | $0.08 + 0.22\,\sigma(\cdot)$ | $(0.08, 0.30)$ | `0.19` |
| $\text{sd}+8$ | `off+11` / `off+10` | `nuc[g].l_field` | `nuc[g].l_syn` $+ 0.02 + 0.38\,\sigma(\cdot)$ | $(l_{\text{syn}}+0.02,\; l_{\text{syn}}+0.40)$ | `0.35` |
| $\text{sd}+9$ | `off+12` / `off+11` | `nuc[g].w_scale` | $0.50 + 4.50\,\sigma(\cdot)$ | $(0.50, 5.00)$ | `3.00` |

核团 $g=1, 2, 3$ 具体的 3D 索引段分别为 `[9..21]`、`[22..34]`、`[35..47]`；2D 索引段分别为 `[9..20]`、`[21..32]`、`[33..44]`。全部 `4` 支 `BPTTBoot` 对照臂完全共享对应父臂解码基因，外加非可遗传的出生前 `40` 试次梯度微调。

---

## 5. 核心实测结果、消融控制与诚实边界

全部数值直接提取并核对自 [minimal_flow_toy_results.json](../../evidence/minimal-flow-toy-v1/minimal_flow_toy_results.json)（RTX 4060 Ti，`allow_tf32=False`，全程总壁钟 `222.68 s`）。

### 5.1 硬件编译属性、PyTorch 等价与不变量预检（`verify`）

- **NVRTC 内核寄存器与溢出**：`3D_NoFluid`（`70 regs, 1316B shmem, 0B spill`）、`3D_Fluid_Full` 与 `3D_Fluid_Dam`（同为 `125 regs, 4284B shmem, 0B spill`）、`2D_Fluid_Dam`（`127 regs, 3436B shmem, 0B spill`）。
- **基因不变量与双置换等变性**：所有流场臂 `min_l_field_minus_l_syn = 0.043758..0.062719 > 0`；全臂双端置换偏差 `dual_perm_max_diff = 0.0`；初始 `omit_sensory_acc = 0.2494`（全部臂精确落在四选一随机线）。
- **PyTorch vs CUDA 逐拍数值等价（诚实披露长程 Lyapunov 分歧）**：
  - 在 60 试短程检验中，全部 4 组变体均达成 `hit60_mis = 0`、`logits60_diff <= 3.815e-6`、`z60_diff <= 4.888e-6`；
  - 在完整 `T=2700` 拍检验中，`MultiNuclei_3D_Fluid_Dam`（`hit_mis=0, rew_diff=0.0, w_diff=1.965e-4, z_diff=7.671e-5, mass_drift_max=2.4e-7, min_rho=0.396993`）、`MultiNuclei_2D_Fluid_Dam`（`hit_mis=0, rew_diff=0.0, w_diff=1.383e-5, mass_drift_max=2.4e-7, min_rho=0.188244`）与 `MultiNuclei_3D_NoFluid`（`hit_mis=0, rew_diff=0.0, w_diff=1.669e-6, mass_drift_max=0.0, min_rho=1.0`）全面严格一致；
  - **长程混沌漂移**：`MultiNuclei_3D_Fluid_Full` 因双向 `tanh(u_i)` 流体平流门控具有正 Lyapunov 放大指数，在 `T=2700` 末放大 `fma` 微小舍入至 `logits_diff = 0.005557, z_diff = 1.09418, w_diff = 2.91182, rho_diff = 0.25640, rew_diff = 12.0, hit_mis = 82`（源码明确标注 `t2700_chaotic_lyapunov = true`），但 `mass_drift_max` 仍严守 `2.4e-7`。
- **BPTT 冷启动单组预检（`bptt_boot_verify`）**：4 世界预检耗时 `10.823 s`，`era0_late_acc = 0.335`，`preserved_v_absmax = 6.54471, preserved_rho_dev = 0.97975`。

### 5.2 9 臂留出盲测总表与因果对照（`EVAL_TOY_SEEDS = 201..212`, `n = 12`）

| 实验臂（类型） | `overall_acc` [95% Boot CI] | `e0 / e1 / e2` 末期准确率 | `rev4 / rev8` | `pos / veto` 全程 | 分种子均值 `[s0, s1]` | `omit_sensory` | `no_plasticity` | `shuffled_rewards` |
|---|---|---|---|---|---|---|---|---|
| `MultiNuclei_3D_Fluid_Full` (零BPTT) | `0.24435` `[0.22056, 0.26727]` | `0.23792 / 0.24750 / 0.23125` | `0.24479 / 0.23438` | `0.25713 / 0.23157` | `[0.25426, 0.23444]` | `0.24944` | `0.25000` | `0.24593` |
| `MultiNuclei_3D_Fluid_Dam` (零BPTT) | `0.24972` `[0.23606, 0.26445]` | `0.26167 / 0.20833 / 0.26792` | `0.27083 / 0.24479` | `0.26306 / 0.23639` | `[0.25611, 0.24333]` | `0.24944` | `0.25352` | `0.26074` |
| `MultiNuclei_2D_Fluid_Dam` (零BPTT) | `0.25204` `[0.23745, 0.26597]` | `0.24583 / 0.25208 / 0.23667` | `0.25000 / 0.25781` | `0.23037 / 0.27370` | `[0.24870, 0.25537]` | `0.24944` | `0.25796` | `0.25139` |
| `Uniform_3D_Fluid_Dam` (零BPTT) | `0.24000` `[0.22736, 0.25227]` | `0.22542 / 0.22917 / 0.22833` | `0.22396 / 0.25260` | `0.22907 / 0.25093` | `[0.24944, 0.23056]` | `0.24944` | `0.25213` | `0.23426` |
| `MultiNuclei_3D_NoFluid` (零BPTT) | `0.24856` `[0.23190, 0.26495]` | `0.23708 / 0.25500 / 0.24792` | `0.24479 / 0.21875` | `0.25667 / 0.24046` | `[0.24454, 0.25259]` | `0.24944` | `0.25565` | `0.24426` |
| `MultiNuclei_3D_Fluid_Full_BPTTBoot` | `0.27779` `[0.26133, 0.29482]` | `0.30708 / 0.23542 / 0.29292` | `0.30208 / 0.31510` | `0.28387 / 0.27214` | `[0.26463, 0.29096]` | `0.25061` | `0.27266` | `0.26778` |
| `MultiNuclei_3D_Fluid_Dam_BPTTBoot` | `0.31504` `[0.29192, 0.33460]` | `0.39958 / 0.17042 / 0.38542` | `0.40625 / 0.39323` | `0.29787 / 0.33201` | `[0.33039, 0.29970]` | `0.25061` | `0.41179` | `0.37835` |
| `Uniform_3D_Fluid_Dam_BPTTBoot` | `0.31535` `[0.29517, 0.33466]` | `0.38375 / 0.18417 / 0.38500` | `0.40104 / 0.41406` | `0.29919 / 0.33115` | `[0.29197, 0.33872]` | `0.25061` | `0.30935` | `0.31778` |
| **`MultiNuclei_3D_NoFluid_BPTTBoot`** | **`0.34339`** `[0.32038, 0.36596]` | `0.43458 / 0.13917 / 0.45167` | `0.50521 / 0.49740` | `0.32197 / 0.36513` | `[0.34929, 0.33750]` | `0.25061` | **`0.49370`** | **`0.42642`** |

关键过程与诊断补充：
- 进化训练曲线表明 5 支纯零反传组在 40 代 NES 期间几乎零进步：`train_logs` 显示 `init_best = -0.46833..-0.41333` 与 `final_dev_score = -0.52278..-0.44333` 全部徘徊在随机线附近；
- 在运行期诊断 `diagnostics` 中，9 臂全员保持精确质量守恒（流体组 `mass_drift_max` 均 `<= 1.25e-6`，`min_rho = 0.021..0.286`），但 `BPTTBoot` 组呈现剧烈权重膨胀（如 `Dam_BPTT s1 max_abs_z = 31.7109`, `Full_BPTT s0 v_norm = 1.7561`），且 `inhibited_frac` 升至 `0.2323..0.4239`（零 BPTT 组仅 `0.0161..0.1222`）。

### 5.3 全部 10 项配对统计学对比（$n=12$）与阴性/伪塑性定位

| 配对对比（A vs B） | `overall_acc` 差 | `Cohen d_z` | `p_exact` | `p_holm` | `veto_acc_all` 差（`p_exact`） | `era1_late_acc` 差（`p_exact`） |
|---|---|---|---|---|---|---|
| `3D_Fluid_Full` vs `3D_NoFluid` | `-0.00421` | `-0.0799` | `0.806152` | `1.0` | `-0.00889` (`0.742676`) | `-0.00750` (`0.435547`) |
| `3D_Fluid_Dam` vs `3D_NoFluid` | `+0.00116` | `+0.0233` | `0.953125` | `1.0` | `-0.00407` (`0.892090`) | `-0.04667` (`0.010254`) |
| `3D_Fluid_Dam` vs `3D_Fluid_Full` | `+0.00537` | `+0.0829` | `0.780273` | `1.0` | `+0.00481` (`0.837891`) | `-0.03917` (`0.073242`) |
| `3D_Fluid_Dam` vs `Uniform_3D_Fluid_Dam` | `+0.00972` | `+0.2830` | `0.398926` | `1.0` | `-0.01454` (`0.448242`) | `-0.02083` (`0.379395`) |
| `3D_Fluid_Dam` vs `2D_Fluid_Dam` | `-0.00231` | `-0.0484` | `0.871094` | `1.0` | `-0.03731` (`0.328613`) | `-0.04375` (`0.089844`) |
| `3D_Fluid_Full_BPTTBoot` vs `3D_Fluid_Full` | `+0.03344` | `+0.4970` | `0.119141` | `0.953128` | `+0.04057` (`0.225586`) | `-0.01208` (`0.589844`) |
| **`3D_Fluid_Dam_BPTTBoot` vs `3D_Fluid_Dam`** | **`+0.06532`** | **`+1.3522`** | **`0.001953`** | **`0.01953`** | **`+0.09562`** (`0.006348`) | `-0.03792` (`0.105957`) |
| `3D_Fluid_Dam_BPTTBoot` vs `Uniform_Dam_BPTTBoot` | `-0.00030` | `-0.0062` | `0.990723` | `1.0` | `+0.00085` (`0.978027`) | `-0.01375` (`0.636719`) |
| `3D_Fluid_Dam_BPTTBoot` vs `3D_NoFluid_BPTTBoot` | `-0.02835` | `-0.4685` | `0.130371` | `0.953128` | `-0.03313` (`0.239258`) | `+0.03125` (`0.295898`) |
| **`3D_Fluid_Dam_BPTTBoot` vs `3D_Fluid_Full_BPTTBoot`** | **`+0.03725`** | **`+1.0460`** | **`0.007812`** | `0.070308` | `+0.05987` (`0.061523`) | **`-0.06500`** (`0.020508`) |

**诚实边界与证伪结论**：
1. **彻底否证“纯零反传 + 潮汐流场可塑性”在此原型上的有效信用分配**：5 支纯零反传局部进化臂全员严守 `0.2400..0.2520` 四分类随机底线，证明在无外置对齐骨架及缺乏明确突触后局部错误信号（仅仅依靠未中心化正活性 $m_i$ 与对称密度排斥引起的 $\Delta\log\rho$ 差）时，三方程流体潮汐无法解出跨延迟与非单调抑止信用分配。
2. **拆穿 `BPTTBoot` 的伪在线学习假象（两项致命证据）**：① 开启 `BPTTBoot` 后虽抬升总分至 `0.2778..0.3434`（且 `Dam` 显著优于 `Full` 证明只抑阻不推开有助保留信息），但关闭全部流场的 **`MultiNuclei_3D_NoFluid_BPTTBoot` 名义反超全部流场组（`0.34339` vs `0.31504`）**，且 **`Uniform` 与 `MultiNuclei` 完全无差（`-0.00030, p=0.991`）**；② 全部 `BPTTBoot` 组在 **Era 1（首次切换到陌生奇排列规则）骤降到 `0.139–0.235`（远低于 `0.25` 随机猜测）**，且在彻底冻结生内塑性的 **`no_plasticity` 控制下反常暴涨并保持 `0.3094–0.4937`、`shuffled_rewards` 保持 `0.3178–0.4264`**——直接证明增益绝大部分来自前 40 试 BPTT 记忆下的初始 `r0` 规则骨架，而该玩具突触规则不仅没能在线学会新规则 `r1`，反而因生内盲目漂移破坏了原有 `r0` 初权重。该阴性定位直接促使主线研究完全放弃 `BPTTBoot` 与 $\Delta\log\rho$ 潮汐信用分配，转向在严格无先验的 `mirror_b4 / mirror_s_long` 上重构无反传突触机制（[kernel-fluid-prototype.md](kernel-fluid-prototype.md)、[highres-fluid-3d.md](highres-fluid-3d.md)）。

---

## 6. 完整可复现命令与验证门禁

1. **硬件预检与逐拍/双端置换验证（`--verify`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
   ```
   验收门禁：输出 `zero_spill`（`local_spill_bytes = 0`）、`min_l_field_minus_l_syn > 0`、`dual_perm_max_diff = 0.0`、`omit_sensory_acc ≈ 0.25`、`hit60_mis = 0` 与 `Dam/NoFluid` 全 2700 拍 `hit_mis = 0`。

2. **从零端到端完整复现 9 臂试验并写盘**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --run --device cuda --out data/minimal-flow-toy/minimal_flow_toy_results.json
   ```
   对应默认超参：`N_mid=48, D_trial=6, evo_gens=40, init_pop=64, pop_pairs=16, birth_reps=2, eval_reps=2, seeds=(0,1)`（RTX 4060 Ti 实测耗时 `~222.68 s`）。

3. **纯 CPU 离线单元与证据完整性校验**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py
   ```
   预期产物校验：[minimal_flow_toy_results.json](../../evidence/minimal-flow-toy-v1/minimal_flow_toy_results.json)（`79,197` 字节，SHA-256 `c61a284d6baec748b77e1c04702e2d96f1c13a39cdc206c10e28d4b28c57e190`）。
