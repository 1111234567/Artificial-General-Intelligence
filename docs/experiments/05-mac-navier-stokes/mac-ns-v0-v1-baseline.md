# MAC Navier-Stokes 前导消融与第一代流体基线：$\bar{h}$ 去中心化、图 FVM 与 $8\times 8\times 8$ 交错网格求解器（V0–V1 / 2026-12-06）

## 1. 实验定位、研究问题与源码/证据映射

**V0–V1 阶段**处于 `mirror_s_long` 长程时空流体神经图演化研究的主线起点（位于减法层流基准 [laminar-fluid-18d-v1](../../evidence/laminar-fluid-18d-v1/README.md) 之后、高吞吐开环三臂受控实验 [V2](mac-ns-v2-open-loop.md) 之前），重点回答三个依次递进的底层机理问题：

1. **V0 神经调制去中心化问题**：在半周期层流 18D 组织网络中（仅正交单向轴突输出 $h_i^+ = \max(0, \tanh(u_{\text{eff},i}))$），仅靠体细胞抑制端负加权资格迹（$s_i = h_i^+ - \beta_{\text{neg}} h_i^-$）在后半程几乎无法维持正负分界，导致深层权值衰减、后半区断流与负抑制通道丢失。直接引入慢滑移均值去中心化 $s_i = h_i^+ - \bar{h}_i$（`hbar_only`）、分位数中心化（`hbar_qctr`），抑或直接放开全双极轴突传输 $\tilde{h}_i = \tanh(u_{\text{eff},i})$（`bipolar_raw` / `bipolar_sym_th`），究竟哪条路径才能真正打开三阶段可塑性适应通道？
2. **V1 不可压/弱可压压强—速度流体介入问题**：在验证 `hbar_only` 有效后，将无压强无散度约束的局部邻域层流替换为受物理守恒与 Helmholtz 压强投影约束的流场（图有限体积 NS `ns_bleed_hbar` vs 欧拉 $8\times 8\times 8$ 交错 MAC 网格频谱 NS `ns_mac_hbar`），能否首次将 `mirror_s_long` 三阶段长流的 `Eval 2400` 平均净回报 `overall_return` 推过零线并突破 $53\%$ 提交准确率？
3. **可塑性门控因果检验（`vhat` vs `decoupled`）**：通过比较依赖流体速度模长的三因素可塑性门控（$g_{\text{flow},i} = \|\mathbf{v}_i\| / \sqrt{\|\mathbf{v}_i\|^2 + v_{\text{sat,pl}}^2}$）与完全解耦流速的可塑性门控（`decoupled`），检验流速大小是否参与真实学习调制。

### 历史源码与冻结证据映射（含严格溯源边界声明）

> [!NOTE]
> **历史源码溯源边界声明**：V0 阶段独立早期的演化脚本（`neg_weight_shade_ablation`、`bipolar_tanh_shade`）以及 V1 图有限体积（Graph FVM）运行脚本（`ns_bleed_hbar`）均属于早期一次性实验脚本，当前工作区 `experiments/` 目录已不再保留这些独立命令行入口文件。为严守“不凭空猜补”的核验准则，本文档对 V0 与 V1 的数学描述、参数编解码与实测数据严格源自：
> 1. 仓库内冻结归档的四份完整 JSON 实测证据与总览说明；
> 2. 工作区现存共用底层 CUDA / 遗传模块：[laminar_fluid_kernel.py](../../../experiments/genomic_agent/laminar_fluid_kernel.py)（V0 层流基线核函数与体细胞状态更新）、[highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py)（V0 18D 自然域基因组初始化中心与解码结构）；
> 3. 完整保留在 [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py) 第 3194–3672 行中的 `_get_old_logic_t4_baseline_kernel`（即 `old_mac_t4_base` 核函数），该核函数以一字不改的物理逻辑与数值实现保留了 V1 阶段 $8\times 8\times 8$ MAC Navier-Stokes 求解器；
> 4. 对已不在工作区的 V1 图 FVM（`ns_bleed_hbar`）具体内部离散通量公式，本文仅如实报告其冻结 JSON 中保存的 `fvm_checks` 数学守恒误差、经实测数值反向核验通过的 `raw_genome -> decoded_genome` 精确映射以及盲测/控制实测数值，**绝不臆测还原缺失脚本的未见代码实现**。

| 模块 / 证据文件 | 角色与精确映射范围 | 字节数 / 关键位置 | 链接 |
|---|---|---|---|
| `docs/evidence/mac-ns-fluid-v1/README.md` | V0–V6 主线证据总索引与 SHA-256 校验清单 | 全文 204 行 | [证据包 README](../../evidence/mac-ns-fluid-v1/README.md) |
| `neg_weight_shade_ablation_results.json` | V0 前导三臂（`control_bneg` / `hbar_only` / `hbar_qctr`）完整预检、18D 基因、盲测、配对统计与深度剖面 | `46,367 B` | [neg_weight_shade_ablation_results.json](../../evidence/mac-ns-fluid-v1/neg_weight_shade_ablation_results.json) |
| `bipolar_tanh_shade_results.json` | V0 前导双极对照（`bipolar_raw` / `bipolar_sym_th`）完整预检、18D 基因、盲测与对照 | `41,410 B` | [bipolar_tanh_shade_results.json](../../evidence/mac-ns-fluid-v1/bipolar_tanh_shade_results.json) |
| `ns_bleed_hbar_results.json` | V1 图 FVM NS + $\bar{h}$（`ns_hbar_vhat` / `ns_hbar_decoupled`）19D 盲测、FVM 预检与奖赏平移审计 | `46,106 B` | [ns_bleed_hbar_results.json](../../evidence/mac-ns-fluid-v1/ns_bleed_hbar_results.json) |
| `ns_mac_hbar_results.json` | V1 MAC NS + $\bar{h}$（`mac_ns_hbar_vhat` / `mac_ns_hbar_decoupled`）20D 盲测、频谱预检与网格流场诊断 | `63,604 B` | [ns_mac_hbar_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_hbar_results.json) |
| `laminar_fluid_kernel.py` | V0 `control_bneg` 层流向量场与突触递推参考内核 | 第 1–900 行 | [laminar_fluid_kernel.py](../../../experiments/genomic_agent/laminar_fluid_kernel.py) |
| `highres_fluid_genetics.py` | 18D 自然域初始化中心、SHADE 工具函数及 `z_init_std` 公式 | 第 117–215、762–800 行 | [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py) |
| `mac_ns_v2_abc.py` | 完整保留 V1 $8\times 8\times 8$ MAC NS 求解器 `old_mac_t4_base`（Step A–E 与双端置换工具） | 第 3194–3672 行 | [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py#L3194-L3672) |
| 核心设计总览与术语表 | 系统总体设计哲学、物理尺度、参数术语规范 | 全局基准 | [design.md](../../design.md) / [graph-parameter-terms.md](../../graph-parameter-terms.md) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_s_long` 任务流生成与无标签三时代结构

所有 V0 与 V1 实验均运行于无外部时代 ID 泄露的三时代非平稳分类任务流 `mirror_s_long`（源码构造参见 [`StructuredRevisitWorld` / `spatial_local_probe.py`](../../../experiments/genomic_agent/spatial_local_probe.py) 与 [`world.py`](../../../experiments/genomic_agent/world.py)）。每个测试世界（world seed）拥有感官端口数 $P = 16$、动作输出端口数 $A = 4$ 与隐藏中间层神经元 $N_{\text{mid}} = 192$（组织单元总数 $N_{\text{tis}} = N_{\text{mid}} + A = 196$，总源节点数 $N_{\text{src}} = P + N_{\text{tis}} = 212$），固定扇入 $K_{\text{SYN}} = 32$，**严格禁止任何感官直连动作捷径**（`s_to_m_shortcuts = 0`）。

在每个试次（trial）$k \in \{0, 1, \dots, 3 \cdot L_{\text{era}} - 1\}$，环境独立采样 3 个核心语义双极符号 $c_1, c_2, c_3 \stackrel{\text{i.i.d.}}{\sim} \{-1, +1\}$、4 个干扰比特 $d_0, d_1, d_2, d_3 \stackrel{\text{i.i.d.}}{\sim} \{-1, +1\}$ 以及高维加性高斯观测噪声 $\boldsymbol{\epsilon}_k \sim \mathcal{N}(\mathbf{0}, 0.05^2 I_{16})$：

- **规范感官向量** $\tilde{\mathbf{x}}_k \in \mathbb{R}^{16}$ 由 4 组 4-端口块拼接加上噪声构成：
  - 索引 `0..3`：$(c_1, -c_1, c_1, -c_1)$；
  - 索引 `4..7`：$(c_2, -c_2, c_2, -c_2)$；
  - 索引 `8..11`：$(c_3, -c_3, c_3, -c_3)$；
  - 索引 `12..15`：$(d_0, d_1, d_2, d_3)$；
  - 随后对每个世界施加固定的端口置换 $\pi_P \in \mathfrak{S}_{16}$，得到实际输入 $\mathbf{x}_k = \pi_P(\tilde{\mathbf{x}}_k + \boldsymbol{\epsilon}_k)$。
- **XOR-双线性潜类与无标签三时代切换 `r0 -> r1 -> r0`**：
  - 潜类索引由 $\text{cls}_k = 2 \cdot \mathbb{I}(c_1 c_2 > 0) + \mathbb{I}(c_2 c_3 > 0) \in \{0, 1, 2, 3\}$ 定义；
  - 规则表 $r_0: \{0,1,2,3\} \to \{0,1,2,3\}$ 为基线双射，而规则表 $r_1$ 强制满足严格错排条件（derangement）：$\forall c \in \{0,1,2,3\},\ r_1[c] \neq r_0[c]$；
  - 训练与标准评估流使用 $L_{\text{era}} = 1200$（总试次 $T = 3600$，`Eval 1200`）；长程泛化评估流使用 $L_{\text{era}} = 2400$（总试次 $T = 7200$，`Eval 2400`）。在 $k = L_{\text{era}}$ 与 $k = 2 L_{\text{era}}$ 处切换规则，但**没有任何外部指示信号、重置脉冲或时代编号输入智能体或流体场**。
- **单步提交与奖赏协议**：每个试次均有 `rdy = 1`，智能体必须经过内部 $D$ 个快速计算微步 $\tau \in \{0, \dots, D-1\}$ 后输出动作 $a_k = \arg\max_{a \in \{0,1,2,3\}} u_{\text{eff}, N_{\text{mid}}+a}^{(D-1)}$。标准设定下 `r_hit = +1.0`、`r_miss = -1.0`、`r_off = 0.0`（均值为 $\pm 1$ 二分回报 `overall_return = 2 * commit_acc - 1`）。

### 2.2 V0/V1 演进参数规模、种子隔离与评测体系

V0 与 V1 全部四组冻结 JSON 实验在 `NVIDIA GeForce RTX 4060 Ti` 上执行（各臂独立进化 `train_seed = 0`）：

1. **SHADE 演化配置**：种群规模 `n_pop = 48`、进化代数 `evo_gens = 60`、每代动态开发集世界数 `n_dev = 4`（动态种子规则 `DYN_DEV_BASE + train_seed*1_000_000 + gen_idx*max(32, n_dev) + w`）。与 V2–V4 的末 $25\%$ 遮罩不同，V0/V1 早期单种子演化以开发集/验证集全流回报（`final_val_dev_score` 对齐 `overall_return`）作为选择依据；每微步上限受早期的 `D` 钳位约束 $D \in [2, 128]$ 限制。
2. **留出盲测集与统计学检验**：最终冠军个体在严格未见过的 `EVAL_WORLD_SEEDS = 5201..5220`（$n = 20$ 个独立世界 × `eval_reps = 4` 次独立随机体细胞初始化 `birth_seeds`）上评估 `Eval 1200`（$3600$ 试次）与 `Eval 2400`（$7200$ 试次）。组间差异通过 $n = 20$ 留出世界的**双尾精确配对置换检验**（`p_exact`）、配对 Cohen's $d_z$ 与 bootstrap $95\%$ 置信区间刻画。
3. **三道物理/因果底线检验**：
   - **去可塑性对照（`no_plasticity`, `reps=2`）**：冻结全部突触可塑性更新（$\eta_w = 0$），检验随机初始流形能否靠记忆/泄漏捷径作弊；
   - **奖赏置乱对照（`shuffled_reward`, `reps=2`）**：打乱奖赏流时间对应关系，检验是否存在非因果奖励窃取；
   - **奖赏平移不变性审计（V1 `reward_offset_audit`）**：在 `offset = 0.00`, `-0.05`（代谢税）, `+0.50` 与固定 $\lambda_r = 0.05$ 下检验 $\delta_k = r_{\text{eff}} - \bar{r}$ 基线减去机制对常值偏移的抵消能力。

---

## 3. 完整数学公式体系（严格对照源码核验）

### 3.1 空间拓扑构型与突触几何初始化

V0 与 V1 的组织空间与 $8\times 8\times 8$ MAC 流体网格均嵌入在 $x$-有界、$y/z$-周期的环面柱体域 $\Omega_{\text{cyl}} = [0, 1]_x \times \mathbb{T}^2_{y,z}$ 中：
- **输入输出固定格点**：$P = 16$ 个感官源位于 $x=0$ 平面 $4\times 4$ 均匀格点 $((i_y + 0.5)/4,\ (i_z + 0.5)/4)$；$A = 4$ 个动作汇位于 $x=1$ 平面 $2\times 2$ 均匀格点 $((i_y + 0.5)/2,\ (i_z + 0.5)/2)$；$N_{\text{mid}} = 192$ 个中间神经元均匀随机分布于 $[0, 1]^3$（禁用 `S -> M` 直连与自环）。
- **环面最小镜像位移与有向单位方向向量**：对突触连接 $j \to i$，定义差向量 $\mathbf{d}_{ji} = \operatorname{wrap}_{y,z}(\mathbf{p}_i - \mathbf{p}_j)$（其中 $y,z$ 分量周期折返至 $[-0.5, 0.5]$），距离平方 $r_{ji}^2 = \|\mathbf{d}_{ji}\|_2^2$，方向单位向量 $\hat{\mathbf{u}}_{ji} = \mathbf{d}_{ji} / \max(\|\mathbf{d}_{ji}\|_2, 10^{-8})$，并以 16-bit 定点数压缩存储（$u_{4,\text{val}} = \operatorname{round}(\operatorname{clip}(\hat{u}, -1, 1)\times 32767)$）。

基于局部长度尺度基因 $l_{\text{syn}}$ 与初始权重尺度因子 $w_{\text{scale}}, z_{\text{init,std}}$，前 $K_{\text{SYN}} = 32$ 条传入突触的静态几何核与初始权重按如下公式构建（对照 `laminar_fluid_kernel.py` 与 `highres_fluid_genetics.py:173`）：

$$
k_{\text{syn}, ir} = \frac{\exp\!\left(-\dfrac{r_{j(i,r), i}^2}{2\, l_{\text{syn}}^2}\right)}{\sqrt{\sum_{s=1}^{K_{\text{SYN}}} \exp\!\left(-\dfrac{r_{j(i,s), i}^2}{l_{\text{syn}}^2}\right) + 10^{-8}}}, \qquad W_{ir}^{(0)} = w_{\text{scale}} \tanh\!\left(z_{ir} \cdot z_{\text{init,std}}\right), \qquad z_{ir} \sim \mathcal{N}(0, 1)
$$

其中 $z_{\text{init,std}} = \frac{1}{2}\ln\!\left(1 + \frac{2}{\text{headroom}}\right)$ 与 $w_{\text{scale}} = \sigma_{w0}(1 + \text{headroom})$ 满足精确恒等式 $w_{\text{scale}} \tanh(z_{\text{init,std}}) = \sigma_{w0}$（直接对应 `highres_fluid_genetics.py:1169` 的数学校验）。

### 3.2 流体定向波束门控与 V0 激活/迹线三路消融方程

在微步 $\tau \in \{0, \dots, D-1\}$ 处，神经元 $i$ 根据其位置处采样到的三维流体速度 $\mathbf{v}_i^{(\tau)}$ 沿入射突触方向 $\hat{\mathbf{u}}_{ir}$ 进行各向异性指数聚束（在 V0 `laminar_fluid_kernel.py` 与 V1 `old_mac_t4_base` 中，速度饱和常数均硬编码固定为 $v_{\text{sat}}^2 = 1.0$，并利用 $m_i = \max_r(\mathbf{v}_{\text{scale}, i} \cdot \hat{\mathbf{u}}_{ir})$ 在 $|c_\alpha| > 25$ 或动作层进行数值稳定消峰）：

$$
\mathbf{v}_{\text{scale}, i}^{(\tau)} = \frac{c_\alpha}{\sqrt{\|\mathbf{v}_i^{(\tau)}\|_2^2 + 1.0}}\,\mathbf{v}_i^{(\tau)}, \qquad \hat{e}_{ir}^{(\tau)} = \exp\!\left(\mathbf{v}_{\text{scale}, i}^{(\tau)} \cdot \hat{\mathbf{u}}_{ir} - m_i\right), \qquad a_{\text{norm}, i}^{(\tau)} = \sqrt{\sum_{r=1}^{K_{\text{SYN}}} \left(k_{\text{syn}, ir}\,\hat{e}_{ir}^{(\tau)}\right)^2 + \epsilon_a}
$$

随后计算突触后膜电位 $u_i^{(\tau+1)}$ 与有效驱动 $u_{\text{eff}, i}^{(\tau+1)} = u_i^{(\tau+1)} + \theta_i^{(\tau)}$。V0 前导消融在**激活函数与可塑性前迹线** $s_i^{(\tau)}$ 上对比了四个核心公式分支（源码对照 `laminar_fluid_kernel.py:1204-1208` 与 `old_mac_t4_base` 第 3440–3457 行）：

$$
u_i^{(\tau+1)} = (1 - \lambda_u)\,u_i^{(\tau)} + \frac{\lambda_u}{a_{\text{norm}, i}^{(\tau)}} \sum_{r=1}^{K_{\text{SYN}}} k_{\text{syn}, ir} W_{ir} \hat{e}_{ir}^{(\tau)} h_{j(i,r)}^{(\tau)}, \qquad \theta_i^{(\tau+1)} = (1 - \lambda_\theta)\,\theta_i^{(\tau)} + \eta_\theta \left(h_{\text{target}} - h_i^{+(\tau+1)}\right)
$$

$$
\begin{cases}
\text{V0 } \mathtt{control\_bneg}: & h_i^+ = \max(0, \tanh u_{\text{eff}, i}),\quad h_i^- = \max(0, -\tanh u_{\text{eff}, i}),\quad s_i = h_i^+ - \beta_{\text{neg}} h_i^- \\
\text{V0/V1 } \mathtt{hbar\_only / V1}: & h_i^+ = \max(0, \tanh u_{\text{eff}, i}),\quad \bar{h}_i^{(\tau+1)} = (1 - \lambda_{\bar{h}})\bar{h}_i^{(\tau)} + \lambda_{\bar{h}} h_i^+,\quad s_i = h_i^+ - \bar{h}_i^{(\tau)} \\
\text{V0 } \mathtt{bipolar\_raw}: & \text{突触传播直接使用 } \tilde{h}_i = \tanh(u_{\text{eff}, i}) \in (-1, 1) \text{（不作半波 ReLU 截断）}
\end{cases}
$$

随后更新两级资格迹 $c_{ir}^x, c_{ir}^y$，并在试次提交时刻 $\tau = D-1$ 根据奖赏基准预测误差 $\delta_k = r_{\text{eff}} - \bar{r}$（$\bar{r} \leftarrow (1-\lambda_r)\bar{r} + \lambda_r r_{\text{eff}}$）与有界饱和学习率 $\eta_{w,\text{eff},i}$ 完成权重更新（`vhat` 臂耦合流速与 $v_{\text{sat,pl}} = 1.0$；`decoupled` 臂固定 $g_{\text{flow},i} = 1$）：

$$
c_{ir}^x \leftarrow (1 - \lambda_c)\,c_{ir}^x + \lambda_c s_i \frac{\hat{e}_{ir}^{(\tau)}}{a_{\text{norm}, i}^{(\tau)}} h_{j(i,r)}^{(\tau)}, \qquad c_{ir}^y \leftarrow (1 - \lambda_e)\,c_{ir}^y + \lambda_e c_{ir}^x
$$

$$
\eta_{w,\text{eff}, i} = \eta_w \left[(1 - \beta_{\text{flow,pl}}) + \beta_{\text{flow,pl}}\frac{\|\mathbf{v}_i^{(D-1)}\|_2}{\sqrt{\|\mathbf{v}_i^{(D-1)}\|_2^2 + 1.0}}\right], \qquad \Delta_{\text{rew}} = \delta_k\, c_{ir}^y
$$

$$
W_{ir}^{\text{new}} = W_{ir}\,e^{-\eta_{w,\text{eff},i}|\Delta_{\text{rew}}|} + w_{\text{scale}}\operatorname{sgn}(\Delta_{\text{rew}})\left(1 - e^{-\eta_{w,\text{eff},i}|\Delta_{\text{rew}}|}\right)
$$

### 3.3 V0 层流向量场 vs V1 $8\times 8\times 8$ 交错 MAC Navier-Stokes 频谱方程

**V0 无压强层流场（`laminar_fluid_kernel.py`）**：直接在突触图上做粘性邻域平滑与神经推力/多孔阻尼混合，完全不求解 $\nabla \cdot \mathbf{v} = 0$ 或压强泊松方程：

$$
\bar{\mathbf{v}}_i = \frac{(1 - \mu_{\text{visc}})\mathbf{v}_i + \mu_{\text{visc}}\sum_r \hat{k}_{ir}\mathbf{v}_{j(i,r)}}{(1 - \mu_{\text{visc}}) + \mu_{\text{visc}}\sum_r \hat{k}_{ir}}, \qquad d_i = \max(0, -c_{f,+}) h_i^+ + \max(0, -c_{f,-}) h_i^-, \qquad p_i = \max(0, c_{f,+}) h_i^+ + \max(0, c_{f,-}) h_i^-
$$

$$
\mathbf{v}_i^{\text{new}} = (1 - \nu)\,e^{-d_i}\,\bar{\mathbf{v}}_i + p_i \sum_{r=1}^{K_{\text{SYN}}} \hat{k}_{ir} |h_{j(i,r)}| \hat{\mathbf{u}}_{ir}
$$

**V1 $8\times 8\times 8$ 交错 MAC Navier-Stokes 频谱求解器（`old_mac_t4_base`, `mac_ns_v2_abc.py:3194-3672`）**：网格步长 $h = 1/8 = 0.125$（$h^{-1} = 8, h^{-2} = 64$），物理体积力为 $0$，改为**开环感官壁压强泵源**（在每个周期仅执行 1 次或每微步把 $P=16$ 端口的 $|\text{obs}|$ 三线性 P2G 散布至 `sh_sp_grid`）。首先以半拉格朗日回溯平流（`x` 边界钳位 $[0,1]$，`y/z` 周期回卷 `wrap01`）得到 $\mathbf{v}^{\text{adv}}$，再通过沿 $z/y$ 实正交周期傅里叶变换 `Q_per` 及沿 $x$ 的正弦/余弦正交变换（`vx` 用 $7\times 7$ `Q_dst1` 强制不可穿透壁边界 $v_x|_{x=0,1}=0$；`vy, vz, p` 用 $8\times 8$ `Q_dct2`）隐式衰减粘滞与时间阻尼 $\nu$：

$$
\lambda_D(m) = 256\sin^2\!\left(\frac{\pi m}{16}\right)\ (m=1..7),\quad \lambda_N(m) = 256\sin^2\!\left(\frac{\pi m}{16}\right)\ (m=0..7),\quad \lambda_P(k) = 256\sin^2\!\left(\frac{\pi k_{\text{per}}}{8}\right),\ k_{\text{per}}=[0,1,1,2,2,3,3,4]
$$

$$
\hat{v}_x^*(m, k_y, k_z) = \frac{1 - \nu}{1 + \mu_{\text{visc}}\big(\lambda_D(m) + \lambda_P(k_y) + \lambda_P(k_z)\big)}\,\hat{v}_x^{\text{adv}}, \qquad \hat{v}_{y,z}^*(m, k_y, k_z) = \frac{1 - \nu}{1 + \mu_{\text{visc}}\big(\lambda_N(m) + \lambda_P(k_y) + \lambda_P(k_z)\big)}\,\hat{v}_{y,z}^{\text{adv}}
$$

逆变换回物理空间后，V1 `old_mac_t4_base` 在物理网格单元上计算压强源注入 $p^* = (1 - \gamma_p) p + c_{\text{in}} S_p$ 与交错差分散度 $d_{i_x,i_y,i_z} = 8\big[(v^*_{x,i_x+1}-v^*_{x,i_x}) + (v^*_{y,i_y+1}-v^*_{y,i_y}) + (v^*_{z,i_z+1}-v^*_{z,i_z})\big]$，再次正交变换至频域执行双分支刚度 Helmholtz 投影（令 $\lambda_{\text{tot}} = \lambda_N(k_x) + \lambda_P(k_y) + \lambda_P(k_z)$）：

$$
\hat{q}(k_x, k_y, k_z) =
\begin{cases}
\dfrac{\hat{p}^* - c_s \hat{d}}{1 + c_s^2 \lambda_{\text{tot}}} \quad (\text{若 } k=(0,0,0) \text{ 则 } \hat{q}_0 = \hat{p}^*_0), & c_s \le 1 \\[6pt]
\dfrac{\hat{p}^*/c_s - \hat{d}}{c_s^{-2} + \lambda_{\text{tot}}} \quad (\text{若 } k=(0,0,0) \text{ 则 } \hat{q}_0 = 0), & c_s > 1
\end{cases}
$$

逆变换回物理空间后，设梯度步长 $g_{\text{sc}} = \min(c_s, 1)$，按交错差分更新速度（$v_x|_{i_x=0} = 0$ 保持不变）并在 $c_s > 1$ 分支恢复压强均值偏移：

$$
v^{\text{new}} = v^* - 8\,g_{\text{sc}}\,\nabla_{\text{MAC}} q, \qquad p^{\text{new}} = \begin{cases} q, & c_s \le 1 \\ q/c_s + \hat{p}^*_{\text{DC}} / \sqrt{512}, & c_s > 1 \end{cases}
$$

最后通过三线性 G2P 从网格（`px` 钳位至 $[0.0625, 0.9375]$，`py, pz` 周期回卷）回采速度给全部 $N_{\text{tis}} = 196$ 个神经元。

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 共同固定结构常数与 V0/V1 基因组编解码对照

所有 V0 与 V1 基因组在 `Block 0 (0..6)` 与 `Block 1 (7..12)` 上完全对齐（共 13 维，唯一演化分歧位于索引 `11` 及尾部流体块）。设通用变换为 $\sigma(x) = (1 + e^{-x})^{-1}$、`logit(p)` $= \ln(\operatorname{clip}(p, 10^{-4}, 0.9999)/(1-\operatorname{clip}(p, 10^{-4}, 0.9999)))$、试验态单拍等效衰减转换函数为 $\tau_{\text{step}}(x, D) = 1 - (1 - \operatorname{clip}(x, 10^{-6}, 1-10^{-6}))^{1/D}$：

| 索引 | 基因名 | 解码公式（经全部 9 个 V0/V1 JSON 以 $\le 10^{-6}$ 误差程序化逆算核验） | 18D V0 (`highres_fluid_genetics.py`) 初始化中心 | 所属实验组适用性 |
|---:|---|---|---|---|
| `0` | `d_ticks` | $D = \operatorname{clip}(\operatorname{round}(\exp(g_0)),\ 2,\ 128) \in \mathbb{Z}$ | $\ln(20.0)$ | V0 (18D), V1 FVM (19D), V1 MAC (20D) |
| `1` | `sigma_w0` | $\sigma_{w0} = \exp(g_1)$ | $\ln(1.30)$ | 同上 |
| `2` | `lam_u` | $\lambda_u = \sigma(g_2)$ | $\operatorname{logit}(0.60)$ | 同上 |
| `3` | `h_target` | $h_{\text{target}} = \exp(g_3)$ | $\ln(0.05)$ | 同上 |
| `4` | `eta_th_trial` | $\eta_{\theta,\text{trial}} = \exp(g_4),\quad \eta_\theta = \eta_{\theta,\text{trial}} / D$ | $\ln(0.035)$ | 同上 |
| `5` | `lam_th_trial` | $\lambda_{\theta,\text{trial}} = \sigma(g_5),\quad \lambda_\theta = \tau_{\text{step}}(\lambda_{\theta,\text{trial}}, D)$ | $\operatorname{logit}(0.01)$ | 同上 |
| `6` | `l_syn` | $l_{\text{syn}} = \max(10^{-6}, \exp(g_6))$ | $\ln(0.60)$ | 同上 |
| `7` | `headroom` | $H = \max(10^{-12}, \exp(g_7)),\quad w_{\text{scale}} = \sigma_{w0}(1+H),\quad z_{\text{init,std}} = \frac{1}{2}\ln(1 + \frac{2}{H})$ | $\ln(3.00)$ | 同上 |
| `8` | `lr_abs` | $\text{lr}_{\text{abs}} = \exp(g_8),\quad \eta_w = \text{lr}_{\text{abs}} / \max(w_{\text{scale}}, 10^{-20})$ | $\ln(0.50)$ | 同上 |
| `9` | `lam_c_trial` | $\lambda_{c,\text{trial}} = \sigma(g_9),\quad \lambda_c = \tau_{\text{step}}(\lambda_{c,\text{trial}}, D)$ | $\operatorname{logit}(0.75)$ | 同上 |
| `10` | `lam_e_trial` | $\lambda_{e,\text{trial}} = \sigma(g_{10}),\quad \lambda_e = \tau_{\text{step}}(\lambda_{e,\text{trial}}, D)$ | $\operatorname{logit}(0.55)$ | 同上 |
| `11` | `beta_neg` / `lam_hbar_trial` | **`control_bneg` & `bipolar_*`**: $\beta_{\text{neg}} = g_{11} \in \mathbb{R}$；**其余 V0 `hbar_*` 与全部 V1**: $\lambda_{\bar{h},\text{trial}} = \sigma(g_{11}),\ \lambda_{\bar{h}} = \tau_{\text{step}}(\lambda_{\bar{h},\text{trial}}, D)$（JSON 中亦同时映射键 `beta_neg`） | `1.0`（`control_bneg`） | 分支复用维 |
| `12` | `lam_r` | $\lambda_r = \sigma(g_{12})$ | $\operatorname{logit}(0.06)$ | V0 (18D), V1 FVM (19D), V1 MAC (20D) |

### 4.2 尾部流体参数块全表（V0 18D vs V1 FVM 19D vs V1 MAC 20D）

| 阶段 / 维度 | 索引 | 参数键 | 精确解码公式（从冻结 JSON `raw_genome -> decoded_genome` 实测反演验证） | 物理意义 / 初始化或固定约束 |
|---|---:|---|---|---|
| **V0 (18D)** | `13` | `nu` | $\nu = \sigma(g_{13})$ | 流速保留衰减补率（中心 $\operatorname{logit}(0.35)$） |
| **V0 (18D)** | `14` | `mu_visc` | $\mu_{\text{visc}} = \sigma(g_{14})$ | 邻域层流粘性混合系数（中心 $\operatorname{logit}(0.50)$） |
| **V0 (18D)** | `15` | `c_f_pos_ss` | $c_{f,+,\text{ss}} = g_{15} \in \mathbb{R},\quad c_{f,+} = \nu \cdot c_{f,+,\text{ss}}$ | 活跃态 $h^+$ 驱动/阻尼强度（中心 `1.50`） |
| **V0 (18D)** | `16` | `c_f_neg_ss` | $c_{f,-,\text{ss}} = g_{16} \in \mathbb{R},\quad c_{f,-} = \nu \cdot c_{f,-,\text{ss}}$ | 抑制态 $h^-$ 驱动/阻尼强度（中心 `0.00`） |
| **V0 (18D)** | `17` | `c_alpha` | $c_\alpha = g_{17} \in \mathbb{R}$ | 有符号定向聚束系数（中心 `0.55`） |
| **V1 FVM (19D)** | `13` | `nu` | $\nu = \sigma(g_{13})$ | 流速衰减率 |
| **V1 FVM (19D)** | `14` | `gamma_p` | $\gamma_p = \sigma(g_{14})$ | 压强泄漏率 |
| **V1 FVM (19D)** | `15` | `c_s` | $c_s = 1.8 \cdot \sigma(g_{15}) \in (0, 1.8)$（实测核验 `ns_hbar_vhat` 与 `decoupled` 比值严格为 $1.80000$） | 图 FVM 不可压投影刚度（受限于 1.8 上界） |
| **V1 FVM (19D)** | `16` | `mu_adv` | $\mu_{\text{adv}} = \exp(g_{16})$ | 图平流步长（无 `mu_visc` 参数） |
| **V1 FVM (19D)** | `17` | `c_in` | $c_{\text{in}} = \exp(g_{17})$ | 感官壁压强泵源增益 |
| **V1 FVM (19D)** | `18` | `c_alpha` | $c_\alpha = g_{18} \in \mathbb{R}$ | 定向聚束系数 |
| **V1 MAC (20D)** | `13` | `nu` | $\nu = \sigma(g_{13})$ | 流速每步阻尼衰减率（通过 $1-\nu$ 施加） |
| **V1 MAC (20D)** | `14` | `gamma_p` | $\gamma_p = \sigma(g_{14})$ | 网格压强每步泄漏率 |
| **V1 MAC (20D)** | `15` | `c_s` | $c_s = \exp(g_{15})$（无界正实数，释放双分支 Helmholtz） | MAC Helmholtz 刚度 / 声速调节参数 |
| **V1 MAC (20D)** | `16` | `mu_visc` | $\mu_{\text{visc}} = \exp(g_{16})$ | MAC 频谱隐式粘滞系数 $\mu_{\text{visc}}$ |
| **V1 MAC (20D)** | `17` | `mu_adv` | $\mu_{\text{adv}} = \exp(g_{17})$ | MAC 半拉格朗日回溯步长 $\mu_{\text{adv}}$ |
| **V1 MAC (20D)** | `18` | `c_in` | $c_{\text{in}} = \exp(g_{18})$ | 感官壁 P2G 压强源增益 |
| **V1 MAC (20D)** | `19` | `c_alpha` | $c_\alpha = g_{19} \in \mathbb{R}$ | 定向聚束系数 |
| **V1 MAC 固定常量** | — | `v_sat, v_sat_pl, beta_flow_pl` | `v_sat = 1.0`, `v_sat_pl = 1.0`; `beta_flow_pl = 1.0` (`vhat`) 或 `0.0` (`decoupled`) | 未编码进 20D 基因，直至 V2 才释放为可演化基因 |

### 4.3 9 个冻结冠军个体的关键实测解码基因一览

| 阶段 / 实验臂 | $D$ | `z_init_std` | `w_scale` | `h_target` | `l_syn` | $\lambda_{\bar{h}}$ / $\beta_{\text{neg}}$ | $\nu$ | $\gamma_p$ | $c_s$ | $\mu_{\text{visc}}$ | $\mu_{\text{adv}}$ | $c_{\text{in}}$ / $c_{f,\pm}$ | $c_\alpha$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `control_bneg` | 39 | 0.00969 | 89.300 | 0.00619 | 0.480 | $\beta=0.12354$ | 0.9388 | — | — | 0.8311 | — | $+2.550 / +2.939$ | +0.897 |
| **`hbar_only`** | 87 | 0.00000 | 87433.88 | 0.00000 | 0.200 | $\lambda_{\bar{h}}=0.0$ | 1.0000 | — | — | 1.0000 | — | $+10.178 / +7.770$ | +0.054 |
| `hbar_qctr` | 52 | 0.05453 | 8.975 | 0.00007 | 2.770 | $\lambda_{\bar{h}}=0.00023$ | 0.0385 | — | — | 0.8339 | — | $+0.237 / -0.141$ | -5.522 |
| `bipolar_raw` | 34 | 0.02535 | 21.471 | 0.00283 | 1.347 | $\beta=-0.21525$ | 0.9414 | — | — | 0.0100 | — | $+0.808 / -1.934$ | +3.715 |
| `bipolar_sym_th` | 72 | 0.04111 | 3.534 | 0.00019 | 1.341 | $\beta=0.75770$ | 0.5698 | — | — | 0.9302 | — | $+5.379 / -0.579$ | +3.297 |
| `ns_hbar_vhat` | 26 | 0.00262 | 2614.75 | 0.16375 | 3.503 | $\lambda_{\bar{h}}=0.00052$ | 0.0066 | 0.9929 | 0.540 | — | 0.1535 | $c_{\text{in}}=2.088$ | +1.842 |
| `ns_hbar_decoupled` | 89 | 0.11851 | 92.010 | 0.16403 | 5.581 | $\lambda_{\bar{h}}=0.00004$ | 0.2715 | 0.1381 | 1.244 | — | 123.24 | $c_{\text{in}}=70.525$ | +2.029 |
| **`mac_ns_hbar_vhat`** | 72 | 0.02004 | 628.29 | 0.15241 | 25.983 | $\lambda_{\bar{h}}=0.00009$ | 0.1174 | 0.4115 | 0.624 | 0.0176 | 0.0106 | $c_{\text{in}}=353.091$ | +2.169 |
| `mac_ns_hbar_decoupled` | 65 | 0.14906 | 133.09 | 0.15138 | 4.379 | $\lambda_{\bar{h}}=0.00041$ | 0.0450 | 0.0172 | 0.018 | 0.0000 | 0.0000 | $c_{\text{in}}=5.234$ | +1.976 |

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 数学预检与 CUDA 硬件守恒门禁

V0 与 V1 所有核函数均在 `NVIDIA GeForce RTX 4060 Ti`（`BLOCK_THREADS = 800`）上全项通过编译、寄存器溢出、PyTorch 等价、双端 `(S+M)` 联合置换与流体守恒数学预检：

- **V0 `neg_weight_shade` 与 `bipolar_tanh`**：全部 14 组变体（`num_regs = 72`, `local_spill_bytes = 0`）；CUDA vs PyTorch 逐拍等价 `hit_diff = 0`（`w_diff <= 3.96e-5`、`vel_diff <= 7.53e-5`、`hbar_diff <= 4.84e-6`）；双端 `(S+M)` 联合置换 `hit_diff = 0, w_diff = 0.0, vel_diff = 0.0`。
- **V1 图 FVM（`ns_bleed_hbar`）**：8 组核函数 `num_regs = 72`, `local_spill_bytes = 0`；FVM 物理守恒验证 `skew_err = 1.192e-7`、`mass_err = 3.576e-7`、`max_row_sum = 1.00000012`；S16/FP32 等价 `hit_diff = 0, dw_diff = 0.0`；双端置换全部误差精确为 `0.0`。
- **V1 $8\times 8\times 8$ MAC NS（`ns_mac_hbar`）**：8 组核函数 `num_regs = 72`, `local_spill_bytes = 0`, 总共享内存 `86,064–91,216 B`（`dyn_shared_bytes = 51,200 B`）；频谱/交错梯度算子校验全绿：`ortho_err = 5.960e-8`、`skew_err = 3.436e-9`、`mass_err = 6.852e-9`、`div_uniform_int = 0.0`、`lin_grad_err = 0.0`、`visc_res_max = 9.537e-7`、`max_energy_ratio = 0.98251`、`stress_div_cs1e6 = 9.688e-5`；S16 等价 `hit_diff = 0, grid_p_diff = 1.19e-6, grid_v_diff = 5.83e-6`；双端置换全部精确 `0.0`。

### 5.2 V0 与 V1 留出盲测（`Eval 1200 / 2400`）与因果控制完整对比表

| 阶段 / 实验臂 ($D$) | `Eval 1200` `overall_return` `[95% CI]` | `Eval 1200` `commit_acc` (`e0 / e1 / e2`, `rev4`, `dead`) | `Eval 2400` `overall_return` `[95% CI]` | `Eval 2400` `commit_acc` (`e0 / e1 / e2`, `rev4`, `dead`) | 因果底线 (`no_plast / shuf_rew`) |
|---|---|---|---|---|---|
| V0 `control_bneg` (`39`) | `-0.29000` `[-0.30198, -0.27806]` | `0.35500` (`0.36625/0.37213/0.39550`, `0.17188`, `0.00792`) | `-0.22775` `[-0.24298, -0.21317]` | `0.38613` (`0.38037/0.42275/0.41538`, `0.16250`, `0.00975`) | `0.24344 / 0.24731` |
| **V0 `hbar_only` (`87`)** | **`-0.13891`** `[-0.14785, -0.12915]` | **`0.43055`** (`0.46625/0.45975/0.47538`, `0.14688`, `0.07580`) | **`-0.08938`** `[-0.10009, -0.07848]` | **`0.45531`** (`0.47775/0.47425/0.49488`, `0.16250`, `0.06705`) | `0.24696 / 0.25007` |
| V0 `hbar_qctr` (`52`) | `-0.23340` `[-0.25445, -0.21303]` | `0.38330` (`0.39337/0.41825/0.41675`, `0.15000`, `0.14001`) | `-0.21090` `[-0.22834, -0.19339]` | `0.39455` (`0.41538/0.40625/0.38363`, `0.21563`, `0.20803`) | `0.24291 / 0.24735` |
| V0 `bipolar_raw` (`34`) | `-0.36799` `[-0.38307, -0.35257]` | `0.31600` (`0.33850/0.32938/0.34263`, `0.23125`, `0.09489`) | `-0.35212` `[-0.36244, -0.34177]` | `0.32394` (`0.34700/0.32963/0.32138`, `0.19687`, `0.13201`) | `0.24912 / 0.25433` |
| V0 `bipolar_sym_th` (`72`) | `-0.42718` `[-0.43682, -0.41800]` | `0.28641` (`0.28850/0.29913/0.30475`, `0.25000`, `0.00105`) | `-0.42129` `[-0.42926, -0.41423]` | `0.28936` (`0.31100/0.27563/0.31088`, `0.27187`, `0.00395`) | `0.24810 / 0.25338` |
| **V1 `ns_hbar_vhat` (`26`)** | `-0.03420` `[-0.04712, -0.02191]` | `0.48290` (`0.55337/0.56400/0.59000`, `0.17500`, `0.33189`) | **`+0.06208`** `[+0.04987, +0.07482]` | **`0.53104`** (`0.56662/0.58075/0.60350`, `0.15937`, `0.29485`) | `0.24812 / 0.25252` |
| V1 `ns_hbar_decoupled` (`89`) | `-0.04835` `[-0.06557, -0.03192]` | `0.47582` (`0.51062/0.51863/0.55500`, `0.12812`, `0.26272`) | `+0.03991` `[+0.02976, +0.04976]` | `0.51995` (`0.54113/0.57562/0.57525`, `0.14688`, `0.24803`) | `0.24857 / 0.24799` |
| **V1 `mac_ns_hbar_vhat` (`72`)** | **`-0.01924`** `[-0.03527, -0.00272]` | **`0.49038`** (`0.53550/0.55525/0.57200`, `0.10938`, `0.33664`) | `+0.05756` `[+0.04351, +0.07153]` | `0.52878` (`0.57900/0.56512/0.58338`, `0.15000`, `0.31678`) | `0.24661 / 0.25024` |
| V1 `mac_ns_hbar_decoupled` (`65`) | `-0.04656` `[-0.06287, -0.02994]` | `0.47672` (`0.51950/0.55712/0.54813`, `0.14688`, `0.30393`) | `+0.03264` `[+0.01870, +0.04621]` | `0.51632` (`0.55112/0.55087/0.57000`, `0.19687`, `0.28806`) | `0.24637 / 0.25157` |

### 5.3 核心配对统计显著性（$n=20$ 留出世界，双尾精确配对置换）

| 配对比较 | `Eval 1200` $\Delta \text{ret}$ ($d_z$, $p$) | `Eval 2400` $\Delta \text{ret}$ ($d_z$, $p$) |
|---|---|---|
| `hbar_only` vs `control_bneg` | **`+0.15109`** (`+4.6295`, `p = 2e-6`) | **`+0.13837`** (`+3.1962`, `p = 2e-6`) |
| `hbar_qctr` vs `control_bneg` | `+0.05660` (`+1.0422`, `p = 3.72e-4`) | `+0.01685`（显著弱于 `hbar_only`） |
| `bipolar_raw` vs `control_bneg` | **`-0.07799`** (`-1.6059`, `p = 6e-6`) | **`-0.12438`** (`-2.5178`, `p = 2e-6`) |
| `bipolar_raw` vs `hbar_only` | **`-0.22908`** (`-5.0330`, `p = 2e-6`) | **`-0.26275`** (`-7.4040`, `p = 2e-6`) |
| `bipolar_sym_th` vs `hbar_only` | **`-0.28827`** (`-8.8234`, `p = 2e-6`) | **`-0.33191`** (`-11.9466`, `p = 2e-6`) |
| `ns_hbar_vhat` vs `hbar_only` | **`+0.10471`** (`+3.9802`, `p = 2e-6`) | **`+0.15145`** (`+3.8034`, `p = 2e-6`) |
| `mac_ns_hbar_vhat` vs `hbar_only` | **`+0.11967`** (`+3.5074`, `p = 2e-6`) | **`+0.14694`** (`+3.5004`, `p = 2e-6`) |
| `mac_ns_hbar_vhat` vs `ns_hbar_vhat` | `+0.01496` (`+0.2938`, `p = 0.2084`) | `-0.00452` (`-0.1083`, `p = 0.6311`) |
| `mac_ns_hbar_vhat` vs `ns_hbar_decoupled` | **`+0.02911`** (`+0.5880`, `p = 0.0182`) | `+0.01765` (`+0.4441`, `p = 0.0625`) |
| `mac_ns_hbar_decoupled` vs `ns_hbar_vhat` | `-0.01235` (`-0.2644`, `p = 0.2511`) | **`-0.02944`** (`-0.7347`, `p = 0.0049`) |

### 5.4 失败臂、拐杖退化及深度物理诊断（诚实边界）

1. **V0 失败臂与虚假/病态发现**：
   - `bipolar_raw` 与 `bipolar_sym_th` **全线大幅倒退**：直接取消 $\max(0, \cdot)$ 非负轴突半波整流后，正负对称突触广播使正反记忆互相抵消并彻底失去表征选择性，反而使 `commit_acc` 跌至 `0.31600 / 0.28641`（显著低于甚至未去中心化的 `control_bneg` `0.35500`）。
   - `hbar_only` 的“名实不符”退化诊断：虽然 `hbar_only` 凭借 `+0.15109` 回报提升显著胜出，但检视其冠军解码基因（第 4.3 节）发现：**`lam_hbar = 0.0`（$g_{11} = -21.955$）、`h_target = 0.0`、`z_init_std = 0.0`、`w_scale = 87433.88`、`nu = 1.0, mu_visc = 1.0`**！且其 `depth_profile_E1_val4` 在 `[0.8, 1.0)` 与 `motor(1.0)` 区域的 `v_norm = 0.0`、`h_pos = 0.0`、`dW_E1_rms = 0.0`——即演化实际上用极端浅表权重爆破（`[0.0, 0.2)` 层 `W_rms = 3549.2`、`dW_E1_rms = 4391.5`）绕过了 $\bar{h}$ 动态平滑本身，把深层完全断流静默。
2. **V1 突破的真实面貌与隐性开环单向喷流警报**：
   - 无论是 `ns_hbar_vhat` 还是 `mac_ns_hbar_vhat`，均经受住了严格的**奖赏平移不变性测试**（如 `mac_ns_hbar_vhat` 在 `offset=0.00 / -0.05 / +0.50` 下 `commit_acc = 0.49151 / 0.49944 / 0.48180`），且在 `depth_profile` 中首次彻底打通深层可塑性——`motor(1.0)` 处的 `dW_E1_rms` 从 V0 `hbar_only` 的 `0.0` 恢复至 **`74.08`**（FVM `ns_hbar_vhat`）与 **`18.22`**（MAC `mac_ns_hbar_vhat`）。
   - **但隐藏着结构性漏洞**：首先，V1 高分伴随着严重动作神经元死亡（`dead_motor_frac = 0.31678–0.33664`）与 `revisit_first4_acc` 仅 `0.10938–0.17500`（低于随机重适应速度）；其次，`mac_ns_hbar_vhat` 的 `mac_flow_diag_E1_val4` 暴露其流体完全是一个**纯沿 $x$ 轴单调衰减的一维压强喷射管**：`grid_p_depth_x = [30.0788, 27.5701, 26.5338, 26.1704, 26.0625, 26.0452, 26.0536, 26.0621]`、`grid_vx_face_x = [15.209, 12.9362, 10.7489, 8.5916, 6.4432, 4.2961, 2.1484]`，而中层横向速度与压强对比度仅 **`mid_depth_vx_contrast = 0.0015`**、**`mid_depth_p_contrast = 0.0001`**！由于 V1 仅单次开环注入 $|\text{obs}|$ 并通过 `old_mac_t4_base` 的物理耦合流速幅度 $|\mathbf{v}_i|$ 放大所有突触的 `eta_w`（等效于深度衰减可塑性标尺），该“开环高能泵压”是否真正参与了工作记忆路由尚未经历“冻结流体”零假设检验——这直接催生了 [V2 受控三臂与 `frozen_fluid` 审讯实验](mac-ns-v2-open-loop.md)。

---

## 6. 完整可复现命令与验证门禁

1. **离线 CPU 证据完整性与共享遗传/流场不变量回归测试**（不触碰 GPU，覆盖 8 份归档 JSON、V2–V4 解码与统一接口验证）：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
2. **只读核验 V0/V1 冻结 JSON SHA-256 哈希与原语数值**：
   ```powershell
   @'
   import hashlib, json
   from pathlib import Path
   base = Path("docs/evidence/mac-ns-fluid-v1")
   for fn in (
       "neg_weight_shade_ablation_results.json",
       "bipolar_tanh_shade_results.json",
       "ns_bleed_hbar_results.json",
       "ns_mac_hbar_results.json",
   ):
       p = base / fn
       h = hashlib.sha256(p.read_bytes()).hexdigest()
       d = json.loads(p.read_text(encoding="utf-8"))
       print(fn, p.stat().st_size, h, list(d["arms"].keys()))
   '@ | .\.venv\Scripts\python.exe -
   ```
3. **验证工作区保留的 V1 MAC `old_mac_t4_base` 与 V2 优化内核心算子等价性**（需独立 CUDA GPU 空闲时运行，避免与正在训练的 GPU 进程争抢）：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --preflight-only --include-old-baseline
   ```
4. **文档链接与数学排版门禁检查**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v0-v1-baseline.md
   ```
