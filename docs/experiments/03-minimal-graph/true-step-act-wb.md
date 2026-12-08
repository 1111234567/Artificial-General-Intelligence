# 极简真步进稠密有向图白板实验（True-Step Act/W_b / 2026-04）

## 1. 实验定位、研究问题与源码/证据映射

本实验紧接 [无读出头统一空间局部组织（Readout-Free Tissue）](readout-free-tissue.md) 对局部微扰、慢疲劳与空间蓝图的对比分析，**做了一次彻底的“归零白板退耦对照（Zero-Crutch Whiteboard Control）”**：彻底剥离空间坐标 $(z,c)$、高斯发育蓝图核、稀疏侧抑制 $u_{\mathrm{rms,pos}}$、慢适应阈值 $\theta$、资格迹衰减以外的一切自适应二阶矩缩放（Edge-RMS / Adam）、独立 `W_init/W_d` 分离及时间常数 $\alpha$ ，仅保留全宇宙最朴素的一组有向图方程：

$$
h_t = \operatorname{act}\!\left(W [x_k; h_{t-1}] + b + \sigma_0 \xi_t\right)
$$

在此极简 **3 维 / 4 维基因** 白板之上，所有神经元（$N_{\mathrm{mid}} = 64$ 个中间节点与 $A = 4$ 个输出节点，共 $N_{\mathrm{tis}} = 68$ ，合并 $P=16$ 个感官源共计 $N_{\mathrm{src}} = 84$ ）统一采用除自环外完全连通的有向权重矩阵 $W \in \mathbb{R}^{68 \times 84}$ 与偏置 $b \in \mathbb{R}^{68}$ 、单一全局 Rademacher 节点微扰三因子更新，以及对每个环境刺激真正按完整离散脑步（brain tick）展开的真实迭代（`D ∈ {1, 4, 8}`）。源码内甚至嵌入了编译期正则扫描 `assert_zero_banned_tokens`，强制禁止任何 `0.005` / `0.018` / `h_pre` / `q_bias_lr` / `torch.float64` 等遗留捷径或魔数潜入核实现。

实验回答四个基本机理问题：

1. **去拐杖极简真步进上限**：在不带自适应二阶矩归一化（RMSProp/Adam）、不带空间拓扑的纯 $3\text{--}4$ 维基因 $W [x;h] + b$ 白板上，全局 Rademacher 节点微扰能否在 `mirror_b4`（13/16 干扰三元 XOR）与 `mirror_s_long` 上显著突破 0.25 盲猜上限？
2. **真内步展开深度 $D \in \{1, 4, 8\}$ 与时钟节拍（`AllTick` vs `RewTick`）的作用**：增加每刺激微步展开深度是否能实质提升三元高阶非线性提取能力？在中间微步反馈 $r_{\mathrm{off}}=0$ 时，每步均触发可塑调节与基线更新的 `AllTick` 相较仅在提交微步触发调制的 `RewTick` 是促进 credit assignment，还是放大无奖赏期的 TD 漂移噪声？
3. **激活极性（`PosTanh` vs `BiTanh`）的表示机制差异**：单极性 $\max(0, \tanh)$ 与双极性 $\tanh$ 在 `mirror_b4` 选路与 `mirror_s_long` 连续反转任务上何者占优？两者在权重子空间信噪比（`SNR`）与表征正交性（`era0_era1_signed_cos`）上是否出现分化？
4. **稠密 $S\to M$ 直连的决断性检验（`freeze_middle` 与 `random_rewire`）**：当允许感官端口直接稠密连向输出节点时，学习究竟发生在深度中间回路内部，还是依然被浅层直连输出端吸纳？

### 源码与冻结证据映射

| 类别 | 文件路径 | 核心职责与核验范围 |
| --- | --- | --- |
| 极简白板 CUDA/PyTorch 核 | [unified_tissue_kernel.py](../../../experiments/genomic_agent/unified_tissue_kernel.py) | `assert_zero_banned_tokens`、`rademacher_tick_pytorch`、`init_true_step_tissue_batch`、`step_true_tick_pytorch`、NVRTC `W3/W4/W5` 核（零寄存器溢出）与 `--verify` |
| 双世界基准与统计探针 | [unified_tissue_probe.py](../../../experiments/genomic_agent/unified_tissue_probe.py) | `TrueStepArmSpec` 6 臂配置、3D/4D 解码、双 $(\mu, \sigma)$ Adam-SNES、`freeze_middle`/`random_rewire` 等 6 项控制、`N_mid` 缩放 |
| 世界流注册器复用 | [readout_free_probe.py](../../../experiments/genomic_agent/readout_free_probe.py) | `_RFStreamRegistry`、`RotatingSubspace4ClassWorld`（`mirror_b4`）与 `StructuredRevisitWorld`（`mirror_s_long`） |
| 统计检验共用底座 | [minimal_ablation_study.py](../../../experiments/genomic_agent/minimal_ablation_study.py) | `_paired_comparison`（精确置换）、`_summarize_vector`（Bootstrap 95% CI）、原子检查点工具 |
| CPU 离线单元测试 | [test_fluid_and_tissue_probes.py](../../../experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py) | JSON 有限性门禁、3D/4D 解码检验及真步进 CPU $(S+M)$ 双置换等变性断言 |
| 冻结证据说明 | [docs/evidence/true-step-act-wb-v1/README.md](../../evidence/true-step-act-wb-v1/README.md) | 方程汇总、预检寄存器记录、主结果与 `freeze_middle` 机制剖析 |
| 冻结实测 JSON | [true_step_act_wb_20seed.json](../../evidence/true-step-act-wb-v1/true_step_act_wb_20seed.json) | `471,527` 字节全量结果（SHA-256 `7600a5f6f86a6ae23e834c89077e4b0a2ada165c075e01512b2287e93e4d14ef`） |
| 架构总览与术语基准 | [design.md](../../design.md)、[graph-parameter-terms.md](../../graph-parameter-terms.md) | 禁直接 `S->M` 捷径动机、后续走向 [极简流体流场原型](../04-spatial-fluid/minimal-flow-toy.md) 的架构分水岭 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 双长寿命盲猜封顶世界

本实验聚焦于最具鉴别力的两套 $T = 3600$ 试次、$P = 16$ 端口、$A = 4$ 动作的非平稳连续世界（详述见 [Readout-Free Tissue §2](readout-free-tissue.md)）：

- **`mirror_b4`（`RotatingSubspace4ClassWorld`）**：三阶段长度 `(1200, 1200, 1200)` ，其中 $\mathrm{era}_0 = \mathrm{era}_2$ 使用互斥抽取的前组 3 个信号端口， $\mathrm{era}_1$ 切换至后组 3 个信号端口，其余 $13/16$ 端口为独立 $\pm 1$ 干扰项；双 XOR 4 分类映射后经无不动点错排 `act_tbl` 输出目标动作，命中 $+1.0$ 、失手 $-1.0$ 。
- **`mirror_s_long`（`StructuredRevisitWorld`）**：三阶段长度 `(1200, 1200, 1200)` ，前 12 规范端口承载由 3 个潜因子生成的结构化双 XOR 信号，第 13–16 端口为干扰项，切换规则同样严格保持 4 动作平衡。

两套世界下的任意无感官/盲猜策略期望准确率严格为 $0.2500$（期望回报 $-0.5000$ ）。演化期严格使用 `DEV_WORLD_SEEDS = (5101..5105)` 共 5 个世界，最终定量对比与控制测试全部在隔离的 `EVAL_WORLD_SEEDS = (5201..5220)` 共 20 个盲测世界上执行。

### 2.2 六条受控实验臂与相等采样预算

所有臂均在纯 FP32（`allow_tf32 = False`）、`train_seeds = (0, 1)`、`init_pop = 96`、`evo_gens = 65`、`pop_pairs = 16`、`birth_reps = 2`（发育期候选批规模 $B = 33 \times 2 \times 5 = 330$ ）、基线规模 `n_mid = 64`、盲测重数 `eval_reps = 4`（$20\times 4 = 80$ 个并行评估实例）下独立演化与评测：

| 实验臂 | 步深 $D$ | 激活极性 | 塑性/价值节奏 | 资格迹 `lam_e` | 基因维度 |
| --- | --- | --- | --- | --- | --- |
| `Pos_D1_3D` | `1` | `PosTanh`: $\max(0, \tanh)$ | `RewTick`（$\tau=0$ 即提交步） | 编译期关闭（`lam_e=1.0`, `#if NO_TRACE`） | `3` |
| `Pos_D4_AllTick_4D` | `4` | `PosTanh`: $\max(0, \tanh)$ | `AllTick`（全部 4 个微步均执行调制） | 连续更新（可进化 $\lambda_e$） | `4` |
| `Pos_D4_RewTick_4D` | `4` | `PosTanh`: $\max(0, \tanh)$ | `RewTick`（微步延续迹，仅第 4 步调权） | 连续更新（可进化 $\lambda_e$） | `4` |
| `Pos_D8_AllTick_4D` | `8` | `PosTanh`: $\max(0, \tanh)$ | `AllTick`（全部 8 个微步均执行调制） | 连续更新（可进化 $\lambda_e$） | `4` |
| `Pos_D8_RewTick_4D` | `8` | `PosTanh`: $\max(0, \tanh)$ | `RewTick`（微步延续迹，仅第 8 步调权） | 连续更新（可进化 $\lambda_e$） | `4` |
| `Bi_D4_RewTick_4D` | `4` | `BiTanh`: $\tanh$ | `RewTick`（微步延续迹，仅第 4 步调权） | 连续更新（可进化 $\lambda_e$） | `4` |

### 2.3 八组预设统计对比与六项机械因果控制

- **预设统计对比**：包含 5 组时钟深度对比（`D4_Rew vs D1`, `D4_All vs D1`, `D8_Rew vs D4_Rew`, `D8_All vs D4_All`, `D8_Rew vs D1`）与 3 组规则/极性对比（`D4_All vs D4_Rew`, `D8_All vs D8_Rew`, `Pos_D4_Rew vs Bi_D4_Rew`）；在 `paired_contrasts` 中对 8 组 `overall_return` 的 $2^{20}$ 精确置换 `p_exact` 并行报告 Holm-Bonferroni `p_holm` 与 Benjamini-Hochberg `p_fdr`。
- **六项因果与机械控制**：
  1. `no_plasticity`（关闭全图权重与偏置可塑性）；
  2. `freeze_middle`（冻结内部 $0 \dots N_{\mathrm{mid}}-1$ 行权重与偏置，仅允许末端 $A=4$ 行适应，直检“究竟是谁在学习”）；
  3. `shuffled_reward`（时间轴随机打乱奖赏流）；
  4. `omit_sensory`（将输入感官观测全置零）；
  5. `tax_neg005`（环境施加 `-0.05` 基础税后再加回 `+0.05` 校验平移不变性）；
  6. `random_rewire`（生成独立随机种子 `random_rewire_seed` 联合打乱端口 $P$ 与动作 $A$ 标签并同步重映射监督目标，检验真实世界中端到端连线不可预设先验的特化）。
- **零样本规模外推**：不经重训直接将演化获得的 3D/4D 基因组迁移到 $N_{\mathrm{mid}} \in \{32, 48, 64, 96, 128\}$（$N_{\mathrm{src}} \in \{52, 68, 84, 116, 148\}$，分别对应 CUDA 线程词数 `n_words = 3, 3, 3, 4, 5`）。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下公式严格对照 [unified_tissue_kernel.py](../../../experiments/genomic_agent/unified_tissue_kernel.py)（第 31–350 行）与 [unified_tissue_probe.py](../../../experiments/genomic_agent/unified_tissue_probe.py)（第 125–548 行）。

### 3.1 稠密无自环统一有向图与出生尺度标定

取内部神经元 $N_{\mathrm{mid}}$ 与动作神经元 $A$ 构成统一组织 $N_{\mathrm{tis}} = N_{\mathrm{mid}} + A$ ，合并输入端口构成总输入源 $N_{\mathrm{src}} = P + N_{\mathrm{tis}}$ 。全连接拓扑仅永久屏蔽每个组织节点的自身自环（允许 $S \to M$ 直连与双向循环），固定扇入度取 $\mathrm{deg} = N_{\mathrm{src}}$ （对应 $N_{\mathrm{src}}-1$ 条非自环入边权重与 $1$ 个节点偏置），缩放常数 $\mathrm{inv\_d} = 1 / N_{\mathrm{src}}$ 。各组织个体在出生时从 CPU 生成高斯独立随机初值：

$$
M^{\mathrm{ns}}_{ij} = 1 - \mathbb{I}[j = P + i], \qquad W_{ij}(0) \sim \mathcal{N}(0, 1)\cdot\frac{\mathrm{is\_w}}{\sqrt{N_{\mathrm{src}}}}\cdot M^{\mathrm{ns}}_{ij}, \qquad b_i(0) \sim \mathcal{N}(0, 1)\cdot\frac{\mathrm{is\_w}}{\sqrt{N_{\mathrm{src}}}}
$$

其余动态缓冲均以严格零初值出生：$h(0) = \mathbf{0}_{N_{\mathrm{tis}}}$ 、 $\bar{h}_{\mathrm{ema}}(0) = \mathbf{0}_{N_{\mathrm{src}}}$ 、 $v_0(0) = 0$ 、 $E_b(0) = \mathbf{0}$ 、 $E_w(0) = \mathbf{0}$ 。

### 3.2 真步进微动力学、无状态 PCG32 微扰与线性动作读出微分

对每个环境刺激试次 $k \in \{0, \dots, K-1\}$ ，系统真实执行 $D$ 个全等物理微步 $\tau \in \{0, \dots, D-1\}$ ，全局绝对脑步计数器记为 $t = k D + \tau$ 。在每步输入 $\tilde{\mathbf{x}}_k$ （若 `omit_sensory=True` 则 $\tilde{\mathbf{x}}_k = \mathbf{0}$ ）作用下，首先拼接当前隐态生成源向量 $\mathbf{h}_{\mathrm{src}} = [\tilde{\mathbf{x}}_k;\; \mathbf{h}] \in \mathbb{R}^{N_{\mathrm{src}}}$ ；当不处于 `deterministic_noise` 且 $\sigma_0 \neq 0$ 时，由无状态 32-bit 哈希 `rademacher_tick` 产生与 PyTorch 比特完全一致的微扰 $\xi_{b,t,i} \in \{-1.0, +1.0\}$ ：

$$
\begin{aligned}
h_0 &= \left((s_0 \cdot 747796405 + 2891336453) \oplus (b \cdot 1664525) \oplus (t \cdot 1013904223) \oplus (i \cdot 374761393)\right) \bmod 2^{32} \\
\mathrm{sh} &= (h_0 \gg 28) + 4, \qquad h_1 = \left(((h_0 \gg \mathrm{sh}) \oplus h_0) \cdot 277803737\right) \bmod 2^{32}, \qquad \xi_i = 2\,\mathrm{Bit}_{31}\!\left((h_1 \gg 22) \oplus h_1\right) - 1
\end{aligned}
$$

全图前向加权、非线性脉冲切换以及局部节点微扰敏感度信号 $\mathrm{post}_i$ 统一如下式（注意：后段动作单元 $m \ge N_{\mathrm{mid}}$ **同样将自身非线性活动 $h^{\mathrm{new}}_m$ 反馈回下一脑步的 $\mathbf{h}$**，但在计算动作选择 logits 的局部梯度导数时因其直接经确定性 $\arg\max$ 输出，固定取线性导数 $f'_m = 1.0$ ）：

$$
\begin{aligned}
u_i &= \sum_{j=0}^{N_{\mathrm{src}}-1} W_{ij}\,h_{\mathrm{src},j} + b_i + \sigma_0\,\xi_i, \qquad \tilde{h}_i = \tanh(u_i), \qquad h^{\mathrm{new}}_i = \begin{cases} \max(0, \tilde{h}_i), & \text{if } \mathrm{pos\_tanh}=1 \\ \tilde{h}_i, & \text{if } \mathrm{pos\_tanh}=0 \end{cases} \\
\mathrm{post}_i &= \xi_i \cdot \begin{cases} (1 - \tilde{h}_i^2)\,\mathbb{I}[u_i > 0], & i < N_{\mathrm{mid}} \land \mathrm{pos\_tanh}=1 \\ (1 - \tilde{h}_i^2), & i < N_{\mathrm{mid}} \land \mathrm{pos\_tanh}=0 \\ 1.0, & i \ge N_{\mathrm{mid}} \end{cases}
\end{aligned}
$$

仅当 $\tau = D - 1$（`is_commit = True`）时读取末段膜电位决策动作：$a_k = \arg\max_{m \in \{0,\dots,A-1\}} u_{N_{\mathrm{mid}} + m}$ ，并仅在 `rdy_k = True` 时判定奖赏 $r_k \in \{r_{\mathrm{hit}}, r_{\mathrm{miss}}\}$ ；非提交微步 $\tau < D-1$ 期间环境回报恒为 $r_{\mathrm{step}} = r_{\mathrm{off}}$ 。

### 3.3 突触前中心化、持续 EMA 状态更新与资格迹累积

设时间缩放全局常数为 $\tau_{\mathrm{slow}} = 0.05$ ，隐状态均值平滑率为 $\tau_h = \tau_{\mathrm{slow}} / D$ 。注意代码执行顺序：**突触前中心化变量 $\mathrm{pre}_j$ 采用于本微步隐态更新前的 $\mathbf{h}_{\mathrm{src}}$**，而指数移动平均均值 $\bar{h}_{\mathrm{ema}}$ 则在本微步末尾更新为下一状态 $\mathbf{h}^{\mathrm{nxt}}_{\mathrm{src}} = [\tilde{\mathbf{x}}_k;\; \mathbf{h}^{\mathrm{new}}]$ ：

$$
\mathrm{pre}_j = h_{\mathrm{src},j} - \bar{h}_{\mathrm{ema}, j}, \qquad \bar{h}_{\mathrm{ema}} \leftarrow \left(1 - \frac{\tau_{\mathrm{slow}}}{D}\right)\bar{h}_{\mathrm{ema}} + \frac{\tau_{\mathrm{slow}}}{D}\,[\tilde{\mathbf{x}}_k;\; \mathbf{h}^{\mathrm{new}}]
$$

当 `plastic=True` 且 `no_trace=False`（$D \in \{4, 8\}$ ）时，**全部微步（无论 `AllTick` 或 `RewTick`）均无条件延续边与偏置的资格迹**；而当 $D=1$（`no_trace=True`）时，编译期宏 `#if NO_TRACE` 直接消除全部资格迹显存读写：

$$
e_{b,i} \leftarrow (1 - \lambda_e)\,e_{b,i} + \lambda_e\,\mathrm{post}_i, \qquad e_{W,ij} \leftarrow (1 - \lambda_e)\,e_{W,ij} + \lambda_e\,(\mathrm{post}_i \cdot \mathrm{pre}_j)
$$

### 3.4 时钟节拍门控（`AllTick` vs `RewTick`）、全局 RPE 与硬限幅更新

记激活布尔门槛为 $\mathrm{do\_mod} = \mathrm{plastic} \land (\mathrm{all\_tick} \lor \mathrm{is\_commit})$ 。`RewTick` 仅在 $\tau = D-1$ 步使用基线学习率 $\tau_v = \tau_{\mathrm{slow}}$ 调制参数；`AllTick` 则每步均用 $\tau_v = \tau_{\mathrm{slow}} / D$ 调节价值基线与权重：

$$
\delta = \begin{cases} \operatorname{clip}(r_{\mathrm{step}} - v_0, -3.0, 3.0), & \text{if } \mathrm{do\_mod}, \\ 0.0, & \text{otherwise}, \end{cases} \qquad v_0 \leftarrow \begin{cases} \operatorname{clip}(v_0 + \tau_v\,\delta, -3.0, 3.0), & \text{if } \mathrm{do\_mod}, \\ v_0, & \text{otherwise} \end{cases}
$$

令全局有效步长为 $\Delta_{\mathrm{step}} = \eta \cdot \delta / N_{\mathrm{src}}$ ，局部迹源记为 $(\tilde{e}_b, \tilde{e}_W) = (\mathrm{post}, \mathrm{post}\otimes \mathrm{pre})$ （若 `no_trace=True`）或 $(e_b, e_W)$ 。在触发写回且未遭冻结掩码 $P^{\mathrm{row}}_i$（`freeze_middle=True` 时前 $N_{\mathrm{mid}}$ 行为 $0$ ，输出端为 $1$ ）屏蔽时执行硬限幅更新（`w_cap = 4.0`）：

$$
W_{ij} \leftarrow \operatorname{clip}\!\left(W_{ij} + \Delta_{\mathrm{step}}\,\tilde{e}_{W,ij},\; -4.0,\; 4.0\right)\cdot M^{\mathrm{ns}}_{ij}, \qquad b_i \leftarrow \operatorname{clip}\!\left(b_i + \Delta_{\mathrm{step}}\,\tilde{e}_{b,i},\; -4.0,\; 4.0\right) \quad (\text{仅 } P^{\mathrm{row}}_i = 1)
$$

### 3.5 双 $(\mu, \sigma)$ 自适应尺度 Adam-SNES 演化更新律

与前作固定线性退火方差不同，`train_true_step_arm_seed` 在 65 代内演化对数效用排名的全对角自然演化梯度 $(\mu, \sigma) \in \mathbb{R}^d \times \mathbb{R}_+^d$ 。对每代按 `dev` 得分散列从高到低排序的 $n_{\mathrm{off}} = 32$ 个对称子代（排名 $r \in \{0, \dots, n_{\mathrm{off}}-1\}$ ）计算零均值对数效用权 $u_r$ ：

$$
\tilde{u}_r = \max\!\left(0,\; \ln\!\left(\frac{n_{\mathrm{off}}}{2} + 1\right) - \ln(r + 1)\right), \qquad u_r = \frac{\tilde{u}_r}{\sum_{q=0}^{n_{\mathrm{off}}-1}\tilde{u}_q} - \frac{1}{n_{\mathrm{off}}}
$$

构造中心与离散度自然梯度并用双套 Adam 一/二阶矩（$\beta_1=0.90, \beta_2=0.99, \epsilon_a=10^{-8}$ ，均含时间步偏置校正 $\hat{m}, \hat{v}$ ）协同更新均值 $\mu$ 与对数步长方差 $\sigma$ ：

$$
\begin{aligned}
\mathbf{g}_\mu &= \boldsymbol{\sigma} \odot \sum_{p=0}^{n_{\mathrm{off}}-1} w_p\,\boldsymbol{\varepsilon}_p, & \boldsymbol{\mu} &\leftarrow \boldsymbol{\mu} + 0.085\,\frac{\hat{\mathbf{m}}_\mu}{\sqrt{\hat{\mathbf{v}}_\mu} + 10^{-8}} \\
\mathbf{g}_\sigma &= \boldsymbol{\sigma} \odot \sum_{p=0}^{n_{\mathrm{off}}-1} w_p\,(\boldsymbol{\varepsilon}_p^2 - 1), & \boldsymbol{\sigma} &\leftarrow \operatorname{clip}\!\left(\boldsymbol{\sigma} \odot \exp\!\left(0.055\,\frac{\hat{\mathbf{m}}_\sigma}{\sqrt{\hat{\mathbf{v}}_\sigma} + 10^{-8}}\right),\; 0.03,\; 1.25\right)
\end{aligned}
$$

---

## 4. 完整基因 / 超参数编码解码全表

严格核对自 [unified_tissue_kernel.py](../../../experiments/genomic_agent/unified_tissue_kernel.py)（第 32–186 行）与 [unified_tissue_probe.py](../../../experiments/genomic_agent/unified_tissue_probe.py)（第 49–165 行、第 441–548 行）。

### 4.1 固定结构与物理常数（不可遗传）

| 常数标识符 | 源码数值 | 语义说明 |
| --- | --- | --- |
| `port_dim` ($P$), `action_dim` ($A$) | `16`, `4` | 感官端口维度与动作边界节点数（`MAX_P=16`, `MAX_A=8`） |
| `DEFAULT_N_MID` ($N_{\mathrm{mid}}$) | `64` | 基准中间节点数（$N_{\mathrm{tis}} = 68,\; N_{\mathrm{src}} = 84$） |
| `SCALE_MIDS` | `(32, 48, 64, 96, 128)` | 零样本宽度缩放中间节点数序列（对应 $N_{\mathrm{src}} = 52, 68, 84, 116, 148$） |
| `n_words_for_src` | `3 (<=96), 4 (<=128), 5 (<=160)` | NVRTC CUDA 核每神经元线程位宽映射 |
| `TAU_SLOW` ($\tau_{\mathrm{slow}}$) | `0.05` | 全局时间常数基准（`tau_h = TAU_SLOW / D`, `tau_v = TAU_SLOW` 或 `TAU_SLOW / D`） |
| `DEFAULT_W_CAP` ($w_{\mathrm{cap}}$) | `4.0` | 权重 $W$ 与偏置 $b$ 更新硬饱和幅值上界（核内再夹取范围 `[1.0, 32.0]`） |
| `r_hit`, `r_miss`, `r_off` | `+1.0`, `-1.0`, `0.0` | 提交正确奖赏、错误惩罚与非提交中间微步反馈（`tax_neg005` 统一偏移 `-0.05`） |
| `delta` / `v_0` 钳位域 | `[-3.0, 3.0]` | 全局奖赏预测误差及基线价值硬限幅 |

### 4.2 3D / 4D 完整基因编码解码全表（第 0 维至第 3 维）

| 维序号 | 参数名 | 所属实验臂 | 精确初值中心 $g_k^{(0)} = \operatorname{logit}(\cdot)$ | 精确解码公式 | 初值解码值 | 核内安全钳位 |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `is_w` | 全部 6 臂 | $\operatorname{logit}((0.40 - 0.10) / 2.40) = -1.9459$ | $0.10 + 2.40\,\sigma(g_0)$ | `0.4000` | `[0.05, 4.0]` |
| `1` | `sigma_0` | 全部 6 臂 | $\operatorname{logit}\!\left(\frac{\ln(0.25/0.004)}{\ln 150}\right) = +1.5522$ | $0.004 \cdot 150^{\sigma(g_1)}$ | `0.2500` | `[0.0, 1.5]` |
| `2` | `lr` | 全部 6 臂 | $\operatorname{logit}\!\left(\frac{\ln((0.25\text{ 或 }0.15)/0.01)}{\ln 250}\right)$（`Pos`: `+0.3360`; `Bi`: `-0.0361`） | $0.01 \cdot 250^{\sigma(g_2)}$ | `0.2500` (`Pos`) / `0.1500` (`Bi`) | `[0.0, 8.0]` |
| `3` | `lam_e` | `AllTick` / `RewTick` 4D 臂（`Pos_D1_3D` 省略此维，固定取 `1.0`） | `AllTick`: $\operatorname{logit}((0.50-0.05)/0.95) = -0.1054$；`RewTick`: $\operatorname{logit}((0.70-0.05)/0.95) = +0.7732$ | $0.05 + 0.95\,\sigma(g_3)$ | `0.5000` (`AllTick`) / `0.7000` (`RewTick`) | `[0.02, 1.0]` |

### 4.3 双 $(\mu, \sigma)$ Adam-SNES 演化与终选超参数

- **初筛散射**：`init_pop = 96`，扰动标准差 `0.85`（第 0 候选强制为 `center_init`），随机出生重复 `birth_reps = 2`，在 5 个 `DEV` 世界测得最优者作为初始中心 $\boldsymbol{\mu}_0$ ，初始演化标准差 $\boldsymbol{\sigma}_0 = 0.45\cdot \mathbf{1}_d$ 。
- **主迭代**：`evo_gens = 65`、`pop_pairs = 16`（对称 $n_{\mathrm{off}} = 32$ 加上中心 $\boldsymbol{\mu}$ 共 33 候选，批规模 $B = 330$ ），Adam 参数 $\beta_1 = 0.90, \beta_2 = 0.99, \epsilon_a = 10^{-8}$ ，$\eta_\mu = 0.085, \eta_\sigma = 0.055$ ，$\boldsymbol{\sigma} \in [0.03, 1.25]$ 。
- **双候选复核终选**：演化结束在独立出生种子 `8000 + train_seed*100 + r*101` 下同时评估历史最优中心 `best_center` 与末代中心 `last_center`，择优交付给后续 20 个盲测世界评测。

---

## 5. 核心实测结果、消融控制与诚实边界

以下所有数值均直接提取并程序化核对自 [true_step_act_wb_20seed.json](../../evidence/true-step-act-wb-v1/true_step_act_wb_20seed.json)（总计 `1295.29 s`：`mirror_b4 640.82 s`、`mirror_s_long 654.45 s`）及 [docs/evidence/true-step-act-wb-v1/README.md](../../evidence/true-step-act-wb-v1/README.md)。

### 5.1 预检、CUDA 零溢出编译指标与 $B=330$ 吞吐

- **静态正则审查与未训随机基线**：`zero_banned_hits = True`；初始化中心 `omit_sensory_init` 在 6 臂上严格收紧于 **`0.2465–0.2478`**（`Pos_D1_3D 0.2478`, `Pos_D4_AllTick_4D 0.2474`, `Pos_D4_RewTick_4D 0.2473`, `Pos_D8_AllTick_4D 0.2465`, `Pos_D8_RewTick_4D 0.2478`, `Bi_D4_RewTick_4D 0.2472`）。
- **寄存器驻留与吞吐**：`W3` 与 `W5` 共 6 组 NVRTC 内核（`Pos_NoTrace / Pos_WithTrace / Bi_WithTrace`）全部达到 **`num_regs = 63–64, shared_bytes = 804–1316 B, local_spill_bytes = 0 B`**（零栈内存溢出）；`B=330, T=3600` 单代演化实测耗时为 `Pos_D1_3D 0.0938 s/gen`、`Pos_D4_RewTick_4D 0.4526 s/gen`、`Bi_D4_RewTick_4D 0.4552 s/gen`、`Pos_D4_AllTick_4D 0.6685 s/gen`、`Pos_D8_RewTick_4D 0.8324 s/gen`、`Pos_D8_AllTick_4D 1.3189 s/gen`（六臂之和 `3.82 s/gen`）。

### 5.2 双世界主盲测结果、诊断信号与已演化基因

#### 表 1：`mirror_b4`（$T=3600$，13/16 干扰端口，双种子均值 $\times$ 20 盲测世界）

| 实验臂 (`dim`) | `overall_return` [95% CI] | `commit_acc` [95% CI] | `e0 / e1` | `psa` | `rev4 / rev8` | `SNR_e0 / e1` | `signed_cos` / `mean_\|h\|` | 典型演化参数 (`s0`, `s1`) `[is_w, sigma_0, lr, lam_e]` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Pos_D8_RewTick_4D`** (`4`) | **`-0.39992`** [-0.40710, -0.39183] | **`0.30004`** [0.29645, 0.30409] | `0.3410 / 0.2746` | **`0.3032`** | `0.2938 / 0.3047` | `2.919 / 1.183` | `0.9590 / 0.0956` | `s0: [0.1101, 0.1390, 0.1294, 0.9437]`; `s1: [0.1124, 0.1172, 0.1219, 0.9397]` |
| `Pos_D4_RewTick_4D` (`4`) | `-0.40267` [-0.41037, -0.39462] | `0.29866` [0.29482, 0.30269] | `0.3468 / 0.2769` | `0.3012` | `0.2906 / 0.3055` | `2.832 / 1.214` | `0.9582 / 0.0906` | `s0: [0.1155, 0.1164, 0.1203, 0.9657]`; `s1: [0.1126, 0.1134, 0.1215, 0.9188]` |
| `Pos_D1_3D` (`3`) | `-0.40813` [-0.41521, -0.40078] | `0.29593` [0.29240, 0.29961] | `0.3360 / 0.2760` | `0.2987` | `0.2969 / 0.2938` | **`3.118 / 1.238`** | `0.9668 / 0.1140` | `s0: [0.1332, 0.2085, 0.1951, 1.0000]`; `s1: [0.1093, 0.1598, 0.1555, 1.0000]` |
| `Bi_D4_RewTick_4D` (`4`) | `-0.40905` [-0.41558, -0.40177] | `0.29548` [0.29221, 0.29912] | `0.3336 / 0.2792` | `0.2992` | `0.2922 / 0.2914` | `0.997 / 1.001` | `0.6002 / 0.1833` | `s0: [0.1183, 0.1205, 0.1179, 0.9058]`; `s1: [0.1230, 0.1196, 0.1052, 0.9176]` |
| `Pos_D8_AllTick_4D` (`4`) | `-0.41838` [-0.42658, -0.40929] | `0.29081` [0.28671, 0.29536] | `0.3238 / 0.2782` | `0.2938` | `0.2812 / 0.3094` | `2.726 / 1.266` | `0.9612 / 0.0952` | `s0: [0.1130, 0.1235, 0.1257, 0.9292]`; `s1: [0.1202, 0.1344, 0.1079, 0.9590]` |
| `Pos_D4_AllTick_4D` (`4`) | `-0.42120` [-0.42932, -0.41233] | `0.28940` [0.28534, 0.29383] | `0.3304 / 0.2797` | `0.2915` | `0.2641 / 0.2898` | `2.874 / 1.244` | `0.9585 / 0.1083` | `s0: [0.1528, 0.1441, 0.1510, 0.8147]`; `s1: [0.1055, 0.1168, 0.1041, 0.9493]` |

#### 表 2：`mirror_s_long`（$T=3600$，结构化双 XOR 持续反转流）

| 实验臂 (`dim`) | `overall_return` [95% CI] | `commit_acc` [95% CI] | `e0 / e1` | `psa` | `rev4 / rev8` | `SNR_e0 / e1` | `signed_cos` / `mean_\|h\|` | 典型演化参数 (`s0`, `s1`) `[is_w, sigma_0, lr, lam_e]` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`Bi_D4_RewTick_4D`** (`4`) | **`-0.18333`** [-0.19515, -0.17211] | **`0.40834`** [0.40243, 0.41395] | `0.4749 / 0.4592` | **`0.4129`** | `0.3141 / 0.2984` | **`1.003 / 1.047`** | **`0.3896 / 0.3301`** | `s0: [0.1205, 0.2063, 0.1003, 0.8989]`; `s1: [0.1312, 0.1913, 0.0989, 0.9314]` |
| `Pos_D1_3D` (`3`) | `-0.19080` [-0.20063, -0.18136] | `0.40460` [0.39968, 0.40932] | `0.4688 / 0.4590` | `0.4079` | **`0.3375 / 0.3398`** | **`5.566 / 4.624`** | `0.9727 / 0.2038` | `s0: [0.1261, 0.1957, 0.1003, 1.0000]`; `s1: [0.1592, 0.3729, 0.1672, 1.0000]` |
| `Pos_D4_AllTick_4D` (`4`) | `-0.19768` [-0.21003, -0.18606] | `0.40116` [0.39498, 0.40697] | `0.4770 / 0.4507` | `0.3977` | `0.3109 / 0.3000` | `3.823 / 3.148` | `0.9543 / 0.1474` | `s0: [0.1329, 0.1507, 0.1039, 0.8883]`; `s1: [0.1405, 0.1097, 0.0785, 0.8509]` |
| `Pos_D8_AllTick_4D` (`4`) | `-0.19927` [-0.20873, -0.18945] | `0.40036` [0.39564, 0.40528] | `0.4773 / 0.4554` | `0.3967` | `0.2875 / 0.3039` | `3.846 / 3.106` | `0.9533 / 0.1462` | `s0: [0.1267, 0.1204, 0.0745, 0.9447]`; `s1: [0.2020, 0.1421, 0.0988, 0.9110]` |
| `Pos_D8_RewTick_4D` (`4`) | `-0.20238` [-0.21392, -0.19179] | `0.39881` [0.39304, 0.40410] | `0.4769 / 0.4557` | `0.3972` | `0.2938 / 0.3023` | `4.083 / 3.416` | `0.9640 / 0.1570` | `s0: [0.1180, 0.1041, 0.0600, 0.9061]`; `s1: [0.1769, 0.1982, 0.1165, 0.9140]` |
| `Pos_D4_RewTick_4D` (`4`) | `-0.21016` [-0.22135, -0.19860] | `0.39492` [0.38932, 0.40070] | `0.4725 / 0.4516` | `0.3900` | `0.3141 / 0.2938` | `4.109 / 4.003` | `0.9540 / 0.1962` | `s0: [0.2724, 0.3597, 0.2583, 0.7717]`; `s1: [0.1324, 0.1104, 0.0750, 0.9244]` |

注：全部 6 臂在两世界上均保持零权重饱和（`w_sat_frac = 0.0`）且几乎无死神经元（`silent_mid_frac <= 0.0001`）。

#### 表 3：8 组预设配对对比检验（基于 20 盲测世界 `overall_return`）

| 配对对比（左 vs 右） | `mirror_b4`: $\Delta_{\mathrm{ov}}$ / $d_z$ / `p_raw` / `p_holm` (`p_fdr`) | `mirror_s_long`: $\Delta_{\mathrm{ov}}$ / $d_z$ / `p_raw` / `p_holm` (`p_fdr`) |
| --- | --- | --- |
| `Pos_D4_RewTick vs Pos_D1` | `+0.00546` / `+0.227` / `3.21e-1` / `9.62e-1` (`4.27e-1`) | **`-0.01937`** / `-0.619` / `1.06e-2` / `7.02e-2` (**`2.83e-2`**，展开反赔) |
| `Pos_D4_AllTick vs Pos_D1` | `-0.01307` / `-0.719` / `5.65e-3` / `3.39e-2` (`1.20e-2`) | `-0.00689` / `-0.173` / `4.54e-1` / `1.00` (`6.06e-1`) |
| `Pos_D8_RewTick vs Pos_D4_RewTick` | `+0.00275` / `+0.153` / `5.00e-1` / `9.99e-1` (`5.06e-1`) | `+0.00778` / `+0.223` / `3.31e-1` / `1.00` (`5.30e-1`) |
| `Pos_D8_AllTick vs Pos_D4_AllTick` | `+0.00282` / `+0.150` / `5.06e-1` / `9.99e-1` (`5.06e-1`) | `-0.00159` / `-0.052` / `8.30e-1` / `1.00` (`8.30e-1`) |
| `Pos_D8_RewTick vs Pos_D1` | `+0.00821` / `+0.418` / `7.73e-2` / `3.09e-1` (`1.24e-1`) | `-0.01159` / `-0.427` / `6.97e-2` / `3.49e-1` (`1.39e-1`) |
| **`Pos_D4_AllTick vs Pos_D4_RewTick`** | **`-0.01853` / `-1.266` / `2.00e-6` / `1.60e-5`** (`AllTick` 显著更差) | **`+0.01248` / `+0.633` / `1.00e-2` / `7.02e-2` (`2.83e-2`)**（方向反转！） |
| **`Pos_D8_AllTick vs Pos_D8_RewTick`** | **`-0.01845` / `-1.477` / `2.30e-5` / `1.61e-4`** (`AllTick` 显著更差) | `+0.00311` / `+0.129` / `5.67e-1` / `1.00` (`6.48e-1`) |
| **`Pos_D4_RewTick vs Bi_D4_RewTick`** | **`+0.00638` / `+0.690` / `5.98e-3` / `3.39e-2`** (`PosTanh` 胜) | **`-0.02684` / `-1.310` / `1.00e-5` / `8.00e-5`** (`BiTanh` 显著胜出) |

### 5.3 六项因果控制与零样本宽度缩放实测

1. **盲门禁全员闭环（`p_exact = 2.00e-6`）**：两世界全部 6 臂在 `no_plasticity`（`commit_acc = 0.2492–0.2509`）、`shuffled_reward`（`0.2474–0.2517`）与 `omit_sensory`（`0.2487–0.2509`）三项对照下精确退化至 0.25 随机猜测线；`tax_neg005` 平移测试除极小采样微偏外均无统计差异（`mirror_b4 p=0.115..0.974`、`mirror_s_long p=0.079..0.714`）。
2. **`freeze_middle` 与 `random_rewire` 的决定性诊断（表 4）**：

| 实验臂 | `mirror_b4`: `freeze_middle` `ov` (`p_exact`) | `mirror_b4`: `random_rewire` `ov` (`p_exact`) | `mirror_s_long`: `freeze_middle` `ov` (`p_exact`) | `mirror_s_long`: `random_rewire` `ov` (`p_exact`) |
| --- | --- | --- | --- | --- |
| `Pos_D1_3D` | `-0.40383` (`7.99e-2`) | `-0.40458` (`5.70e-1`) | **`-0.18297` (`1.03e-2`, 高于完整组!)** | `-0.20724` (`1.09e-2`) |
| `Pos_D4_AllTick_4D` | `-0.41949` (`4.11e-1`) | `-0.42203` (`8.85e-1`) | `-0.19314` (`1.02e-1`) | `-0.19167` (`5.20e-1`) |
| `Pos_D4_RewTick_4D` | `-0.40353` (`7.34e-1`) | `-0.40631` (`4.18e-1`) | **`-0.19800` (`1.38e-2`, 高于完整组!)** | `-0.19895` (`2.12e-1`) |
| `Pos_D8_AllTick_4D` | `-0.41951` (`4.67e-1`) | `-0.41988` (`7.47e-1`) | **`-0.19234` (`1.33e-2`, 高于完整组!)** | `-0.18381` (`1.87e-2`) |
| `Pos_D8_RewTick_4D` | `-0.39982` (`9.53e-1`) | `-0.40914` (`9.20e-2`) | `-0.19420` (`7.47e-2`) | `-0.19137` (`2.34e-1`) |
| `Bi_D4_RewTick_4D` | `-0.40740` (`2.88e-1`) | `-0.41220` (`3.59e-1`) | `-0.19009` (`7.53e-2`) | `-0.19289` (`3.83e-1`) |

3. **零样本宽度缩放 $N_{\mathrm{mid}} \in \{32, 48, 64, 96, 128\}$ 呈现“倒 U 形退化”**：
   - 在 `mirror_b4` 上，几乎全部臂均在进化尺寸 $N_{\mathrm{mid}} = 48\text{--}64$ 处见顶（`Pos_D8_RewTick`: `0.2900 -> 0.2976 -> 0.3000 -> 0.2939 -> 0.2899`），放大至 `128` 反而回落；
   - 在 `mirror_s_long` 上同样不随规模单调增长，甚至多数在 `N=128` 显著掉分：`Bi_D4_RewTick` 从 `0.4083 (N=64)` 跌至 `0.3903 (N=128)`，`Pos_D4_RewTick` 从 `0.3949` 跌至 `0.3714`，`Pos_D1_3D` 从 `0.4076 (N=48)` 跌至 `0.3879 (N=128)`。

### 5.4 诚实边界与关键负面发现

1. **极简白板的性能绝对上限明显受限，且未产生真跨层深度表示**：
   无自适应边级梯度归一化（RMS/Adam）与空间分化时，`mirror_b4` 最高仅 `0.3000`（远低于 `V2_Full_18` 的 `0.4525` 与 [Readout-Free Hebb](readout-free-tissue.md) 的 `0.3778`），`mirror_s_long` 最高仅 `0.4083`（远低于 Readout-Free 的 `0.8430`）。
2. **`freeze_middle` 与参数极小收敛揭示“浅层输出直连吸纳”拐杖效应**：
   冻结全部 64 个中间节点可塑性后，`mirror_b4` 无一受损（$p=0.08\text{--}0.95$），而 `mirror_s_long` 上的 `Pos_D1_3D`、`Pos_D4_RewTick_4D` 与 `Pos_D8_AllTick_4D` 甚至**显著高于完整可塑组**（分别高出 `+0.0078`、`+0.0122`、`+0.0069`, $p=0.010\text{--}0.014$）！同时全员进化出极小出生权值（`is_w = 0.106..0.272`）与极大迹衰减（`lam_e = 0.77..0.97`）。原因在于只要结构上允许感官 $S \to M$ 直连且不禁用输出直接突触，随机高维中间投影叠加 $S \to M$ 线性微扰读出就能拿到局部最优解；内部层反而在全局标量 `delta` 节点微扰下引入更新方差干扰。
3. **`BiTanh` 在 `SNR = 1.00x` 下逆袭反超与 `PosTanh` 正交漂移现象**：
   在 `mirror_s_long` 上 `Bi_D4_RewTick_4D`（`SNR = 1.003/1.047`）显著击败 `Pos_D4_RewTick_4D`（`SNR = 4.109/4.003`, `d_ov = +0.02684`, $p_{\mathrm{Holm}} = 8.0\times 10^{-5}$ ），原因之一是 `BiTanh` 激活零中心对称且动态幅度翻倍（`mean_abs_h_mid = 0.3301`，跨阶段表征余弦相似仅 `0.3896`），而 `PosTanh` 虽然通过稀疏静息与正半轴高信噪比把信号端口权重拉大 3–5 倍（`SNR <= 5.57x`），但同时导致神经元响应方向高度固着（`era0_era1_signed_cos = 0.953–0.973`）。
4. **`AllTick` vs `RewTick` 的任务依赖符号反转**：
   在弱信号 `mirror_b4` 上，非提交微步以 $r_{\mathrm{off}}=0$ 持续驱动权重调节的 `AllTick` 均显著劣于仅在奖赏时刻更新的 `RewTick`（`D4` 与 `D8` 均输 `-0.0185`, $p_{\mathrm{Holm}} \le 1.61\times 10^{-4}$ ），证明无奖赏微步内的空转 RPE 放大了随机漂移；然而在强结构相关性 `mirror_s_long` 上，持续平滑更新基线与迹线的 `Pos_D4_AllTick_4D` 反而在无 Holm 校正时略优（`+0.01248`, `p_fdr = 2.83e-2`）。
5. **研究结论对仓库演进的直接指向**：本轮极其干净的阴性/半阳性实验确立了仓库下一代演化方向——**若不严格禁止 $S\to M$ 捷径并在空间连续媒介上建立可微分的局部场物理，单纯增加时间微步 $D$ 并不能促使全连接网络自行学会深度内部表达**；这直接催生了 Stage 04 系列实验（[极简流体流场原型](../04-spatial-fluid/minimal-flow-toy.md) 与 [3D 高分空间流体](../04-spatial-fluid/highres-fluid-3d.md)）。

---

## 6. 完整可复现命令与验证门禁

以下命令全部对应本实验源码与冻结证据，**严禁在 GPU 运行后台正式实验期间调用 CUDA 相关命令；离线单元测试与文档验证仅使用 CPU**：

### 6.1 GPU 核等价验证与完整复现命令（仅作归档记录）

```powershell
# 1. 运行 NVRTC CUDA vs PyTorch 严格数值等价、3 分段一致性、0 字节溢出与吞吐验证
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_kernel --verify --device cuda

# 2. 单独执行探针预检门禁（banned_tokens 审查、W3/W5 内核属性、omit_sensory~0.25、B=330 代耗）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --device cuda

# 3. 从零完整复现双世界 6 臂 x 2 种子 x 20 盲测世界 + 6 项因果控制 + N_mid 缩放（RTX 4060 Ti 约 22 分钟）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --run --device cuda --no-resume --out data/unified-tissue-probe/true_step_act_wb_20seed.json --ckpt data/unified-tissue-probe/true_step_act_wb_ckpt.pt
```

### 6.2 CPU 离线单元测试、SHA-256 核对与仓库文档校验

```powershell
# 1. CPU 离线单元测试（验证 JSON 有限性、3D/4D 解码边界及真步进 (S+M) 双排列等变性）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py

# 2. 校验冻结证据 SHA-256 字节锁（7600a5f6...4d14ef，471,527 bytes）
Get-FileHash f:\agi\docs\evidence\true-step-act-wb-v1\true_step_act_wb_20seed.json -Algorithm SHA256

# 3. 仓库文档链接、锚点与格式静态门禁（纯 CPU）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/03-minimal-graph/true-step-act-wb.md docs/evidence/true-step-act-wb-v1/README.md
.\.venv\Scripts\python.exe -B scripts/check_docs.py
```
