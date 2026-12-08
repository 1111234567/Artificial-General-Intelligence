# 无读出头统一空间局部组织（Readout-Free Tissue / 2026-04）

## 1. 实验定位、研究问题与源码/证据映射

本实验是 Minimal-Graph 路线在完成 [空间局部化 Blueprint 蓝图探测（Route-B）](spatial-route-b-blueprint.md) 之后，针对其**最后一处全局特权捷径——独立非局部读出层 $W_{M\leftarrow I}$** 进行彻底切除的架构跃迁实验。

在 Route-B（`spatial_local_probe.py`）中，内部神经元虽然受空间距离衰减、均值侧抑制 `u_bar` 和慢适应阈值 $\theta$ 约束，但最终动作决策仍依赖一套独立维护的、`64 -> 4` 全连接对称读出矩阵 $W_{\mathrm{d}}[M\leftarrow I]$，且保留读出端特权 Q-TD 更新规则（虽已取消 $W_{MI}^T$ 回传）；当 `M` 层与内部 `I` 层分离时，进化倾向于将大部分快速特征映射压入直连读出通道（`SpatialB_FrozenInternal` 与完整组统计打平）。

为此，本实验构建了 **无读出头统一空间局部组织（Readout-Free Unified Spatial Tissue）**：将全部 $N_{\mathrm{tot}} = 64$ 个神经元视为同一个 $(z, c) \in [0, 1]^2$ 空间画布中的局部动力学单元，其中前 $N_{\mathrm{int}} = 60$ 个为内部神经元，最后 $A = 4$ 个固定放置在远端边界 $z_m = 1.0$ 作为动作边界神经元（motor boundary neurons），直接与稀疏局部出口群（`exit_flag`）连接，彻底取消独立 `W_MI` 参数矩阵、取消读出权重转置反向传播与全局 Q-TD 值函数头，并将内部脉冲学习规则与边界动作输出统一到同一套局部资格迹 + 边级偏置校正 RMS + PCG Rademacher 节点微扰（或纯 Hebb）架构之下。

实验围绕三个核心科学问题展开：

1. **去特权读出后的可演化性（Evolvability without $W_{M\leftarrow I}$）**：在取消独立全连接读出层与精确权重转置反馈后，空间 Blueprint、稀疏侧抑制与局部可塑性是否仍能在 `StructuredRevisitWorld`（`mirror_s`, $T=1080$ 与 `mirror_s_long`, $T=3600$）上击败仅末端可塑对照 `RF_MotorOnly` 并追平 `V2_Full_18`？
2. **三元非线性 XOR 与长寿命盲区验证（`mirror_b4` 试金石）**：在 `13/16` 干扰端口、严格 4 动作平衡（盲猜天花板 $=0.25$）且需要三元非线性的 `RotatingSubspace4ClassWorld`（`mirror_b4`, $T=3600$）上，PCG Rademacher 并行节点微扰（`RF_Blueprint_NP`）与无微扰局部 Hebb 调制（`RF_Blueprint_Hebb`）各自如何表现？并行节点微扰的高维方差瓶颈是否会在长寿命弱关联任务中暴露？
3. **局部慢疲劳与跨期保留（Slow Fatigue & Revisit Memory）**：去除独立读出头并延长至 $T=3600$ 后，慢自适应阈值 $\theta$ 是否能稳定驱动 `revisit_first4_acc` / `revisit_first8_acc` 的跨期记忆保护，还是会被进化推向近视短半衰期遗忘？

### 源码与冻结证据映射

| 类别 | 文件路径 | 核心职责与核验范围 |
| --- | --- | --- |
| 统一空间核实现 | [readout_free_kernel.py](../../../experiments/genomic_agent/readout_free_kernel.py) | `rademacher_hash_pytorch`、`_compute_unified_traits`、`init_readout_free_batch`、`permute_readout_free_state_and_params`、`step_readout_free_pytorch` 及 NVRTC C++ CUDA 核 |
| 基准与演化脚本 | [readout_free_probe.py](../../../experiments/genomic_agent/readout_free_probe.py) | `RotatingSubspace4ClassWorld`（`mirror_b4`）、6 臂基因编码解码、SNES-Adam 演化、因果对照、$N$-缩放与跨世界零样本迁移 |
| 复用的空间底座 | [spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py) | `build_spatial_fields`、u32 位掩码打包/解包与 `DEFAULT_W_CAP = 16.0` |
| 复用的世界与对比底座 | [spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py) | `StructuredRevisitConfig`、`StructuredRevisitWorld`（`mirror_s`/`mirror_s_long`）、`V2_Full_18` 核接口 |
| V2 对照基线 | [minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py) | `V2_Full_18` 参数解码与 V2 对照逻辑 |
| 冻结证据说明 | [docs/evidence/spatial-readout-free-v1/README.md](../../evidence/spatial-readout-free-v1/README.md) | 预检通过纪录、CUDA 编译寄存器/溢出实测、双排列零差及总壁钟时间汇总 |
| 冻结实测 JSON | [readout_free_probe_20seed.json](../../evidence/spatial-readout-free-v1/readout_free_probe_20seed.json) | `769,684` 字节全量结果（SHA-256 `bbfe6128697a3c5f1ae9fc10f42c5adc7eb3b7444dd6eb6afc1a0ad1759ed410`） |
| 架构总览与术语基准 | [design.md](../../design.md)、[graph-parameter-terms.md](../../graph-parameter-terms.md) | 研究目标、拐杖清单及 `u_rms_pos` / `Subspace SNR` 术语定义 |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 三套测试世界配置

实验在三套等感官-动作维度（$P=16, A=4$）、严格隔离 `DEV_WORLD_SEEDS`（5 个演化期世界）与 `EVAL_WORLD_SEEDS`（20 个盲测世界）的非平稳连续生命周期世界中进行评测：

| 世界标签 | 世界类 | `(era_0, era_1, era_2)` 长度 | 总步数 $T$ | 信号端口结构 | 盲猜上限 | 线性 Ridge 上界 | 冻结 RO-64 上界 | 非线性 Oracle 上界 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mirror_s` | `StructuredRevisitWorld` | `(360, 360, 360)` | `1080` | 前 12 规范端口投影至 3 个潜规则因子 $(c_1,c_2,c_3)$（高冗余相关），加 4 维干扰端口；`era0 == era2` | `0.2500` | `0.3100` | `0.9995` | `1.0000` |
| `mirror_s_long` | `StructuredRevisitWorld` | `(1200, 1200, 1200)` | `3600` | 同 `mirror_s`（3.33 倍生命周期拉伸，验证长寿命适应与遗忘动力学） | `0.2500` | 复用 `mirror_s` | 复用 `mirror_s` | 复用 `mirror_s` |
| `mirror_b4` | `RotatingSubspace4ClassWorld` | `(1200, 1200, 1200)` | `3600` | 每 era 仅 **3** 个独立信标端口（$\mathrm{era}_0=\mathrm{era}_2$ 为随机抽取的前组 3 端口，$\mathrm{era}_1$ 为互斥后组 3 端口），其余 **13/16** 为 i.i.d. Rademacher 干扰 | `0.2500` | `0.2440` | `0.3555` | `1.0000` |

在 `RotatingSubspace4ClassWorld`（`mirror_b4`）的每个时间步 $t$ ，外部首先以固定高斯观测噪声 $\sigma_{\mathrm{obs}} = 0.05$ 生成 16 维输入 $\mathbf{x}_t \in \mathbb{R}^{16}$ （基信号为独立 $\pm 1$ Rademacher 流），根据当前所在阶段 $\mathrm{era} \in \{0, 1, 2\}$ 读取三元组信号端口 $(p_a, p_b, p_c)$ ，通过双 XOR 分类规则确定类别编号 $c_t \in \{0, 1, 2, 3\}$ ：

$$
c_t = 2\,\mathbb{I}\!\left[x_{t, p_a} x_{t, p_b} > 0\right] + \mathbb{I}\!\left[x_{t, p_b} x_{t, p_c} > 0\right]
$$

随后通过无不动点错排动作表 `act_tbl[era, c_t]`（分别来自 `DEV_PERMS_4` 与 `EVAL_PERMS_4`）映射到目标动作 $a_t^\star \in \{0,1,2,3\}$ 。由于双符号乘积保证四类严格等概率（$1/4$），且任一固定动作在任意阶段都恰好命中 $1/4$ ，**`mirror_b4` 与 `mirror_s` 的任意盲动或忽视感官策略的期望准确率严格封顶于 $0.25$（回报期望 $-0.50$）**。回报机制为命中给 $+1.0$ 、失手给 $-1.0$ （因果压力测试 `tax_neg005` 统一偏移 $-0.05$ ）。

### 2.2 六条对比臂与演化-盲测流水线

六条测试臂在完全统一的算力与采样预算下运行（`train_seeds = [0, 1]`、`init_pop = 128`、`evo_gens = 75`、`pop_pairs = 16`、每代候选数 $1 + 2\times 16 = 33$、`birth_reps = 2`、批规模 $B = 33 \times 2 \times 5 = 330$ 个体，评测 `eval_reps = 4`，总评测世界批规模 $20 \times 4 = 80$）：

1. **`RF_Blueprint_NP`**（41 维）：空间 $G=4$ 高斯核蓝图 + **PCG Rademacher 节点微扰（`use_np=True`）** + 慢疲劳阈值 $\theta$ + 边级偏置校正 RMS。
2. **`RF_Blueprint_Hebb`**（44 维）：完全相同的空间 $G=4$ 蓝图，**关闭微扰（`use_np=False, sigma_xi=0`）**，在可塑性调制与迹线中采用纯局部活动 $h_i$ 与基准可进化偏移 $c_{0,i}$。
3. **`RF_MotorOnly`**（41 维，`frozen_internal=True`）：编码架构同 `RF_Blueprint_NP`，但在初始化最后将内部 $60$ 个神经元的学习率置零（`lr_int = 0.0`），仅保留末端 $4$ 个边界动作神经元从顶层出口突触学习；注意其保留 41 维是因为运动神经元学习率 $lr_m$ 需先从 $z=1.0$ 处的蓝图核插值得到后再将 `lr_int` 清零。
4. **`RF_Blueprint_NoFatigue`**（36 维，`no_fatigue=True`）：直接从基因组移除 `lambda_th` 与 `kern_eta_fat[4]`，将 $\eta_{\mathrm{fat}}=0,\lambda_\theta=0$ 。
5. **`RF_Uniform_NP`**（16 维，`spatial_mode="uniform"`）：取消 $(z, c)$ 空间拓扑分化与蓝图核，全图均匀连接概率 $p_{\mathrm{conn}}$ 与标量 $\alpha, lr, \eta_{\mathrm{fat}}$ 共享，保留无读出头拓扑与节点微扰。
6. **`V2_Full_18`**（18 维，参考天花板）：来自 [Minimal-Graph v2](minimal-graph-v2-litmus.md) 的带独立 $W_{M\leftarrow I}$ 读出头、1-hop 对称权重转置 `e-prop`、Q-TD 与 `Adam`（$W_{\mathrm{cap}} = 64.0$）参考上限臂。

### 2.3 统计检验与五项因果/缩放门禁

- **主指标体系**：`overall_return`、`commit_acc`、`era0_late_acc`（`era_0` 末尾 $\min(60, L_0)$ 步）、`era1_late_acc`、`post_switch_acc`（切换后的全体提交步）、`post_switch_return`、`revisit_first4_acc`、`revisit_first8_acc`（进入 `era_2` 回归旧规则后的前 4 步与前 8 步命中率）。
- **统计推断**：在 20 个盲测世界上对双种子均分后做配对比较，报告配对均值差 $\Delta$、效应量 $\mathrm{Cohen's}\; d_z$、精确符号翻转检验 `p_exact`，并对 8 组预设两两对比做 **Holm-Bonferroni 校正（`p_holm`）**（`commit_acc` 附 Benjamini-Hochberg `p_fdr`）。
- **五项因果/结构控制与双零样本泛化**：
  1. `no_plasticity`：关闭权重与阈值在线更新（`plastic=False`）；
  2. `shuffled_reward`：时间随机打乱外部奖赏序列；
  3. `omit_sensory`：置零感官流观测，检验隐蔽偏置或盲猜泄露；
  4. `tax_neg005`：外加 `-0.05` 基础税并用 `+0.05` 校正检验回报平移不变性；
  5. `lesion_25pct`：出生时直接置零前 $25\%$ 内部神经元（RF 组 $15/60$，V2 组 $16/64$），检验系统对内部体液计算的实际依赖度；
  6. `dual_perm_trained`：已训练基因组在感官端口随机重排与动作标签随机重排双重作用下的等变性误差；
  7. 零样本宽度缩放 $N_{\mathrm{tot}} \in \{32, 48, 64, 96, 128\}$ 与跨世界零样本迁移矩阵（3 源世界 $\times$ 3 目标世界）。

---

## 3. 完整数学公式体系（严格对照源码核验）

以下所有公式均严格核对自 [readout_free_kernel.py](../../../experiments/genomic_agent/readout_free_kernel.py)（第 46–777 行）与 [readout_free_probe.py](../../../experiments/genomic_agent/readout_free_probe.py)（第 384–1088 行）。

### 3.1 统一空间坐标布局、轴对称核插值与稀疏连接拓扑

全图神经元编号为 $V = P + N_{\mathrm{tot}}$ ，其中感官端口 $S = [0, P)$ 、内部神经元 $I = [P, P + N_{\mathrm{int}})$ 、动作边界神经元 $M = [P + N_{\mathrm{int}}, P + N_{\mathrm{tot}})$ ，且 $N_{\mathrm{tot}} = N_{\mathrm{int}} + A$ 。每个内部神经元赋予 2D 坐标 $(z_i, c_i) \in (0, 1)^2$ ；每个动作边界神经元 $m \in \{0,\dots,A-1\}$ 固定放置于远端边界 $z_m = 1.0,\; c_m = (m + 0.5)/A$ 。

在 `blueprint` 模式下，内部神经元在 $z$ 轴按 $G=4$ 个高斯发育核（中心 $\mu_{z,g}$ 由排序累积间距 `0.08 + 0.84*(cumsum(q) - 0.5*q)` 决定、混合权 $w_g = \operatorname{softmax}(\ell_{\mathrm{mix}})_g$ 、带宽 $\sigma_{k,g}$ ）进行软插值得到 $\alpha_i, \eta_i, \eta_{\mathrm{fat},i}, c_{0,i}$ ；**而动作边界神经元仅依据纵向距离 $\Delta z_m = 1.0 - \mu_{z,g}$ 作横向对称（axisymmetric）插值**以维持严格动作置换等变性：

$$
k_{m,g} = \frac{w_g \exp\!\left(-\frac{(1.0 - \mu_{z,g})^2}{2\sigma_{k,g}^2}\right)}{\sum_{j=1}^{G} w_j \exp\!\left(-\frac{(1.0 - \mu_{z,j})^2}{2\sigma_{k,j}^2}\right)}, \qquad \tau_m = \sum_{g=1}^{G} k_{m,g}\,\tau_g \quad (\tau \in \{\alpha, \eta, \eta_{\mathrm{fat}}, c_0\})
$$

若设置 `frozen_internal=True`（`RF_MotorOnly`），系统在完成上述 $\eta_m$ 插值后显式将全部内部神经元学习率清零（ $\eta_i \leftarrow 0$ for $i < N_{\mathrm{int}}$ ）。稀疏连接掩码完全局域化：**禁止 $S\to M$ 与 $M\to M$ 边**，内部与进出连接分别由独立概率与出口区（`exit_bool`）决定，且竞争掩码 `comp_mask` **显式剔除自环**：

$$
p_{i\leftarrow s}^{IS} = \exp\!\left(-\frac{z_i^2}{2\sigma_s^2}\right), \quad p_{i\leftarrow j}^{II} = \mathbb{I}[i \neq j]\exp\!\left(-\frac{d_{ij}^2}{2r_{\mathrm{loc}}^2}\right), \quad \text{exit}_i \sim \operatorname{Bernoulli}\!\left(\exp\!\left(-\frac{(1.0 - z_i)^2}{2\sigma_m^2}\right)\right)
$$

其中几何距离带可进化方向偏移 $d_{ij}^2 = \left((z_i - z_j) - \delta_{\mathrm{drift}}\right)^2 + (c_i - c_j)^2$ ，并强制至少保证 top-$z$ 的 $n_{\mathrm{floor}} = \max(4, \lfloor N_{\mathrm{int}}/8 \rfloor)$ 个内部节点开启 `exit_flag`；竞争抑制半径 $r_{\mathrm{comp}}$ 钳位在 $[0.08, 0.70]$ ，内部侧抑制掩码为 $\mathbb{I}[d_{ij}^2 \le r_{\mathrm{comp}}^2 \land i \neq j]$ ，边界动作节点间采用均匀异动竞争 $w^{\mathrm{comp}}_{mm'} = \mathbb{I}[m \neq m']/(A - 1)$ 。所有有效突触权阵均采用 $\mu\mathrm{P}$ 度数反比初始化与学习率缩放 $d^{-1}_{\mathrm{in}}$ （非零 $W_{\mathrm{init}}[M\leftarrow I] = \sigma_{IM}/\sqrt{d_{mi}}$ ，其余初始化为 $W_{\mathrm{init}} \sim \mathcal{N}(0, \sigma_{\mathrm{blk}}^2 / d_{\mathrm{in}})$ ）。

### 3.2 子步内部动力学、$u_{\mathrm{rms,pos}}$ 稀疏侧抑制与无状态 32-bit PCG Rademacher 节点微扰

在每个外部时间步 $t$ ，内部节点运行 $k_{\mathrm{inner}} = 2$ 个微积分步（子步松弛率 $\alpha_{\mathrm{sub}, i} = 1 - \operatorname{clamp}(1 - \alpha_i, 10^{-5}, 1)^{1/k_{\mathrm{inner}}}$ ）。令当前子步合并突触净电流为 $u^{\mathrm{int}}_i$ ，只取正部分的局域均方根电流 $u_{\mathrm{rms},i}$ 、净去极化潜力 $u^{\mathrm{net}}_i$ 以及无扰干净脉冲响应 $a^{\mathrm{clean}}_i$ 定义为：

$$
\begin{aligned}
u^{\mathrm{int}}_i &= \sum_{s \in S} W_{\mathrm{eff},is}\,\tilde{x}_{t,s} + \sum_{j \in I} W_{\mathrm{eff},ij}\,h^{\mathrm{work}}_j + \sum_{m \in M} W_{\mathrm{eff},im}\,a^{\mathrm{prev}}_m + w_{\delta,i}\tanh(\delta^{\mathrm{prev}}) + b_{\mathrm{init},i} \\
u_{\mathrm{rms}, i} &= \sqrt{\frac{1}{N^{\mathrm{comp}}_i}\sum_{j \neq i} \mathbb{I}[j \in \mathcal{N}_{\mathrm{comp}}(i)]\,\max\!\left(0,\, u^{\mathrm{int}}_j\right)^2 + 10^{-8}}, \qquad a^{\mathrm{clean}}_i = \max\!\left(0,\, \tanh\!\left(u^{\mathrm{int}}_i - \gamma_{\mathrm{inh}} u_{\mathrm{rms}, i} - \theta_i\right)\right)
\end{aligned}
$$

在 `use_np=True` 时，CUDA 与 PyTorch 共享比特严格一致的 32-bit 无符号哈希 `rademacher_hash`（每条微步按 `(noise_seed, b, t*k_inner + k, i)` 计算），将第 31 位映射为 $\xi_i \in \{-1.0, +1.0\}$ ：

$$
\begin{aligned}
h_0 &= \left((s_0 \cdot 747796405 + 2891336453) \oplus (b \cdot 1664525) \oplus (t_k \cdot 1013904223) \oplus (i \cdot 374761393)\right) \bmod 2^{32} \\
h_1 &= \left(((h_0 \gg \mathrm{sh}) \oplus h_0) \cdot 277803737\right) \bmod 2^{32}, \quad \mathrm{sh} = (h_0 \gg 28) + 4, \qquad \xi_i = 2\,\mathrm{Bit}_{31}\!\left((h_1 \gg 22) \oplus h_1\right) - 1
\end{aligned}
$$

将 $\sigma_\xi \xi_i$ 注入抑制后阈值潜力得到带噪响应 $a^{\mathrm{noisy}}_i = \max(0, \tanh(u^{\mathrm{net}}_i + \sigma_\xi \xi_i))$ 并记录局部节点微扰信号 $\Delta h^{\mathrm{sub}}_i = \alpha_{\mathrm{sub},i}\,(a^{\mathrm{noisy}}_i - a^{\mathrm{clean}}_i)\,L_i$ （其中 $L_i \in \{0,1\}$ 为损伤掩码）；在 `use_np=False`（`RF_Blueprint_Hebb`）时，$\Delta h^{\mathrm{sub}}_i$ 退化为纯激活状态 $h^{\mathrm{work}}_i$ 本身。内部突触前电流对 S/M 端口在 $k_{\mathrm{inner}}$ 微步上累积 $\Delta h^{\mathrm{acc}}_i$ ，而对 I–I 递归则保留末子步微扰 $\Delta h^{\mathrm{last}}_i$ 与末前隐状态 $h^{\mathrm{last}}_i$ 。

### 3.3 统一标量 TD 奖赏误差、慢适应疲劳阈值与 Instar 边级偏置校正 RMS 更新

在 $t_{\mathrm{step}} > 0$ 且开启可塑性时，整个网络使用唯一的全局标量基线 $v_0$ （无任何独立 Q-TD 向量头）：

$$
\delta_t = \operatorname{clip}\!\left(r_{t-1} - v_0,\; -3.0,\; 3.0\right), \qquad v_0 \leftarrow \operatorname{clip}\!\left(v_0 + v_{\mathrm{lr}}\,\delta_t,\; -3.0,\; 3.0\right)
$$

全部 $N_{\mathrm{tot}}$ 个神经元共享同一套慢疲劳稳态阈值演化规则（钳位上界提高至 $8.0$ ，较 Route-B 的 $6.0$ 更宽）以及基于瞬时 TD 惊奇度衰减的权重保真项：

$$
\theta_n \leftarrow \operatorname{clip}\!\left((1 - \lambda_\theta)\,\theta_n - \eta_{\mathrm{fat},n}\,\delta_t\,h^{\mathrm{prev}}_n,\; 0.0,\; 8.0\right) L_n, \qquad k^{\mathrm{keep}}_w = 1 - \min\!\left(0.99,\; \rho_0\,|\tanh(\delta_t)|\right)
$$

第三因子调制号 $m_n$ 按学习模式二选一：微扰臂仅用零均值双曲误差 $m_n = \tanh(\delta_t)$ ；纯 Hebb 臂叠加可进化基线漂移 $m_n = c_{0,n} + \tanh(\delta_t)$ 。针对每条有效边 $(u \to n)$ ，利用局部后突触迹 $e^{\mathrm{post}}_n$ 构造 **Instar 阻尼因子**，并用带时间偏置校正的局域二阶矩 $V_{\mathrm{sq},nu}$ 做边级 RMSProp/Adam 自适应步长归一化（`ADAPT_EPS = 1e-4`、`w_cap = 16.0`）：

$$
\begin{aligned}
g_{nu} &= m_n\,E_{nu}, \qquad V_{\mathrm{sq},nu} \leftarrow \beta_2\,V_{\mathrm{sq},nu} + (1 - \beta_2)\,g_{nu}^2, \qquad k^{\mathrm{inst}}_n = \frac{1}{1 + 0.25\,\eta_n\,|m_n|\,e^{\mathrm{post}}_n} \\
W_{\mathrm{d},nu} &\leftarrow \operatorname{clip}\!\left(k^{\mathrm{keep}}_w\,k^{\mathrm{inst}}_n\,W_{\mathrm{d},nu} + k^{\mathrm{inst}}_n\,\eta_n\,\frac{g_{nu}}{\sqrt{V_{\mathrm{sq},nu} / \max(1 - \beta_2^{t}, 10^{-6})} + 10^{-4}},\; -w_{\mathrm{cap}},\; w_{\mathrm{cap}}\right) M^{\mathrm{valid}}_{nu}
\end{aligned}
$$

其中最终生效权重矩阵保持 $\mu\mathrm{P}$ 度数反比缩放：$W_{\mathrm{eff},nu} = W_{\mathrm{init},nu} + d_{\mathrm{in},nu}^{-1} W_{\mathrm{d},nu}$ 。

### 3.4 边界动作神经元整合、稀疏交叉竞争采样与策略微扰迹

在微步循环完成后，4 个边界动作神经元 $m \in \{0,\dots,A-1\}$ （对应总索引 $N_{\mathrm{int}} + m$ ）只通过局部出口权阵收集内部神经元激活，并彼此竞争：

$$
u_m = \sum_{j \in I_{\mathrm{exit}}} W_{\mathrm{eff},mj}\,h^{\mathrm{new}}_j, \qquad u_{\mathrm{rms},m} = \sqrt{\frac{1}{A - 1}\sum_{m' \neq m} \max(0, u_{m'})^2 + 10^{-8}}, \qquad z_m = \frac{(u_m - \gamma_{\mathrm{inh}} u_{\mathrm{rms},m} - \theta_m)\,L_m}{\tau_{\mathrm{temp}}}
$$

通过严格排列不变的对数求和（按动作排序累加消除浮点非结合律）计算 softmax 概率 $\pi_m$ 与归一化对数配分函数 $\log Z$ ；在非确定性采样下加注 Gumbel 流噪声选出最终动作 $a_t = \arg\max_m (z_m - \log Z + \varepsilon^{\mathrm{Gumbel}}_{t,m})$ 并构造 one-hot 向量 $\mathbf{a}^{\mathrm{new}} \in \{0,1\}^A$ 。随后，**边界神经元复用完全同构的微扰残差或 Hebbian 活性进入全局资格迹更新**（其中对动作神经元无需再投掷 Rademacher 噪声，因为策略采样残差 $a_m - \pi_m$ 本身即是严格零期望的无偏 REINFORCE 节点微扰！）：

$$
\Delta h_m = \begin{cases} (a^{\mathrm{new}}_m - \pi_m)\,L_m, & \text{if } \mathrm{use\_np}=\mathrm{True}, \\ a^{\mathrm{new}}_m\,L_m, & \text{if } \mathrm{use\_np}=\mathrm{False}, \end{cases} \qquad e^{\mathrm{post}}_n \leftarrow \left((1 - \alpha_n)\,e^{\mathrm{post}}_n + \alpha_n\,|\Delta h_n|\right) L_n
$$

全部边迹 $E_T \in \mathbb{R}^{V \times N_{\mathrm{tot}}}$ 统一按照神经元自身平滑时间常数 $\alpha_n$ 进行指数更新：

$$
E_{nu} \leftarrow (1 - \alpha_n)\,E_{nu} + \alpha_n \times \begin{cases} \Delta h^{\mathrm{acc}}_i \cdot \tilde{x}_{t,s}, & (u=s \in S,\; n=i \in I), \\ \Delta h^{\mathrm{acc}}_i \cdot a^{\mathrm{prev}}_m, & (u=m \in M,\; n=i \in I), \\ \Delta h^{\mathrm{last}}_i \cdot h^{\mathrm{last}}_j, & (u=j \in I,\; n=i \in I), \\ \Delta h_m \cdot h^{\mathrm{new}}_j, & (u=j \in I,\; n=m \in M). \end{cases}
$$

---

## 4. 完整基因 / 超参数编码解码全表

对照 [readout_free_probe.py](../../../experiments/genomic_agent/readout_free_probe.py)（第 384–548 行）及 [readout_free_kernel.py](../../../experiments/genomic_agent/readout_free_kernel.py)（第 26–39 行），所有结构常数、6 臂基因组逐维解码与演化超参数如下。

### 4.1 固定结构常数（不可遗传）

| 参数名 | 源码取值 | 作用范围 |
| --- | --- | --- |
| $N_{\mathrm{tot}}, N_{\mathrm{int}}, A, P, V$ | `64, 60, 4, 16, 80` | 基准规模（$N_{\mathrm{int}} = N_{\mathrm{tot}} - A,\; V = P + N_{\mathrm{tot}}$） |
| `SCALE_NEURONS` | `(32, 48, 64, 96, 128)` | 零样本宽度外推规模序列 |
| $k_{\mathrm{inner}}$ | `2` | 每一外部时间步内的微积分迭代步数 |
| $G$ | `4` | `blueprint` 模式下 $z$ 轴发育高斯核个数 |
| `ADAPT_EPS` | `1e-4` | 边级偏置校正 RMS 分母阻尼常数 |
| `DEFAULT_W_CAP` | `16.0` | `RF_*` 各臂可塑权重 $W_d$ 钳位上界（`V2_Full_18` 的 `V2_W_CAP` 为 `64.0`） |
| `r_comp` 硬边界 | `[0.08, 0.70]` | `init_readout_free_batch` 内部对有效竞争半径再钳位 |
| `theta` 硬边界 | `[0.0, 8.0]` | 慢疲劳阈值硬限幅区间 |
| `MAX_P, MAX_N, MAX_A` | `64, 128, 8` | NVRTC CUDA 核静态位掩码容量上限 |

### 4.2 `RF_Uniform_NP` 16 维完整基因编码解码表

| 维序号 | 参数名 | 初值中心 $g_k^{(0)}$ | 精确解码公式 | 初值解码值 | 物理范围 |
| --- | --- | --- | --- | --- | --- |
| `0` | `p_conn_uniform` | `-0.4` | $0.05 + 0.90\,\sigma(g_0)$ | `0.4112` | $(0.05, 0.95)$ |
| `1` | `gamma_inh` | `-0.2` | $2.50\,\sigma(g_1)$ | `1.1254` | $(0, 2.50)$ |
| `2` | `is_IS` | `-0.1` | $3.00\,\sigma(g_2)$ | `1.4251` | $(0, 3.00)$ |
| `3` | `is_II` | `-0.4` | $3.00\,\sigma(g_3)$ | `1.2040` | $(0, 3.00)$ |
| `4` | `is_IM` | `-1.5` | $2.00\,\sigma(g_4)$ | `0.3649` | $(0, 2.00)$ |
| `5` | `is_b` | `-1.8` | $2.00\,\sigma(g_5)$ | `0.2837` | $(0, 2.00)$ |
| `6` | `w_delta_std` | `-1.8` | $2.00\,\sigma(g_6)$ | `0.2837` | $(0, 2.00)$ |
| `7` | `lambda_th` | `0.0` | $0.0002 \cdot 500^{\sigma(g_7)}$ | `0.00447` | $[0.0002, 0.10]$ |
| `8` | `sigma_xi` | `-1.2` | $0.02 + 0.78\,\sigma(g_8)$ | `0.2006` | $(0.02, 0.80)$ |
| `9` | `v_lr` | `-0.8` | $0.30\,\sigma(g_9)$ | `0.0930` | $(0, 0.30)$ |
| `10` | `rho_0` | `-2.2` | $0.02\,\sigma(g_{10})$ | `0.0020` | $(0, 0.02)$ |
| `11` | `temp` | `-1.0` | $0.04 + 0.36\,\sigma(g_{11})$ | `0.1368` | $(0.04, 0.40)$ |
| `12` | `beta_2` | `1.2` | $0.80 + 0.198\,\sigma(g_{12})$ | `0.9522` | $(0.80, 0.998)$ |
| `13` | `uniform_alpha` | `0.2` | $0.05 + 0.94\,\sigma(g_{13})$ | `0.5668` | $(0.05, 0.99)$ |
| `14` | `uniform_lr_int` | `-1.5` | $1.50\,\sigma(g_{14})$ | `0.2736` | $(0, 1.50)$ |
| `15` | `uniform_eta_fat` | `-0.8` | $3.00\,\sigma(g_{15})$ | `0.9301` | $(0, 3.00)$ |

注：`RF_Uniform_NP` 的 `uniform_c0 = 0.0` 固定为常数；`init_std_blocks` 第三项在构造阶段映射为 `(is_IS, is_II, is_IM)`。

### 4.3 `RF_Blueprint_*` 系列（41D / 36D / 44D）完整基因编码解码表

四条蓝图臂共享相同的主干逻辑，仅通过条件字段裁剪：
- **`RF_Blueprint_NP`** 与 **`RF_MotorOnly`**（均 **41 维**）：保留全部 17 维全局标量头部 + 24 维核分布尾部（`RF_MotorOnly` 保留 `kern_lr_int[4]` 以经 $z=1.0$ 边界插值生成 $\eta_m$ ，随后仅在神经元初始化内部置 $\eta_{0..59} = 0$ ）。
- **`RF_Blueprint_NoFatigue`**（**36 维**）：从头部删除 `lambda_th`、从尾部删除 `kern_eta_fat[4]`，强制 $\lambda_\theta = 0,\;\eta_{\mathrm{fat}} = 0$ 。
- **`RF_Blueprint_Hebb`**（**44 维**）：从头部删除 `sigma_xi`（强制 $\sigma_\xi = 0,\;\mathrm{use\_np}=\mathrm{False}$ ），并在尾部末尾追加 4 维 `kern_c0[4]`（16 维头部 + 28 维尾部）。

#### 头部（全局结构与调制超参数，16–17 维）

| 条件序号 | 参数名 | 所属臂存在性 | 初值中心 $g^{(0)}$ | 精确解码公式 | 初值解码值 |
| --- | --- | --- | --- | --- | --- |
| `0` | `sigma_s` | 全部 4 臂 | `-0.4` | $0.15 + 1.35\,\sigma(g)$ | `0.6918` |
| `1` | `sigma_m` | 全部 4 臂 | `-0.4` | $0.15 + 1.35\,\sigma(g)$ | `0.6918` |
| `2` | `r_loc` | 全部 4 臂 | `-0.4` | $0.10 + 0.55\,\sigma(g)$ | `0.3207` |
| `3` | `r_comp` | 全部 4 臂 | `-0.6` | $0.10 + 0.45\,\sigma(g)$ | `0.2594` |
| `4` | `drift_z` | 全部 4 臂 | `0.0` | $0.30\,\tanh(0.4\,g)$ | `0.0000` |
| `5` | `gamma_inh` | 全部 4 臂 | `-0.2` | $2.50\,\sigma(g)$ | `1.1254` |
| `6` | `is_IS` | 全部 4 臂 | `-0.1` | $3.00\,\sigma(g)$ | `1.4251` |
| `7` | `is_II` | 全部 4 臂 | `-0.4` | $3.00\,\sigma(g)$ | `1.2040` |
| `8` | `is_IM` | 全部 4 臂 | `-1.5` | $2.00\,\sigma(g)$ | `0.3649` |
| `9` | `is_b` | 全部 4 臂 | `-1.8` | $2.00\,\sigma(g)$ | `0.2837` |
| `10` | `w_delta_std` | 全部 4 臂 | `-1.8` | $2.00\,\sigma(g)$ | `0.2837` |
| `cond` | `lambda_th` | 除 `NoFatigue` 外（索引 11） | `0.0` | $0.0002 \cdot 500^{\sigma(g)}$ | `0.00447` |
| `cond` | `sigma_xi` | 除 `Hebb` 外（`NP`/`MotorOnly` 索引 12，`NoFatigue` 索引 11） | `-1.2` | $0.02 + 0.78\,\sigma(g)$ | `0.2006` |
| `+0` | `v_lr` | 全部 4 臂（13 / 12 / 12） | `-0.8` | $0.30\,\sigma(g)$ | `0.0930` |
| `+1` | `rho_0` | 全部 4 臂（14 / 13 / 13） | `-2.2` | $0.02\,\sigma(g)$ | `0.0020` |
| `+2` | `temp` | 全部 4 臂（15 / 14 / 14） | `-1.0` | $0.04 + 0.36\,\sigma(g)$ | `0.1368` |
| `+3` | `beta_2` | 全部 4 臂（16 / 15 / 15） | `1.2` | $0.80 + 0.198\,\sigma(g)$ | `0.9522` |

#### 尾部（$G=4$ 个高斯发育核参数，20–28 维）

| 切片（偏移量） | 参数块（每块 4 维） | 所属臂存在性 | 初值中心 $g^{(0)}$ | 精确解码公式 |
| --- | --- | --- | --- | --- |
| `0..3` | `kern_z_logits[0..3]` | 全部 4 臂 | `[0.0, 0.0, 0.0, 0.0]` | $\mu_z = 0.08 + 0.84\,(\operatorname{cumsum}(q) - 0.5\,q),\; q = \operatorname{softmax}(g)$ |
| `4..7` | `kern_sigma[0..3]` | 全部 4 臂 | `[-0.7, -0.7, -0.7, -0.7]` | $0.10 + 0.45\,\sigma(g)$ （初值 `0.2493`） |
| `8..11` | `kern_mix_logits[0..3]` | 全部 4 臂 | `[0.0, 0.0, 0.0, 0.0]` | $w_{\mathrm{mix}} = \operatorname{softmax}(g)$ |
| `12..15` | `kern_alpha[0..3]` | 全部 4 臂 | `[0.8, 0.3, -0.2, 0.5]` | $0.05 + 0.94\,\sigma(g)$ |
| `16..19` | `kern_lr_int[0..3]` | 全部 4 臂（含 `MotorOnly`） | `[-1.5, -1.5, -1.5, -1.5]` | $1.50\,\sigma(g)$ （初值 `0.2736`） |
| `20..23` | `kern_eta_fat[0..3]` | 除 `NoFatigue` 外 | `[-0.8, -0.8, -0.8, -0.8]` | $3.00\,\sigma(g)$ （初值 `0.9301`） |
| `24..27` | `kern_c0[0..3]` | **仅 `RF_Blueprint_Hebb`** | `[-1.2, -1.2, -1.2, -1.2]` | $\sigma(g)$ （初值 `0.2315`） |

参考上限臂 **`V2_Full_18`** 采用与 [Minimal-Graph v2](minimal-graph-v2-litmus.md) 完全相同的 18 维基因解码（通过 `init_v2_compact_batch` 实例化 `V2_Full_18` 基因空间）。

### 4.4 SNES-Adam 演化与两阶段选择协议

每条演化轨迹执行以下步骤（`train_rf_arm_seed`）：
1. **初始随机散射筛选**：以基因先验中心 `center_init` 加零均值正态扰动 $\mathcal{N}(0, 0.90^2 I)$ 构造 `init_pop = 128` 候选体（第 0 号固定为无扰中心 `center_init`），在 5 个 `dev` 世界上测得得分最高者作为迭代起点 `init_best`。
2. **反对称 SNES + Adam 迭代（`evo_gens = 75`）**：每代采样 `pop_pairs = 16` 对反对称噪声 $(+z_p, -z_p)$ 构造 $1 + 32$ 候选体，按秩次效用映射为 $u_r = r/(n_{\mathrm{off}}-1) - 0.5$ ，以线退火扰动 $\sigma(t) = 0.35 \to 0.04$ 与线退火学习率 $\eta_{\mathrm{evo}}(t) = 0.14 \to 0.03$ 、带 $10^{-4}$ L2 衰减与 Adam $(\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8})$ 更新演化中心 `center`。
3. **4 阶段复核选优**：演化完成后将 `init_best`、`evo_mid`（第 `evo_gens//2 - 1 = 36` 代中心）、`evo_best`（历史最高个体）与 `evo_center`（终代中心）在 4 个独立 `birth_reps` 下重新测试 `dev` 分数，择优交付给后续全盲测。

---

## 5. 核心实测结果、消融控制与诚实边界

以下所有数据均直接提取并程序化核对自冻结证据 [readout_free_probe_20seed.json](../../evidence/spatial-readout-free-v1/readout_free_probe_20seed.json)（总计 `1376.39 s` 运行时长：`mirror_s 217.51 s`、`mirror_s_long 555.88 s`、`mirror_b4 595.17 s`）及 [docs/evidence/spatial-readout-free-v1/README.md](../../evidence/spatial-readout-free-v1/README.md)。

### 5.1 预检等价性、硬件汇编特征与 `mirror_b4` $T=3600$ 代耗

- **数值等价与双排列不变性**：三世界全部流对齐（`obs_diff = 0.0`, `rew_diff = 0.0`, `cm_mis = 0`, `hm_mis = 0`）；Readout-Free 空间 CUDA 核与 PyTorch 参考前向差异 `u_net_diff <= 3.28e-7`、`wd_diff <= 5.48e-5`、`rew_diff = 0.0`、`chunk3_vs_chunk1_diff = 0.0`；全部 6 条臂在 `mirror_b4` 预检及全部训练后模型上的感官+动作双重排列（`dual_perm`）误差严格为 **`0.0`（0 次动作错配）**。
- **CUDA 编译资源与吞吐**：`spatial-readout-free-v1` 的 `P16_N64_A4` Readout-Free CUDA 核实测 `num_regs=85, shared_bytes=1704, local_spill_bytes=128`；对照组 `v2_kernel_attrs_P16_N64_A4` 在 JSON 预检中为 `num_regs=96, shared_bytes=2748, local_spill_bytes=192`。在最重的 `mirror_b4`（$T=3600$）单代演化中，`RF_Blueprint_NP` 仅耗时 **`0.4944 s/gen`**（`RF_Blueprint_Hebb 0.4945`、`RF_MotorOnly 0.4032`、`RF_Blueprint_NoFatigue 0.4961`、`RF_Uniform_NP 0.4511`），比带读出头与 1-hop 转置的 `V2_Full_18`（`0.7937 s/gen`）快约 `37.7%`。

### 5.2 三世界盲测主成绩、内部诊断与演化超参数解码

#### 表 1：`mirror_s`（$T=1080$，双种子 $\times$ 20 盲测世界 $\times$ 4 出生重复）实测对比

| 对比臂 | `overall_return` [95% CI] | `commit_acc` [95% CI] | `era0` / `era1` 末段 | `psa` | `rev4` / `rev8` | 双种子 `commit_acc` | `wd_is` / `wd_ii` / `wd_mi` | `act` / `theta` / `jacc` | `SNR_e0` / `SNR_e1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`RF_Blueprint_NoFatigue`** | **`+0.3591`** [+0.3447, +0.3727] | **`0.6795`** [0.6723, 0.6864] | `0.8743` / `0.8588` | `0.6448` | `0.0578` / `0.0719` | `0.6769, 0.6822` | `1.720 / 0.899 / 2.069` | `0.1361 / 0.0000 / 0.7287` | `1.0155 / 1.0184` |
| `RF_Blueprint_NP` | `+0.3211` [+0.3086, +0.3333] | `0.6605` [0.6543, 0.6667] | `0.8509` / `0.8429` | `0.6301` | `0.0594` / `0.0758` | `0.6526, 0.6685` | `2.507 / 1.253 / 2.199` | `0.1417 / 0.0457 / 0.7368` | `1.0170 / 1.0204` |
| `RF_Uniform_NP` | `+0.3148` [+0.3021, +0.3267] | `0.6574` [0.6510, 0.6633] | `0.8503` / `0.8327` | `0.6256` | `0.0578` / `0.0820` | `0.6418, 0.6730` | `3.296 / 1.516 / 1.868` | `0.1165 / 0.0053 / 0.6760` | `1.0282 / 1.0375` |
| `RF_MotorOnly` | `+0.2857` [+0.2721, +0.2997] | `0.6428` [0.6361, 0.6498] | `0.8474` / `0.8101` | `0.6031` | `0.0563` / `0.0805` | `0.6209, 0.6648` | `0.000 / 0.000 / 2.432` | `0.1674 / 0.0384 / 0.8680` | `1.0109 / 1.0109` |
| `V2_Full_18` | `+0.1117` [+0.0981, +0.1257] | `0.5558` [0.5491, 0.5629] | `0.6429` / `0.6844` | `0.5799` | `0.1328` / `0.1781` | `0.4719, 0.6398` | `10.169 / 0.707 / 3.691` | `0.9982 / 0.0000 / 1.0000` | `1.6275 / 1.7155` |
| `RF_Blueprint_Hebb` | `+0.0313` [+0.0134, +0.0480] | `0.5156` [0.5067, 0.5240] | `0.6395` / `0.5989` | `0.4952` | `0.1328` / `0.1742` | `0.5140, 0.5173` | `4.861 / 2.786 / 2.135` | `0.1141 / 0.0444 / 0.4024` | `1.5260 / 1.4899` |

#### 表 2：`mirror_s_long`（$T=3600$）实测对比

| 对比臂 | `overall_return` [95% CI] | `commit_acc` [95% CI] | `era0` / `era1` 末段 | `psa` | `rev4` / `rev8` | 双种子 `commit_acc` | `wd_is` / `wd_ii` / `wd_mi` | `act` / `theta` / `jacc` | `SNR_e0` / `SNR_e1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`RF_Blueprint_NP`** | **`+0.6860`** [+0.6792, +0.6925] | **`0.8430`** [0.8396, 0.8463] | `0.9574` / `0.9621` | `0.8312` | `0.0219` / `0.0281` | `0.8342, 0.8518` | `3.094 / 2.351 / 3.526` | `0.1563 / 0.0565 / 0.7565` | `1.0403 / 1.0575` |
| `V2_Full_18` | `+0.6782` [+0.6618, +0.6924] | `0.8391` [0.8309, 0.8462] | `0.9663` / `0.9823` | `0.8686` | `0.0234` / `0.0664` | `0.8362, 0.8420` | `8.473 / 1.482 / 3.360` | `0.9987 / 0.0000 / 1.0000` | `2.4264 / 2.6397` |
| `RF_Blueprint_NoFatigue` | `+0.6776` [+0.6716, +0.6838] | `0.8388` [0.8358, 0.8419] | `0.9581` / `0.9597` | `0.8236` | `0.0141` / `0.0234` | `0.8325, 0.8452` | `3.033 / 1.984 / 3.483` | `0.1387 / 0.0000 / 0.7076` | `1.0364 / 1.0496` |
| `RF_Uniform_NP` | `+0.6641` [+0.6578, +0.6704] | `0.8320` [0.8289, 0.8352] | `0.9603` / `0.9543` | `0.8048` | `0.0281` / `0.0266` | `0.8311, 0.8330` | `4.191 / 2.116 / 2.793` | `0.0775 / 0.0038 / 0.6412` | `1.0375 / 1.0414` |
| `RF_MotorOnly` | `+0.6552` [+0.6411, +0.6690] | `0.8276` [0.8205, 0.8345] | `0.9713` / `0.9726` | `0.7926` | `0.0172` / `0.0234` | `0.8176, 0.8377` | `0.000 / 0.000 / 3.463` | `0.1812 / 0.0307 / 0.8923` | `1.0112 / 1.0112` |
| `RF_Blueprint_Hebb` | `+0.4858` [+0.4716, +0.5004] | `0.7429` [0.7358, 0.7502] | `0.8229` / `0.8079` | `0.7480` | `0.0828` / `0.1164` | **`0.6079, 0.8780`** | `6.899 / 4.453 / 5.783` | `0.1573 / 0.0334 / 0.7141` | `1.6727 / 1.6771` |

#### 表 3：`mirror_b4`（$T=3600$，13/16 干扰端口与三元双 XOR）实测对比

| 对比臂 | `overall_return` [95% CI] | `commit_acc` [95% CI] | `era0` / `era1` 末段 | `psa` | `rev4` / `rev8` | 双种子 `commit_acc` | `wd_is` / `wd_ii` / `wd_mi` | `act` / `theta` / `jacc` | `SNR_e0` / `SNR_e1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `V2_Full_18`（参照上限） | **`-0.0949`** [-0.0990, -0.0907] | **`0.4525`** [0.4505, 0.4546] | `0.4929` / `0.4964` | `0.4495` | `0.2328` / `0.2570` | `0.4525, 0.4526` | `12.441 / 0.404 / 2.341` | `0.9966 / 0.0000 / 1.0000` | `2.1396 / 2.1277` |
| **`RF_Blueprint_Hebb`** | **`-0.2444`** [-0.2512, -0.2373] | **`0.3778`** [0.3744, 0.3814] | `0.4555` / `0.4707` | `0.3754` | `0.2328` / `0.2437` | `0.3748, 0.3809` | `3.082 / 2.073 / 1.044` | `0.0878 / 0.0474 / 0.4112` | **`2.2989 / 2.2241`** |
| `RF_MotorOnly` | `-0.4211` [-0.4247, -0.4178] | `0.2894` [0.2877, 0.2911] | `0.2960` / `0.3036` | `0.2898` | `0.2172` / `0.2227` | `0.2907, 0.2882` | `0.000 / 0.000 / 1.499` | `0.1735 / 0.1224 / 0.8538` | `0.9984 / 1.0057` |
| `RF_Uniform_NP` | `-0.4331` [-0.4374, -0.4285] | `0.2835` [0.2813, 0.2857] | `0.3127` / `0.2955` | `0.2801` | `0.2313` / `0.2391` | `0.2862, 0.2807` | `2.096 / 1.773 / 1.386` | `0.1101 / 0.0160 / 0.4853` | `1.1798 / 1.1440` |
| `RF_Blueprint_NoFatigue` | `-0.4464` [-0.4512, -0.4418] | `0.2768` [0.2744, 0.2791] | `0.2921` / `0.2906` | `0.2751` | `0.2484` / `0.2461` | `0.2729, 0.2808` | `2.517 / 2.230 / 1.115` | `0.2194 / 0.0000 / 0.7220` | `1.0489 / 1.0527` |
| **`RF_Blueprint_NP`（塌缩）** | **`-0.4540`** [-0.4580, -0.4504] | **`0.2730`** [0.2710, 0.2748] | `0.2788` / `0.2754` | `0.2724` | `0.2078` / `0.2305` | `0.2673, 0.2787` | `2.503 / 2.317 / 1.200` | `0.2317 / 0.0910 / 0.8154` | `1.0284 / 1.0172` |

#### 表 4：8 组预设配对检验汇总（`overall_return` 差值 $\Delta_{\mathrm{ov}}$、Cohen's $d_z$ 与 `p_holm`）

| 配对对比（左 vs 右） | `mirror_s`: $\Delta_{\mathrm{ov}}$ / $d_z$ / `p_holm` | `mirror_s_long`: $\Delta_{\mathrm{ov}}$ / $d_z$ / `p_holm` | `mirror_b4`: $\Delta_{\mathrm{ov}}$ / $d_z$ / `p_holm` |
| --- | --- | --- | --- |
| `RF_Blueprint_NP vs RF_MotorOnly` | `+0.03542` / `+1.07` / **`6.00e-4`** | `+0.03076` / `+1.01` / **`1.91e-3`** | **`-0.03290` / `-3.11` / `1.60e-5`** （显著反超失利） |
| `RF_Blueprint_NP vs RF_Blueprint_Hebb` | `+0.28983` / `+6.21` / `1.60e-5` | `+0.20018` / `+5.36` / `1.60e-5` | **`-0.20966` / `-12.52` / `1.60e-5`** |
| `RF_Blueprint_NP vs RF_Blueprint_NoFatigue` | **`-0.03800` / `-1.33` / `1.60e-5`** （去疲劳显著更优） | `+0.00836` / `+0.48` / `1.45e-1`（无显著差异） | `-0.00764` / `-0.95` / `1.16e-3` |
| `RF_Blueprint_NP vs RF_Uniform_NP` | `+0.00628` / `+0.20` / `3.73e-1` | `+0.02195` / `+1.37` / **`2.28e-4`** | `-0.02095` / `-1.88` / `1.60e-5` |
| `RF_Blueprint_NP vs V2_Full_18` | **`+0.20939` / `+5.30` / `1.60e-5`** | `+0.00782` / `+0.24` / `4.88e-1`（统计追平） | `-0.35911` / `-26.79` / `1.60e-5` |
| `RF_Blueprint_Hebb vs RF_MotorOnly` | `-0.25441` / `-5.35` / `1.60e-5` | `-0.16942` / `-3.10` / `1.60e-5` | **`+0.17676` / `+10.69` / `1.60e-5`** （唯一跑出强信号） |
| `RF_Uniform_NP vs RF_MotorOnly` | `+0.02913` / `+0.81` / `3.30e-3` | `+0.00881` / `+0.27` / `4.88e-1` | `-0.01195` / `-0.97` / `1.16e-3` |
| `V2_Full_18 vs RF_MotorOnly` | `-0.17397` / `-4.11` / `1.60e-5` | `+0.02294` / `+0.60` / `5.77e-2` | `+0.32620` / `+27.81` / `1.60e-5` |

### 5.3 五项因果控制、`lesion_25pct` 局部依赖度与零样本宽度/跨世界迁移

1. **三项盲门禁完全锁死（所有世界 $\times$ 全部 6 臂）**：
   - `no_plasticity`：`commit_acc = 0.2482–0.2508`，相比完整组坍塌幅度极显著（`p_exact = 2.00e-6`）；
   - `shuffled_reward`：`commit_acc = 0.2457–0.2517`（`p_exact = 2.00e-6`），证明系统不存在无奖赏关联伪学习；
   - `omit_sensory`：**全部 3 世界 $\times$ 6 臂严格收紧于 `0.2477–0.2506`**（`mirror_s 0.2477–0.2499`、`mirror_s_long 0.2496–0.2506`、`mirror_b4 0.2493–0.2504`），证明完全消灭了偏置作弊通路；
   - `tax_neg005`（回报平移不变性）：扣 `-0.05` 基础税再加回 `+0.05` 后与原回报对比全不显著（`mirror_s p=0.233..0.914`、`mirror_s_long p=0.433..0.946`、`mirror_b4 p=0.391..0.717`）；
   - `dual_perm_trained`：三世界全部 6 臂均精确达到 `max_diff = 0.0, act_mismatches = 0`。

2. **`lesion_25pct`（出生期切除 $25\%$ 内部神经元）揭示结构依赖差异**：
   - 在 `mirror_s` 与 `mirror_s_long` 上，切掉 $15/60$ 内部神经元导致所有 RF 空间臂性能发生高度显著断崖下滑（`mirror_s`: `RF_Blueprint_NP d_ov = -0.09747`, `p = 2.00e-6`；`NoFatigue d_ov = -0.11912`；`MotorOnly d_ov = -0.12509`；`mirror_s_long`: `RF_Blueprint_NP d_ov = -0.09153`, `p = 2.00e-6`），**而拥有稠密全连接读出头的 `V2_Full_18` 几乎毫无敏感性**（`mirror_s d_ov = -0.01189, p = 0.0837`；`mirror_s_long d_ov = -0.00075, p = 0.926`）——说明密集全连接读出可以靠剩余 48 个神经元平滑兜底掩盖局部损坏，而空间出口依赖型无读出组织则将信息真实承载在空间局部通路内。
   - 在未学会 `mirror_b4` 的失败臂 `RF_Uniform_NP` 上，切除 $25\%$ 内部噪声神经元反而略微提升表现（`d_ov = +0.01047, p = 2.56e-4`）。

3. **零样本宽度缩放 $N \in \{32, 48, 64, 96, 128\}$（`commit_acc`）**：
   - 在 `mirror_s_long` 上，空间核 + $\mu\mathrm{P}$ 缩放随 $N$ 单调向上扩展：`RF_Blueprint_NP` 从 `0.7379 (N=32)` 一路攀升至 **`0.8853 (N=128)`**（`NoFatigue 0.7030 -> 0.8861`，`MotorOnly 0.6684 -> 0.8793`，`Uniform_NP 0.7402 -> 0.8715`），反超同期 `V2_Full_18`（仅平缓升至 `0.8480`）；在 `mirror_s` 上 `NoFatigue` 与 `NP` 同样平滑扩至 `0.7378` / `0.7218`（`V2_Full_18` 停滞在 `0.5656`）。
   - 然而在 `mirror_b4` 上，受限于学习法则本身未能突破，规模扩大无法带来收益：`RF_Blueprint_Hebb` 峰值在训练尺寸 $N=64$（`0.3778`），升至 $N=128$ 略降至 `0.3715`；`RF_Blueprint_NP` 全程平坦在 `0.2687–0.2744`。

4. **跨世界单基因组零样本迁移（`best_seed_by_arm` 提交准确率 `commit_acc`：`s / s_long / b4`）**：

| 源训练世界 $\to$ 目标评估世界 | `RF_Blueprint_NP` | `RF_Blueprint_Hebb` | `RF_Uniform_NP` | `V2_Full_18` |
| --- | --- | --- | --- | --- |
| `mirror_s -> (s / s_long / b4)` | `0.6685 / 0.8331 / 0.2788` | `0.5173 / 0.6107 / 0.3166` | `0.6730 / 0.8328 / 0.2792` | `0.6398 / 0.8619 / 0.3350` |
| `mirror_s_long -> (s / s_long / b4)` | `0.6697 / 0.8518 / 0.2761` | `0.6560 / 0.8779 / 0.2894` | `0.6719 / 0.8330 / 0.2806` | `0.5662 / 0.8420 / 0.2750` |
| `mirror_b4 -> (s / s_long / b4)` | `0.4647 / 0.6532 / 0.2787` | `0.4371 / 0.5621 / 0.3809` | `0.4077 / 0.5167 / 0.2862` | `0.4671 / 0.4898 / 0.4526` |

### 5.4 诚实边界与关键反常诊断

1. **并行节点微扰（NP）在长寿命高干扰三元任务（`mirror_b4`）上全面塌缩**：
   `RF_Blueprint_NP` 在 `mirror_b4` 仅得 `0.2730`，**显著输给完全冻结内部可塑性的 `RF_MotorOnly`（`0.2894`, `d_ov = -0.03290`, $p_{\mathrm{Holm}} = 1.60\times 10^{-5}$）**。根因是每微步独立注入 $N_{\mathrm{int}}=60$ 维 Rademacher 节点微扰后，每条突触梯度估计叠加了来自其余 59 个并发微扰的 $\mathcal{O}(\sqrt{N_{\mathrm{int}}})$ 无关方差；在三元 XOR 信号每端口边缘相关弱、且有 `13/16` 纯干扰端口持续轰炸的条件下，信噪比低于纯 Hebbian 门控，导致内部突触非但未建立特征提取，反而向运动末端输送大量微扰相关性噪声（`SNR` 仅 `1.028/1.017`，而 `RF_Blueprint_Hebb` 达 **`2.299/2.224`**）。
2. **`RF_Blueprint_Hebb` 的双相极化、种子不稳定性与对微扰机制的反超**：
   在 `mirror_b4` 上，完全无需反向权重转置、也无需微扰噪声的 `RF_Blueprint_Hebb` 大幅领先 `RF_MotorOnly` $+0.0884$ 提交率（`d_ov = +0.17676`, $d_z = +10.69$, `p_holm = 1.60e-5`）并且其内部端口信噪比 `2.2989/2.2241` **反超 `V2_Full_18` 的 `2.1396/2.1277`**；但在 `mirror_s_long` 上却发生极端种子撕裂：`seed 0` 落入次优局部坑（`commit_acc = 0.6079`, `kern_c0 = [0.279, 0.045, 0.195, 0.185]`），而 `seed 1` 一举跑出 **`0.8780`（全场所有臂最高单种子分数！）**（`kern_c0 = [0.765, 0.795, 0.191, 0.060]`, `beta_2 = 0.9941`），揭示纯 Hebb 对基线 $c_0$ 与二阶矩衰减 $\beta_2$ 初值演化高度敏感。
3. **跨期重访记忆（`rev4`/`rev8`）全线失守与 $\lambda_\theta$ 进化近视**：
   无论 `mirror_s` 还是 `mirror_s_long`，`RF_Blueprint_NP` 的 `rev4` 仅为 `0.0594` 与 `0.0219`（甚至**远低于盲猜基线 `0.25`**！）。解码参数表明进化几乎将全部臂的 $\lambda_\theta$ 推至衰减上限区间（`0.041–0.095`，对应阈值记忆半衰期仅约 `7–17` 步），并在 `mirror_s` 中令 **`RF_Blueprint_NoFatigue` 显著反超完整 `RF_Blueprint_NP`（`0.6795` vs `0.6605`, `p_holm = 1.60e-5`）**；网络实际上是靠极高活性覆盖率与快速在线覆盖来遗忘旧规则并拟合当前 era（所以刚进入 `era_2` 前 4 步受 `era_1` 反向残留惯性拖累产生 `<0.06` 的负相关反转）。
4. **遗留局限**：本轮 20 盲测世界统计基于 `train_seeds = (0, 1)` 两个演化随机种子完成；此外 `RF_Blueprint_Hebb` 与 `RF_Blueprint_NP` 的优势任务世界恰好互补倒置（一个胜 `mirror_b4`、另一个稳胜 `mirror_s`/`mirror_s_long`），促使下一代 [真实步活动白板化实验（True-Step Act/W_b）](true-step-act-wb.md) 彻底转向无微扰/无 RMS 简化白板来剖析跨时间步激活更新与长寿命反超机制。

---

## 6. 完整可复现命令与验证门禁

以下命令全部对应本实验源码与冻结证据，**严禁在 GPU 正在执行后台正式实验期间擅自重新运行 CUDA 基准；文档核验与 JSON 检查仅在 CPU 只读执行**：

### 6.1 复现 CUDA 预检、全量基准与单元测试（仅作可复现归档）

```powershell
# 1. 预检（校验流等价性、Oracle 天花板、双排列 0.0 误差及 CUDA P16_N64_A4 寄存器属性）
.\.venv\Scripts\python.exe -m experiments.genomic_agent.readout_free_probe --preflight --device cuda

# 2. 完整基准训练 + 20 盲测世界评测 + 因果电池 + 宽度缩放 + 跨世界迁移
.\.venv\Scripts\python.exe -m experiments.genomic_agent.readout_free_probe --device cuda --worlds mirror_s,mirror_s_long,mirror_b4 --seeds 0 1 --init-pop 128 --evo-gens 75 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --out data/readout-free-probe/readout_free_probe_20seed.json --ckpt data/readout-free-probe/readout_free_probe_ckpt.pt
```

### 6.2 CPU 只读一致性检查、SHA-256 核对与文档校验命令

```powershell
# 1. 核验冻结 JSON SHA-256 字节锁（应与 README 一致：bbfe6128...9ed410，769,684 bytes）
Get-FileHash f:\agi\docs\evidence\spatial-readout-free-v1\readout_free_probe_20seed.json -Algorithm SHA256

# 2. 仓库文档链接、锚点与格式静态门禁（纯 CPU）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/03-minimal-graph/readout-free-tissue.md docs/evidence/spatial-readout-free-v1/README.md
.\.venv\Scripts\python.exe -B scripts/check_docs.py
```
