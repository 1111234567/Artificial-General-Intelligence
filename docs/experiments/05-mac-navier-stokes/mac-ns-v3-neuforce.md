# MAC Navier-Stokes 闭环神经元体力与周期风模态诊断：移除感官泵源的局部因果通量驱动（V3 / 2026-12-06）

## 1. 实验定位、研究问题与源码/证据映射

**V3 阶段**（源码 [`mac_ns_v3_neuforce.py`](../../../experiments/genomic_agent/mac_ns_v3_neuforce.py)，代号 `mac_v3_neuforce`，`25D`）是针对 [V2 开环流体研究](mac-ns-v2-open-loop.md) `frozen_fluid` 不跌分退化诊断实施的**第一性原理物理闭环改造**：

1. **彻底移除外部感官开环泵压（`S_p = 0`）**：删除 V1–V2 中的感官壁压强增益基因 `c_in`、带符号源 `c_sgn` 与全部双染色场。流体压强不再由感官壁强行泵入，而是**完全由神经网络内部动力激发的散度 $-\nabla\cdot\mathbf{v}^*$ 经 Helmholtz 投影自发产生**；
2. **恢复基于局部突触因果通量 $\mathbf{j}_i$ 的三维神经元体力（P2G Force）与多孔阻尼**：组织神经元（含全部 `192` 个中间神经元与 `4` 个动作神经元）实时计算经过流体聚束门控后的局部有效有向突触通量 $\mathbf{j}_i$，并根据正/负双无界演化基因 `c_f_pos, c_f_neg` 决定沿 $\mathbf{j}_i$ 注入三维流体动量（推力 `push_i`）或局部指数吸收动量（多孔阻尼 `damp_i`），再经交错网格 Helmholtz 投影与 G2P 速度采样反过来动态重塑所有神经元的方向波束权与学习速率，**强行封闭“神经激活 ↔ 三维流场 ↔ 突触波束与可塑性”的双向因果环**；
3. **验证核心假设与暴露结构瓶颈**：检验 V3 是否终于打破 V2 的“冻结流体不跌分”怪圈（即要求 `frozen_fluid_1200` 与 `zero_force_1200` 同步触发因果崩塌），同时通过 3D 网格占用与跨时代流速分布剖析为何在半周期域 $[0,1]_x \times \mathbb{T}^2_{y,z}$ 下闭环成绩反略逊于 V2 开环对照，从而为 [V4 六壁刚性封闭盒改造](mac-ns-v4-closed-box.md) 提供直接物理解剖依据。

| 文件路径 | 映射内容 | 位置 / 字节数 | 链接 |
|---|---|---|---|
| `experiments/genomic_agent/mac_ns_v3_neuforce.py` | V3 25D 编解码、因果通量体力与融合频谱 NVRTC 内核、SHADE 训练与 4 套因果消融评测 | `3387` 行（解码 `L62–185`，核函数 `L340–1559`，诊断 `L3004–3262`） | [mac_ns_v3_neuforce.py](../../../experiments/genomic_agent/mac_ns_v3_neuforce.py) |
| `experiments/genomic_agent/mac_ns_v2_abc.py` | 共享 `8×8×8` 谱表、SHADE 子代生成、物种聚类与 `VAL_DEV/EVAL` 评估组件 | 公共依赖模块 | [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py) |
| `docs/evidence/mac-ns-fluid-v1/ns_mac_v3_neuforce_results.json` | V3 `25D` 3 种子基准吞吐、留出盲测、`vs Arm A` 配对统计、三大机制消融与流场诊断 | `91,644 B` | [ns_mac_v3_neuforce_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_v3_neuforce_results.json) |
| `docs/evidence/mac-ns-fluid-v1/README.md` | 第 `1.4` 节 V3 闭环结果与 `343/512` 稀疏性、`mean_cos` 环风诊断汇总 | 第 `72–88` 行 | [证据包 README](../../evidence/mac-ns-fluid-v1/README.md) |
| `experiments/genomic_agent/tests/test_mac_ns_fluid.py` | V3 25D 解码不变式、双置换等价性及因果开关（`no_plasticity` / `frozen_fluid`）单测 | 第 `107–335` 行 | [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_s_long` 世界与适应度对齐

V3 与 [V2](mac-ns-v2-open-loop.md) 共享完全一致的受控实验协议，实现严格的**单因子机构变量隔离**（只将开环 `S_p` 替换为闭环神经体力 $\mathbf{f}_{\text{neu}}$）：
- **任务流**：`mirror_s_long`（$P=16, A=4, N_{\text{mid}}=192, K_{\text{SYN}}=32$，零 `S->M` 捷径；无标签三时代 `r0 -> r1 -> r0` 错排切换，`L_era=1200` / `2400`，观测噪声 $\sigma=0.05$，`r_hit=+1.0, r_miss=-1.0, r_off=0.0`）；
- **适应度**：单目标 `per_era_late_25pct`（每时代最后 `300` 拍共 `900` 试次掩码均值，`chunk_trials=1200`, 门禁 `max_d_ticks=96`）；
- **Speciated SHADE**：`n_pop=96, evo_gens=80, train_seed in {0, 1, 2}`，4 个动态开发世界，块级交叉边界调整为 25D `V3_BLOCKS = (0..7, 7..13, 13..25)`，最终于 `VAL_DEV_SEEDS = 10000..10019`（20 世界 × 2 诞生种子）选优并提交至 `EVAL_WORLD_SEEDS = 5201..5220`（`n=20, reps=4`）盲测。

### 2.2 V3 专项因果消融与跨时代流场重布线诊断

1. **三路物理因果消融（`EVAL-1200, n=20, reps=4`）**：
   - **`frozen_fluid_1200`**：在独立验证流 `VAL_DEV` 时代 1 尾窗提取的稳态流场快照（`steady_fields`）上冻结全程速度场与压强场（`FROZEN_FLUID=1`），测试神经网络是否真依赖动态实时流体；
   - **`zero_force_1200`**：将第 `18, 19` 维基因强行置零（$c_{f,+} = c_{f,-} = 0$），在保持流体求解器开启的前提下仅关闭神经体力与多孔阻尼源，检验“神经主动施力”本身是否为因果必需；
   - **`zero_cfneg_1200`**：仅将第 `19` 维 $c_{f,-} = 0$，分离兴奋态 $h_i^+$ 与抑制态 $h_i^-$ 对流场耦合的各自贡献。
2. **跨时代流场重布线（Cross-Era Flow Rewiring）与方向色散诊断（`run_depth_and_flow_diagnosis_v3`, 第 3004–3180 行）**：
   分别于 Era 0 末（`k=1160..1200`）、Era 1 末（`k=2360..2400`）及 Era 2 末（`k=3560..3600`）各采样 `40` 试次交错网格场 $(p, v_x, v_y, v_z)$，量化 `div_rms`、`transverse_speed_mean`、中层（$i_x \in \{3,4\}$）横向对照度与方向试次内离散度 `mid_v_dir_trial_dispersion`，以及不同时代平均速度场之间的 $\ell_2$ 位移与余弦距离 `flow_era_cos_dist_0to1 / 1to2`。

---

## 3. 完整数学公式体系（严格对照源码核验）

### 3.1 半周期几何拓扑与定向因果突触通量 $\mathbf{j}_i$

V3 保持组织空间与 MAC 网格定义在 $[0, 1]_x \times \mathbb{T}^2_{y,z}$ 半周期环面柱体域上（`wrap01` 处理 $y,z$）。在微步 $\tau$ 的 `Step A1 / Step A2`（`mac_ns_v3_neuforce.py:920-981, 1020-1071`）中，所有 $N_{\text{tis}} = 196$ 个组织神经元（`192` 中间 + `4` 动作）均利用上一拍 G2P 速度采样 $\mathbf{v}_i^{(\tau)}$ 沿入射有向边 $\hat{\mathbf{u}}_{ir}$ 执行指数聚束与前向整合，并同步累加**局域加权有向突触因果通量矢量** $\mathbf{j}_i^{(\tau)} \in \mathbb{R}^3$：

$$
\mathbf{v}_{\text{scale}, i}^{(\tau)} = \frac{c_\alpha}{\sqrt{\|\mathbf{v}_i^{(\tau)}\|_2^2 + v_{\text{sat}}^2}}\,\mathbf{v}_i^{(\tau)}, \qquad \hat{e}_{ir}^{(\tau)} = \exp\!\left(\mathbf{v}_{\text{scale}, i}^{(\tau)} \cdot \hat{\mathbf{u}}_{ir} - m_i\right), \qquad a_{\text{norm}, i}^{(\tau)} = \sqrt{\sum_{r=1}^{K_{\text{SYN}}} \left(k_{\text{syn}, ir}\,\hat{e}_{ir}^{(\tau)}\right)^2 + \epsilon_a}
$$

$$
\text{syn}_{\text{raw}, i}^{(\tau)} = \sum_{r=1}^{K_{\text{SYN}}} k_{\text{syn}, ir} W_{ir} \hat{e}_{ir}^{(\tau)} h_{j(i,r)}^{(\tau)}, \qquad \mathbf{j}_i^{(\tau)} = \frac{1}{a_{\text{norm}, i}^{(\tau)}} \sum_{r=1}^{K_{\text{SYN}}} \left(k_{\text{syn}, ir} W_{ir} \hat{e}_{ir}^{(\tau)} h_{j(i,r)}^{(\tau)}\right) \hat{\mathbf{u}}_{ir}
$$

其中内核以 16-bit 整数存储方向向量 $\hat{\mathbf{u}}_{ir}$（乘 `INV_S16 = 1/32767` 还原），因此 `jx_raw, jy_raw, jz_raw` 在单个并行微步归约内顺带以几乎零额外访存成本完成计算。

### 3.2 有符号推力/阻尼分离与 P2G 三线性力场散射

在激活计算完成后，定义节点 $i$ 的兴奋态与抑制态（仅对非负半波激活 $h_i^+$ 施加传播，同时用 $\tanh(u_{\text{eff},i})$ 负半波反映强抑制态）：

$$
u_{\text{eff}, i} = u_i^{(\tau+1)} + \theta_i^{(\tau)}, \qquad h_i^+ = \max(0, \tanh u_{\text{eff}, i}), \qquad h_i^- = \max(0, -\tanh u_{\text{eff}, i})
$$

不同于线性带符号加力，V3 对两个无界基因 $c_{f,+}, c_{f,-} \in \mathbb{R}$ **按符号精确劈裂为正推力标量 `push_i` 与非负多孔阻尼系数 `fd_i`**（当基因为正时沿通量方向加速流体，当基因为负时变成阻滞动量的局部多孔介质阻尼，见 `mac_ns_v3_neuforce.py:971-980, 1058-1068`）：

$$
\text{push}_i = \max(0, c_{f,+})\, h_i^+ + \max(0, c_{f,-})\, h_i^-, \qquad d_{\text{neu}, i} = \max(0, -c_{f,+})\, h_i^+ + \max(0, -c_{f,-})\, h_i^-
$$

$$
\mathbf{f}_{\text{neu}, i}^{(\tau)} = \frac{\text{push}_i}{\sqrt{\|\mathbf{j}_i^{(\tau)}\|_2^2 + j_{\text{sat}}^2}}\,\mathbf{j}_i^{(\tau)}
$$

只要 $\mathbf{f}_{\text{neu}, i} \neq \mathbf{0}$ 或 $d_{\text{neu}, i} \neq 0$，各神经元的 `lane 0` 立即调用 `p2g_force_cell`（`mac_ns_v3_neuforce.py:507-550`），通过 `atomicAdd` 将 $(\mathbf{f}_{\text{neu}, i}, d_{\text{neu}, i})$ 按三线性权（$x$ 钳位至 $[0,7]$，$y,z$ 按 `wrap01` 周期回卷至 $8$ 个单元索引）散射累加至网格单元中心累计缓冲区 `sh_fc_{x,y,z,d}`：

$$
\mathbf{F}_{\text{cell}}(\mathbf{c}) = \sum_{i=0}^{N_{\text{tis}}-1} w_{\text{P2G}}(\mathbf{c}, \mathbf{p}_i)\,\mathbf{f}_{\text{neu}, i}^{(\tau)}, \qquad D_{\text{cell}}(\mathbf{c}) = \sum_{i=0}^{N_{\text{tis}}-1} w_{\text{P2G}}(\mathbf{c}, \mathbf{p}_i)\, d_{\text{neu}, i}^{(\tau)}
$$

### 3.3 Step B/C/D：交错面力插值、时间阻尼前移与零感官源闭环投影

在 `Step B`（`mac_ns_v3_neuforce.py:1084-1155`）中，首先由两侧相邻网格单元平均出各个交错面上的体力与多孔阻尼系数（不可穿透左右边界面 $i_x = 0$ 上强行置 $v_x = 0$）：

$$
f_{x,\, (i_x,i_y,i_z)} = \frac{1}{2}\left(F_{\text{cell},x}(i_x-1,i_y,i_z) + F_{\text{cell},x}(i_x,i_y,i_z)\right), \qquad d_{x,\, (i_x,i_y,i_z)} = \frac{1}{2}\left(D_{\text{cell}}(i_x-1,i_y,i_z) + D_{\text{cell}}(i_x,i_y,i_z)\right)
$$

$f_y, d_y$（沿 $y$ 周期左邻 $i_{y}-1 \bmod 8$ 平均）与 $f_z, d_z$（沿 $z$ 周期左邻 $i_z-1 \bmod 8$ 平均）同理。**关键数学变动**：V3 将全局阻尼因子 $(1 - \nu)$ 与局域指数多孔吸收 $\exp(-d)$ **提前至 `Step B` 与体力叠加之间**，确保新注入的神经元体力不会立即被 $(1 - \nu)$ 抹除，同时彻底取消感官压强泵源（`S_p = 0`）：

$$
v_\alpha^*(\mathbf{c}_{\text{face}}) = (1 - \nu)\,\exp\!\left(-d_\alpha(\mathbf{c}_{\text{face}})\right)\,v_\alpha^{\text{adv}}(\mathbf{c}_{\text{face}}) + f_\alpha(\mathbf{c}_{\text{face}}), \qquad p^*(\mathbf{c}) = (1 - \gamma_p)\,p(\mathbf{c})
$$

随之 `Step C+D`（`mac_ns_v3_neuforce.py:1159-1305`）仅施加粘滞隐式扩散分母（**不再重复乘以 `1 - nu`**）并执行与 V2 完全一致的频谱散度—Helmholtz 投影—频谱梯度扣除（$x$: `DST-I / DCT-II`；$y,z$: `DFT-8` 周期）：

$$
\hat{v}_x^{\text{visc}} = \frac{\hat{v}_x^*}{1 + \mu_{\text{visc}}\big(\lambda_D(k_x) + \lambda_P(k_y) + \lambda_P(k_z)\big)}, \qquad \hat{v}_{y,z}^{\text{visc}} = \frac{\hat{v}_{y,z}^*}{1 + \mu_{\text{visc}}\big(\lambda_N(k_x) + \lambda_P(k_y) + \lambda_P(k_z)\big)}
$$

> **周期 `(0,0,0)` 无阻尼均匀风模态的数学根源**：观察上式在 $v_{y,z}$ 通道的零波数直流模态 $(k_x=0, k_y=0, k_z=0)$：由于 $\lambda_N(0) = 0$ 且 $\lambda_P(0) = 0$，不仅分母 $1 + \mu_{\text{visc}} \cdot 0 = 1$（**零粘滞耗散**），而且均匀直流横向风 $\mathbf{v}_{\perp} = (0, \bar{v}_y, \bar{v}_z)$ 的散度恒为 $0$（**零压强抵抗**）、穿过 $y=0/1$ 和 $z=0/1$ 周期边界毫无碰撞损失（**零壁面反压消散**），只受 $(1-\nu)e^{-d}$ 的全局均匀时间衰变控制！一旦局部神经体散射出微弱的全局非零平均横向合力，整个环面网格便会自发积蓄为一个跨越整个神经组织绕环吹拂的刚体均匀风。

最终经 `Step E` 沿 $[0,1]_x \times \mathbb{T}^2_{y,z}$ 三线性回采流速 $\mathbf{v}_i$，清零 `sh_fc_{x,y,z,d}` 并以包含 $\beta_{\text{flow,pl}}, v_{\text{sat,pl}}$ 的三因素饱和可塑性更新突触权值（公式同 V2 第 3.3 节，且无染料偏置 $\Delta u_{\text{dye}}=0, m_{\text{dye}}=1$）。

---

## 4. 完整基因 / 超参数编码解码全表

V3 基因组共 **25 维**（`V3_DIM = 25`），区块切分为 `V3_BLOCKS = (slice(0, 7), slice(7, 13), slice(13, 25))`：相对于 V2 Arm A（`23D`），仅移除了 `c_in`（原 `18`），新增 3 个闭环体力基因（`18: c_f_pos`, `19: c_f_neg`, `20: j_sat`）并顺延 `c_alpha..beta_flow_pl` 至 `21..24`。固定组织常数、MAC 网格（$8^3=512, h=0.125$）、`BLOCK_THREADS=384, EDGES_PER_T=16, EH_REGS=12` 及 SHADE 参数与 V2 完全一致。

| 索引 | 基因名 | 精确解码公式（源码 `mac_ns_v3_neuforce.py:98-185`） | 初始化中心 `make_v3_init_center` | 表型向量映射 |
|---:|---|---|---|---|
| `0` | `d_ticks` | $D_{\text{raw}} = \max(1, \operatorname{round}(e^{g_0})),\ D = \min(D_{\text{raw}}, 10^6)$（门禁 $\le 96$） | $\ln(20.0)$ | $\tanh(0.5 \ln \max(D, 10^{-12}))$ |
| `1` | `sigma_w0` | $\sigma_{w0} = \exp(g_1)$ | $\ln(1.10)$ | $\tanh(0.5 \ln \max(\sigma_{w0}, 10^{-12}))$ |
| `2` | `lam_u` | $\lambda_u = \sigma(g_2)$ | $\operatorname{logit}(0.60)$ | $\lambda_u$ |
| `3` | `h_target` | $h_{\text{target}} = \exp(g_3)$ | $\ln(0.05)$ | $\tanh(0.5 \ln \max(h_{\text{target}}, 10^{-12}))$ |
| `4` | `eta_th_trial` | $\eta_{\theta,\text{trial}} = \exp(g_4),\quad \eta_\theta = \eta_{\theta,\text{trial}} / D$ | $\ln(0.035)$ | $\tanh(0.5 \ln \max(\eta_{\theta,\text{trial}}, 10^{-12}))$ |
| `5` | `lam_th_trial` | $\lambda_{\theta,\text{trial}} = \sigma(g_5),\quad \lambda_\theta = 1 - (1 - \lambda_{\theta,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.01)$ | $\lambda_{\theta,\text{trial}}$ |
| `6` | `l_syn` | $l_{\text{syn}} = \max(10^{-6}, \exp(g_6))$ | $\ln(0.45)$ | $\tanh(0.5 \ln \max(l_{\text{syn}}, 10^{-12}))$ |
| `7` | `headroom` | $H = \max(10^{-12}, e^{g_7}),\ w_{\text{scale}} = \sigma_{w0}(1+H),\ z_{\text{init,std}} = \frac{1}{2}\ln(1+\frac{2}{H})$ | $\ln(3.00)$ | $\tanh(0.5 \ln \max(H, 10^{-12}))$ |
| `8` | `lr_abs` | $\text{lr}_{\text{abs}} = \exp(g_8),\quad \eta_w = \text{lr}_{\text{abs}} / \max(w_{\text{scale}}, 10^{-20})$ | $\ln(0.50)$ | $\tanh(0.5 \ln \max(\text{lr}_{\text{abs}}, 10^{-12}))$ |
| `9` | `lam_c_trial` | $\lambda_{c,\text{trial}} = \sigma(g_9),\quad \lambda_c = 1 - (1 - \lambda_{c,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.75)$ | $\lambda_{c,\text{trial}}$ |
| `10` | `lam_e_trial` | $\lambda_{e,\text{trial}} = \sigma(g_{10}),\quad \lambda_e = 1 - (1 - \lambda_{e,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.55)$ | $\lambda_{e,\text{trial}}$ |
| `11` | `lam_hbar_trial` | $\lambda_{\bar{h},\text{trial}} = \sigma(g_{11}),\quad \lambda_{\bar{h}} = 1 - (1 - \lambda_{\bar{h},\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.08)$ | $\lambda_{\bar{h},\text{trial}}$ |
| `12` | `lam_r` | $\lambda_r = \sigma(g_{12})$ | $\operatorname{logit}(0.06)$ | $\lambda_r$ |
| `13` | `nu` | $\nu = \sigma(g_{13})$ | $\operatorname{logit}(0.18)$ | $\nu$ |
| `14` | `gamma_p` | $\gamma_p = \sigma(g_{14})$ | $\operatorname{logit}(0.10)$ | $\gamma_p$ |
| `15` | `c_s` | $c_s = \exp(g_{15})$ | $\ln(0.15)$ | $\tanh(0.5 \ln \max(c_s, 10^{-12}))$ |
| `16` | `mu_visc` | $\mu_{\text{visc}} = \exp(g_{16})$ | $\ln(0.005)$ | $\tanh(0.5 \ln \max(\mu_{\text{visc}}, 10^{-12}))$ |
| `17` | `mu_adv` | $\mu_{\text{adv}} = \exp(g_{17})$ | $\ln(0.10)$ | $\tanh(0.5 \ln \max(\mu_{\text{adv}}, 10^{-12}))$ |
| **`18`** | `c_f_pos` | $c_{f,+} = g_{18} \in \mathbb{R}$（正值：沿 $\mathbf{j}_i$ 推力；负值：多孔阻尼） | **`1.50`** | $\tanh(0.5\, c_{f,+})$ |
| **`19`** | `c_f_neg` | $c_{f,-} = g_{19} \in \mathbb{R}$（抑制态 $h_i^-$ 的推力/阻尼符号基因） | **`0.00`** | $\tanh(0.5\, c_{f,-})$ |
| **`20`** | `j_sat` | $j_{\text{sat}} = \exp(g_{20}) > 0$（神经因果通量饱和分母尺度） | **$\ln(1.00)$** | $\tanh(0.5 \ln \max(j_{\text{sat}}, 10^{-12}))$ |
| `21` | `c_alpha` | $c_\alpha = g_{21} \in \mathbb{R}$ | `2.00` | $\tanh(0.5\, c_\alpha)$ |
| `22` | `v_sat` | $v_{\text{sat}} = \exp(g_{22}) > 0$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat}}, 10^{-12}))$ |
| `23` | `v_sat_pl` | $v_{\text{sat,pl}} = \exp(g_{23}) > 0$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat,pl}}, 10^{-12}))$ |
| `24` | `beta_flow_pl` | $\beta_{\text{flow,pl}} = \sigma(g_{24}) \in (0, 1)$ | $\operatorname{logit}(0.80)$ | $\beta_{\text{flow,pl}}$ |

### 三颗 V3 演化冠军个体解码关键参数实测值

| 种子 (`D`) | 训练耗时 (`s`) | `final_val_dev` | `h_target` | `l_syn` | `w_scale` | `nu` | `gamma_p` | `c_s` | `mu_visc` | `mu_adv` | `c_f_pos` | `c_f_neg` | `j_sat` | `c_alpha` | `v_sat` | `beta_flow_pl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `V3_s0` (`91`) | 2168.58 | -0.00783 | `0.02533` | 25.58 | 0.5036 | 0.9732 | 0.9688 | 0.0294 | **8.06e8** | 3.61 | **+2.7615** | -3.1536 | 0.0 | +1.1699 | 0.0014 | 0.8797 |
| **`V3_s1`** (`62`) | 2033.79 | **+0.07156** | `0.01595` | 252.70 | 0.2798 | 0.9996 | 0.0823 | 0.2763 | **5125.8** | **3.98e12** | **+3.6238** | -7.7701 | 0.0221 | +1.0391 | 0.0 | 0.0066 |
| `V3_s2` (`70`) | 5492.11 | +0.01594 | `0.01755` | 2.67 | 0.7182 | 0.9719 | 0.0143 | 61.31 | 0.6935 | 1.17 | **+9.3995** | -4.0976 | 0.0077 | +6.3872 | 0.0982 | 0.2529 |

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 基准吞吐、盲测性能及与开环 V2 Arm A 的配对对照

在 RTX 4060 Ti 上，V3 因在核内增加全神经元 3D 通量归约、P2G `atomicAdd` 与多孔阻尼计算，`D=72 (384)` 耗时 `31.659 s`（`init96`: `9.188 s`），实测吞吐 **`3.144 M ticks/s`**，全量 3 种子盲测与多路消融总耗时 **`312.52 s`**。跨 3 种子汇总及与 [V2 Arm A](mac-ns-v2-open-loop.md) 的精确配对结果如下：

| 评测窗口 / 对比口径 | `overall_return` `[95% CI]` | `commit_acc` `[95% CI]` | `late3_mean_acc_300` (`[95% CI]`, 三种子 `s0 / s1 / s2`) | `e0 / e1 / e2`, `rev4` |
|---|---|---|---|---|
| **V3 汇总 `Eval 1200`** | `-0.11878` `[-0.14066, -0.09593]` | `0.44061` `[0.42967, 0.45204]` | `0.52273` `[0.50747, 0.53831]` (`0.48938 / 0.56133 / 0.51747`) | `0.54413/0.51346/0.51421`, `0.16458` |
| **V3 汇总 `Eval 2400`** | `-0.03725` `[-0.05570, -0.01875]` | `0.48138` `[0.47215, 0.49063]` | `0.53222` `[0.51962, 0.54475]` (`0.49115 / 0.56447 / 0.54103`) | `0.54729/0.52958/0.52242`, `0.14375` |
| **配对 `V3 vs Arm A` (1200)** | **`-0.05154`** ($d_z=-1.2610,\ p=8.4\times 10^{-5}$) | **`-0.02577`** ($p=8.4\times 10^{-5}$) | **`-0.02819`** `[-0.04297, -0.01320]` ($d_z=-0.8203,\ p=0.001978$) | — |
| **配对 `V3 vs Arm A` (2400)** | **`-0.06919`** ($d_z=-1.7361,\ p=2\times 10^{-6}$) | **`-0.03459`** ($p=2\times 10^{-6}$) | **`-0.04004`** `[-0.05430, -0.02673]` ($d_z=-1.2679,\ p=2.1\times 10^{-5}$) | — |

### 5.2 重大因果突破：三大种子集体拒绝旁路，冻结流场与撤除体力双双崩塌

尽管总体精度落后于 V2 Arm A 约 `2.8–4.0 pp`，但 V3 在因果机制消融上实现了整个研究线的**历史性反转**——彻底根除了 V2“流体纯属空壳”的退化模式：

| 种子 (`D`) | 完整 `1200 late3` (`acc`, `dead%`) | 因果底线 (`no_plast / shuf_rew` `acc`) | `frozen_fluid_1200` (`late3`, `Δ`, $p$) | `zero_force_1200` (`late3`, `Δ`, $p$) | `zero_cfneg_1200` (`late3`, `Δ`, $p$) | 平移审计 `late3` (`0 / -0.05 / +0.50`) |
|---|---|---|---|---|---|---|
| `V3_s0` (`91`) | `0.48938` (`0.41815`, `0.000`) | `0.24733 / 0.24921` | `0.23701` (**`-0.25236`**, `2e-6`) | `0.25210` (**`-0.23728`**, `2e-6`) | `0.48917` (`-0.00021`, `0.963`) | `0.48119 / 0.48539 / 0.48019` |
| **`V3_s1`** (`62`) | **`0.56133`** (`0.47474`, `0.000`) | `0.25435 / 0.25542` | `0.23540` (**`-0.32593`**, `2e-6`) | `0.23935` (**`-0.32199`**, `2e-6`) | `0.55939` (`-0.00194`, `0.671`) | `0.56092 / 0.56594 / 0.56542` |
| `V3_s2` (`70`) | `0.51747` (`0.42893`, `0.000`) | `0.25306 / 0.25452` | `0.30044` (**`-0.21703`**, `2e-6`) | `0.30168` (**`-0.21579`**, `2e-6`) | `0.52247` (`+0.00500`, `0.544`) | `0.51603 / 0.51375 / 0.52436` |

- **真因果双向耦合实锤**：与 V2 全军冻结不跌分（甚至微升）形成极鲜明对比，V3 三颗种子无论在 `frozen_fluid_1200`（全部跌落 `-0.217` 至 `-0.326`，`p=2e-6`）还是仅撤去神经元体力 `zero_force_1200`（跌落 `-0.216` 至 `-0.322`，`p=2e-6`）下均**直接垮塌至接近随机猜想区间（`0.235–0.302`）**；且所有三个种子实现了 **`dead_motor_frac = 0.00000` 零死神经元**、严格通过 `no_plasticity` / `shuffled_reward` 及 `-0.05 / +0.50` 奖赏平移审计（最大偏差不足 `1.1 pp`）。

### 5.3 两大结构病根诊断与诚实边界

虽然 V3 真正打通了闭环因果耦合，但其性能反低于 V2 且未释放三维涡旋表达力。经对齐 [flow_3d_unified.html](../../evidence/mac-ns-fluid-v1/flow_3d_unified.html) 与 `mac_flow_diag_E1_val4` 数据，精准定位出**两大物理解剖病根**与一项退化局限：

| 种子 | `grid_vx_face_x` & `div_rms` | `transverse_speed_mean` | `mid_depth_vx / p_contrast` | `mid_v_dir_trial_dispersion` | 末帧 `mean_cos`（来自 README 3D 诊断） | `flow_era_cos_dist` (`0->1` / `1->2`) |
|---|---|---|---|---|---|---|
| `V3_s0` | `[0.0]*7`, `0.0` | `0.00772` | `0.00001 / 0.0` | `0.94170` | **`0.98931`** | `0.779316 / 0.741046` |
| `V3_s1` | `[0.0]*7`, `0.0` | `0.00337` | `0.73728 / 0.27908` | `0.97561` | **`0.98730`** | `0.770486 / 0.702613` |
| `V3_s2` | `[0.0]*7`, `0.0` | `0.01627` | `0.92463 / 0.44502` | `0.96963` | **`0.96590`** | `0.857191 / 0.590187` |

1. **病根一：周期性 $y/z$ 边界允许无阻尼 `(0,0,0)` 全域均匀横向环风替代局域涡流**：三颗种子将时间阻尼系数 $\nu$ 进化至 **`0.9719–0.9996`** 并伴随极大粘滞（`V3_s0` $\mu_{\text{visc}}=8.06\times 10^8$，`V3_s1` $\mu_{\text{visc}}=5125.8$），几乎抹杀掉所有空间高频局域涡旋（`k > 0`），唯独保留零波数模态 `k=(0,0,0)` 的无阻尼均匀横向风！因此，尽管 `mid_v_dir_trial_dispersion`（试次之间风向切换，例如随试次输入变号而转向）高达 `0.94–0.98` 且时代间分布大幅改向（`flow_era_cos_dist_0to1 = 0.77–0.86`），但在**任意单个时刻的空间全场视角下，全盒流体方向几乎高度平行一致性对齐**（末帧 $k=3600$ 时三种子全域风向余弦均值达 **`0.98931 / 0.98730 / 0.96590`**）。实质上，V3 把周期性 $8\times 8\times 8$ MAC 流体当作了一根“**按试次左右摆动的零阻尼全域横向风开关**”：这正解释了为何 `V3_s1` 在关闭流场可塑性门控（`beta_flow_pl = 0.0066`）的同时，光凭高 `c_alpha` 方向选择性仍极度依赖该全局风向指针！
2. **病根二：体素极度稀疏与低活性稳态挤压局部交互**：在 `EVAL` 基准代表世界 `seed=5201` 上，`196` 个组织单元分布于 $8^3 = 512$ 个网格单元中，经 CPU 网格最近邻统计仅 **`169/512`（`33.0%`）单元含有组织点，多达 `343/512`（`67.0%`）网格单元完全空置**；同时三种子将稳态目标激活压到极低水平（`h_target = 0.02533 / 0.01595 / 0.01755`）并把 `c_f_neg` 全数演化为负数（`-3.15 / -7.77 / -4.10`，仅作多孔阻尼），在 `zero_cfneg_1200` 敲除后三者均无统计变化（$p \ge 0.544$），表明流体推进完全依赖正激活态 $c_{f,+} > 0$。

为彻底消除“周期性环面上的无阻尼全局均匀风”投机解，下一阶段将物理边界收紧为 [V4 六壁刚性封闭盒 `[0, 1]^3`](mac-ns-v4-closed-box.md)。

---

## 6. 完整可复现命令与验证门禁

1. **离线 CPU 单元测试（校验 V3 25D 解码、`dual_perm` 双置换等价性及 `no_plasticity / frozen_fluid` 开关与 `seed=5201` 体素占空比）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
   ```powershell
   @'
   import torch
   g = torch.Generator(device="cpu").manual_seed(5201)
   pos_mid = torch.rand((192, 3), generator=g, dtype=torch.float32)
   pos_m = torch.tensor([[1.0, (iy+0.5)/2, (iz+0.5)/2] for iy in range(2) for iz in range(2)], dtype=torch.float32)
   pos_tis = torch.cat([pos_mid, pos_m], dim=0)
   cx = (pos_tis[:, 0] * 8.0).floor().clamp(0, 7).long()
   cy = (pos_tis[:, 1] * 8.0).floor().clamp(0, 7).long()
   cz = (pos_tis[:, 2] * 8.0).floor().clamp(0, 7).long()
   occ = len(set((int(x), int(y), int(z)) for x, y, z in zip(cx, cy, cz)))
   print(f"occupied={occ}/512, empty={512-occ}/512 ({(512-occ)/512:.4%})")
   '@ | .\.venv\Scripts\python.exe -
   ```
2. **CUDA GPU 上复现 V3 预检、基准吞吐、训练与完整盲测/消融**（需 GPU 空闲，读写 `data/mac-ns-fluid/`）：
   ```powershell
   # 预检（4组内核 0B spill + 3态因果力 CUDA vs PyTorch 等价 + 双置换 + zero_forcing_null）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode preflight

   # 吞吐基准测试
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode bench

   # 单种子 80 代训练（seed in 0, 1, 2）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode train --train-seed 0

   # 3 种子完整盲测、配对 Arm A 与 3 路因果消融
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode eval
   ```
3. **文档结构与数学公式门禁检查**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v3-neuforce.md
   ```
