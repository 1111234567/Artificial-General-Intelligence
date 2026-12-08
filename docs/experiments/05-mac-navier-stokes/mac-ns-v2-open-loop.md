# MAC Navier-Stokes 三臂受控研究与开环退化拆穿：无染料 / 带符号泵压 / 双染色输运（V2 / 2026-12-06）

## 1. 实验定位、研究问题与源码/证据映射

**V2 阶段**（源码 [`mac_ns_v2_abc.py`](../../../experiments/genomic_agent/mac_ns_v2_abc.py)）紧承 [V0–V1 第一代 MAC 基线](mac-ns-v0-v1-baseline.md)，围绕两个核心科学目标构建 3 臂受控演化实验（统一 `mirror_s_long` 世界、`3 seeds`、`n_pop=96`、`evo_gens=80`）：

1. **硬件吞吐重构与可耦合维度的全面释放**：在保留 [V1 `old_mac_t4_base`](mac-ns-v0-v1-baseline.md) 数学语义的前提下，将 `BLOCK_THREADS = 800` 四线程/神经元核函数全面重构为 `BLOCK_THREADS = 384`、`EDGES_PER_T = 16`（中层 `2` 线程/神经元 + `12` 个 `eh` 寄存器与 `sh_tmp_pool`、动作层 `32` 线程/神经元）及寄存器蝶形正交频谱（`dft8_fwd/inv`, `dct2_fwd/inv`, `dst1_sym`）融合求解器，使 RTX 4060 Ti 吞吐相对 V1 提升 **`2.69×–3.56×`**；同时将 V1 硬编码的 `v_sat=1.0`, `v_sat_pl=1.0`, `beta_flow_pl in {0, 1}` 全部释放为可进化基因（`23D / 24D / 36D`）。
2. **揭示“纯感官开环泵压”的物理机理与潜在因果退化**：在所有三臂均不注入中层神经元体力（$\mathbf{f}_{\text{neu}} = \mathbf{0}$）的条件下，对比：
   - **Arm A (`mac_v2_abs`, `23D`)**：纯无符号绝对观测壁压强源 $c_{\text{in}} \cdot \operatorname{P2G}(|\mathbf{x}_k|)$；
   - **Arm B (`mac_v2_signed`, `24D`)**：在 Arm A 基础上增加无界带符号壁压强源项 $c_{\text{sgn}} \cdot \operatorname{P2G}(\mathbf{x}_k)$，检验奇对称物理感官推力能否改善特征保持；
   - **Arm C (`mac_v2_dye`, `36D`)**：在三维 MAC 网格上联合平流—扩散—泄漏—注入正/负两套非负化学被动染色标量场 $(C^+, C^-)$（分别由 $\max(\mathbf{x}_k, 0)$ 与 $\max(-\mathbf{x}_k, 0)$ 驱动），将流体位置采样得到的染色浓度直接耦合至神经元膜电位偏置 $\Delta u_{\text{dye}}$ 与突触可塑性三因素乘子 $m_{\text{dye}}$。
   通过 **`frozen_fluid_1200`**（完全冻结流场至稳态快照）、**`zero_csgn_1200`** 与 **`zero_dye_{all,pl_only,u_only}_1200`** 因果敲除，直接审计流体动力学究竟是否真正参与实时在线计算。

| 文件路径 | 映射内容 | 位置 / 字节数 | 链接 |
|---|---|---|---|
| `experiments/genomic_agent/mac_ns_v2_abc.py` | V2 三臂配置、光谱表、编解码、融合 NVRTC 内核、SHADE 演化器及保留的 V1 基线核函数 | `4910` 行（V2 核 `L925–2400`，解码 `L240–450`，SHADE `L508–730`） | [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py) |
| `experiments/genomic_agent/highres_fluid_genetics.py` | 共享 `update_shade_memory`（Lehmer 加权均值）、Cauchy/Normal 采样、动态开发流生成 | 第 `69` 处引入，`L762–800` | [highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py#L762-L800) |
| `docs/evidence/mac-ns-fluid-v1/ns_mac_v2_abc_results.json` | 3 臂 × 3 种子基准吞吐、盲测汇总、逐种子 `raw/decoded_genome`、因果对照、机制消融、平移审计与流场诊断 | `338,473 B` | [ns_mac_v2_abc_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_v2_abc_results.json) |
| `docs/evidence/mac-ns-fluid-v1/README.md` | 第 `1.3` 节 V2 汇总对比、SHA-256 校验与可视化交互看板索引 | 第 `50–69` 行 | [证据包 README](../../evidence/mac-ns-fluid-v1/README.md) |
| `experiments/genomic_agent/tests/test_mac_ns_fluid.py` | V2 解码器不变量、双置换等价性与 JSON 证据一致性单测 | 第 `38–335` 行 | [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 任务流与“仅末 25% 只读掩码”单目标适应度

任务流保持与 [V0–V1](mac-ns-v0-v1-baseline.md) 完全同构的 `mirror_s_long`（$P=16, A=4, N_{\text{mid}}=192, K_{\text{SYN}}=32$，零 `S->M` 捷径，`r0 -> r1 -> r0` 无标签错排三时代切换，观测噪声 $\sigma = 0.05$，`r_hit=+1.0, r_miss=-1.0, r_off=0.0`）。从 V2 起，演化适配度函数正式升级为 **`per_era_late_25pct`**（`build_late_score_mask`, `mac_ns_v2_abc.py:219-234`）：

- 对于任意 $L_{\text{era}}$ 的流（训练时 $L_{\text{era}} = 1200$，$T = 3600$），定义外部只读二值掩码 $M_k \in \{0, 1\}$，仅在每个时代的最后 $25\%$ 区间置 `1`：

$$
M_k = \sum_{e=0}^{2} \mathbb{I}\!\left(b_{e,1} - \max\!\big(1, \operatorname{round}(0.25 (b_{e,1} - b_{e,0}))\big) \le k < b_{e,1}\right)
$$

  即在 $L_{\text{era}}=1200$ 时每时代末 `300` 拍、共 **`900`** 个有效计分试次（$900 / 3600$）。智能体及流场核心**永远无法读取** $M_k$ 或时代边界，仅在外部统计 `score_sum / mask_sum` 作为候选者适应度；
- **硬性致死防超时门禁**：若候选者解码后任意参数非有限或 $D_{\text{raw}} > \text{max\_d\_ticks} = 96$，直接赋值 `-1e6` 判为无效突变体（`chunk_trials = 1200`）。

### 2.2 物种分化 SHADE（`Speciated SHADE`, `n_pop=96, evo_gens=80`）与盲测协议

每条实验臂均对独立演化种子 `train_seed in {0, 1, 2}` 执行 80 代物种分化 SHADE 演化（`rng_seed = 31000 + train_seed * 131 + 17`）：

1. **初始种群**：`pop[0] = center`（各臂初始化中心见第 4 节），其余 95 个槽位按 `center + 0.45 * N(0, I)` 采样；
2. **动态开发流与世代诞生种子**：第 $g \in \{1..80\}$ 代在 4 个动态开发世界上评估（`DYN_DEV_BASE + train_seed*1_000_000 + g*32 + w`，`w=0..3`），该代所有候选者共用诞生种子 `[6000 + train_seed*100 + g*17]`；
3. **自适应阈值物种聚类**：基于平滑表型距离 $\|\boldsymbol{\phi}(x) - \boldsymbol{\phi}(\text{leader})\|_2 \le \tau_{\text{compat}}$ 划分物种，初始 $\tau_{\text{compat}} = 1.25 \sqrt{\text{dim}/20.0}$，每代维持物种数目标在 $[6, 12]$（$<6$ 时 $\times 0.90$ 且不低于 `0.15`；$>12$ 时 $\times 1.12$ 且不高于 `8.0`）；
4. **跨物种异构交叉与自适应历史记忆**：`H = 6` 槽历史均值 `mem_f = 0.50`, `mem_cr = 0.70`（成功子代按适应度增量加权 Lehmer 均值更新，`update_shade_memory`）；子代 $40\%$ 采用染色体功能块级交叉（`block_slices`：以 $15\%$ 概率从异物种精英引入 `donor`），$60\%$ 采用标准二项式交叉；外部档案上限 `2 * n_pop = 192` 并按 $1.25\,\tau_{\text{compat}}$ 筛选近邻；
5. **EMA 分数追踪与精英终选**：父代胜出时按 `0.5 * prev + 0.5 * o_score`、落败时按 `0.7 * prev + 0.3 * p_score` 更新；每隔 `8` 代将死槽位（$\le -10^5$）重置为前 4 精英微扰（`+ 0.15 * N(0,I)`）。终选由前 `8` 物种领袖与前 `8` 名人堂（`hof[:16]`，`L2 > 1e-4` 去重）在独立固定验证集 `VAL_DEV_SEEDS = 10000..10019`（20 世界 × 2 诞生种子 `8000 + train_seed*100 + {0, 101}`）上决出唯一冠军，并在盲测 `EVAL_WORLD_SEEDS = 5201..5220`（`n=20, reps=4`）及 `frozen_fluid / zero_dye / zero_csgn / offset_audit` 上全面评测。

---

## 3. 完整数学公式体系（严格对照源码核验）

### 3.1 规范排序感官 P2G 源项注入（三臂分化核心）

在半周期环面柱体 $[0,1]_x \times \mathbb{T}^2_{y,z}$ 与 $8\times 8\times 8$ 交错 MAC 网格（步长 $h = 1/8 = 0.125$）上，每个试次开始前，内核先在 shared memory 对 $P=16$ 个感官端口坐标 $(p_x, p_y, p_z)$ 做**规范字典序排序** `sh_sp_ord`（`mac_ns_v2_abc.py:1513-1529`），以保证不同端口置换下浮点累加顺序严格一致（`dual_perm = 0.0`）。随后对每个网格单元中心 $\mathbf{c} = (i_x, i_y, i_z)$ 计算三线性 P2G 核权（$x$ 轴钳位至 $[0,7]$，$y/z$ 轴周期折叠至 $[-4, 4]$）：

$$
w_{\text{tr}}(\mathbf{c}, p) = \max\!\left(0, 1 - |\operatorname{clip}(8 p_x - 0.5, 0, 7) - i_x|\right) \prod_{\alpha \in \{y,z\}} \max\!\left(0, 1 - \left|\operatorname{wrap}_{[-4,4]}\!\big(8\operatorname{wrap}_{[0,1)}(p_\alpha) - 0.5 - i_\alpha\big)\right|\right)
$$

据此，三臂在每试次开始时（$\tau = 0$，只计算一次感官注入）生成不同的网格源场 $S_p(\mathbf{c})$ 与双染色源场 $S_{d^+}(\mathbf{c}), S_{d^-}(\mathbf{c})$（对照 `mac_ns_v2_abc.py:1555-1589`）：

$$
\begin{cases}
\text{Arm A (`ARM\_MODE=0`):} & S_p(\mathbf{c}) = c_{\text{in}} \sum_{p=0}^{P-1} w_{\text{tr}}(\mathbf{c}, p)\, |x_{k,p}| \\
\text{Arm B (`ARM\_MODE=1`):} & S_p(\mathbf{c}) = c_{\text{in}} \sum_{p=0}^{P-1} w_{\text{tr}}(\mathbf{c}, p)\, |x_{k,p}| + c_{\text{sgn}} \sum_{p=0}^{P-1} w_{\text{tr}}(\mathbf{c}, p)\, x_{k,p} \\
\text{Arm C (`ARM\_MODE=2`):} & S_{d^+}(\mathbf{c}) = \sum_{p=0}^{P-1} w_{\text{tr}}(\mathbf{c}, p) \max(x_{k,p}, 0),\quad S_{d^-}(\mathbf{c}) = \sum_{p=0}^{P-1} w_{\text{tr}}(\mathbf{c}, p) \max(-x_{k,p}, 0)
\end{cases}
$$

### 3.2 全寄存器蝶形 MAC Navier-Stokes 求解器与被动双染色输运（Step B1/B2 + C+D）

V2 在每拍 $\tau$ 内（无任何中层神经元体力 $\mathbf{f}_{\text{neu}} = \mathbf{0}$）沿两条交错时序通道更新双染色与 Navier-Stokes 流体场：

1. **Step B1（仅 Arm C）**：利用上一拍经过 Helmholtz 投影的单元中心平均速度 $\mathbf{u}_{\text{cell}}(\mathbf{c}) = \big(\frac{v_{x,i_x}+v_{x,i_x+1}}{2},\ \frac{v_{y,i_y}+v_{y,i_y+1}}{2},\ \frac{v_{z,i_z}+v_{z,i_z+1}}{2}\big)$（注意此处用投影速度回溯染料，与 Step B2 速度回溯同步分离！），分别以独立平流步长 $\mu_{\text{adv}, d^\pm}$ 半拉格朗日回溯后执行线性泄漏与感官染色注入（`mac_ns_v2_abc.py:1744-1776`）：

$$
C^{\pm\, *}(\mathbf{c}) = (1 - \gamma_{d^\pm})\, \operatorname{Interp}_{\text{cell}}\!\left(C^{\pm}, \operatorname{clip}_x(\mathbf{x}_c - \mu_{\text{adv}, d^\pm}\mathbf{u}_{\text{cell}})\right) + c_{\text{in}, d^\pm} S_{d^\pm}(\mathbf{c})
$$

2. **Step B2（全三臂）**：沿交错面中心以 $\mu_{\text{adv}}$ 执行半拉格朗日速度回溯得 $\mathbf{v}^{\text{adv}}$（$v_x|_{i_x=0} = 0$），并计算无体力压强源步：

$$
p^*(\mathbf{c}) = \begin{cases} (1 - \gamma_p)\,p(\mathbf{c}) + S_p(\mathbf{c}), & \text{Arm A / B} \\ (1 - \gamma_p)\,p(\mathbf{c}) + c_{\text{in}}\big(S_{d^+}(\mathbf{c}) + S_{d^-}(\mathbf{c})\big), & \text{Arm C} \end{cases}
$$

3. **Step C+D（全三臂 + Arm C 融合染色扩散）**：使用 `384` 线程在单次频域蝶形流水线（`z: dft8_fwd -> y: dft8_fwd -> x: dst1_sym / dct2_fwd`）内并发完成粘滞隐式衰减（速度乘 $(1-\nu)/(1 + \mu_{\text{visc}}\lambda)$）与双染色隐式各向同性扩散（`mac_ns_v2_abc.py:1928-1934`）：

$$
\widehat{C}^{\pm}_{\text{new}}(k_x, k_y, k_z) = \frac{\widehat{C}^{\pm\, *}(k_x, k_y, k_z)}{1 + \kappa_{d^\pm} \big(\lambda_N(k_x) + \lambda_P(k_y) + \lambda_P(k_z)\big)}
$$

4. **严格频率空间散度、Helmholtz 投影与频谱梯度扣除**：记交错正弦—余弦求导特征值 $d^{\text{eig}}_x(m) = 16\sin(\pi m / 16)\ (m=1..7)$（满足 $(d^{\text{eig}}_x)^2 = \lambda_D = \lambda_N$），并在 $y, z$ 轴 `DFT-8` 实正交余弦/正弦伙伴对 $(c, s) \in \{(1,2), (3,4), (5,6)\}$ 与奈奎斯特模态 $7$ 上作用解析复差分矩阵系数 $(a_k, b_k)$（`dp_a`, `dp_b`, `mac_ns_v2_abc.py:167-173`）构成交错中心频域散度 $\hat{d}$ 与对应谱梯度：

$$
\hat{d}(k_x, k_y, k_z) = \mathbb{I}(k_x \ge 1)\, d^{\text{eig}}_x(k_x)\,\hat{v}_x^* + \sum_{\alpha \in \{y,z\}} \left(a_{k_\alpha} \hat{v}_\alpha^*(k_\alpha) + b_{k_\alpha} \hat{v}_\alpha^*(\operatorname{partner}(k_\alpha))\right)
$$

   再按双分支 Helmholtz 投影求取势函数 $\hat{q}$（$c_s \le 1: \frac{\hat{p}^* - c_s \hat{d}}{1 + c_s^2\lambda}$；$c_s > 1: \frac{\hat{p}^*/c_s - \hat{d}}{c_s^{-2} + \lambda}$），并以系数 $g_{\text{sc}} = \min(c_s, 1)$ 构造频谱梯度扣除，如 $v_x$ 支路直接写回 $\hat{v}_x^{\text{new}} = \hat{v}_x^* + g_{\text{sc}}\,d^{\text{eig}}_x(k_x)\,\hat{q}$，$v_{y,z}$ 支路通过伴随反对称系数 $a_{k_\alpha}\hat{q}(k_\alpha) - b_{k_\alpha}\hat{q}(\operatorname{partner}(k_\alpha))$ 回退至物理网格（`mac_ns_v2_abc.py:1985-2008`），**精确等价于 V1 物理空间 MAC 差分梯度投影**（误差仅 $\sim 10^{-7}$ FP32 舍入）。

### 3.3 染色浓度双通路读取、神经激活与带流场/染色乘子的可塑性规则

在 Step E（`mac_ns_v2_abc.py:2092-2129`）中，每个组织神经元 $i$ 除了三线性采样局部速度 $\mathbf{v}_i^{(\tau)}$ 外，Arm C 还对称重采样正/负双染色浓度 $(C_i^+, C_i^-)$ 并通过饱和非线性压缩至 $[0, 1)$：

$$
\tilde{C}_i^+ = \frac{\max(0, C_i^+)}{\max(0, C_i^+) + 1.0}, \qquad \tilde{C}_i^- = \frac{\max(0, C_i^-)}{\max(0, C_i^-) + 1.0}
$$

由此产生 Arm C 特有的两项即时调制信号——膜电位偏置 $\Delta u_{\text{dye}, i}$ 与可塑性乘子 $m_{\text{dye}, i} \in (0, 2)$（在 Arm A/B 中等价恒有 $\Delta u_{\text{dye},i} = 0, m_{\text{dye},i} = 1$）：

$$
\Delta u_{\text{dye}, i} = w_{u, d^+}\, \tilde{C}_i^+ + w_{u, d^-}\, \tilde{C}_i^-, \qquad m_{\text{dye}, i} = \frac{2.0}{1.0 + \exp\!\left(-(w_{\text{pl}, d^+}\, \tilde{C}_i^+ + w_{\text{pl}, d^-}\, \tilde{C}_i^- + b_{\text{pl,dye}})\right)}
$$

神经元动态与可读波束门控把可进化饱和尺 $v_{\text{sat}}$ 与 $v_{\text{sat,pl}}$ 及软流场混合因子 $\beta_{\text{flow,pl}} \in (0,1)$ 全部纳入计算（`mac_ns_v2_abc.py:1612, 1657, 2207`）：

$$
\mathbf{v}_{\text{scale}, i} = \frac{c_\alpha}{\sqrt{\|\mathbf{v}_i\|_2^2 + v_{\text{sat}}^2}}\,\mathbf{v}_i, \qquad u_{\text{eff}, i} = u_i + \theta_i + \Delta u_{\text{dye}, i}, \qquad h_i^+ = \max(0, \tanh(u_{\text{eff}, i})), \qquad s_i = h_i^+ - \bar{h}_i
$$

$$
\eta_{w,\text{eff}, i} = \eta_w \left[(1 - \beta_{\text{flow,pl}}) + \beta_{\text{flow,pl}}\frac{\|\mathbf{v}_i\|_2}{\sqrt{\|\mathbf{v}_i\|_2^2 + v_{\text{sat,pl}}^2}}\right] m_{\text{dye}, i}, \qquad W_{ir}^{\text{new}} = W_{ir}\,e^{-\eta_{w,\text{eff},i}|\delta_k c_{ir}^y|} + w_{\text{scale}}\operatorname{sgn}(\delta_k c_{ir}^y)\left(1 - e^{-\eta_{w,\text{eff},i}|\delta_k c_{ir}^y|}\right)
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 公共基因块 Block 0 (`0..6`)、Block 1 (`7..12`) 与 Block 2 (`13..22` / `23`)

V2 三臂严格共享前 23 维结构（`A: 23D`, `B: 24D`, `C: 36D`），均取消了早期 `D in [2, 128]` 的生硬截断（解码为 `[1, 10^6]` 并在外层通过 `max_d_ticks = 96` 淘汰超时个体）。块交叉边界：`A` 为 `(0..7, 7..13, 13..23)`、`B` 为 `(0..7, 7..13, 13..24)`、`C` 为 `(0..7, 7..13, 13..23, 23..36)`。

| 索引 | 基因名 | 精确解码公式（源码 `mac_ns_v2_abc.py:295-372`） | 初始化中心 `make_v2_init_center` | 表型向量映射（SHADE 物种聚类空间） |
|---:|---|---|---|---|
| `0` | `d_ticks` | $D_{\text{raw}} = \max(1, \operatorname{round}(e^{g_0})),\ D = \min(D_{\text{raw}}, 10^6) \in \mathbb{Z}$ | $\ln(20.0)$ | $\tanh(0.5 \ln \max(D, 10^{-12}))$ |
| `1` | `sigma_w0` | $\sigma_{w0} = \exp(g_1)$ | $\ln(1.10)$ | $\tanh(0.5 \ln \max(\sigma_{w0}, 10^{-12}))$ |
| `2` | `lam_u` | $\lambda_u = \sigma(g_2)$ | $\operatorname{logit}(0.60)$ | $\lambda_u$ |
| `3` | `h_target` | $h_{\text{target}} = \exp(g_3)$ | $\ln(0.05)$ | $\tanh(0.5 \ln \max(h_{\text{target}}, 10^{-12}))$ |
| `4` | `eta_th_trial` | $\eta_{\theta,\text{trial}} = \exp(g_4),\quad \eta_\theta = \eta_{\theta,\text{trial}} / D$ | $\ln(0.035)$ | $\tanh(0.5 \ln \max(\eta_{\theta,\text{trial}}, 10^{-12}))$ |
| `5` | `lam_th_trial` | $\lambda_{\theta,\text{trial}} = \sigma(g_5),\quad \lambda_\theta = 1 - (1 - \lambda_{\theta,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.01)$ | $\lambda_{\theta,\text{trial}}$ |
| `6` | `l_syn` | $l_{\text{syn}} = \max(10^{-6}, \exp(g_6))$ | $\ln(0.45)$ | $\tanh(0.5 \ln \max(l_{\text{syn}}, 10^{-12}))$ |
| `7` | `headroom` | $H = \max(10^{-12}, \exp(g_7)),\ w_{\text{scale}} = \sigma_{w0}(1+H),\ z_{\text{init,std}} = \frac{1}{2}\ln(1 + \frac{2}{H})$ | $\ln(3.00)$ | $\tanh(0.5 \ln \max(H, 10^{-12}))$ |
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
| `18` | `c_in` | $c_{\text{in}} = \exp(g_{18})$ | $\ln(1.50)$ | $\tanh(0.5 \ln \max(c_{\text{in}}, 10^{-12}))$ |
| `19` | `c_alpha` | $c_\alpha = g_{19} \in \mathbb{R}$ | `2.00` | $\tanh(0.5\, c_\alpha)$ |
| `20` | `v_sat` | $v_{\text{sat}} = \exp(g_{20})$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat}}, 10^{-12}))$ |
| `21` | `v_sat_pl` | $v_{\text{sat,pl}} = \exp(g_{21})$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat,pl}}, 10^{-12}))$ |
| `22` | `beta_flow_pl` | $\beta_{\text{flow,pl}} = \sigma(g_{22}) \in (0, 1)$ | $\operatorname{logit}(0.80)$ | $\beta_{\text{flow,pl}}$ |
| `23` (`B`) | `c_sgn` | $c_{\text{sgn}} = g_{23} \in \mathbb{R}$（**仅 Arm B**） | `0.00` | $\tanh(0.5\, c_{\text{sgn}})$ |

> 注：以上带试次衰减转换均使用 $\lambda^c = \operatorname{clip}(\lambda, 10^{-6}, 1 - 10^{-6})$ 并通过 `-expm1(log1p(-lambda^c) / D)` 计算数值高精度幂根；表型向量的尺度正实数先取 $\ln$ 后经 $\tanh(0.5 \cdot)$ 压缩以实现距离均匀聚类。

### 4.2 Arm C Block 3 专属双染色输运基因表（索引 `23..35`, 共 13 维）

| 索引 | 基因名 | 解码公式 | 初始化中心 | 表型向量映射 | 物理 / 神经调制作用 |
|---:|---|---|---|---|---|
| `23` | `gamma_dp` | $\gamma_{d^+} = \sigma(g_{23})$ | $\operatorname{logit}(0.08)$ | $\gamma_{d^+}$ | $C^+$ 染料每拍泄漏衰减率 |
| `24` | `gamma_dm` | $\gamma_{d^-} = \sigma(g_{24})$ | $\operatorname{logit}(0.08)$ | $\gamma_{d^-}$ | $C^-$ 染料每拍泄漏衰减率 |
| `25` | `kappa_dp` | $\kappa_{d^+} = \exp(g_{25})$ | $\ln(0.0005)$ | $\tanh(0.5 \ln \max(\kappa_{d^+}, 10^{-12}))$ | $C^+$ 谱空间扩散系数 |
| `26` | `kappa_dm` | $\kappa_{d^-} = \exp(g_{26})$ | $\ln(0.0005)$ | $\tanh(0.5 \ln \max(\kappa_{d^-}, 10^{-12}))$ | $C^-$ 谱空间扩散系数 |
| `27` | `mu_adv_dp` | $\mu_{\text{adv}, d^+} = \exp(g_{27})$ | $\ln(0.25)$ | $\tanh(0.5 \ln \max(\mu_{\text{adv}, d^+}, 10^{-12}))$ | $C^+$ 网格速度平流步长 |
| `28` | `mu_adv_dm` | $\mu_{\text{adv}, d^-} = \exp(g_{28})$ | $\ln(0.25)$ | $\tanh(0.5 \ln \max(\mu_{\text{adv}, d^-}, 10^{-12}))$ | $C^-$ 网格速度平流步长 |
| `29` | `c_in_dp` | $c_{\text{in}, d^+} = \exp(g_{29})$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(c_{\text{in}, d^+}, 10^{-12}))$ | 正向感官输入 $\max(x, 0)$ 的 P2G 染料注入增益 |
| `30` | `c_in_dm` | $c_{\text{in}, d^-} = \exp(g_{30})$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(c_{\text{in}, d^-}, 10^{-12}))$ | 负向感官输入 $\max(-x, 0)$ 的 P2G 染料注入增益 |
| `31` | `w_pl_dp` | $w_{\text{pl}, d^+} = g_{31} \in \mathbb{R}$ | `0.00` | $\tanh(0.5\, w_{\text{pl}, d^+})$ | $C^+$ 对可塑性门控 $m_{\text{dye}}$ 的调质权 |
| `32` | `w_pl_dm` | $w_{\text{pl}, d^-} = g_{32} \in \mathbb{R}$ | `0.00` | $\tanh(0.5\, w_{\text{pl}, d^-})$ | $C^-$ 对可塑性门控 $m_{\text{dye}}$ 的调质权 |
| `33` | `b_pl_dye` | $b_{\text{pl,dye}} = g_{33} \in \mathbb{R}$ | `0.00` | $\tanh(0.5\, b_{\text{pl,dye}})$ | 染料可塑性门控偏置（初值 $2\sigma(0)=1.0$ 中性点） |
| `34` | `w_u_dp` | $w_{u, d^+} = g_{34} \in \mathbb{R}$ | `0.00` | $\tanh(0.5\, w_{u, d^+})$ | $C^+$ 对膜电位偏置 $\Delta u_{\text{dye}}$ 的权重 |
| `35` | `w_u_dm` | $w_{u, d^-} = g_{35} \in \mathbb{R}$ | `0.00` | $\tanh(0.5\, w_{u, d^-})$ | $C^-$ 对膜电位偏置 $\Delta u_{\text{dye}}$ 的权重 |

### 4.3 固定网格/网络常数与 9 个冻结冠军个体的演化关键值

固定网络结构常数与 V0/V1 完全一致（$P=16, A=4, N_{\text{mid}}=192, K_{\text{SYN}}=32$，`s_to_m_shortcuts=0`，$8^3 = 512$ 网格，$h = 0.125$）；CUDA 核启动结构采用 `BLOCK_THREADS = 384`、`EDGES_PER_T = 16`、`EH_REGS = 12`、`MIN_BLKS = 2`（开启 `COLLECT_DIAG` 或 `FROZEN_FLUID` 时为 `1`）。SHADE 固定常数：`n_pop = 96, evo_gens = 80, n_dev = 4, H = 6, mem_f = 0.50, mem_cr = 0.70, max_d_ticks = 96, block_cross_prob = 0.40, cross_species_donor_prob = 0.15`。

| 种子个体 (`D`) | 训练耗时 (`s`) | `final_val_dev` | `l_syn` | `h_target` | `nu` | `gamma_p` | `c_s` | `mu_visc` | `c_in` (`c_sgn`) | `beta_flow_pl` | 典型极端 / 特征解码值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A_s0` (`37`) | 2724.88 | +0.16189 | 491.25 | 0.1526 | 0.0021 | 0.9868 | 0.0998 | 0.0206 | 67.16 | 0.9787 | $v_{\text{sat}} = 10^{-6},\ v_{\text{sat,pl}} = 0.042$ |
| `A_s1` (`11`) | 1875.80 | +0.12950 | 7.95 | 0.1116 | 0.9988 | 0.4927 | 0.6375 | 0.0009 | 2.10 | 0.9990 | $\mu_{\text{adv}} = 14.27,\ \lambda_u = 0.905$ |
| `A_s2` (`21`) | 2807.27 | +0.13506 | 2.71 | 0.1548 | 0.0001 | 0.0336 | 0.0051 | 2.4e-5 | 0.0025 | 0.9676 | `c_in` 近零几乎关闭开环泵源 |
| `B_s0` (`78`) | 1193.89 | +0.15489 | 6.40 | 0.1551 | 0.9973 | 0.0127 | 0.0523 | 0.0019 | 83.62 (`-2.092`) | 0.9618 | $v_{\text{sat,pl}} = 14.96$ |
| `B_s1` (`47`) | 936.43 | +0.09094 | 0.33 | 0.1449 | 0.1499 | 0.0536 | 0.0523 | 0.0009 | 2.91 (`+1.639`) | 0.0590 | $\beta_{\text{flow,pl}}$ 降至 `0.059` |
| `B_s2` (`12`) | 950.32 | +0.11167 | 266165.5 | 0.1743 | 0.0000 | 0.0689 | 18.055 | **3.79e8** | **2.60e6** (`-6.172`) | 0.00006 | **数值爆破逃逸**：$v_{\text{sat,pl}}=9.45\times 10^{30},\ w_{\text{scale}}=3.46\times 10^{10}$ |
| `C_s0` (`53`) | 1684.54 | +0.12483 | 41.65 | 0.1437 | 0.0299 | 0.1324 | 0.0122 | 0.0005 | 9.45 | 0.3569 | $c_{\text{in}, d^\pm}=0.127/5.99,\ w_{u,d^+}=1.663$ |
| `C_s1` (`24`) | 986.05 | +0.14122 | 1.13 | 0.1497 | 0.0715 | 0.0028 | 0.0013 | 0.2402 | 318.74 | 0.9906 | $c_{\text{in}, d^-}=1.33\times 10^5,\ b_{\text{pl}}=-2.663$ |
| **`C_s2`** (`44`) | 1504.68 | **+0.23533** | 2.77 | 0.1194 | 0.0001 | 0.6964 | 0.1433 | 0.0126 | 0.62 | 0.8423 | $\gamma_{d^+}=8\times 10^{-6},\ \kappa_{d^+}=9.28,\ w_{\text{pl},d^+}=28.71,\ b_{\text{pl}}=-10.70,\ w_{u,d^+}=10.34$ |

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 硬件吞吐基准与三臂留出盲测汇总（RTX 4060 Ti）

在 `benchmark` 测试（`D=72`, `384` 并行轨迹）上，V2 重构核函数相对 V1 取得了大幅硬件加速（3 臂总盲测与消融墙钟共 `eval_wall_sec = 229.76 s`）：
- **Arm A (`23D`)**：`12.021 s`（`init96`: `3.437 s`），吞吐 **`8.280 M ticks/s`**（相对 V1 `D=72` 提速 **`3.441×`**）；
- **Arm B (`24D`)**：`12.002 s`（`init96`: `3.467 s`），吞吐 **`8.293 M ticks/s`**（相对 V1 提速 **`3.447×`**）；
- **Arm C (`36D`)**：`15.371 s`（`init96`: `4.610 s`），吞吐 **`6.475 M ticks/s`**（相对 V1 提速 **`2.691×`**）。

跨 3 颗独立演化种子 × 20 留出盲测世界（`world_agg_*`）及与 V1 基准的配对检验结果如下：

| 实验臂 | `Eval 1200` `overall_return` / `commit_acc` | `Eval 1200` `late3_mean_acc_300` (`[95% CI]`, 三种子 `s0/s1/s2`) | `Eval 2400` `overall_return` / `commit_acc` | `Eval 2400` `late3_mean_acc_300` (`[95% CI]`, 三种子 `s0/s1/s2`, `rev4`) |
|---|---|---|---|---|
| **Arm A (`23D`)** | `-0.06724` / `0.46638` `[0.46103, 0.47168]` | `0.55092` `[0.54434, 0.55745]` (`0.56371/0.53319/0.55586`) | `+0.03194` / `0.51597` `[0.51162, 0.52028]` | `0.57226` `[0.56625, 0.57812]` (`0.58299/0.54571/0.58808`, `rev4=0.13333`) |
| **Arm B (`24D`)** | `-0.07829` / `0.46086` `[0.45767, 0.46449]` | `0.54578` `[0.54036, 0.55125]` (`0.55143/0.54378/0.54213`) | `+0.01865` / `0.50932` `[0.50406, 0.51389]` | `0.58455` `[0.57536, 0.59331]` (`0.58072/0.58734/0.58560`, `rev4=0.14792`) |
| **Arm C (`36D`)** | **`-0.05591` / `0.47204`** `[0.46825, 0.47589]` | **`0.56308`** `[0.55689, 0.56983]` (`0.54756/0.55036/0.59132`) | **`+0.05754` / `0.52877`** `[0.52591, 0.53160]` | **`0.59654`** `[0.59064, 0.60226]` (`0.57213/0.59066/0.62682`, `rev4=0.13958`) |

- **三臂间双尾配对精确置换检验 (`paired_abc`)**：
  - **`C vs A`**：`Eval 1200 late3` 提升 **`+0.01216`**（$d_z = +0.5851,\ p = 0.017328$）；`Eval 2400 late3` 提升 **`+0.02428`** `[+0.01685, +0.03191]`（$d_z = +1.3669,\ p = 1.7\times 10^{-5}$），`commit_acc` 提升 `+0.01280`（$p = 1.1\times 10^{-5}$）；
  - **`B vs A`**：在 `Eval 2400 late3` 高出 `+0.01229`（$d_z = +0.6616,\ p = 0.009342$），但在全流 `commit_acc` 反降 `-0.00553`（1200, $p=0.0376$）与 `-0.00664`（2400, $p=0.0323$）；
  - **`C vs B`**：`Eval 1200 late3` 高 `+0.01730`（$p = 1.34\times 10^{-4}$）、`Eval 2400 commit_acc` 高 `+0.01944`（$p = 4\times 10^{-6}$）；
- **与 V1 基线的配对对比 (`paired_vs_baselines`)**：三臂在 `Eval 1200 / 2400` 均以 $p = 2\times 10^{-6}$ 远超 V0 `control_bneg` 与 `hbar_only`，且 **Arm C 在 `Eval 2400` 上的总体回报与提交精度追平 V1 最强流场基线**（vs `ns_hbar_vhat`: $\Delta\text{ret}=-0.00454, p=0.4544$；vs `mac_ns_hbar_vhat`: $\Delta\text{ret}=-0.00002, p=0.9972$），同时**全部 9 个个体在 `no_plasticity` 与 `shuffled_reward` 下均精准跌回四选一随机基线 `0.240–0.257`**。

### 5.2 逐个体机制因果敲除与“开环流场退化”铁证

对所有 9 个冠军个体在 `Eval 1200 (n=20, reps=4)` 上执行**机制级消融**（`delta_vs_full` 精确度量消融组减去完整组的 `late3_mean_acc_300` 差值）：

| 个体 | 完整组 `1200 late3` (`acc`) | `frozen_fluid_1200` (`Δ late3`, $p$) | 臂专属敲除消融 (`Δ late3`, $p$) | 奖赏平移审计 `late3` (`0 / -0.05 / +0.50`) |
|---|---|---|---|---|
| `A_s0` | `0.56371` (`0.47997`) | `0.55643` (`-0.00728`, `0.413`) | — | `0.56581 / 0.56842 / 0.54447` |
| `A_s1` | `0.53319` (`0.47010`) | `0.54386` (`+0.01067`, `0.209`) | — | `0.52267 / 0.54200 / 0.52517` |
| `A_s2` | `0.55586` (`0.44908`) | `0.56979` (`+0.01393`, `0.192`) | — | `0.56925 / 0.56256 / 0.51428` |
| `B_s0` | `0.55143` (`0.47352`) | `0.55214` (`+0.00071`, `0.929`) | `zero_csgn`: `0.56456` (`+0.01312`, `0.231`) | `0.55428 / 0.55831 / 0.53547` |
| `B_s1` | `0.54378` (`0.45717`) | `0.54640` (`+0.00263`, `0.777`) | `zero_csgn`: `0.55244` (`+0.00867`, `0.151`) | `0.54258 / 0.54975 / 0.51381` |
| `B_s2` | `0.54213` (`0.45188`) | `0.54500` (`+0.00288`, `0.574`) | `zero_csgn`: `0.54011` (`-0.00201`, `0.667`) | `0.53869 / 0.53611 / 0.54589` |
| `C_s0` | `0.54756` (`0.46752`) | `0.56926` (**`+0.02171`**, `0.0042`) | `zero_dye_all`: **`+0.01397`** (`0.052`)；`pl_only`: `-0.00608` (`0.427`)；`u_only`: `+0.00690` (`0.323`) | `0.55844 / 0.55858 / 0.52878` |
| `C_s1` | `0.55036` (`0.46497`) | `0.54319` (`-0.00717`, `0.334`) | `zero_dye_all`: `-0.01804` (`0.090`)；`pl_only`: `-0.00250` (`0.665`)；`u_only`: `-0.01240` (`0.156`) | `0.55183 / 0.55125 / 0.53617` |
| **`C_s2`** | **`0.59132`** (`0.48364`) | `0.59253` (`+0.00121`, `0.887`) | `zero_dye_all`: **`-0.12463`** (`p=2e-6`)；`pl_only`: **`-0.03146`** (`1.11e-4`)；`u_only`: **`-0.08928`** (`2e-6`) | `0.58706 / 0.60842 / 0.52886` |

### 5.3 核心失败模式与因果归因（诚实边界）

1. **`frozen_fluid` 全军“不跌反涨”，彻底拆穿 V2 开环流场为空壳**：全部 9 个种子（包括 3 个 A、3 个 B、3 个 C）在完全冻结 MAC 速度与压强场至静态快照后，`late3_mean_acc_300` **零一例显著下跌**，在 `C_s0` 上甚至因为去掉了流体波动而**显著反涨 `+0.02171` ($p = 0.0042$)**！原因十分彻底：当流体仅接受感官壁 $x=0$ 开环泵压（$\mathbf{f}_{\text{neu}} = \mathbf{0}$）时，智能体的实时激活与长程工作记忆从不回写入流场，流体只能产生固定朝 $+x$ 方向的稳定背景矢量或微弱干扰（例如 `A_s0` 的 `mid_v_dir_trial_dispersion = 0.0114`、`C_s2` 仅 `0.00222`），神经演化很快学会用静态偏置或屏蔽流场将其当作常值辅助标尺。
2. **Arm B 带符号注入成负收益或引发数值爆炸**：`zero_csgn_1200` 敲除 $c_{\text{sgn}}$ 后在 `B_s0`（`+0.01312`）和 `B_s1`（`+0.00867`）反而轻度提分，而 **`B_s2`** 将 $\mu_{\text{visc}}$ 进化至 `3.79e8`、`c_in` 至 `2.60e6`、`v_sat_pl` 至 `9.45e30`（`div_rms = 11944.36`、`grid_p0 = 1.18e6`），完全饱和掉了流速门控 `beta_flow_pl = 6.3e-5`。
3. **Arm C 最强个体 `C_s2` 的“静态全箱染料水库”拐杖**：表面上 `C_s2` 在 `Eval 2400 late3` 冲到 **`0.62682`**，且置零染料权重 `zero_dye_all_1200` 使其暴跌 **`-0.12463`**（$p=2\times 10^{-6}$，其中电位偏置 `zero_dye_u_only` 占 `-0.08928`、可塑性门控 `zero_dye_pl_only` 占 `-0.03146`）。然而查验 `mac_flow_diag_E1_val4` 却揭示了真相：`C_s2` 将正染料衰减率压到近零（$\gamma_{d^+} = 8\times 10^{-6}$）并把扩散推高至 $\kappa_{d^+} = 9.28$、速度耦合压到 `nu = 8.7e-5, mu_adv_dp = 0.0`，使得 `grid_dp_depth_x = [1699.0204, 1699.0201, ..., 1699.0192]` 变成一个**全网格空间均匀、试次间几乎零涨落（`mid_dye_trial_std = 0.00294`, `neuron_m_dye_trial_std = 0.0`, `neuron_m_dye_mean = 2.000`）的静态背景常量偏置水库**！即便是依赖 `C_s2` 染色的显著加分，依赖的也是被拉成稳态偏置的 $w_{u,d^+} \cdot 1.0 + w_{\text{pl}}$ 标量，而非三维平流输运；同时在 `+0.50` 奖励平移下 `C_s2` 从 `0.58706` 滑落至 `0.52886`（-5.8 pp），`dead_motor_frac` 依然高达 `0.318–0.393`。**结论非常明确：只要流场是单向感官开环泵驱动、不包含中层神经元体力闭环，演化就不会真正依赖瞬时流体动力学**——这直接促使研究路线转向 [V3 闭环神经元体力模型](mac-ns-v3-neuforce.md)。

---

## 6. 完整可复现命令与验证门禁

1. **离线 CPU 单元测试（校验 V2 解码器、双置换等价性与 JSON 完整度）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
2. **CUDA GPU 上复现 V2 核函数预检、吞吐基准、单臂训练或三臂全量评测**（仅在无其他 GPU 训练进程时运行，默认读写 `data/mac-ns-fluid/`）：
   ```powershell
   # 预检（包含与 V1 old_mac_t4_base 等价检验及双置换检验）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --preflight-only --include-old-baseline

   # 吞吐基准测试
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --bench-only

   # 单臂/单一种子训练（示例：Arm C, seed 2）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --train --arm C --train-seed 2 --evo-gens 80 --n-pop 96

   # 全量 3 臂 × 3 种子盲测、配对统计与机制消融汇总
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --eval-all
   ```
3. **只读解析验证 V2 冻结 JSON 与机制消融差值**：
   ```powershell
   @'
   import json
   from pathlib import Path
   d = json.loads(Path("docs/evidence/mac-ns-fluid-v1/ns_mac_v2_abc_results.json").read_text(encoding="utf-8"))
   for ak in ("A", "B", "C"):
       print(ak, "world_agg_2400_late3:", d["arms"][ak]["world_agg_2400"]["late3_mean_acc_300"])
       for sk, sv in d["arms"][ak]["per_seed"].items():
           ab = {k: v["delta_vs_full"]["diff_mean"] for k, v in sv["mechanism_ablations_1200_reps4"].items()}
           print(f"  {ak}_s{sk}:", ab)
   '@ | .\.venv\Scripts\python.exe -
   ```
4. **文档规范核验**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v2-open-loop.md
   ```
