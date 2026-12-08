# S/M 虚空源汇流驱动与 192 节点封闭盒突破（V6 `ioflow-192` / 2026-12）

## 1. 实验定位、研究问题与源码/证据映射

V6（代号 `mac_v6_ioflow`，拓扑 `box192_k32`）针对 V4/V5 封闭盒中“无外部边界流体驱动导致中层流场冷启动僵死”的根本瓶颈（参见 [mac-ns-v5-box768.md](mac-ns-v5-box768.md)），在不恢复感知壁人为泵压（即保持硬壁无穿透 $\mathbf{v}\cdot\mathbf{n}|_{\partial\Omega}=0$ 与仅中层动量体力 `mid-only P2G`）的前提下，将基因组由 25D 扩展为 **29D**，新增 4 维感知/动作（S/M）局部体心虚空源汇（void source/sink）强度基因 `(c_io_s_pos, c_io_s_neg, c_io_m_pos, c_io_m_neg)`。核心研究问题为：
1. 由感觉端口与动作端口的当前神经激活直接调制局域体心质量源汇 $q_{\text{io}}$、驱动六壁封闭盒内部产生压力差与定向贯穿流场，能否在不破坏对偶置换等变性（sensory + motor `dual_perm == 0.0`）的条件下，突破 50% 以上的非线性多纪元表现？
2. 演化的跨纪元计算真实依赖虚空 I/O 流驱动，还是隐蔽依赖了中层体力或局部捷径？通过 `zero_io_only`、`zero_mid_force_only`、`zero_all_forcing` 与空间深度剖析予以严格归因。

**源码与证据精确映射**：
- 核心实现与测试源码：
  - [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)（4,056 行；29D 编解码、多拓扑构建、S/M 体心无碰撞查表、`v6_192_fast` NVRTC 内核与 20 世界评测）
  - [mac_ns_interface.py](../../../experiments/genomic_agent/mac_ns_interface.py)（将 `v6_ioflow_192` 与 V2/V3/V4 纳入统一模型注册接口）
  - [mac_ns_dashboard.py](../../../experiments/genomic_agent/mac_ns_dashboard.py)（提取 3D 帧轨迹与深度演化指标）
  - [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)（CPU 单元测试与 JSON/HTML/等变/因果开关验证）
- 冻结证据档案（均处于 [docs/evidence/mac-ns-fluid-v1/](../../evidence/mac-ns-fluid-v1/README.md)）：
  - [ns_mac_v6_box192_k32_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_v6_box192_k32_results.json)（3 粒子 160 代评估、1200/2400 盲测、因果与机制消融全量实测数据）
  - [flow_3d_unified.html](../../evidence/mac-ns-fluid-v1/flow_3d_unified.html)（含 `V7_0` / `V6G16_0` / `V6A_0..2` / `V6_0..2` 与 V4/V3/V2 全 23 个模型 3D 流场与突触活动交互快照）
  - [v6_convergence_depth.html](../../evidence/mac-ns-fluid-v1/v6_convergence_depth.html)（收敛轨迹、长边路由跳数、`l_syn` 抄近路与 trial 内 $\tau$ 尾拍空转诊断）
- 设计与术语文档：[docs/design.md](../../design.md)、[docs/graph-parameter-terms.md](../../graph-parameter-terms.md)、[docs/experiments.md](../../experiments.md)

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_s_long` 双时间尺度评估流（1200 & 2400）

训练与评测仍基于 `StructuredRevisitWorld`（$P=16,\, A=4$，$\sigma_{\text{noise}} = 0.05$，双 XOR 四分类规则 $y_t = 2\mathbb{I}(c_{1,t}c_{2,t}>0) + \mathbb{I}(c_{2,t}c_{3,t}>0)$，每世界独立端口与动作置换 $\pi_P, \pi_A$，具体见 [mac-ns-v5-box768.md](mac-ns-v5-box768.md) 第 2 节）：
- **演化期设置（`1200`）**：`evo_gens = 160`、`n_pop = 96`、`n_dev = 4`（每代动态重采 4 个开发世界）、`era_len = 1200`（总长 $T = 3600$ 试次，`chunk_trials = 3600` 在 Linux PRO 6000 单块内核整生命周期直出，`1200` 在 Windows 拆块），适应度 `late_dyn` 为各纪元最后 $25\%$（末 $300$ 试次）回报均值。静态验证冠军从 20 个 `VAL_DEV_SEEDS` (`10000..10019`) 选出。
- **冻结盲测集（`EVAL_WORLD_SEEDS = 5201..5220`，20 个世界）**：
  - **标准纪元盲测（`eval_1200`）**：`era_len = 1200`（总长 $3600$ 试次），`4` 次不同出生种子（`eval_reps = 4`）并行取均值后汇总 20 个世界。报告 `commit_acc`、`late3_mean_acc_300`（每纪元末 $300$ 试次均值）、`late3_mean_acc_100`、`era0/1/2_late_acc` 与 `revisit_first4_acc`。
  - **双倍纪元迁移盲测（`eval_2400`）**：同一已演化基因组与出生过程，零样本外推至 `era_len = 2400`（总长 $7200$ 试次），检验塑性收敛高度与跨纪元回访保持率。

### 2.2 因果对照与机制消融体系

- **2 次重复因果对照（`causal_controls_1200_reps2`）**：验证行为依赖在线可塑性而非先天静态映射或随机噪声。
- **4 次重复机制消融（`mechanism_ablations_1200_reps4`，与完整模型作 20 世界精确配对置换 $p_{\text{exact}}$ 检验）**：
  1. `zero_io_only_1200`：强制所有 S/M 虚空源汇为 0（$c_{\text{io},s}^\pm = c_{\text{io},m}^\pm = 0$），完整保留中层 P2G 神经体力；
  2. `zero_mid_force_only_1200`：仅置零中层神经体力（$c_f^+ = c_f^- = 0$），完整保留 S/M 虚空源汇投影流；
  3. `zero_all_forcing_1200`：同时置零虚空源汇与中层体力（仅剩无流体突触动力学）；
  4. 另有 `mac_ns_interface.py` 与 `v6_convergence_depth.html` 支持 `frozen_fluid` 等深层解剖（注：S/M 端口坐标位于 $x=0$ 与 $x=1$ 面上，经 `_build_io_port_p2g_tables` 进行细胞碰撞断言，保证 $16+4=20$ 个端口在 $8\times 8\times 8$ 盒内互不抢占同一体心格子或仅归属自身端口）。

---

## 3. 完整数学公式体系（严格对照源码核验）

核心步进逻辑定义于 [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py) 的 `mac_v6_step_torch`（第 2604–2740 行）、`run_mac_v6_rollout_torch`（第 2744–3050 行）与 CUDA 核 `_build_v6_192_fast_source`。

### 3.1 `box192_k32` 突触连接与仅中层体力（Mid-Only P2G）

组织体包含感知端口 $P=16$（位于 $x=0$）、中间神经元 $N_{\text{mid}} = 192$（分布于 $[0,1]^3$）与动作端口 $A=4$（位于 $x=1$）。每个组织节点 $i \in \{0,\dots,195\}$ 连接欧氏距离最近的 $K_{\text{syn}} = 32$ 个前驱 $j = \text{nb}(i, r)$（排除自身）：

$$
k^{\text{raw}}_{ir} = \exp\!\left(-\frac{d^2_{ir}}{2 l_{\text{syn}}^2}\right), \qquad \hat{k}_{ir} = \frac{k^{\text{raw}}_{ir}}{\sqrt{\sum_{q=0}^{31} (k^{\text{raw}}_{iq})^2 + 10^{-8}}}, \qquad W_{ir}(0) = w_{\text{scale}}\tanh\!\left(z_{\text{init\_std}}\cdot zw_{ir}\right)
$$

动作节点不参与动量体力 P2G 散布；仅中间神经元 $i < N_{\text{mid}}$ 贡献体心推力 $\mathbf{f}_i$ 与阻尼 $f^{\text{drag}}_i$：

$$
\mathbf{f}_i = \frac{\max(c_f^+,0)h_i^+ + \max(c_f^-,0)h_i^-}{\sqrt{\|\mathbf{j}_i\|_2^2 + j_{\text{sat}}^2}}\mathbf{j}_i, \qquad f^{\text{drag}}_i = \max(-c_f^+,0)h_i^+ + \max(-c_f^-,0)h_i^- \qquad (i < N_{\text{mid}})
$$

### 3.2 S/M 虚空质量源汇注入与体心离散映射

在每个微步 $\tau$ 中，感知端口按当前观测信号 $x_k \in \mathbb{R}$ 的正/负半波生成端口通量，动作端口按其当前正/负半波神经活动生成接收通量，经各自三线性权重 $w_{\text{port}}(c)$ 映射至互不碰撞的边缘体心单元 $c \in \{0,\dots,511\}$（`io_cell_port_u`, `io_cell_w_u`）：

$$
q^{\text{port}}_p = \begin{cases}
c_{\text{io},s}^+ \max(x_p, 0) + c_{\text{io},s}^- \max(-x_p, 0), & 0 \le p < P \\
c_{\text{io},m}^+ h_{\text{mot}, p-P}^+ + c_{\text{io},m}^- h_{\text{mot}, p-P}^-, & P \le p < P+A
\end{cases}
$$

$$
q_{\text{io}}(c) = w_{\text{port}}(c) \cdot q^{\text{port}}_{\text{port\_id}(c)} \quad (\text{当 }\text{port\_id}(c) \neq -1\text{，否则 }0)
$$

### 3.3 虚空源汇驱动散度投影（$8 \times 8 \times 8$ 正交谱求解）

平流与粘性衰减得到中间速度谱 $\hat{\mathbf{v}}^{\text{int}}$ 后（完全同 V5 的 DCT-II / DST-I $N=8$ 基），V6 将虚空源汇网格 $q_{\text{io}}$ 直接叠加于压力目标 $p^*$ 中，并经 3D DCT-II 变换进入人工可压缩性散度投影：

$$
p^*(\mathbf{x}) = (1 - \gamma_p)\, p(\mathbf{x}) + q_{\text{io}}(\mathbf{x}), \qquad \hat{p}^* = \mathcal{F}_{\text{DCT2}}(p^*), \qquad \hat{d} = \kappa_m \hat{v}_x^{\text{int}} + \kappa_n \hat{v}_y^{\text{int}} + \kappa_p \hat{v}_z^{\text{int}}
$$

在所有非零模态 $(m,n,p) \neq (0,0,0)$（其中 $\Lambda_{mnp} = \lambda_N(m)+\lambda_N(n)+\lambda_N(p)$）上联立求解投影势 $\hat{q}_{mnp}$ 并更新速度与压力场：

$$
\hat{q}_{mnp} = \begin{cases}
\dfrac{\hat{p}^*_{mnp} - c_s \hat{d}_{mnp}}{1 + c_s^2 \Lambda_{mnp}}, & c_s \le 1 \\
\dfrac{\hat{p}^*_{mnp}/c_s - \hat{d}_{mnp}}{c_s^{-2} + \Lambda_{mnp}}, & c_s > 1
\end{cases}
\qquad \text{（DC 模态：} c_s\le 1\text{ 取 }\hat{p}^*_{000}\text{，否则取 }0\text{）}
$$

$$
\hat{v}_\alpha^{\text{new}} = \hat{v}_\alpha^{\text{int}} + \min(c_s, 1)\, \kappa_\alpha \hat{q}_{mnp}, \qquad \hat{p}^{\text{new}}_{mnp} = \begin{cases} \hat{q}_{mnp}, & c_s \le 1 \\ \hat{p}^*_{000}\text{ (DC) 或 }\hat{q}_{mnp}/c_s, & c_s > 1 \end{cases}
$$

在稳态与不可压耦合极限下，虚空源汇等效地在盒内产生净散度 $\nabla\cdot\vec{v} \propto q_{\text{io}} - \bar{q}_{\text{io}}$（由于封闭壁面对 DC 零模压力梯度不作用于速度，仅扣除全局均值 $\bar{q}_{\text{io}}$ 后的零净通量差驱动内部流场），使得左壁感觉激活向右壁动作端口持续喷流或抽吸。

### 3.4 速度场调制突触流、稳态可塑性与动作读出

速度场读取、突触注意力 `e_ir`、膜电位泄漏积分 `u_i`、适应阈值 $\theta_i$ 与双曲饱和权重更新形式与 V5 保持完全一致（见 [mac-ns-v5-box768.md](mac-ns-v5-box768.md) 第 3.4–3.5 节），在试次末拍（$\tau = D - 1$）按运动神经元有效电位 $\tilde{u}_{N_{\text{mid}}+a} = u_{N_{\text{mid}}+a} + \theta_{N_{\text{mid}}+a}$ 执行确定性 $\operatorname{argmax}$ 动作读出（含负值与零平手默认落于 `a=0`，详见 [mac-ns-v6-grid16-mirror-a-audit.md](mac-ns-v6-grid16-mirror-a-audit.md) 的深入审计）：

$$
a^* = \min\operatorname*{argmax}_{a \in \{0,\dots,A-1\}} \tilde{u}_{N_{\text{mid}}+a}
$$

---

## 4. 完整基因 / 超参数编码解码全表

V6 将基因组扩充为 **29 维无界向量** $\mathbf{g} \in \mathbb{R}^{29}$（`V6_DIM = 29`），划分 3 个染色体功能连锁块 `V6_BLOCKS = (slice(0,7), slice(7,13), slice(13,29))`，出生种群采样 $\mathbf{g}(0) = \mathbf{c}_{\text{V6}} + 0.45\,\boldsymbol{\epsilon},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I_{29})$。

### 4.1 29D 基因逐维编码与精确解码表

其中第 `0..24` 维的解码方程完全继承 `v4.decode_v4_genome`（公式与 [mac-ns-v5-box768.md](mac-ns-v5-box768.md) 表 4.1 完全相同），仅 `g[0]`（`d_ticks`）与 `g[6]`（`l_syn`）中心随拓扑调整；新增 `g[25..28]` 为 4 个虚空源汇强度基因。

| 维 | 块 | 基因标识符 | 物理/代数语义 | `box192_k32` 初始中心（物理值） | 代码精确解码公式（`decode_v6_genome`） |
|---:|:---:|---|---|---|---|
| 0 | B0 | `d_ticks` | 每试次微步数 $D$ | $\ln(20.0) \approx 2.995732$ ($20$) | $D=\operatorname{int32}(\min(10^6,\max(1,\operatorname{round}(e^{g_0}))))$ |
| 1 | B0 | `sigma_w0` | 出生权重基础尺度 | $\ln(1.10) \approx 0.095310$ ($1.10$) | $\sigma_{w0} = e^{g_1}$ |
| 2 | B0 | `lam_u` | 膜电位泄漏积分率 | $\operatorname{logit}(0.60) \approx 0.405465$ ($0.60$) | $\lambda_u = \sigma(g_2)$ |
| 3 | B0 | `h_target` | 目标稳态活动度 $h_{\text{target}}$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $h_{\text{target}} = e^{g_3}$ |
| 4 | B0 | `eta_th_trial` | 试次级阈值稳态学习率 | $\ln(0.035) \approx -3.352407$ ($0.035$) | $\eta_\theta = e^{g_4} / \operatorname{float32}(D)$ |
| 5 | B0 | `lam_th_trial` | 试次级阈值泄漏衰减率 | $\operatorname{logit}(0.01) \approx -4.595120$ ($0.01$) | $p=\operatorname{clip}(\sigma(g_5),10^{-6},1-10^{-6}),\, \lambda_\theta = -\operatorname{expm1}(\ln(1-p)/d_f)$ |
| 6 | B0 | `l_syn` | 突触高斯空间尺度 | $\ln(0.45) \approx -0.798508$ ($0.45$) | $l_{\text{syn}} = \max(e^{g_6}, 10^{-6})$ |
| 7 | B1 | `headroom` | 权饱和裕度倍数 | $\ln(3.00) \approx 1.098612$ ($3.00$) | $H=\max(e^{g_7},10^{-12}),\, w_{\text{scale}}=\sigma_{w0}(1+H),\, z_{\text{init\_std}}=0.5\ln(1+2/H)$ |
| 8 | B1 | `lr_abs` | 绝对塑性步长基准 | $\ln(0.50) \approx -0.693147$ ($0.50$) | $\text{lr}_{\text{abs}} = e^{g_8},\, \eta_w = \text{lr}_{\text{abs}} / \max(w_{\text{scale}}, 10^{-20})$ |
| 9 | B1 | `lam_c_trial` | 试次级一阶资格迹衰减 | $\operatorname{logit}(0.75) \approx 1.098612$ ($0.75$) | $\lambda_c = -\operatorname{expm1}(\ln(1-\operatorname{clip}(\sigma(g_9),10^{-6},1-10^{-6}))/d_f)$ |
| 10 | B1 | `lam_e_trial` | 试次级二阶资格迹衰减 | $\operatorname{logit}(0.55) \approx 0.200671$ ($0.55$) | $\lambda_e = -\operatorname{expm1}(\ln(1-\operatorname{clip}(\sigma(g_{10}),10^{-6},1-10^{-6}))/d_f)$ |
| 11 | B1 | `lam_hbar_trial` | 试次级活动基线衰减 | $\operatorname{logit}(0.08) \approx -2.442347$ ($0.08$) | $\lambda_{\bar{h}} = -\operatorname{expm1}(\ln(1-\operatorname{clip}(\sigma(g_{11}),10^{-6},1-10^{-6}))/d_f)$ |
| 12 | B1 | `lam_r` | 奖赏基线 $\bar{r}$ EMA 率 | $\operatorname{logit}(0.06) \approx -2.751535$ ($0.06$) | $\lambda_r = \sigma(g_{12})$ |
| 13 | B2 | `nu` | 流体全局速度阻尼率 | $\operatorname{logit}(0.18) \approx -1.516348$ ($0.18$) | $\nu = \sigma(g_{13})$ |
| 14 | B2 | `gamma_p` | 压力衰减率 $\gamma_p$ | $\operatorname{logit}(0.10) \approx -2.197225$ ($0.10$) | $\gamma_p = \sigma(g_{14})$ |
| 15 | B2 | `c_s` | 人工可压缩性声速 | $\ln(0.15) \approx -1.897120$ ($0.15$) | $c_s = e^{g_{15}}$ |
| 16 | B2 | `mu_visc` | 隐式谱粘性系数 | $\ln(0.005) \approx -5.298317$ ($0.005$) | $\mu_{\text{visc}} = e^{g_{16}}$ |
| 17 | B2 | `mu_adv` | 平流回溯时间尺度 | $\ln(0.10) \approx -2.302585$ ($0.10$) | $\mu_{\text{adv}} = e^{g_{17}}$ |
| 18 | B2 | `c_f_pos` | 正半波中层推力/拖曳 | $1.50$ ($+1.50$) | $c_f^+ = g_{18}$ |
| 19 | B2 | `c_f_neg` | 负半波中层推力/拖曳 | $0.00$ ($0.00$) | $c_f^- = g_{19}$ |
| 20 | B2 | `j_sat` | 中层体力分母饱和 | $\ln(1.00) = 0.0$ ($1.00$) | $j_{\text{sat}} = e^{g_{20}}$ |
| 21 | B2 | `c_alpha` | 速度流向注意力增益 | $2.00$ ($+2.00$) | $c_\alpha = g_{21}$ |
| 22 | B2 | `v_sat` | 注意力速度饱和阈值 | $\ln(1.00) = 0.0$ ($1.00$) | $v_{\text{sat}} = e^{g_{22}}$ |
| 23 | B2 | `v_sat_pl` | 可塑性流速门控饱和 | $\ln(1.00) = 0.0$ ($1.00$) | $v_{\text{sat\_pl}} = e^{g_{23}}$ |
| 24 | B2 | `beta_flow_pl` | 流速对学习率混合比 | $\operatorname{logit}(0.80) \approx 1.386294$ ($0.80$) | $\beta_{\text{flow\_pl}} = \sigma(g_{24})$ |
| **25** | **B2** | **`c_io_s_pos`** | **感知正活动虚空源汇强度** | **$1.00$ ($+1.00$)** | **$c_{\text{io},s}^+ = g_{25}$（无界恒等）** |
| **26** | **B2** | **`c_io_s_neg`** | **感知负信号虚空源汇强度** | **$0.00$ ($0.00$)** | **$c_{\text{io},s}^- = g_{26}$（无界恒等）** |
| **27** | **B2** | **`c_io_m_pos`** | **动作正激活虚空源汇强度** | **$-1.00$ ($-1.00$)** | **$c_{\text{io},m}^+ = g_{27}$（负值作汇，正值作源）** |
| **28** | **B2** | **`c_io_m_neg`** | **动作负活动虚空源汇强度** | **$0.00$ ($0.00$)** | **$c_{\text{io},m}^- = g_{28}$（无界恒等）** |

### 4.2 不可遗传固定常数与 `TOPO_SPECS` 注册表

| 拓扑标识符 | $N_{\text{mid}}$ | $K_{\text{syn}}$ | `d0` 初始值 | `ls0` 初始值 | 边选取规则 |
|---|---:|---:|---:|---:|---|
| `box192_k32`（主冻结结果） | $192$ | $32$ | $20.0$ | $0.45$ | 纯欧氏 32-NN（静态 S/M 平均 3.621 跳） |
| `box768_k8_local` | $768$ | $8$ | $24.0$ | $0.18$ | 纯欧氏 8-NN |
| `box768_k8_sw` | $768$ | $8$ | $24.0$ | $0.45$ | 6 近邻 + 2 长程（排除 S $\to$ M 直连） |
| `box768_k32_local`（扩展选项） | $768$ | $32$ | $24.0$ | $0.25$ | 纯欧氏 32-NN |

固定网格与系统常数：`MAC_N = 8`、`MAC_CELLS = 512`、`MAX_P = 16`、`MAX_A = 4`、`N_SRC = 212`（对 192），`v6_192_fast` 在 RTX PRO 6000 采用单 block 全试次流式驻留内核（`eval_wall_sec = 64.03s` 完成全 3 粒子 1200/2400 盲测及所有因果消融）。

---

## 5. 核心实测结果、消融控制与诚实边界

全部数值精确读取自冻结文件 [ns_mac_v6_box192_k32_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_v6_box192_k32_results.json) 与 [v6_convergence_depth.html](../../evidence/mac-ns-fluid-v1/v6_convergence_depth.html)。

### 5.1 三粒子 160 代演化与 20 世界盲测总表（`box192_k32`）

| 粒子 / 统计 | 训练 GPU / 用时 | 选定 $D$ | `init_best` $\to$ `val_dev` | `EVAL 1200` `late3_300` | `EVAL 1200` `commit_acc` | `EVAL 2400` `late3_300` | `EVAL 2400` `commit_acc` | `EVAL 2400` `era0/1/2_late` | `revisit_first4` (1200 / 2400) | `dead_motor` (1200 / 2400) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **Seed 0** | PRO 6000 (`1445.61s`, `8.98s/g`) | $46$ | `-0.20056` $\to$ `0.13883` | `0.55633` | `0.46565` | `0.59397` | `0.51512` | `0.58613 / 0.59225 / 0.60712` | `0.16562 / 0.11875` | `0.38537 / 0.37728` |
| **Seed 1** | PRO 6000 (`1140.12s`, `7.06s/g`) | $80$ | `-0.34333` $\to$ `0.13506` | `0.57243` | `0.47552` | `0.59820` | `0.52382` | `0.58650 / 0.62487 / 0.61612` | `0.14375 / 0.14062` | `0.38118 / 0.36391` |
| **Seed 2** | PRO 6000 (`812.71s`, `5.03s/g`) | $31$ | `-0.30611` $\to$ `0.12061` | `0.56108` | `0.46781` | **`0.60328`** | `0.51877` | `0.59825 / 0.61375 / 0.60387` | `0.16875 / 0.08750` | `0.35468 / 0.35585` |
| **3-Seed 均值 ($\pm\text{sd}$)** | — | $31..80$ | — | **`0.56328`** ($\pm 0.00827$) | **`0.46966`** ($\pm 0.00519$) | **`0.59848`** ($\pm 0.00466$) | **`0.51924`** ($\pm 0.00437$) | **`0.59029 / 0.61029 / 0.60904`** | **`0.15937 / 0.11562`** | — |

20 世界聚合 95% Bootstrap 置信区间：`EVAL 1200` `late3_mean_acc_300 = 0.56328` (`[0.55278, 0.57330]`)、`commit_acc = 0.46966` (`[0.46284, 0.47580]`)；外推至 `EVAL 2400` 后全部粒子继续显著爬升，`late3_mean_acc_300 = 0.59848` (`[0.59137, 0.60542]`，单粒子最高 `0.60328`)，`overall_return = +0.03847`（首次转为正回报）。

### 5.2 因果机制消融（`mechanism_ablations_1200_reps4`）与流场诊断

| 粒子 | 完整 `full` `late3_300` | `zero_io_only` (`diff` / $p_{\text{exact}}$) | `zero_mid_force_only` (`diff` / $p_{\text{exact}}$) | `zero_all_forcing` (`diff` / $p_{\text{exact}}$) | 演化 `(c_io_s+, c_io_s-, c_io_m+, c_io_m-)` | 实测活流场 `v_front / v_mid / v_mot` (`ex`, `sp_dir_div`) |
|---|---:|---|---|---|---:|---|
| Seed 0 | `0.55633` | `0.33013` (**`-0.22621`**, `p=2e-6`) | `0.54881` (`-0.00753`, `p=0.4435`) | `0.33996` (`-0.21638`, `p=2e-6`) | `(+14.28, +8.22, +4.89, -0.15)` | `7.65 / 5.39 / 0.45` (`ex=0.9865, sp_dir=0.0836`) |
| Seed 1 | `0.57243` | `0.32561` (**`-0.24682`**, `p=2e-6`) | `0.56311` (`-0.00932`, `p=0.3482`) | `0.33172` (`-0.24071`, `p=2e-6`) | `(+11.42, +2.96, -20.05, -7.92)` | `18.37 / 0.32 / 18.92` (`ex=0.6289, sp_dir=0.1610`) |
| Seed 2 | `0.56108` | `0.31608` (**`-0.24500`**, `p=2e-6`) | `0.56046` (`-0.00063`, `p=0.9403`) | `0.31608` (`-0.24500`, `p=2e-6`) | `(+18.41, +19.68, -15.62, -28.11)` | `0.89 / 0.52 / 0.40` (`ex=0.9648, sp_dir=0.0429`) |

**关键机制发现**：关闭 S/M 虚空源汇（`zero_io_only`）使 3 粒子分别暴跌 **`-22.62%`、`-24.68%`、`-24.50%`**（配对检验均达到最小精确 $p_{\text{exact}} = 2 \times 10^{-6}$），几乎等价于彻底去除全部流体的 `zero_all_forcing`；而移除中层体力的 `zero_mid_force_only` 仅带来不显著微落 **`-0.75%`、`-0.93%`、`-0.06%`**（$p = 0.35\text{--}0.94$）。这证明在 `box192_k32` 架构下，**决定性的宏观穿网流与非线性计算能力由 S/M 虚空源汇压差提供，中层体力退居次要辅助**。

### 5.3 诚实缺陷与深度解剖（来自 [v6_convergence_depth.html](../../evidence/mac-ns-fluid-v1/v6_convergence_depth.html)）

尽管 V6 在 `192/K=32` 取得了迄今最高分数，深度剖析明确揭示出四个诚实边界与结构性缺陷：
1. **`l_syn` 数值发散与“3.62 跳”空间捷径**：`box192_k32` 静态几何的平均边长为 `d_median = 0.2978`、`d_p90 = 0.4148`，在全连通意义下 **S $\to$ M 无权最短路径均值仅 `3.621` 跳**（3 跳占 205 对、4 跳占 296 对、5 跳仅 11 对），前向性 `fwd_geom = 0.5434`。演化后的三粒子的特征尺度 $l_{\text{syn}}$ 分别扩增为 **`287.22`（Seed 0）、`18621.18`（Seed 1）、`0.5317`（Seed 2）**，前两粒子彻底抹除了空间局部衰减核的距离偏好；即使结合定向流场门控，其前向净流比重飙升至 `fwd_eff = 0.8736 / 0.8989 / 0.9308`，但前 25% 最强通路 shortest-hops 仍仅 **`4.01 / 3.91 / 3.93` 跳**（有效 DAG 期望深度的 `dag_fwd_hops_eff = 6.76 / 6.68 / 6.58` 跳）。
2. **试次内尾拍严重空转（Idle Tail）**：在零记忆瞬时世界 `mirror_s_long` 上，演化出巨大内部微步数 $D \in \{46, 80, 31\}$，而逐拍精度解剖（`tau_settling`）显示三粒子分别在 $\tau_{95} = 24 / 34 / 20$ 步即已达到最终准确率的 $95\%$（对应实测 `acc_end = 0.5875 / 0.5667 / 0.6062`），尾拍空转比例 `idle_tail_frac` 高达 **`45.65% / 56.25% / 32.26%`**，说明多出微步主要充当对输入噪音的多次流场平滑与慢收敛裕度，而非深层逻辑推理。
3. **死电机（Dead Motor）普遍存在与突触/阈值无界漂移**：三粒子在盲测中分别有 **`35.47%–38.54%`**（1200）和 **`35.59%–37.73%`**（2400）的试次出现无正电位动作输出（`best_v <= 0` 仍能靠 `a=0` 胜出，参见下一文档的专项审计）；且到 $k=3600$ 试次末，自适应阈值 `theta_rms` 持续积累至 `49.4 / 3351.8 / 1357.4`、`W_rms` 升至 `43.4 / 2782.8 / 1006.1`。
4. **惊喜回访冷迁移仍弱（`revisit_first4_acc` $\approx 11.6\%\text{--}15.9\%$）**：规则 $r_1 \to r_0$ 切换瞬间前 4 拍表现低于随机水平 $25\%$，依赖于全流式在线塑料权重的逐步重写，而非零样本无学习重构记忆，且全 32-NN `192` 架构在跨度更大的 `768/K=8` + 时序记忆世界 `mirror_a` 中随即暴露了深层结构性漏洞（详见 [mac-ns-v6-grid16-mirror-a-audit.md](mac-ns-v6-grid16-mirror-a-audit.md)）。

---

## 6. 完整可复现命令与验证门禁

以下命令对应 [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)、[mac_ns_dashboard.py](../../../experiments/genomic_agent/mac_ns_dashboard.py) 与 [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)（在 `f:\agi` 下运行）：

### 6.1 GPU 预检、三粒子演化训练与 20 世界冻结盲测
```powershell
# 1) NVRTC 一致性、碰撞自检、双端置换与速度基准（CUDA GPU）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode preflight --topo box192_k32 --world mirror_s_long

# 2) 三粒子（seed = 0, 1, 2）160 代演化训练
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode train --topo box192_k32 --world mirror_s_long --train-seed 0 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/ioflow_v6_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode train --topo box192_k32 --world mirror_s_long --train-seed 1 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/ioflow_v6_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode train --topo box192_k32 --world mirror_s_long --train-seed 2 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/ioflow_v6_runs

# 3) 1200/2400 盲测、因果对照与机制消融全量评估（输出对齐冻结证据 JSON）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode eval --topo box192_k32 --world mirror_s_long --eval-reps 4 --runs-dir data/mac-ns-fluid/ioflow_v6_runs --out-json docs/evidence/mac-ns-fluid-v1/ns_mac_v6_box192_k32_results.json
```

### 6.2 统一接口 3D 仪表盘生成与纯 CPU 单元测试门禁
```powershell
# 从冻结检查点重新生成 3D 交互面板 HTML
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_dashboard --preset all --out docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html

# CPU-only 快速门禁测试（验证 JSON/HTML、解码、因果开关与双端置换）
$env:CUDA_VISIBLE_DEVICES = ""; .\.venv\Scripts\pytest.exe experiments/genomic_agent/tests/test_mac_ns_fluid.py -q
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence/mac-ns-fluid-v1/README.md
```
