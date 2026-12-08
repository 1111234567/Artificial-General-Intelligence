# 极简纯正非对称流体-神经五核心（V7 Pure-NS / 2026-12）

## 1. 实验定位、研究问题与源码/证据映射

V7（代号 `mac_v7_pure`，默认拓扑 `box768_k8_local_g16`）针对 V6 `mirror_a` 审计数（参见 [mac-ns-v6-grid16-mirror-a-audit.md](mac-ns-v6-grid16-mirror-a-audit.md)）暴露出的“$D=1$ FP32 非正规数暗自激 + 2/4 动作不平衡白嫖 + 11 类残留稳态/尺度补丁遮蔽真实计算”问题，对神经网络与 $16^3$ MAC Navier-Stokes 物理世界进行**彻底净化与降维重建**：将 29D 退耦减半为 **14D 无补丁极简核心**，并将测试世界升级为 4 动作完全均衡的 `mirror_a4`（`BalancedTemporalJoint4World`）。本实验聚焦的核心研究问题是：
1. 在彻底剥离 $\theta_i$、`h_target`、$\bar{h}_i$、`lam_u`、二阶 $c_{ir}$、`l_syn` / $\hat{k}_{ir}$ 核缩放、`headroom`/`w_scale` 饱和、`v_sat`/`j_sat`/`v_sat_pl`/`beta_flow_pl` 门控与人工可压缩近似后，仅保留“**非对称有向图 + 纯正半波流向调制 + 严格 Chorin 散度投影流场 + 一阶三因子局部可塑性 + 唯一正值胜出读出**”的五核心架构，能否在绝对零暗自激（`omit_sensory=True` 下全网严格为零）与多跳纯局部连通图（`768/K=8/16^3`）上真实演化出跨干扰延迟的联合工作记忆？
2. 本阶段状态说明：已完成 `mirror_a4` 在**持续输入（`--input-mode clamped`）`seed=0` 160 代全套盲测（RTX 4060 Ti）**与**单拍脉冲输入（`--input-mode pulse`）3 种子 × 160 代全量盲测（RTX PRO 6000，含同台 V6 `box192_k32 / box192_k8_local` 脉冲对照）**。如第 5 节实测所示：**14D 纯五核心彻底清零了虚假得分（`omitSens=0.0000`）并建立了真物理流场依赖（`clamped` 下 `frozen_fluid -11.48 pp`, `p=4e-6`），但无论 `clamped` 还是 `pulse`（`EVAL-1200 commit_acc = 0.23108`, `omit_cue1` 全无显著变化），均受困于 11.5 跳前向点乘连乘衰减与无对比项三因子律，触发种群退化回 `D=1` 与无界基因漂移。** 后续带纯泄漏膜记忆（15D）与固定点阵+多高斯核团分化（51D）扩展及分卡 `sm89/sm120` 加速引擎详见姊妹文档 [mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md)。

**源码与证据精确映射**：
- 核心实现源码：[mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py)（4,400+ 行；含 `BalancedTemporalJoint4World`、`14D/15D/51D` 编解码、Chorin $16^3$ 谱投影与 SHADE 演化）
- 分卡优化与对照实现：[mac_ns_v7_kernel_sm89.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm89.py)（RTX 4060 Ti 优化 NVRTC 引擎）、[mac_ns_v7_kernel_sm120.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm120.py)（RTX PRO 6000 调度后端）、[mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py) 与 [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)（含 `--input-mode pulse` 同台对照）
- 统一接口与交互可视化：[mac_ns_interface.py](../../../experiments/genomic_agent/mac_ns_interface.py)（`v7_pure_768` 注册适配器）、[mac_ns_dashboard.py](../../../experiments/genomic_agent/mac_ns_dashboard.py) 与 [统一 23 模型 3D 流场看板 `flow_3d_unified.html`](../../evidence/mac-ns-fluid-v1/flow_3d_unified.html)（含 `V7_0` 16³ 实时三维涡旋、IO 源汇与半波突触活动交互快照）
- 关联前代基准与设计总纲：[mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md)、[mac-ns-v6-grid16-mirror-a-audit.md](mac-ns-v6-grid16-mirror-a-audit.md)、[docs/design.md](../../design.md)、[docs/graph-parameter-terms.md](../../graph-parameter-terms.md)
- 本地实时训练与评估产物：`data/mac-ns-fluid/pure_v7_runs/ns_mac_v7_mirror_a4_results.json`（`clamped s0`）、`data/mac-ns-fluid/pulse_runs/ns_mac_v7_mirror_a4_pulse_results.json`（V7 `pulse` 3 种子）及 `ns_mac_v6_box192_{k32,k8_local}_mirror_a4_pulse_results.json`（均留在 `data/`，暂不入库 `docs/evidence/`）

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_a4`（`BalancedTemporalJoint4World`）形式化定义

为根除旧 `mirror_a` 每纪元 4 个输出电机仅使用其中 2 个而放任 2 个死电机白嫖 $50\%$ 猜测的漏洞，V7 在 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py)（第 105–370 行）实现了 4 动作完全均衡的联合线索工作记忆世界 `BalancedTemporalJoint4World`：
- **端口与试次时序**：$P = 16$（`port_dim`），$A = 4$（`action_dim`），高斯噪声 $\sigma_{\text{noise}} = 0.02$，每个世界种子独立固定物理端口置换 $\pi_P \in S_{16}$ 与动作置换 $\pi_A \in S_4$。每个试次包含 4 个无重置连续相位：
  1. `PHASE_CUE1`（1 步）：端口 $(0, 1)$ 呈 $(+c_1, -c_1)$，$c_1 \in \{-1, +1\}$ 等概率随机；
  2. `PHASE_DIST`（$d \in \{1, 2\}$ 步随机延迟）：端口 $(2, 3)$ 注入同能量随机干扰信号 $(b_d, -b_d)$，干扰结束前感官不复现 $c_1$；
  3. `PHASE_CUE2`（1 步）：端口 $(0, 1)$ 呈 $(+c_2, -c_2)$，$c_2 \in \{-1, +1\}$ 等概率随机；
  4. `PHASE_READY`（1 步）：端口 $(4, 5)$ 呈 $(+1, -1)$ 就绪提示。
- **均衡四分类规则与奇偶置换严格隔离**：真实类别由跨干扰延迟的两个线索联合决定，4 类先验严格各占 $25\%$：
  $$
  \text{cls}_t = 2 \cdot \mathbb{I}(c_{1,t} > 0) + \mathbb{I}(c_{2,t} > 0) \in \{0, 1, 2, 3\}
  $$
  规则集合将 $S_4$ 的全部 24 个四元双射置换按逆序数奇偶性严格 12/12 对分为 `DEV_PERMS_4`（偶群 $A_4$）与 `EVAL_PERMS_4`（奇陪集 $S_4 \setminus A_4$）。在给定世界池中抽取 Era 0 规则 $r_0$ 后，Era 1 规则 $r_1$ 从**同池中满足全错排（$\forall c \in \{0..3\},\, r_1(c) \neq r_0(c)$）的恰好 3 个同奇偶错排**中等概率抽取，Era 2 再回访 $r_0$（即 $r_0 \to r_1 \to r_0$）：
  - **数学防作弊性质**：在任意单个纪元内 4 个电机全部等频出现（$25\%$）；且即使完全知晓历史动作空间或盲偏某一通道，无感官状态与单步 $D=1$ 猜想在数学期望上均严格锁定为 $25\%$（甚至叠加 V7 严格唯一正值读出护栏后死电机恒判负 $r_{\text{miss}} = -1.0$，等效适应度 $-1.0$）。

### 2.2 拓扑结构、演化预算与 Windows TDR 工程护栏

- **纯局部 `box768_k8_local_g16` 图生成**：$N_{\text{mid}} = 768$，$K_{\text{syn}} = 8$（纯欧氏 8-NN，无随机长程跳边）。沿用 64 次可达重采样协议（`eff_seed = sk + attempt * 1_000_003`），严格确保无 S $\to$ M 直连（`s_to_m_shortcuts == 0`）、所有感知端口至少有 1 条出边（`s_out_min >= 1`）、跨网无任何不可达对（`unreachable_pairs == 0`）。默认随机几何体跨越跳数为 **`hops min=9, med=11.5, max=15`**（其中 `seed=0` 实测 `s_out = 1..8, hops min=10, med=12, max=14`）。
- **演化与平台调度参数**：`evo_gens = 160`、`n_pop = 96`、`n_dev = 4`、`era_len = 1200`（3 个纪元共 $3600$ 次 READY 决断及中间延迟流步；适应度 `late_dyn` 取各纪元最后 $25\%$ 决断均值），`VAL_DEV_SEEDS = 10000..10019`、`EVAL_WORLD_SEEDS = 5201..5220`。在 Windows WDDM 下为避免单次核函数调用超过 2 秒触发 TDR 驱动复位，CLI 对 `win32` 自动采用压测锁定的 **`chunk_trials = 10`** 分块执行，而 Linux 端保持整段全生命周期直通执行。

---

## 3. 完整数学公式体系（严格对照源码核验）

全部动力学严格按照 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) 中纯 FP32（`allow_tf32 = False`）PyTorch 参考步进（`mac_v7_step_torch`, `run_mac_v7_rollout_torch`, 第 2136–2480 行）与 NVRTC 内核（`mac_v7_pure_g16_chunk`, 第 1310–1870 行）给出。

### 3.1 纯高斯出生权重与无补丁网络状态

剔除一切 `headroom`、`w_scale` 饱和缩放与 `l_syn` / $\hat{k}_{ir}$ 静态高斯距离权重。所有神经元状态初值 $h_i = 0, v_i = 0, p = 0, e_{ir} = 0, \bar{r} = 0$，出生权值完全由单个高斯标准差 $\sigma_{w0}$ 决定：

$$
W_{ir}(0) = \sigma_{w0} \cdot zw_{ir}, \qquad zw_{ir} \sim \mathcal{N}(0, 1), \qquad i \in \{0,\dots,N_{\text{tis}}-1\},\; r \in \{0,\dots,7\}
$$

### 3.2 输入模式（`clamped` vs `pulse`）、半波流场边点积调制与零偏置非线性激活

为检验多跳网络在无持续外部钳位下的波前自传播能力，新增 `--input-mode {clamped,pulse}` 开关：在第 $k$ 外拍微步 $\tau \in \{0,\dots,D-1\}$ 内，外部感官输入与端口源汇满足：

$$
\mathbf{x}_k^{(\tau)} = \begin{cases} \mathbf{x}_k, & \text{mode}=\text{clamped} \;\lor\; \tau = 0 \\ \mathbf{0}, & \text{mode}=\text{pulse} \;\land\; \tau \ge 1 \end{cases}, \qquad q_S^{(\tau)} = \begin{cases} q_S(\mathbf{x}_k), & \text{mode}=\text{clamped} \;\lor\; \tau = 0 \\ \mathbf{0}, & \text{mode}=\text{pulse} \;\land\; \tau \ge 1 \end{cases}
$$

（即在 `pulse` 模式下仅第 0 个微步注入单拍脉冲，$\tau \ge 1$ 起感官壁立即静默，信号必须依赖中间节点和流体速度在 `[0,1]^3` 内接力穿过 `9..15` 跳抵达运动壁。）

同时，摒弃 $\exp(\cdot)$ 归一化注意力与自适应偏置 $\theta_i$、膜电位记忆 $\lambda_u$。在获取神经元坐标处流体速度 $\mathbf{v}_i$ 后，仅当流体真实沿突触几何方向 $\mathbf{u}_{j \to i} = \frac{\mathbf{x}_i - \mathbf{x}_j}{\|\mathbf{x}_i - \mathbf{x}_j\|_2}$ 正向流过（夹角 $\le 90^\circ$）时产生正权重门控 $g_{j \to i}$（夹角 $>90^\circ$ 严格截断为 $0$）：

$$
g_{j \to i} = \max\!\left(0,\, \mathbf{v}_i \cdot \mathbf{u}_{j \to i}\right), \qquad z_i = \sum_{r=0}^{K-1} W_{ir} \cdot g_{j_r \to i} \cdot h_{\text{nb}(i,r)}, \qquad h_i^+ = \max\!\left(0,\, \tanh(a_{\text{act}} z_i)\right)
$$

（注：由严格零偏置保证，当 $h_{\text{nb}} \equiv 0$ 或 $\mathbf{v}_i \equiv \mathbf{0}$ 时，$z_i \equiv 0 \implies h_i^+ \equiv 0$，从根本上杜绝任何黑暗自激或非正规数雪崩。）

### 3.3 单位方向中层体力（Mid-Only P2G）与 S/M 虚空源汇

动作神经元不产动量体力，且取消一切拖曳（drag）与分母饱和参数 `j_sat`。仅中间神经元 $i < N_{\text{mid}}$ 按与局部净突触动量 $\mathbf{j}_i$ 同向的单位向量（防除零偏置 $10^{-8}$）乘以体推力 $c_f h_i^+$ 散布至 4096 网格：

$$
\mathbf{j}_i = \sum_{r=0}^{K-1} \left(W_{ir} g_{j_r \to i} h_{\text{nb}(i,r)}\right)\mathbf{u}_{j_r \to i}, \qquad \mathbf{f}_i = \begin{cases} c_f h_i^+ \dfrac{\mathbf{j}_i}{\|\mathbf{j}_i\|_2 + 10^{-8}}, & h_i^+ > 0 \;\land\; c_f \neq 0 \;\land\; \|\mathbf{j}_i\|_2 > 0 \\ \mathbf{0}, & \text{otherwise} \end{cases}
$$

与此同时，位于 $x=0$ 的感知端口按观测信号正负半波产生虚空源汇，位于 $x=1$ 的动作端口以单基因 $c_{\text{io},m}$ 产生虚空源汇（并由各自互不碰撞的三线性体心权重 $w_{\text{port}}(c)$ 写入网格 $q_{\text{io}}(c)$）：

$$
q^{\text{port}}_p = \begin{cases}
c_{\text{io},s}^+ \max(x_p, 0) + c_{\text{io},s}^- \max(-x_p, 0), & 0 \le p < P \\
c_{\text{io},m}\, h^+_{\text{mot}, p-P}, & P \le p < P+A
\end{cases}, \qquad q_{\text{io}}(c) = w_{\text{port}}(c)\, q^{\text{port}}_{\text{port\_id}(c)}
$$

### 3.4 单步长 $\Delta t$ 半拉格朗日平流、隐式粘性与严格 Chorin 散度投影（$16^3$）

V7 废除松弛压力因子 $\gamma_p$、人工声速 $c_s$ 与解耦步长 $\mu_{\text{adv}}$，统一采用单一物理时间步 $\Delta t$。半拉格朗日回溯采样结合指数阻尼 $e^{-\nu \Delta t}$ 与相邻体心推力梯形积分：

$$
\mathbf{x}_{\text{back}} = \operatorname{clip}\!\left(\mathbf{x}_{\text{face}} - \Delta t\, \mathbf{v}_{\text{interp}},\, 0,\, 1\right), \qquad \mathbf{v}^{\text{adv}}_\alpha = e^{-\nu \Delta t}\, \mathcal{I}_\alpha(\mathbf{x}_{\text{back}}) + \tfrac{\Delta t}{2}\left(f_{\alpha,\text{cell}^-} + f_{\alpha,\text{cell}^+}\right)
$$

在 $16^3$ 正交 DCT-II / DST-I 谱空间按隐式粘性 $\hat{v}_\alpha^{\text{int}} = \hat{v}_\alpha^{\text{adv}} / (1 + \mu_{\text{visc}}\Delta t\, \Lambda_\alpha)$ 衰减后，执行**严格 Helmholtz-Chorin 不可压源汇投影**（零模 `phi_hat[0,0,0] = 0`，直接从流场强加 $\nabla_h \cdot \mathbf{v}^{\text{new}} = q_{\text{io}} - \bar{q}_{\text{io}}$）：

$$
\hat{\phi}_{mnp} = \begin{cases} 0, & (m,n,p)=(0,0,0) \\ \dfrac{\hat{q}_{\text{io},mnp} - \hat{d}_{mnp}}{\Lambda_{mnp}}, & (m,n,p)\neq(0,0,0) \end{cases}, \qquad \hat{v}_\alpha^{\text{new}} = \hat{v}_\alpha^{\text{int}} + \kappa_\alpha \hat{\phi}_{mnp}, \qquad \hat{p}^{\text{new}}_{mnp} = \frac{\hat{\phi}_{mnp}}{\Delta t}
$$

### 3.5 严格唯一正值胜出读出（反死电机 & 严格 $S_4$ 等变）

在每个试次的最后微步（$\tau = D - 1$）且处于 `READY` 相位时，彻底修正旧版 `best_a = 0` 默认赢平手漏洞，仅当所有动作通道突触前加权净输入 $\mathbf{z}_{\text{mot}} \in \mathbb{R}^4$ 出现**唯一正值最大值**（`best_v > 0 && tie_cnt == 1`）时才允许合法命中，零值、全负或正值平手（如双端置换边界或死电机）一律记为未命中（获 `r_miss`）：

$$
\text{hit}_t = \mathbb{I}\!\left(\text{rdy}_t = 1\right) \cdot \mathbb{I}\!\left(\max_a z_{\text{mot},a} > 0\right) \cdot \mathbb{I}\!\left(\left|\left\{a : z_{\text{mot},a} = \max_{a'} z_{\text{mot},a'}\right\}\right| = 1\right) \cdot \mathbb{I}\!\left(\operatorname*{argmax}_a z_{\text{mot},a} = y^{\text{unit}}_t\right)
$$

### 3.6 一阶局部资格迹与线性三因子权重更新

去除二阶缓冲 $c_{ir}$、基线 $\bar{h}_i$ 减法与流速塑性门控 $\beta_{\text{flow\_pl}}$，仅保留最简洁的**一阶纯局部 Hebbian 资格迹**与线性权重衰变/更新：

$$
e_{ir} \leftarrow (1 - \lambda_e) e_{ir} + \lambda_e\, h_i^+ \left(g_{j_r \to i} h_{\text{nb}(i,r)}\right)
$$

仅当试次决策完成时（$\tau = D - 1$ 且 `rdy = 1`），计算 RPE 调制 $\delta = r_{\text{eff}} - \bar{r}$ 并同步更新奖赏基线与连接权：

$$
\bar{r} \leftarrow (1 - \lambda_r)\bar{r} + \lambda_r r_{\text{eff}}, \qquad W_{ir} \leftarrow (1 - \lambda_w) W_{ir} + \eta_w \delta\, e_{ir}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 V7 Pure-NS 14D 基因逐维全表（`0..13`）

V7 基因组缩减至 **14 维**（`V7_DIM = 14`），划分为 3 个功能连锁块 `V7_BLOCKS = (slice(0,4), slice(4,10), slice(10,14))`：Block 0 控制几何网络深度与放大倍率、Block 1 控制 Chorin 流体时间与虚空驱动、Block 2 控制一阶三因子可塑性。初始化按每维定制标准差采样 $\mathbf{g}(0) = \mathbf{c}_{\text{V7}} + \boldsymbol{\sigma}_{\text{init}} \odot \boldsymbol{\epsilon}$。

| 维 | 块 | 基因标识符 | 物理/算法语义 | 渗流校准初始中心 $c_{\text{V7}}$（物理值） | 初始采样标准差 $\sigma_{\text{init}}$ | 源码精确解码公式（`decode_v7_genome`） |
|---:|:---:|---|---|---:|---:|---|
| 0 | B0 | `d_ticks` | 每试次物理演化微步数 $D$ | $\ln(20.0) \approx 2.995732$ ($20$) | $0.45$ | $D = \operatorname{int32}(\operatorname{clamp}(\operatorname{round}(e^{g_0}),\, 1,\, 10^6))$ |
| 1 | B0 | `sigma_w0` | 出生纯高斯权重标准差 $\sigma_{w0}$ | $\ln(4.50) \approx 1.504077$ ($4.50$) | $0.45$ | $\sigma_{w0} = e^{g_1}$ |
| 2 | B0 | `a_act` | 零偏置 $\tanh$ 激活斜率增益 $a_{\text{act}}$ | $\ln(3.50) \approx 1.252763$ ($3.50$) | $0.45$ | $a_{\text{act}} = e^{g_2}$ |
| 3 | B0 | `c_f` | 中层神经元单位方向体推力 | $8.00$ ($+8.00$) | $4.00$ | $c_f = g_3$（无界恒等） |
| 4 | B1 | `dt` | 单一全局流体物理步长 $\Delta t$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $0.45$ | $\Delta t = e^{g_4}$ |
| 5 | B1 | `mu_visc` | Chorin 隐式谱粘性系数 $\mu_{\text{visc}}$ | $\ln(0.005) \approx -5.298317$ ($0.005$) | $0.45$ | $\mu_{\text{visc}} = e^{g_5}$ |
| 6 | B1 | `nu` | 流体全局线性阻尼率 $\nu$ | $\ln(1.50) \approx 0.405465$ ($1.50$) | $0.45$ | $\nu = e^{g_6}$ |
| 7 | B1 | `c_io_s_pos` | 感知正信号虚空源汇强度 | $25.00$ ($+25.00$) | $12.00$ | $c_{\text{io},s}^+ = g_7$（无界恒等） |
| 8 | B1 | `c_io_s_neg` | 感知负信号虚空源汇强度 | $-12.00$ ($-12.00$) | $8.00$ | $c_{\text{io},s}^- = g_8$（无界恒等） |
| 9 | B1 | `c_io_m` | 动作正半波虚空源汇强度 | $-6.00$ ($-6.00$) | $4.00$ | $c_{\text{io},m} = g_9$（无界恒等） |
| 10 | B2 | `eta_w` | 一阶三因子 Hebbian 学习率 $\eta_w$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $0.45$ | $\eta_w = e^{g_{10}}$ |
| 11 | B2 | `lam_e` | 一阶资格迹指数更新率 $\lambda_e$ | $\operatorname{logit}(0.20) \approx -1.386294$ ($0.20$) | $0.45$ | $\lambda_e = \sigma(g_{11})$ |
| 12 | B2 | `lam_r` | 奖赏基线 $\bar{r}$ EMA 更新率 $\lambda_r$ | $\operatorname{logit}(0.06) \approx -2.751535$ ($0.06$) | $0.45$ | $\lambda_r = \sigma(g_{12})$ |
| 13 | B2 | `lam_w` | 权重微弱遗忘衰减率 $\lambda_w$ | $\operatorname{logit}(0.005) \approx -5.293305$ ($0.005$) | $0.45$ | $\lambda_w = \sigma(g_{13})$ |

### 4.2 V7 相对 V6 剥离清单与固定不可遗传结构常数

- **完全剥除的 15 维冗余/补丁基因（29D $\to$ 14D）**：永久移除 `lam_u`、`h_target`、`eta_th_trial`、`lam_th_trial`、`l_syn`、`headroom`、`lam_c_trial`、`lam_hbar_trial`、`gamma_p`、`c_s`、`mu_adv`、`c_f_neg`、`j_sat`、`c_alpha`、`v_sat`、`v_sat_pl`、`beta_flow_pl`、`c_io_m_neg` 等补丁与冗余维度，并将 `lr_abs`/`eta_w` 与试次微步缩放彻底解耦直连。
- **不可遗传固定结构与硬件常数**：
  - 拓扑与图结构：`TOPO_NAME = "box768_k8_local_g16"`、$N_{\text{mid}} = 768$、$K_{\text{syn}} = 8$、$P_{\max} = 16$、$A_{\max} = 4$、$N_{\text{tis}} = 772$、$N_{\text{src}} = 788$、64 次可达重采样约束；
  - 网格与内核资源：`MAC_N = 16`、`MAC_CELLS = 4096`、`BLOCK_THREADS = 512`（16 warps）、动态共享内存 `81,920 B`（或冻结臂 `65,536 B`）+ 静态共享内存 $\sim 3.8\text{ KB}$（总共享内存 $\le 85,744\text{ B}$）、`blks/SM = 1`；演化设置 `n_pop = 96, n_dev = 4, era_len = 1200, evo_gens = 160, max_d_ticks = 96`。

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 Stage 1 已完成全项前置门禁与硬件/物理验证结果

项目在正式启动 160 代长跑前，由 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) 的 `preflight_verify_v7` 与渗流校准程序实测并记录了全部 Stage 1 门禁指标（以下均按真实记录逐项核对列出）：

1. **6 组 NVRTC 编译变体零溢出核验**：覆盖 `(PLASTIC ∈ {0,1}, COLLECT_DIAG ∈ {0,1}, FROZEN_FLUID ∈ {0,1})` 共 6 组有效编译配置，实测全部满足 **`local_spill_bytes = 0 B`**、`shm <= 85,744 B`、`block_threads = 512`、`active_blks_per_sm = 1`。
2. **Chorin 散度投影精度与刚性壁边界核验**：在 $16^3$ 谱求解器上实测内部散度与目标零均值源汇残差 **`max|div(v) - (q - qbar)| = 1.20e-5`**（相对误差 `rel = 3.19e-6 < 1e-5` 门限），且刚性封闭壁面法向速度 **`wall0 = 0.0`** 精确成立。
3. **3 工况 NVRTC CUDA vs PyTorch FP32 参考一致性校验**：
   - `normal`（正常演化，$k=40$ 步）：神经元活动最大绝对差 **`h = 2.43e-5`**、`hit = 0`（无决策分歧）；
   - `strong`（强源汇高推力工况，$k=1$ 步）：最大绝对差 **`h = 1.03e-5`**；
   - `frozen`（冻结流场臂，$k=40$ 步）：最大绝对差 **`h = 4.29e-6`**。
4. **双端置换严格等变性校验（`dual_perm`）**：同时对感知端口与动作通道施加任意置换，V7 核输出决策分歧 **`hit = 0`**、权重最大差 **`w = 0.0`**、流速最大差 **`vel = 0.0`**、流体网格最大差 **`grid = 0.0`**；而在对称打破边界（zero-motor / 唯一正胜出触发）峰值测试中，内部门控电机峰值可达 **`zm_peak = 0.629`**。
5. **绝对零暗自激（`omit_sensory=True`）与零强迫空转核验**：
   - 彻底切断感官输入 `omit_sensory=True` 后：实测全部神经元活动 **`max|h| = 0.0`**、全部流体速度 **`max|v| = 0.0`**、全部资格迹 **`max|e| = 0.0`**、有效正胜出命中数 **`hits = 0`**；即使伴随遗忘衰变 $\lambda_w$，Hebbian 残差仅 **`hebb_res = 2.86e-6`**（权重呈纯指数缩减 `w_scale = [0.9559, 0.9607]`），彻底根除 V6 `2.939e-41` FP32 非正规数自激；
   - 在完全零强迫空转校验 `zero_all_forcing_null` 下：实测 **`v = 0.0, h = 0.0`**。
6. **渗流初值校准与 Windows TDR 压测选定**：
   - 依据初始种群跨 `9..15` 跳纯局部图的信号渗流到达率校准出最优 V7 初始中心（`d_ticks=20, sigma_w0=4.5, a_act=3.5, c_f=8.0, dt=0.05, mu=0.005, nu=1.5, c_io_s+=25, c_io_s-=-12, c_io_m=-6`）；
   - 经 Windows RTX 4060 Ti TDR 压测锁定 `chunk_trials = 10`：在最坏负载 `D = 96` 时单次内核执行仅 **`worst_D96 = 0.824s < 1.0s`**（远离 2s 驱动重置阈值）；初始代 `gen 0` 全种群 96 个个体中 **`95/96 (99.0%)` 保持活跃有效前传**，初始适应度统计为 **`center = -0.6970, med = -0.7060, max = -0.4404`**。

### 5.2 `seed=0` 160 代演化与 `EVAL 5201..5220` 完整盲测结果（已实测）

#### 训练收敛轨迹与 `VAL_DEV` 选冠解码（`seed=0`）
- **演化总耗时与轨迹**：RTX 4060 Ti（Windows, `chunk_trials = 10`）完成 `160` 代进化共耗时 **`2,727.2 s`（均值 `16.67 s/gen`）**。`init_best_dyn_dev = -0.49451`，`dyn_dev_trace` 全程在 `[-0.5343, -0.3713]` 区间震荡（收尾第 160 代种群个体一度出现 `pmax = 6.00e9` / `D=1` / `eta_w=0.0` 发散飘移，最终 `VAL_DEV_SEEDS` 从 15 个 HOF 候选中选中 `final_val_dev_score = -0.52838`、`D=55` 的平衡个体作为冠军）。
- **入选冠军解码参数（`ns_mac_v7_mirror_a4_results.json`）**：`d_ticks = 55`, `sigma_w0 = 5.99505`, `a_act = 314.938538`, `c_f = 16.639725`, `dt = 0.564947`, `mu_visc = 0.002209`, `nu = 1.98322`, `c_io_s_pos = 41.643841`, `c_io_s_neg = -37.897629`, `c_io_m = -24.485312`, `eta_w = 0.019062`, `lam_e = 0.456799`, `lam_r = 0.012186`, `lam_w = 0.000736`。

#### 留出盲测、`live_flow` 诊断与全部因果/机理消融（`EVAL_WORLD_SEEDS = 5201..5220`, `n=20`）

| 评测口径 / 对照臂 | `late3_mean_acc_300` (mean ± sd) | `commit_acc` | `overall_return` | `dead_motor` | 相对 `Eval-1200` 差值 & $p_{\text{exact}}$ / 结论 |
|---|---:|---:|---:|---:|---|
| **`EVAL-1200`（完整模型, `reps=4`）** | `0.24075 ± 0.01827` | `0.23594` | `-0.11735` | `3.49%` | `era0/1/2 = 0.2480/0.2471/0.2485`, `rev4/8 = 0.2344/0.2281` |
| **`EVAL-2400`（倍长寿命, `reps=4`）** | `0.24621 ± 0.01434` | `0.24306` | `-0.11425` | `3.36%` | `era0/1/2 = 0.2293/0.2569/0.2524`, `rev4/8 = 0.2719/0.2875` |
| `omit_sensory`（零感官对照, `reps=2`） | **`0.00000 ± 0.00000`** | `0.00000` | `-0.22221` | **`100.0%`** | 彻底消除暗自激与死电机白嫖（对比 V6 `0.465–0.525`） |
| `no_plasticity`（关闭可塑性, `reps=2`） | `0.20960 ± 0.05018` | `0.21346` | `-0.12735` | `11.81%` | 较完整组低 `-3.12 pp`，仍仅随机附近 |
| `shuffled_reward`（奖赏置乱, `reps=2`） | `0.20915 ± 0.06274` | — | `-0.12917` | `12.56%` | 与 `no_plasticity` 持平 |
| `zero_all_forcing_1200`（零外驱, `reps=4`） | **`0.00000`** | — | — | — | **`-0.24075` ($d_z=-13.18, p=2\times 10^{-6}$)**（100% 流场传信号） |
| `zero_io_only_1200`（去 S/M 源汇, `reps=4`） | **`0.00000`** | — | — | — | **`-0.24075` ($d_z=-13.18, p=2\times 10^{-6}$)** |
| `frozen_fluid_1200`（冻结流场, `reps=4`） | **`0.12598`** | — | — | — | **`-0.11477` ($d_z=-1.84, p=4\times 10^{-6}$)**（真依赖动态流体） |
| `zero_mid_force_only_1200`（去中层体力, `reps=4`） | `0.18949` | — | — | — | **`-0.05126` ($d_z=-1.37, p=4\times 10^{-6}$)**（中层体推力具真实正贡献） |
| `omit_cue1_1200`（切除线索 1, `reps=4`） | `0.23290` | — | — | — | **`-0.00785` ($d_z=-0.47, p=0.0519$)**（**未学出 `cue1` 跨期工作记忆**） |

- **冠军流场实测诊断（`live_flow_diag`）**：`v(front/mid/mot) = (1.07425 / 1.00545 / 0.72841)`，动能各向高度均衡（`ex/ey/ez = 0.3330 / 0.3457 / 0.3214`），`curl_rms = 12.71117`、`sp_dir_div = 0.9900`、`div_rms = 0.508443`、`40` 拍静默排水末 `drain_max_h = 1.0, drain_max_v = 3.992`。

### 5.3 诚实科学诊断：为何纯五核心打通了物理因果，却未破 `25%` 异或工作记忆？

1. **虚假捷径与暗自激已 100% 根除**：`omit_sensory = 0.0000` 与 `frozen_fluid -11.48 pp / zero_mid -5.13 pp`（均 $p \le 4\times 10^{-6}$）证明 V7 的信号确系通过 3D 动态流体输运并受中层体力正贡献驱动，不再像 V6 `D=1` 靠非正规数自激或 V2 靠开环静态压差躺赢。
2. **一阶非负 Hebb 迹 + 标量全局 RPE 的结构性信用分配瓶颈**：由于激活 $h_i^+ \ge 0$ 且半波流向门控 $g_{j\to i} \ge 0$，一阶资格迹 $e_{ir} \ge 0$ 始终非负；在需要跨 `PHASE_DIST`（$d\in\{1,2\}$）将极性互补的 $c_1, c_2 \in \{-1,+1\}$ 异或路由至 4 个输出电机的任务中（`9..15` 跳纯局部图），缺少带符号对比后项或动作空间差分信用分配，导致 `omit_cue1` 仅差 `-0.78 pp`（$p=0.052$），全网退化为微弱依赖 `cue2` 或近随机态（`24.1%–24.6%`）。
3. **无界增益失控将 $\tanh$ 推向硬阶跃并把流体推向高 CFL 湍流**：冠军被选到 `a_act = 314.94`（将非线性压缩为硬 `0/1` 开关，丧失模拟工作记忆连续保真度）且 `dt = 0.565` 叠加 `v ~ 1.07` 引发剧烈翻滚（`curl = 12.71`）冲刷短期状态；同时 SHADE 种群末期出现 `pmax = 6.00e9` 无界漂移。

### 5.4 单拍脉冲（`pulse`）3 种子全量盲测与 V6 脉冲对照（2026-12-08）

为排除持续信号重复钳位驱动微步对 $11.5$ 跳接力的掩盖，在 `mirror_a4` 上强制开启单拍脉冲输入 `--input-mode pulse`（仅 $\tau=0$ 注入刺激），同时完成 **V7-base 14D 3 种子 × 160 代**（RTX PRO 6000，`eval_wall = 60.4 s`）与同台 **V6 `box192_k32` / `box192_k8_local` 各 3 种子 × 160 代**（RTX 4060 Ti，`eval_wall = 61.89 s / 91.5 s`）盲测。

| 实验臂（拓扑 / 维度 / GPU） | 种子选定 $D$ | `EVAL-1200 commit_acc` (`late3_300`) | `EVAL-2400 commit_acc` (`late3_300`) | `dead_motor` (`1200`) | 因果对照 & 机制消融实测边界 |
|---|---|---:|---:|---|---|
| **V7-base (`768/K=8/16³`, `14D`, PRO 6000)** | `[30, 1, 1]` | **`0.23108 ± 0.00867`** (`0.23233 ± 0.01030`)<br>`[0.23749, 0.23453, 0.22122]` | `0.23640 ± 0.00755` (`0.23683 ± 0.00954`)<br>`[0.24129, 0.24021, 0.22771]` | `3.96% / 6.24% / 11.38%` | `omit_sensory = 0.0000`（`dead=100%`）；`zero_all / zero_io = 0.0000` ($p=2\times 10^{-6}$）；`zero_mid`: `s0/s1 = 0.0000` ($p=2\times 10^{-6}$)、`s2 = 0.19526` (`-2.56 pp`, $p=0.00938$)；`frozen_fluid`: `-10.73 / -9.72 / -10.66 pp`（因 `dead_motor` 升至 `47.1% / 44.1% / 54.1%`）；`omit_cue1`: `+0.15 / +0.76 / +1.09 pp`（$p=0.80/0.28/0.25$） |
| **V6 `box192_k32` (`29D`, 4060 Ti)** | `[66, 1, 4]` | `0.25222 ± 0.00395` (`0.25536 ± 0.01194`)<br>`[0.25383, 0.24772, 0.25510]` | `0.25256 ± 0.00603` (`0.25548 ± 0.00941`) | `0.00% / 0.00% / 0.03%` | 全部 5 项机制消融（`zero_all/io/mid`、`frozen_fluid`、`omit_cue1`）相对完整版均无统计差异（$p = 0.0865\text{--}1.000$）；`rev4 = 0.2500` |
| **V6 `box192_k8_local` (`29D`, 4060 Ti)** | `[58, 3, 59]` | `0.24843 ± 0.00210` (`0.24875 ± 0.00111`)<br>`[0.25002, 0.24922, 0.24605]` | `0.24915 ± 0.00460` (`0.24610 ± 0.00405`) | `0.00% / 8.34% / 0.00%` | 全部 5 项机制消融均无统计差异（$p = 0.210\text{--}0.993$）；稳态 `theta` 允许 `0%` 死电机但未学会工作记忆 |

**`pulse` 3 种子收口剖析（揭示为何必须转向膜记忆与多核团架构）**：
1. **准确率精确锁死在 `0.25 * (1 - dead_motor)` 随机天花板**：`s0/s1/s2` 的活跃非死动作命中率均约 $25\%$（甚至 `frozen_fluid` 跌分也完全源于死电机率升至 `44.1%–54.1%`），`omit_cue1` 差值不显著说明跨期工作记忆尚未形成。
2. **无膜记忆下 $D \to 1$ 种群坍缩与无界参数飘移**：第 160 代种群内部 `D==1` 占比分别高达 **`100.0% (s0) / 100.0% (s1) / 97.9% (s2)`**、`eta_w == 0` 占比 **`86.5% / 100.0% / 96.9%`**、`lam_w == 0` 占比 **`100.0% / 96.9% / 100.0%`**，原始基因无界漂移至 **`pop_abs_max = 4.95e7 / 5.88e9 / 1.73e9`**（其中 `s1/s2` 冠军解码为 `D=1, dt ~ 10^8..10^15, mu_visc=nu=0`，仅 `s0` 靠独立 `VAL_DEV` 从第 7 个候选捞回 `D=30` 的有限流场个体）。因为在单拍脉冲下、不含膜电位延续时，连续经过 $11.5$ 跳强乘微小 $\max(0, \mathbf{v}_i\cdot\mathbf{u}_{j\to i})$ 导致神经脉冲迅速衰减归零，大微步 $D$ 无正向梯度可得反而徒增试次代价，直接驱动下一代升级为**带纯泄漏膜记忆 + 实时解耦资格迹（15D `V7-Leaky`）与固定点阵多核团完整分化（51D `V7-Leaky-MultiNuclei`）**（详见 [mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md)）。

---

## 6. 完整可复现命令与验证门禁

以下命令严格对应 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) 的 CLI 参数（工作目录 `f:\agi`）：

### 6.1 Stage 1 预检与一致性/零暗自激/TDR 验证
```powershell
# 运行全套 Stage 1 门禁：6 核零溢出、Chorin 散度误差、3 工况 NVRTC/PyTorch 对齐、dual_perm、omit_sensory=0 与 gen 基准
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode preflight --world mirror_a4
```

### 6.2 Stage A：160 代正式演化训练与 20 世界盲测评估（`clamped` 与 `pulse`）
```powershell
# 1) 持续输入 (clamped)：RTX 4060 Ti 默认自动分块（也可显式指定 --gpu-profile sm89）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode train --world mirror_a4 --input-mode clamped --train-seed 0 --evo-gens 160 --n-pop 96 --era-len 1200 --chunk-trials 10 --log-every 5 --runs-dir data/mac-ns-fluid/pure_v7_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode eval --world mirror_a4 --input-mode clamped --eval-seeds 0 --eval-reps 4 --chunk-trials 10 --runs-dir data/mac-ns-fluid/pure_v7_runs --out-json data/mac-ns-fluid/pure_v7_runs/ns_mac_v7_mirror_a4_results.json

# 2) 单拍脉冲 (pulse)：V7 14D 训练与 3 种子盲测，以及同台 V6 pulse 对照
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode train --world mirror_a4 --input-mode pulse --mem-mode none --train-seed 0 --evo-gens 160 --n-pop 96 --era-len 1200 --runs-dir data/mac-ns-fluid/pulse_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode eval --world mirror_a4 --input-mode pulse --mem-mode none --eval-seeds 0,1,2 --eval-reps 4 --runs-dir data/mac-ns-fluid/pulse_runs --out-json data/mac-ns-fluid/pulse_runs/ns_mac_v7_mirror_a4_pulse_results.json
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v6_ioflow.py --mode eval --topo box192_k32 --world mirror_a4 --input-mode pulse --eval-seeds 0,1,2 --runs-dir data/mac-ns-fluid/pulse_runs
```

### 6.3 统一 3D 流场看板重绘与纯 CPU 文档/单测校验
```powershell
# 重新抽取全系列 23 模型（含 V7_0 16³）并生成统一 3D HTML 看板
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_dashboard --preset all --device cuda:0 --out docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html

# 检查所有相对路径、文档完整性与 MAC-NS 离线单元测试
.\.venv\Scripts\python.exe -B scripts/check_docs.py
$env:CUDA_VISIBLE_DEVICES = ""; .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
```
