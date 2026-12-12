# V8 局部信用分配三臂对照（51D 多核团基底 + 无前向流阻 + 奖励回波 / 双相微推 / 2026-12-09 收官）

## 1. 实验定位、研究问题与源码映射

`V8`（代号 `mac_ns_v8_credit`，下设三支递增对照臂：**Arm A `54D`**、**Arm B `56D`**、**Arm C `56D`**）建立在 `51D` 固定点阵与高斯核团组织基底（`6×6×6 = 216` 背景点阵 + `G = 3` 封闭盒高斯核团 + 7 项逐神经元特性 RBF 插值，参见 [mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md)）之上，专门攻克 `V7` 系列（14D `pulse` / 15D `V7-Leaky` / 51D `Gen 100` 断点）实测锁定的**四把连环死锁**：

1. **前向硬点乘连乘衰减**：`V7` 每跳硬乘 $\max(0, \mathbf{v}_i\cdot\mathbf{u}_{j\to i})$ 导致单拍脉冲穿过 `11.5` 跳即衰减归零，逼迫进化用 `dt -> 0` 无旋边界势流与 `D -> 1` 作弊保分；
2. **局部可塑性缺探索对比与 Dead-ReLU 脑死亡**：全网半波激活 $h_i^+ \ge 0$ 与全局标量 $\delta$ 直接相乘，导致选错时连带惩罚未选中动作与抑制性突触失明（一旦被压负便永久 $e_{ir}=0$）；
3. **跨层 `O(h⁴)` 尺度失衡与资格迹耦合**：缺乏跨层步长自校准且线性更新易爆；
4. **SHADE 无界原始基因漂移**：在 `25%` 盲猜高原上无阻尼漂飞至 `10⁶–10¹⁰`，将 `exp / sigmoid / nuc_mu` 等核心基因全数拍死在极值墙角。

围绕**“取消前向流场点乘，把 `16^3` 不可压 Navier-Stokes 物理流场专职用于空间与物理信用分配”**这一核心构想，本实验保持严格零反向传播、零 `S -> M` 直连、零特权独立读出头 `W_MI`、零感官预测头与 `dual_perm = 0.0` 双端等变，设计三支单因子递增研究臂：

- **Arm A（`54D`，背景体积传输空间门控基线）**：彻底移除前向流场点乘、改用零偏置双极 $\tanh$ + 等变 Gumbel-Max Softmax 动作对比 $(a_m - \pi_m)$ + 外步解耦 `Miconi/EH` 高通去均值迹 + 逐节点 RMS 归一化 + `Oja` 自稳更新；现有前向神经体力维持的 3D 流场仅用光滑有界方向投影调控局部权重改写（探索“先修好前向+局部规则、流场只做背景门控”能走多远）。
- **Arm B（`56D`，零净通量运动壁 `16^3` 奖励回波信用分配）**：在 Arm A 上进一步为 `READY` 拍加入严格零净通量（$\sum_{m=0}^3 d_m \equiv 0$）的运动壁奖励回波源汇 $q_m^{\text{fb}} = c_{\text{fb}}\,\delta\,(a_m - \pi_m)$，经单切片精确 Closed-Box Chorin 泊松投影生成 3D 信用回波速度场 $\mathbf{v}^{\text{fb}}(\mathbf{x})$，直接按空间方向调制中层突触改写（流场真正承担 3D 定向信用分配与河道雕刻）。
- **Arm C（`56D`，Equilibrium Propagation / Coupled Learning 双相微推对比）**：复用 Arm B 同款 3D 泊松信用回波 $\mathbf{v}^{\text{fb}}$，在拿到奖励后先执行 `K_nudge = 3` 微步物理微推弛豫（Nudged Phase），直接以每颗中层神经元的物理态差 $L_i^{\text{nudge}} = h_i^{\text{nudge}} - h_i^{\text{free}}$ 乘以外步解耦突触前归一化迹 $\hat{e}_{ir}$ 完成纯局部对比更新，并将弛豫后状态严格恢复至自由态 $h^{\text{free}}$ 继续无重置连续流。

**源码与档案精确映射**：
- V8 核心演化引擎、三臂参考步进与因果/机制评测：[mac_ns_v8_credit.py](../../../experiments/genomic_agent/mac_ns_v8_credit.py)
- V8 硬件优化 NVRTC 内核与分卡自适应调度：[mac_ns_v8_kernel.py](../../../experiments/genomic_agent/mac_ns_v8_kernel.py)、[mac_ns_v8_kernel_4060ti.py](../../../experiments/genomic_agent/mac_ns_v8_kernel_4060ti.py)（34-SM Windows WDDM 波次/防 TDR）、[mac_ns_v8_kernel_l4.py](../../../experiments/genomic_agent/mac_ns_v8_kernel_l4.py)（58-SM Linux L4 单发整程）
- 分卡独立训练/预检/打包入口：RTX 4060 Ti 本地入口 [mac_ns_v8_4060ti.py](../../../experiments/genomic_agent/mac_ns_v8_4060ti.py)、Colab L4 打包与心跳运行入口 [mac_ns_v8_l4.py](../../../experiments/genomic_agent/mac_ns_v8_l4.py)
- 复用的 51D 几何/流构建与 GPU 建表基座：[mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py)、[mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)、[organism.py](../../../experiments/genomic_agent/organism.py)（等变 Gumbel 流）
- 纯 CPU 离线回归单测：[test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)
- 本地实时训练与盲测产物：`data/mac-ns-fluid/v8_runs/ns_mac_v8_arm_{a,b,c}_mirror_a4_pulse_results.json` 与 `v8_arm_{a,b,c}_mirror_a4_pulse_s{0..4}.pt`（留存 `data/`）
- 关联前置文档：[mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md)、[mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md)、[docs/design.md](../../design.md)、[docs/reference.md](../../reference.md)

---

## 2. 任务世界、消融矩阵与硬件配置

### 2.1 `mirror_a4`（`pulse` 默认 / `clamped` 可选）统一基准
- 沿用严格 4 动作均衡、$A_4$（开发集）与 $S_4\setminus A_4$（评估集）奇偶全错排隔离的 `BalancedTemporalJoint4World`（`P = 16, A = 4, era_len = 1200`, 3 纪元 $r_0 \to r_1 \to r_0$, 随机延迟 $d \in \{1, 2\}$, 底噪 $\sigma_{\text{noise}} = 0.02$）。
- 默认强制 **`--input-mode pulse`**（仅 $\tau = 0$ 注入一次感官输入与端口源汇，后续 $\tau \ge 1$ 感官壁严格静默），动态重采开发集 `dynamic_dev_seeds`、`VAL_DEV_SEEDS = 10000..10019` 选冠、冻结 20 世界盲测 `EVAL_WORLD_SEEDS = 5201..5220`（双时间尺度 `eval_1200` & 零样本外推 `eval_2400`）。

### 2.2 全套因果控制与机制消融开关
对每支手臂的每个种子，盲测除全配指标外强制运行以下控制干预：
1. **三项基本因果控制（`reps = 2`）**：`no_plasticity`（停用权重更新）、`shuffled_reward`（独立随机置乱奖励序列）、`omit_sensory`（切断全部感官输入验证严格 `0.0000` 零暗自激）；
2. **代谢税平移不变性（`tax_neg005`, `reps = 2`）**：每拍额外扣除 `-0.05` 常数税，通过把初始奖赏基线设于 $\bar{r}(0) = r_{\text{off}}$ 验证轨迹完全平移不变；
3. **流场与信用专属机理消融（`reps = 4`）**：`zero_io_only`（关掉前向 I/O 源汇）、`zero_mid_force_only`（关掉中层体力）、`frozen_fluid`（冻结流场）、`omit_cue1`（抹除第一线索验证跨干扰工作记忆）、`zero_fb_flow`（Arm B/C 专属：关闭奖励回波泊松速度 $\mathbf{v}^{\text{fb}} \equiv \mathbf{0}$）、`zero_nudge`（Arm C 专属：关闭微推耦合 $\kappa_{\text{nudge}} \to 0,\ \beta_{\text{nudge}} = 0$）。

### 2.3 分架构 GPU、LPT 波次打包与 Windows TDR 安全分块
- **`4060ti`（本机 RTX 4060 Ti，`34` SMs / 8 GB / Windows WDDM）**：优先线程块 `bt ∈ (384, 512, 256)`；评估端放弃碎 `D` 桶，按 `d_ticks` 降序 **LPT 波次打包** 至 `34`-SM 整数倍（`D <= 32` 取 `136 = 4×34` 块、`D > 32` 取 `68 = 2×34` 块），每次 Kernel Launch 自动按 `budget // (waves * D_max)` 计算最大安全分块（Arm A/B 预算 `3600`、Arm C 预算 `2800`，单次 Launch 稳压 `0.08–0.45 s`，远低于 2 s WDDM TDR 同时大幅削减 Launch 与全局网格重载次数）。
- **`l4`（Colab Linux NVIDIA L4，`58` SMs / 24 GB）**：优先线程块 `bt ∈ (384, 512, 256)`；Linux 下直接全周期单次发射 `chunk = 3600` 与 `max_eval_b = 768`（单发容纳全部 `192 × 4` 个体且按 LPT 降序铺满 `58` SMs），并配 15 秒心跳打印、逐种子增量成果包 `/content/v8_l4_results.tar.gz` 与进度文件 `/content/v8_l4_status.json`（Windows 下若误选 `l4` 会自动回退到 `4060ti` 安全分块）；在非 Win 环境可通过 [mac_ns_v8_l4.py](../../../experiments/genomic_agent/mac_ns_v8_l4.py) `--mode pack` 预打包 `.tar.gz`。
- **`sm120`（RTX PRO 6000 Blackwell）**：优先线程块 `bt ∈ (384, 256, 512)`，Linux 下全周期 `chunk = 3600`、`max_eval_b = 768`。

---

## 3. 完整数学公式体系（Arms A / B / C 严格逐行对照）

全部三臂共享同一 51D 拓扑（`6×6×6` 立方点阵 $216$ 节点 + $G=3$ 镜像反射高斯核团 $552$ 前景节点，总中层 $N_{\text{mid}} = 768$、动作壁 $A = 4$、总激活节点 $N_{\text{tis}} = 772$、纯局部欧氏 `K=8` 入边、零 `S->M` 直连）与 `7` 项逐神经元原空间 RBF 凸插值（$(\sigma_{w0,i}, a_{\text{act},i}, c_{f,i}, \lambda_{u,i}, \eta_{w,i}, \lambda_{e,\text{tick},i}, \lambda_{w,i})$，公式完全同 V7 MultiNuclei）。

### 3.1 零前向流阻双极泄漏动力学与前向 $16^3$ NS 驱动（Arms A / B / C 共有）

彻底废除前向流场点乘门控 $g_{j\to i}$ 与半波截断，改为纯局部加权和、一阶泄漏膜电位与零偏置双极 $\tanh$（零输入时 $\tanh(0) \equiv 0$，兼顾零暗自激与负激活表达）：

$$
z_i = \sum_{r=0}^{7} W_{ir}\, h_{\text{nb}(i,r)}, \qquad u_i^+ = (1 - \lambda_{u,i})\, u_i + z_i, \qquad h_i^+ = \tanh\!\big(a_{\text{act},i}\, u_i^+\big)
$$

前向 $16^3$ Chorin 不可压 Navier-Stokes 物理方程保持不变（边界源汇 $q_S, q_M$ 与中层 P2G 单位方向体力 $\mathbf{f}_i$ 仍持续演化盒内流场）：

$$
\mathbf{j}_i = \sum_{r=0}^{7}\left(W_{ir}\, h_{\text{nb}(i,r)}\right)\mathbf{u}_{j_r\to i}, \qquad \mathbf{f}_i = c_{f,i}\, h_i^+\, \frac{\mathbf{j}_i}{\|\mathbf{j}_i\|_2 + 10^{-8}} \quad \big(|h_i^+| > 0 \land c_{f,i}\neq 0 \land \|\mathbf{j}_i\|_2 > 0,\;\; i < N_{\text{mid}}\big)
$$

### 3.2 严格 $S_4$ 等变 Gumbel-Max 动作采样与零通量对比项（Arms A / B / C 共有）

到达决断拍 `READY` 末微步（$\tau = D - 1$ 且 `rdy = 1`）时，读取动作层膜电位 $l_m = u^+_{N_{\text{mid}}+m}$。首先执行**绝对脑死亡/零暗保护**：若 $\max_m |l_m| = 0$，直接判哑火未命中（$d_m \equiv 0$，`dead_cnt += 1`）；否则引入 5 比较器严格排列不变加法网络 `sorted_sum4` 与温度 $T = \exp(g_{51})$ 计算软策略与预先采样的等变 Gumbel 噪声采样：

$$
s_m = \frac{l_m}{\max(T, 10^{-4})}, \qquad s_{\max} = \max_{m'} s_{m'}, \qquad Z_4 = \operatorname{sorted\_sum}_4\!\left(e^{s_m - s_{\max}}\right), \qquad \pi_m = \frac{e^{s_m - s_{\max}}}{Z_4}
$$

$$
q_m = (s_m - s_{\max} - \ln Z_4) + G_{k, m}, \qquad a^* = \operatorname{argmax}_m q_m \quad (\text{仅唯一最大 } \text{tie\_cnt}=1\text{ 允许命中})
$$

由此产生严格零和 REINFORCE 动作责任对比项与平移不变奖赏基线（初始 $\bar{r}(0) = r_{\text{off}}$）：

$$
d_m = \mathbb{I}(m = a^*) - \pi_m \in (-1, +1), \qquad \sum_{m=0}^{3} d_m \equiv 0, \qquad \delta = r_{\text{eff}} - \bar{r}, \qquad \bar{r} \leftarrow (1 - \lambda_r)\bar{r} + \lambda_r r_{\text{eff}}
$$

### 3.3 外步解耦资格迹、逐节点 RMS 归一化与 Oja 自稳更新（Arms A / B / C 共有）

为将记忆半衰期彻底与内部微步深 $D$ 解耦，每个外步 $k$ 仅在 $\tau = 0$ 执行一次指数遗忘；外步内按 $1/D$ 累积局部突触迹：

$$
e_{ir} \leftarrow \big(1 - \lambda_{e,\text{tick},i}\big)\, e_{ir} \qquad (\tau = 0 \text{ 时每外步执行一次})
$$

$$
\text{微步累积 } (\tau \in \{0..D-1\}):\quad e_{ir} \leftarrow e_{ir} + \frac{1}{D}\cdot \begin{cases}
h_{\text{nb}(i,r)}, & i \ge N_{\text{mid}}\text{ (全体运动端) 或 } i < N_{\text{mid}}\text{ (Arm C)} \\
\psi_i^{(\tau)}\, h_{\text{nb}(i,r)}, & i < N_{\text{mid}}\text{ (Arm A / B)}
\end{cases}
$$

其中 Arm A/B 中层采用 `Miconi/EH` 无偏高通对比因子（$\bar{u}_i$ 仅在每个外步末 $\tau = D - 1$ 更新，初始 $\bar{u}_i = 0$，保证零暗自激）：

$$
\psi_i^{(\tau)} = \tanh\!\Big(a_{\text{act},i}\big(u_i^+ - \bar{u}_i\big)\Big), \qquad \bar{u}_i \leftarrow (1 - \lambda_{\bar{u}})\,\bar{u}_i + \lambda_{\bar{u}}\, u_i^+ \quad (\tau = D - 1)
$$

在 `READY` 拍（$\delta \neq 0$）结算更新时，先构成突触局部有效迹 $\tilde{e}_{ir}$（对运动端 $i = N_{\text{mid}} + m$ 乘入动作对比项 $\tilde{e}_{mr} = d_m \cdot e_{mr}$；对隐藏层直接取 $\tilde{e}_{ir} = e_{ir}$），再经逐神经元单标量 RMS 步长自校准（消除感知端与运动端 10,000 倍量级差）后按 `Oja` 活动依赖稳定法则更新：

$$
\text{ms}_i = \frac{1}{8}\sum_{r=0}^{7} \tilde{e}_{ir}^2, \qquad v_i \leftarrow (1 - \lambda_r)\, v_i + \lambda_r\, \text{ms}_i, \qquad \hat{e}_{ir} = \frac{\tilde{e}_{ir}}{\sqrt{v_i} + 10^{-6}}
$$

$$
W_{ir}^+ = \Big(1 - \lambda_{w,i}\,(h_i^+)^2\Big) W_{ir} + \eta_{w,i}\tanh\!\big(\text{drive}_{ir}\big)
$$

（所有三臂的运动端 $i \ge N_{\text{mid}}$ 统一使用精确策略梯度驱动：$\text{drive}_{mr} = \delta \cdot \hat{e}_{mr}$。）

### 3.4 三臂单因子核心区别：隐藏层驱动信号 $\text{drive}_{ir}$ 与 `16^3` 奖励回波

以下精确列出 Arms A、B、C 在中层（$i < N_{\text{mid}}$）上的唯一单因子递进差异（当动作无输入死灭时三者均严格退化为 `0`）：

1. **Arm A（`54D`，背景三维流体方向门控基线）**：读取当前前向流体速度 $\mathbf{v}_i$ 做平滑有界单位流向投影：
   $$
   \alpha_{ir}^{\text{flow}} = \frac{\mathbf{v}_i}{\sqrt{\|\mathbf{v}_i\|_2^2 + 1}}\cdot \mathbf{u}_{j_r\to i} \in (-1, +1), \qquad \text{drive}_{ir}^{(A)} = \delta \cdot \left(1 + \beta_{\text{flow}}\,\alpha_{ir}^{\text{flow}}\right) \cdot \hat{e}_{ir}
   $$

2. **Arm B（`56D`，运动壁零净通量 `16^3` 奖励回波信用分配）**：在 `READY` 拍且 $\delta \neq 0$（未启用 `frozen_fluid / zero_fb_flow`）时，4 个运动口以严格零净通量向 `ix = 15` 边界面发射奖励回波质量源汇 $q_m^{\text{fb}} = c_{\text{fb}}\,\delta\, d_m$。在已有 `sh_adv_x` SMEM 缓存内逐分量求解 3D 封闭盒精确泊松格林函数 $\nabla^2 \phi^{\text{fb}} = q^{\text{fb}},\, \mathbf{v}^{\text{fb}} = \nabla\phi^{\text{fb}}$（同时注入盒子速度场 $\mathbf{v} \leftarrow \mathbf{v} + \mathbf{v}^{\text{fb}}$ 并在各神经元位置三线性采样 $\mathbf{v}_i^{\text{fb}}$）：
   $$
   \hat{q}_{15}^{\text{fb}}[n, p] = \mathcal{F}_{\text{DCT2}}^{(y,z)}\!\left[q_{15}^{\text{fb}}\right], \qquad \hat{\phi}^{\text{fb}}_{m,n,p} = \begin{cases} 0, & (m,n,p)=(0,0,0) \\ \dfrac{q_{\text{dct2}}[m,15]\,\hat{q}_{15}^{\text{fb}}[n,p]}{\Lambda_{mnp}}, & (m,n,p)\neq(0,0,0) \end{cases}
   $$
   $$
   \alpha_{ir}^{\text{fb}} = \frac{\mathbf{v}_i^{\text{fb}}}{\sqrt{\|\mathbf{v}_i^{\text{fb}}\|_2^2 + 1}}\cdot \mathbf{u}_{j_r\to i} \in (-1, +1), \qquad \text{drive}_{ir}^{(B)} = \left(\beta_{\text{glob}}\,\delta + \beta_{\text{flow}}\,\alpha_{ir}^{\text{fb}}\right) \cdot \hat{e}_{ir}
   $$

3. **Arm C（`56D`，Equilibrium Propagation / Coupled Learning 双相微推对比）**：先快照当前自由态 $(u^{\text{free}}, h^{\text{free}})$ 并按与 Arm B 完全相同的泊松格林函数算出回波速度 $\mathbf{v}_i^{\text{fb}}$（计算对应局部方向投影 $\alpha_{ir}^{\text{fb}}$），随即在关闭外部输入（$\mathbf{x}=\mathbf{0}$）下执行 `K_nudge = 3` 微步物理微推弛豫：
   $$
   z_i^{\text{nudge}} = \begin{cases}
   \sum_{r=0}^{7}\left(W_{ir} + \kappa_{\text{nudge}}\,\alpha_{ir}^{\text{fb}}\right) h_{\text{nb}(i,r)}^{\text{nudge}}, & i < N_{\text{mid}} \\
   \sum_{r=0}^{7} W_{ir}\, h_{\text{nb}(i,r)}^{\text{nudge}} + \kappa_{\text{nudge}}\,\delta\, d_{i - N_{\text{mid}}}, & i \ge N_{\text{mid}}
   \end{cases}
   $$
   $$
   u_i^{\text{nudge}} \leftarrow \big(1 - \lambda_{u,i}\big) u_i^{\text{nudge}} + z_i^{\text{nudge}}, \qquad h_i^{\text{nudge}} = \tanh\!\big(a_{\text{act},i}\, u_i^{\text{nudge}}\big) \qquad (\text{执行 } 3 \text{ 微步})
   $$
   随后以双相活动对比差 $L_i^{\text{nudge}} = h_i^{\text{nudge}} - h_i^{\text{free}} \in (-2, +2)$ 作为中层神经元专属局部信用信号，并立即将神经元状态恢复至 $(u^{\text{free}}, h^{\text{free}})$：
   $$
   \text{drive}_{ir}^{(C)} = \left(\beta_{\text{glob}}\,\delta\, h_i^{\text{free}} + \beta_{\text{nudge}}\, L_i^{\text{nudge}}\right)\cdot \hat{e}_{ir}
   $$

---

## 4. 完整全维基因编码解码表与 SHADE 防漂移安全护栏

### 4.1 公共 51D 基底（索引 `0..50`）与三臂 Block 6 扩展维（`51..dim-1`）

索引 `0..50` 的拓扑排布、3 个核团偏移及全 `7` 项逐神经元特征映射完全复用 51D `V7-Leaky-MultiNuclei`（参见 [mac-ns-v7-leaky-multinuclei.md](mac-ns-v7-leaky-multinuclei.md) 第 4 节），仅因剔除前向硬点乘连乘衰减而下调了初始权重与驱流中心：

| 维 | 块 | 基因标识符 | 适用臂 | V8 初始中心（物理值） | $\sigma_{\text{init}}$ | 精确解码公式与 SHADE 原始安全域护栏 |
|---:|:---:|---|---|---:|---:|---|
| 0 | B0 | `d_ticks` | A/B/C | $\ln(16.0)$ (`16`) | `0.45` | $D = \operatorname{round}(e^{g_0})$；护栏 $g_0 \in [0, \ln 64]$（$D \in [1, 64]$） |
| 1* | B0 | `sigma_w0` | A/B/C | $\ln(0.15)$ (`0.15`) | `0.45` | $\sigma_{w0} = e^{g_1}$（临界边缘 $g_{\text{eff}}\approx 1.21$）；指数护栏 $[-8, 4]$（$[3.35\times 10^{-4}, 54.6]$） |
| 2* | B0 | `a_act` | A/B/C | $\ln(1.00)$ (`1.00`) | `0.45` | $a_{\text{act}} = e^{g_2}$；指数护栏 $[-8, 4]$ |
| 3* | B0 | `c_f` | A/B/C | `2.00` | `1.50` | $c_f = g_3$；线性护栏 $[-50, 50]$ |
| 4* | B0 | `lam_u` | A/B/C | $\operatorname{logit}(0.35)$ (`0.35`) | `0.45` | $\lambda_u = \sigma(g_4)$；Sigmoid 护栏 $[-6, 6]$（$[0.00247, 0.9975]$） |
| 5..7 | B1 | `dt, mu_visc, nu` | A/B/C | `0.05 / 0.005 / 1.50` | `0.45` | $\exp(\cdot)$ 解码；指数护栏 $[-8, 4]$ |
| 8..10 | B1 | `c_io_s+, c_io_s-, c_io_m` | A/B/C | `12.0 / -6.0 / -3.0` | `6.0 / 4.0 / 2.0` | 线性恒等；护栏 $[-50, 50]$ |
| 11* | B2 | `eta_w` | A/B/C | $\ln(0.05)$ (`0.05`) | `0.45` | $\eta_w = e^{g_{11}}$；指数护栏 $[-8, 4]$ |
| 12* | B2 | `lam_e_tick` | A/B/C | $\operatorname{logit}(0.25)$ (`0.25`) | `0.45` | $\lambda_{e,\text{tick}} = \sigma(g_{12})$（外步衰减）；护栏 $[-6, 6]$ |
| 13 | B2 | `lam_r` | A/B/C | $\operatorname{logit}(0.06)$ (`0.06`) | `0.45` | $\lambda_r = \sigma(g_{13})$（基线与 RMS 率）；护栏 $[-6, 6]$ |
| 14* | B2 | `lam_w` | A/B/C | $\operatorname{logit}(0.01)$ (`0.01`) | `0.45` | $\lambda_w = \sigma(g_{14})$（Oja 稳态衰变率）；护栏 $[-6, 6]$ |
| 15..50 | B3..B5 | 3 个高斯核团 (`3×12D`) | A/B/C | $\mu\sim[0.1,0.9]^3$, $\sigma=0.18$, $w=1.0$ | 按对应维对齐 | $\mu_{\text{raw}}\in[-3,3]$, $\sigma_{\text{raw}}\in[\ln 0.05, \ln 0.60]$, $w_{\text{mix,raw}}\in[-3,3]$；7 特性同上护栏 |
| **51** | **B6** | `temp_act` | **A/B/C** | $\ln(0.50)$ (`0.50`) | `0.45` | $T = \exp(g_{51})$（Softmax 探索温度）；指数护栏 $[-8, 4]$ |
| **52** | **B6** | `lam_ubar` | **A / B** | $\operatorname{logit}(0.15)$ (`0.15`) | `0.45` | $\lambda_{\bar{u}} = \sigma(g_{52})$（外步均值高通率）；护栏 $[-6, 6]$ |
| **52** | **B6** | `kappa_nudge` | **C** | $\ln(0.50)$ (`0.50`) | `0.45` | $\kappa_{\text{nudge}} = \exp(g_{52})$（微推耦合强度）；指数护栏 $[-8, 4]$ |
| **53** | **B6** | `beta_flow` | **A / B** | `1.00` | `0.60` | $\beta_{\text{flow}} = g_{53}$（流场方向调制权重）；线性护栏 $[-50, 50]$ |
| **53** | **B6** | `beta_nudge` | **C** | `2.00` | `1.00` | $\beta_{\text{nudge}} = g_{53}$（双相态差信用权重）；线性护栏 $[-50, 50]$ |
| **54** | **B6** | `c_fb` | **B / C** | `12.00` | `6.00` | $c_{\text{fb}} = g_{54}$（运动壁零通量回波源汇强度）；护栏 $[-50, 50]$ |
| **55** | **B6** | `beta_glob` | **B / C** | B:`0.50` / C:`0.20` | `0.45` | $\beta_{\text{glob}} = \sigma(g_{55})$（全局 $\delta$ 残差混合比）；护栏 $[-6, 6]$ |

注：`guard_v8_raw_genome` 在每次 `sample_v8_init_population` 之后及每代 `generate_shade_offspring_blocks` 生成子代进入仿真之前直接施加，从数学物理意义域上杜绝 `pop_abs_max -> 10¹⁰` 把基因拍成 FP32 上下溢死点，同时留出跨越几个数量级的充分连续搜索空间。

---

## 5. 全套硬件预检验证（RTX 4060 Ti `4060ti` / Colab `l4` & `sm120` 编译门禁）

以下汇总表记录在本地 NVIDIA RTX 4060 Ti（`4060ti` 后端，启用 `fast_neural`、蝶形谱算子、惰性 G2P 与全流体寄存器驻留重构后）针对 `Arm A (54D)`、`Arm B (56D)` 与 `Arm C (56D)` 执行全套门禁预检与 `D=64` 压测的实测结果（`l4` / `sm120` 全流体基线亦已完成零溢出编译核验）：

| 验证项目 | Arm A (`54D`, `4060ti`) | Arm B (`56D`, `4060ti`) | Arm C (`56D`, `4060ti`) |
|---|---|---|---|
| **NVRTC 编译资源（全有效变体）** | `4` 全流体变体全过：`bt=384`, `regs=141..168`, `shm<=94304 B`, `spill=0 B`, `blks/SM=1` | `5` 全流体（`bt=384, regs=72..96, shm<=94304 B, spill=0 B`）+ **`4` 零流体直通**（`bt=768, regs=53..80, shm<=3720 B, spill=0 B, blks/SM=1`）全过 | `5` 全流体（`bt=384, regs=92..101, shm<=94304 B, spill=0 B`）+ **`4` 零流体直通**（`bt=768, regs=53..80, shm<=6904 B, spill=0 B, blks/SM=1`）全过 |
| **CUDA vs PyTorch 纯 FP32 一致性** | `k=40` 全过（`normal`: `hit=0, h=1.49e-6, u=1.55e-6, w=8.01e-6, e=2.16e-5, vel=1.73e-7, gv=2.28e-7`；`frozen`: `h=1.79e-6, w=1.31e-5`） | `k=40` 全过（`normal`: `h=2.29e-5, w=3.92e-6, gv=6.25e-7`；**`fast_normal`**: `hit=0, h=9.05e-6, w=3.23e-6, e=4.34e-6, sc=0.00e+00`；`fast_frozen`/`fast_zfb`: `w=1.11e-5, sc=0.00e+00`） | `k=40` 全过（`normal`: `h=4.32e-7, w=4.77e-7, gv=5.87e-8`；**`fast_normal`**: `hit=0, h=5.96e-7, w=3.87e-7, e=1.52e-6, sc=0.00e+00`；`fast_frozen`/`fast_zfb`: `w=8.94e-7, sc=0.00e+00`） |
| **Chorin 散度与刚壁零通量验证** | `live 16³`: `v=(0.0088/0.0149/0.0052)`, `curl=0.2415`, `div=1.20e-2` | `live 16³`: `v=(0.0045/0.0088/0.0022)`, `curl=0.2202`, `div=3.52e-2`；单切片 Poisson 回波刚壁零通量 `0.0` 且散度 `< 1e-5` | `live 16³`: `v=(0.0118/0.0242/0.0084)`, `curl=0.2782`, `div=3.58e-2`；单切片 Poisson 回波刚壁零通量 `0.0` 且散度 `< 1e-5` |
| **双端 `(S+M)` 等变（含 Gumbel 流置换）** | `hit=0`, `w/u/vel/grid = 0.00e+00`, `zm_peak=0.176` PASS | 全流体与直通 **`fast_dual_perm`** 均 `hit=0, w/u/vel/grid = 0.00e+00, sc=0.00e+00, zm_peak=0.160` PASS | 全流体与直通 **`fast_dual_perm`** 均 `hit=0, w/u/vel/grid = 0.00e+00, sc=0.00e+00, zm_peak=0.138` PASS |
| **零暗自激（`omit_sensory=True`）& 平移不变（`tax_neg005`）** | 零暗 `h/v/e/dW = 0.0, hits=0`；`tax`: `hit=0, w=8.84e-7, ret=1.04e-7` PASS | 零暗 `0.0, hits=0`；`tax`: `hit=0, w=1.42e-7, ret=1.04e-7` PASS | 零暗 `0.0, hits=0`；`tax`: `hit=0, w=1.49e-7, ret=1.04e-7` PASS |
| **`1-gen` 吞吐与 `D=64` 压测** | **`32.86 s/gen`**（`maxB=68, D64_ch=28`，较原基线 `52.95 s` 提速 `1.61×`、较蝶形优化 `48.04 s` 再提 `1.46×`）\| `alive=192/192` \| `max=-0.1061`；全员 `D=64` 压测 **`119.31 s/gen`**（`80.4 ms/chunk`, `finite=192/192` 零 TDR） | **`1.19 s/gen`**（`fast_neural maxB=768, D64_ch=163`，较 `56.78 s` 提速 `47.7×`）\| `alive=192/192` \| `max=-0.1089`；全员 `D=64` 压测 **`3.44 s/gen`**（`149.6 ms/chunk`, `finite=192/192` 零 TDR） | **`1.20 s/gen`**（`fast_neural maxB=768, D64_ch=163`，较 `58.05 s` 提速 `48.4×`）\| `alive=192/192` \| `max=-0.1011`；全员 `D=64` 压测 **`3.46 s/gen`**（`150.5 ms/chunk`, `finite=192/192` 零 TDR） |

### 5.1 零漂移计算优化（`mac_v8_fast_neural_chunk` + Arm A 全流体加速）

- **Arms B/C 零流体直通核（`mac_v8_fast_neural_chunk`，`BLOCK_THREADS=768`）**：因 Arms B/C 已完全剔除前向流速点乘且 `c_f` 体力未接回神经元输入/可塑性，训练与纯行为评测仅依赖线性运动壁 Poisson 绿函数回波 $\mathbf{v}_{\text{fb}}(x_i) = \sum_{a=0}^3 (c_{\text{fb}}\delta\Delta m_a)\,\mathbf{G}_a(x_i)$。初始化阶段按唯一运动壁布局预缓存 $4$ 组单元通量 Poisson 基向量 `fb_basis_u`，内核采用 `1` 线程/神经元寄存器驻留 `w[0..7]`、`e[0..7]`、`uint4` 压缩邻接表及 `sorted_sum4` 保序等变叠加（SMEM `3.5-6.9 KB`，零微步全局突触流量）；Arm C 的资格迹按外步累加和 `sh_h_sum` 统一更新，双相微推阶段实时计算有效权重并内联只读 `__ldg` 参数，将寄存器峰值稳控在 `80 regs`、`spill=0 B`，维持 $0.00\text{e}+00$ 双端等变与 Windows WDDM 防 TDR（`D=64` 下单次分块仅约 `150 ms`）。
- **Arm A 与全流体零漂移加速（纯 FP32 无 `--use_fast_math`）**：（1）将 16 点 `DCT-II` / `DST-I` 奇对称块内的 `64`-FMA 稠密循环替换为精确 4 点复数 FFT / 偶奇蝶形分解（机器精度 $< 10^{-7}$），并在 `!COLLECT_DIAG` 时跳过中间微步无效 `G2P` 采样；（2）消除 `X` 轴 4 路 warp 分歧，拆分为同质 Pass X1（`768` 线）、合并访存的 `4096` 网格 Chorin 投影 Pass X2 与 Pass X3 逆变换，并将谱常数表预载入 `320 B` `__shared__` 内存消除 16 路常量缓存串行化；（3）对 Arm A 启用 `USE_SMEM_NFORCE`，将中层神经体力 `sh_nfx/y/z`（`2304` floats）零额外 SMEM 复用到 `sh_adv_x`（`4096` floats），在 `P2G` 后原位写入三分量 SoA `g_fc` 并去重半拉格朗日 `Advect` 共享内存读取、以 `__shfl_up_sync` 共享相邻 `fcz`；（4）`ARM0_REG_MID`（`BLOCK_THREADS=384`，每线程固定负责 `2` 个中层神经元）将 `w[8]`、`e[8]`、`u`、`u_bar` 与打包邻接表 `nb_pk` 全程驻留寄存器，避免内循环高频全局突触读写并保持全变体 `spill=0 B`。

---

## 6. 完整可复现命令与验证门禁

以下命令分别对应 [mac_ns_v8_4060ti.py](../../../experiments/genomic_agent/mac_ns_v8_4060ti.py)（Windows RTX 4060 Ti）、[mac_ns_v8_l4.py](../../../experiments/genomic_agent/mac_ns_v8_l4.py)（Colab L4）、[mac_ns_v8_g4.py](../../../experiments/genomic_agent/mac_ns_v8_g4.py) 与 [mac_ns_v8_kernel_g4.py](../../../experiments/genomic_agent/mac_ns_v8_kernel_g4.py)（Colab `gpu-g4` `sm_120` 专核打包与运行）及底层 [mac_ns_v8_credit.py](../../../experiments/genomic_agent/mac_ns_v8_credit.py) CLI（工作目录 `f:\agi`）：

```powershell
# 1. 本地 RTX 4060 Ti (4060ti 34-SM 自适应后端) 预检、串行训练与盲测
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_4060ti.py --mode preflight --arms a,b,c
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_4060ti.py --mode run --arms a,b,c --seeds 0,1,2 --evo-gens 160

# 2. Colab L4 (l4 58-SM 单发整程后端) 本地打包、上传与保活运行 + sm120 编译核验
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_l4.py --mode preflight --arms b --no-bench
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_l4.py --mode pack --arms a,b,c --seeds 0,1,2
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_credit.py --mode preflight --arm b --input-mode pulse --gpu-profile sm120 --no-bench
# （Colab L4 拿到新卡后上传 agi_v8_l4.tar.gz 到 /content/agi_v8_l4.tar.gz 并直接运行：）
# colab upload -s gpu-l4 data/mac-ns-fluid/v8_runs/agi_v8_l4.tar.gz /content/agi_v8_l4.tar.gz
# colab exec -s gpu-l4 --env V8_L4_ARMS=a,b,c --env V8_L4_SEEDS=0,1,2 -f experiments/genomic_agent/mac_ns_v8_l4.py

# 3. 底层单臂直连命令 & 纯 CPU 离线单测与文档合规校验
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v8_credit.py --mode train --arm b --gpu-profile 4060ti --train-seed 0 --evo-gens 160 --runs-dir data/mac-ns-fluid/v8_runs
$env:CUDA_VISIBLE_DEVICES = ""; .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md
```

---

## 7. 全三臂 5 种子统一盲测、因果控制与诚实机理结论

全部 15 个训练检查点（Arms A/B/C × `seeds = 0..4`，本地 RTX 4060 Ti 与 Colab L4 协同训练 160 代）已合并至本地，并在本机 RTX 4060 Ti 统一评测基准（`mac_ns_v8_4060ti.py --mode eval --arms a,b,c --seeds 0,1,2,3,4 --world mirror_a4 --input-mode pulse`，20 盲测世界 × 4 reps）下完成全量评估与因果/机制消融：

### 7.1 三臂 5 种子盲测表现汇总（`mirror_a4`, `pulse`）

| 实验臂 | 维度 | `EVAL-1200` 均值±标准差 (`95% CI`) | `EVAL-1200 late3` (`300`) | 纪元后期 `era0 / era1 / era2` | `EVAL-2400` 均值±标准差 (`late3`) | 逐种子 `EVAL-1200` (`s0..s4`) |
|---|---|---|---|---|---|---|
| **Arm A（背景方向门控）** | `54D` | `0.2928 ± 0.0319` (`[0.2827, 0.3042]`) | `0.3205 ± 0.0497` | `0.3292 / 0.3044 / 0.3411` | `0.3011 ± 0.0401` (`0.3337`) | `0.2464 (D=1), 0.3162, 0.3273, 0.2948, 0.2790` |
| **Arm B（奖励回波方向调制）** | `56D` | `0.2836 ± 0.0252` (`[0.2743, 0.2943]`) | `0.2985 ± 0.0340` | `0.3166 / 0.2933 / 0.3068` | `0.3008 ± 0.0391` (`0.3245`) | `0.2749, 0.3280, 0.2776, 0.2652, 0.2724` |
| **Arm C（EP 双相微推对比）** | `56D` | **`0.3289 ± 0.0589`** (`[0.3170, 0.3419]`) | **`0.3762 ± 0.0948`** | **`0.4152 / 0.3338 / 0.3979`** | **`0.3524 ± 0.0725`** (`0.3972`) | `0.3907, 0.3270, 0.2987, 0.3800, 0.2480 (D=1)` |

- **最强单种子突破**：`Arm C s0` 达到 **`EVAL-1200 = 0.3907`**（`late3 = 0.4795`，`era0 = 0.5864`，`era2 = 0.5199`），长程零样本外推 **`EVAL-2400 = 0.4251`**（`late3 = 0.5074`）；`Arm C s3` 亦达 **`EVAL-1200 = 0.3800`**（`late3 = 0.4468`，`era2 = 0.4859`）与 **`EVAL-2400 = 0.4123`**（`late3 = 0.4854`）。`Arm A s2` 最好成绩为 `0.3273 / 0.3569`，`Arm B s1` 最好成绩为 `0.3280 / 0.3693`。
- **首轮重访保持 (`revisit_first4_acc`)**：5 种子均值分别为 `Arm A 0.2706 / 0.2381`、`Arm B 0.2494 / 0.2606`、`Arm C 0.2487 / 0.2669`（仍主要靠纪元切换后快速再学习适应，高维跨纪元零样本重访固定记忆较弱）。

### 7.2 基本因果控制与 Cue-1 记忆验证（全部 15 种子通过）

| 控制 / 消融项（`EVAL-1200`, 5 种子均值） | Arm A | Arm B | Arm C | 科学判定 |
|---|---|---|---|---|
| `omit_sensory`（切断感官输入） | `0.0000` | `0.0000` | `0.0000` | 全部严格零暗自激 |
| `no_plasticity`（停用可塑性） | `0.2492` | `0.2492` | `0.2471` | 全部回落至 `0.25` 盲猜基线 |
| `shuffled_reward`（随机置乱奖励） | `0.2535` | `0.2532` | `0.2451` | 全部回落至 `0.25` 盲猜基线，证明依赖真实奖赏因果 |
| `tax_neg005`（每拍扣税 `-0.05`） | `0.2925`（`ΔRet<=0.0025`） | `0.2886`（`ΔRet<=0.0046`） | `0.3302`（`ΔRet<=0.0041`） | 通过奖赏平移不变性检验 |
| `omit_cue1`（抹除第 1 线索，`late3 Δ`） | `-0.0090`（`s2: -0.0327, p=0.003`） | `-0.0030`（`s1: -0.0324, p=0.036`） | **`-0.0328`**（`s0: -0.0949, p<0.001`; `s3: -0.0684, p<0.001`） | 高分种子真正依赖 Cue-1 跨干扰工作记忆完成联合判别 |

### 7.3 诚实正/负向机理剖析（Fluid / Nudge 因果审计）

1. **正向突破（解除 V7 四把死锁真实有效）**：废除前向流阻、改用零偏置双极 $\tanh$、引入运动壁等变 Gumbel Softmax 动作对比 $(a_m - \pi_m)$ 与外步解耦 RMS/Oja 迹之后，`13/15` 个独立种子稳定超过 `0.25` 盲猜线（而 V7 纯流体 14D/15D 在同条件下全数困死或作弊）；其中 `Arm C`（5 种子均值 `0.3289 / 0.3524`，最高 `0.3907 / 0.4251`）显著优于 A/B。
2. **Arm C 双相微推（`zero_nudge`）的细粒度分化**：消融关闭耦合微推（$\kappa_{\text{nudge}}\to 0, \beta_{\text{nudge}}=0$）后，`s0` 与 `s1` 出现强因果下跌（`s0: Δ=-0.0970, p<0.001`；`s1: Δ=-0.0803, p<0.001`），证实对比微推在这些种子上真实主导信用分配；但 `s2` 因演化漂入强负符号 `beta_nudge = -50.0` 而出现反向抬升（`Δ=+0.0919, p<0.001`），`s3` 则主要依靠 `D=61` 高维循环储备池与运动层 Oja 即取得 `0.3800 / 0.4123`（`zero_nudge Δ=+0.0030, p=0.755`）；此外因 `K_NUDGE=3` 微推本身包含运动壁电反馈项 $(\kappa_{\text{nudge}}\delta)d_m$ 与 3 拍循环自由态差，即使在 `zero_fb_flow=True` 时局部对比微推仍继续工作。
3. **诚实负向发现（3D 流体信道自身未产生显著独立因果增益）**：对三臂全部 15 个种子执行 `frozen_fluid` 与 `zero_fb_flow` 配对消融后，均未观测到统计显著的性能回落——5 种子均值配对差在 `late3` 上为：**`Arm A frozen_fluid Δ = -0.0038`**（单种子最优 `p=0.139`）、**`Arm B zero_fb_flow Δ = +0.0032`**、**`Arm C zero_fb_flow Δ = +0.0000`**（仅 `Arm C s1` 呈不显著边际趋势 `Δ=-0.0167, p=0.086`）。核心物理原因在于：单拍封闭盒运动壁泊松回波 $\mathbf{v}^{\text{fb}}$ 的 $4$ 组源汇挤在同一 `x=15` 边界平面，经三维泊松核迅速平滑衰减后到达中层神经元时的方向信噪比，远弱于离散图内突触连接与运动层 $(a_m - \pi_m)$ 对比信号；同时说明下步研究必须从“单次无记忆泊松边界回波/弱方向点乘”升级为能真正携带结构化局部信号的耦合机制。

### 7.4 基因与个体收敛特征剖析（15 种子全表与护栏撞墙审计）

为审视 54D/56D 搜索空间配合 `guard_v8_raw_genome` 盒式护栏在 160 代 SHADE 下的真实收敛行为，下表汇总全部 `15` 颗盲测冠军的演化物理参数、流场涡量与关键消融归因：

| 臂/种子 | $D$ | `E1200` (`late3`) | `E2400` (`late3`) | $\sigma_{w0} / a_{\text{act}} / \lambda_u$ | $\eta_w / \lambda_{e,\text{tick}} / \lambda_w$ | $T$ (`temp_act`) | 臂专属参数 | 关键消融 (`late3 Δ`, `p_exact`) |
|---|---|---|---|---|---|---|---|---|
| **A s0** | `1` | `0.2464` (`0.2461`) | `0.2481` (`0.2519`) | `54.60 / 54.60 / 0.9975` | `0.0003 / 0.9975 / 0.0025` | `0.0003` | `beta_flow=-50.0` | `frz=+0.0049` (`0.287`) |
| **A s1** | `9` | `0.3162` (`0.3524`) | `0.3182` (`0.3622`) | `0.0003 / 0.0003 / 0.0025` | `54.60 / 0.9948 / 0.0030` | `0.0003` | `beta_flow=+26.49` | `frz=-0.0100` (`0.465`), `omitC1=-0.0103` (`0.432`) |
| **A s2** | `60` | `0.3273` (`0.3760`) | `0.3569` (`0.4072`) | `54.60 / 54.60 / 0.0025` | `0.0028 / 0.3748 / 0.0047` | `0.0146` | `beta_flow=-38.58` | `frz=+0.0063` (`0.450`), **`omitC1=-0.0327`** (`0.0035`) |
| **A s3** | `64` | `0.2948` (`0.3233`) | `0.2942` (`0.3246`) | `54.60 / 0.1384 / 0.1377` | `0.0110 / 0.9975 / 0.8131` | `0.0030` | `beta_flow=-50.0` | `frz=-0.0130` (`0.315`), `omitC1=+0.0035` (`0.758`) |
| **A s4** | `64` | `0.2790` (`0.3044`) | `0.2883` (`0.3223`) | `54.60 / 0.0007 / 0.0494` | `9.539 / 0.9975 / 0.0025` | `54.60` | `beta_flow=-19.69` | `frz=-0.0074` (`0.139`), `omitC1=-0.0050` (`0.393`) |
| **B s0** | `20` | `0.2749` (`0.2950`) | `0.2970` (`0.3268`) | `0.0049 / 0.0003 / 0.9970` | `0.0004 / 0.0025 / 0.0264` | `0.0003` | `c_fb=-50.0, beta_glob=0.0025` | `zfb=+0.0045` (`0.558`), `omitC1=+0.0115` (`0.174`) |
| **B s1** | `63` | `0.3280` (`0.3576`) | `0.3693` (`0.4188`) | `6.299 / 0.1362 / 0.0538` | `0.0464 / 0.9948 / 0.9823` | `0.0003` | `c_fb=+50.0, beta_glob=0.0163` | `zfb=+0.0010` (`0.898`), **`omitC1=-0.0324`** (`0.0358`) |
| **B s2** | `13` | `0.2776` (`0.2859`) | `0.2842` (`0.2907`) | `54.60 / 0.0423 / 0.9975` | `54.60 / 0.9933 / 0.4156` | `0.0770` | `c_fb=-3.58, beta_glob=0.0069` | `zfb=+0.0086` (`0.417`), `omitC1=+0.0173` (`0.072`) |
| **B s3** | `18` | `0.2652` (`0.2730`) | `0.2782` (`0.2995`) | `3.060 / 0.3437 / 0.3134` | `0.0075 / 0.9975 / 0.9242` | `0.0044` | `c_fb=-32.40, beta_glob=0.0552` | `zfb=+0.0012` (`0.133`), `omitC1=-0.0007` (`0.922`) |
| **B s4** | `14` | `0.2724` (`0.2811`) | `0.2754` (`0.2864`) | `54.60 / 0.0036 / 0.9975` | `19.61 / 0.9931 / 0.0434` | `0.0003` | `c_fb=+50.0, beta_glob=0.0271` | `zfb=+0.0005` (`0.927`), `omitC1=-0.0106` (`0.0458`) |
| **C s0** | `64` | **`0.3907`** (`0.4795`) | **`0.4251`** (`0.5074`) | `54.60 / 0.0003 / 0.0593` | `9.471 / 0.9785 / 0.9975` | `0.0249` | `kappa=54.60, beta_nudge=+50.0, c_fb=-50.0` | `zfb=+0.0008` (`0.922`), **`zn=-0.0970`** (`2e-6`), **`omitC1=-0.0949`** (`4e-6`) |
| **C s1** | `15` | `0.3270` (`0.3907`) | `0.3615` (`0.4205`) | `0.205 / 1.061 / 0.2955` | `0.129 / 0.9019 / 0.0095` | `0.0136` | `kappa=0.0003, beta_nudge=+0.248, beta_glob=0.183` | `zfb=-0.0167` (`0.086`), **`zn=-0.0803`** (`2e-6`) |
| **C s2** | `59` | `0.2987` (`0.3166`) | `0.3132` (`0.3305`) | `54.38 / 0.0003 / 0.0747` | `54.60 / 0.9360 / 0.5316` | `0.0214` | `kappa=54.60, beta_nudge=-50.0, beta_glob=0.9975` | `zfb=+0.0131` (`0.135`), **`zn=+0.0919`** (`8e-6`) |
| **C s3** | `61` | `0.3800` (`0.4468`) | `0.4123` (`0.4854`) | `1.479 / 0.0086 / 0.0527` | `0.230 / 0.9975 / 0.9975` | `0.0003` | `kappa=0.0003, beta_nudge=+50.0, c_fb=+50.0` | `zfb=+0.0014` (`0.288`), `zn=+0.0030` (`0.755`), **`omitC1=-0.0684`** (`2e-6`) |
| **C s4** | `1` | `0.2480` (`0.2476`) | `0.2499` (`0.2421`) | `0.583 / 0.0207 / 0.9958` | `54.47 / 0.0029 / 0.0086` | `15.66` | `kappa=3.60, beta_nudge=-50.0, beta_glob=0.9975` | `zfb=+0.0015` (`0.752`), `zn=-0.0028` (`0.570`) |

从上表可提炼三条清醒的结构性收敛结论：
1. **高维护栏撞墙依然普遍**：在 `54D–56D` 空间下，即使设了 `guard_v8_raw_genome`，大量种子仍把 $\sigma_{w0}, a_{\text{act}}, \eta_w, T$ 推顶至指数护栏极值（`exp(4) ≈ 54.60` 或 `exp(-8) ≈ 0.0003`）、把 $\lambda_r, \lambda_{e,\text{tick}}, \lambda_w, \beta_{\text{glob}}$ 推至 Sigmoid 极值（`0.0025` / `0.9975`）、把 $c_f, c_{\text{fb}}, \beta_{\text{nudge}}$ 推顶到线性墙 `±50.0`，且 3 颗高分种子顶死在 `D=64`（`A s3/s4`, `C s0`），另有 `A s0` 与 `C s4` 掉回 `D=1`。说明高维核团叠加多层边界框仍诱发寻优推墙，且固定 `D <= 64` 人为限制了深时序搜索空间。
2. **高分种子明确涌现真实长程工作记忆与慢积分特性**：凡 `EVAL-1200 >= 0.32` 的高分个体（`A s2`, `B s1`, `C s0`, `C s3`）均自发拉高了时间展开深 `D = 59..64` 并调低了膜泄漏率 $\lambda_u \in [0.0025, 0.0593]$（以及接近贪心的低温 $T \le 0.025$），同时全员出现显著 `omit_cue1` 跌幅（`-0.0324` 至 `-0.0949`）；此外在 `B s1`（`curl=3.36`）与 `A s0`（`curl=1.50`）之外，`C s0` 虽然拿最高分，但 `curl=0.00003`，其内部动力学完全靠图连接与双相微推支撑。
3. **Arm C 内部出现四路策略分化**：`s0` 与 `s1` 真正通过 EP 双相微推获得强大局部信用（`zero_nudge Δ = -0.0970 / -0.0803`）；`s2` 将 `beta_nudge` 飘成 `-50.0` 造成局部反相拖拽；`s3` 虽高达 `0.3800 / 0.4123`，却靠高维循环储备池 (`D=61`) 与运动端 Softmax-Oja 获胜（`zero_nudge Δ = +0.0030`）。

### 7.5 从 V8 收口到下一代极简重构的方向定位

结合 V8 全量消融与基因审计，下一步将**不做多层外部补丁叠加，重回 V7 51D 基座做极简结构重构**：
- **剖析 V8 过重根因**：① 运动端 `Softmax + Gumbel + sorted_sum4` 与显式策略梯度 $(a_m - \pi_m)$ 在本质上构成变相特权读出层（允许 `C s3` 绕开中层塑形拿高分）；② `RMS + Oja + Miconi/EH` 补丁叠床架屋；③ Arm C 的“冻结现场—无感官倒带 3 拍微推—回滚 `h_free`”违背连续物理流自然演进；④ 强加 `D <= 64` 与高维护栏反而掩盖了无边界局部规则的真实动力学。
- **收敛的下一步实验设计思路（保留 V7 51D 组织，单因子极简改革）**：
  1. **读出与前向极简净化**：取消 Softmax/Gumbel/RMS/Oja，采用**2 个运动口双符号直读（直接映射 4 动作，零包装）**；**彻底移除流场对前向激活的干涉**（零偏置双极 $\tanh$ 纯局部图传播）；移除 `D <= 64` 截断与额外基因组护栏；
  2. **突触权重改挂“出端”＋流场专职局部可塑性**：将权重由接收者入端改挂发送者出端 $W_{i\to k_r}$，直接对应节点本地流速 $\mathbf{v}_i$ 与出边向量 $\mathbf{u}_{i\to k_r}$，以非负顺流门控决定出边可塑/冻结区间；并对输出口流体源汇做严格 `A/B` 单因子对照（原版活动驱动 $c_{\text{io},m} h_{\text{out}}$ vs 奖惩反相驱动 $c_{\text{io},m} h_{\text{out}} \delta$），以独立检验流场如何在无 Softmax/无倒带下承担真正因果信用分配。

### 7.6 增补对照：V8 三臂在 `ep3_a4` 脉冲 + `meta4i_v2` 四岛 GA（360 代 / 7,200 拍）下的表现（`2026-12-11`）

为与 V9 / V10-A 处于完全对齐的新世界与新优化器口径下对比，在 Colab `gpu-g4`（`sm_120`，[mac_ns_v8_g4.py](../../../experiments/genomic_agent/mac_ns_v8_g4.py)）上以 **`ep3_a4` 脉冲、`meta4i_v2` 四岛 GA、`n_pop=192`、`era_len=2400`、`evo_gens=360`、`seed=0`** 重跑 V8 全三臂并在 20 个留出世界评测（180 代阶段已由旧 GA 的 `25%` 平台跃升至 A `30.48%` / B `32.23%` / C `34.52%`，续跑至 360 代三臂全部继续稳步攀升）：

| 实验臂 | 演化 $D$ | `MIX-1200` | **`MIX-2400`** | `2400` 三情节 (`ep0/ep1/ep2`) | `2400` 切换 `sw` | `no_plast` / `shuf_rew` | `omit_ctx` (`1200`) | `omit_cue1` (`1200`) | `frozen_fluid` (`1200`) |
|---|---:|---:|---:|:---:|---:|:---:|---|---|---|
| **V8 Arm A** (`54D`) | `13` | `0.2871` | **`0.3113`** | `0.310 / 0.304 / 0.318` | `0.3087` | `0.2508 / 0.2437` | `-0.0082` (`p=0.256`) | `-0.0090` (`p=0.271`) | `+0.0034` (`p=0.584`) |
| **V8 Arm B** (`56D`) | `14` | `0.3280` | **`0.3488`** | `0.404 / 0.323 / 0.312` | `0.3488` | `0.2514 / 0.2491` | **`-0.0305` (`p=0.0054`)** | **`-0.0332` (`p=3.4e-4`)** | `-0.0053` (`p=0.260`) |
| **V8 Arm C** (`56D`) | `9` | `0.3338` | **`0.3521`** | `0.383 / 0.334 / 0.336` | `0.3509` | `0.2637 / 0.2659` | **`-0.0377` (`p=1.5e-5`)** | **`-0.0390` (`p=8.0e-5`)** | `+0.0038` (`p=0.246`) |

- 全部三臂 `omit_sensory = 0.0000`、零死锁且三个情节全部站上 `30%+`；**Arm B/C 明确习得对 `PHASE_CTX` 与 `CUE1` 的双重显著依赖**，但 `frozen_fluid / zero_fb_flow / zero_nudge` 均未呈现显著独立跌幅（仍为突触与 Softmax 对比信号主导；跨代与 V9 / V10-A 完整横评见 [mac-ns-v10a-puzzle-dev.md](mac-ns-v10a-puzzle-dev.md) §7.2）。

### 7.7 零退火、零分数先验四岛 GA（`meta4i_v3`）360 代三臂复验对照（`2026-12-12`）

排查 `meta4i_v2` 发现其残留玻尔兹曼模拟退火与分数先验开关后，在 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py) 中将其重构为严格满足正仿射不变性（$a f + b,\ a>0$）的零退火四岛 GA **`meta4i_v3`**（前 `12.5%` 验证精英 + `8.3%` 中位数准入新人 + `~66.7%` 锦标赛 + `12.5%` 上半区最远点多样性），并在 Colab `gpu-g4`（`sm_120`）以完全相同的 `ep3_a4` 脉冲、`n_pop=192`、`era_len=2400`、`evo_gens=360`、`seed=0` 完成 V8 全三臂复验（产物归档于本机 `data/mac-ns-fluid/v8_v3_runs/`）：

| 实验臂（`meta4i_v3`） | 演化 $D$ | `MIX-1200` | **`MIX-2400`**（vs `v2`） | `2400` 三情节 (`ep0/ep1/ep2`) | `2400` 切换 `sw` | `no_plast` / `shuf_rew` (`1200`) | `omit_ctx` (`1200`) | `omit_cue1` (`1200`) | `frozen_fluid` (`1200`) |
|---|---:|---:|---:|:---:|---:|:---:|---|---|---|
| **V8 Arm A** (`54D`) | `24` | `0.3189` | **`0.3226`** (**`+0.0113`**) | `0.337 / 0.331 / 0.297` | `0.3208` | `0.2561 / 0.2434` | **`-0.0342` (`p=8.2e-5`)** | **`-0.0289` (`p=0.0014`)** | `-0.0047` (`p=0.399`) |
| **V8 Arm B** (`56D`) | `8` | `0.3042` | **`0.3218`** (`-0.0270`) | `0.362 / 0.318 / 0.284` | `0.3209` | `0.2468 / 0.2479` | **`-0.0191` (`p=0.0272`)** | **`-0.0263` (`p=0.0075`)** | `-0.0013` (`p=0.742`) |
| **V8 Arm C** (`56D`) | `6` | `0.3137` | **`0.3375`** (`-0.0146`) | `0.377 / 0.319 / 0.315` | `0.3348` | `0.2580 / 0.2551` | **`-0.0200` (`p=0.0027`)** | **`-0.0395` (`p=1.7e-5`)** | `+0.0028` (`p=0.144`) |

- **复验结论**：去掉模拟退火与分数开关后，**Arm A** 在更深展步（$D=24$）下明显反超 `meta4i_v2`（`MIX-1200 +3.18%`、`MIX-2400 +1.13%`），且 `omit_ctx` 从不显著跃升至全 7 臂最强的 **`-0.0342 (p=8.2e-5)`**；**Arm B/C** 较 `v2` 小幅回落但仍保持三臂最高（`Arm C 0.3375`）与 `omit_ctx / omit_cue1` 双显著；全部三臂 `omit_sensory = 0.0000`、`tax_neg005` 零漂移，但 **`frozen_fluid` 与 `zero_fb_flow / zero_nudge` 仍无显著跌幅**，彻底确认流体独立增益缺失属于架构物理瓶颈而非优化器缺陷。
