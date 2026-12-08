# Route-B 2D 圆柱高斯蓝图空间探针与特权读出证伪（spatial-route-b-blueprint / 2026-12-03）

## 1. 实验定位、研究问题与源码/证据映射

`spatial-route-b-blueprint`（即 `spatial-readout-free-v1` 的 Part I，`2026-12-03`）承接 [minimal-graph-v2-litmus.md](minimal-graph-v2-litmus.md) 提出的两个核心未解难题而设立：(1) 移除 `v2` 中的 1 跳对称读出转置回传 $W_{MI}^T$，改用纯本地空间发育组织与纯局域突触法则（内部用无回传局部三因子 + 内星稳态，外加均值侧抑制 `u_bar` 与动态阈值疲劳 `theta`），能否靠空间分区自组织在照妖镜世界中学会内部计算？(2) 修补 `mirror_a / mirror_b` 每时代只启用 `2/4` 动作造成的 `omit_sensory` 盲猜漏洞，构造 4 动作严格均衡的非线形回访新基准 `mirror_s`（`StructuredRevisitWorld`）。

为在可控演化时间内运行多世界 6 臂消融，本工作同步开发了全融合 L2 常驻 NVRTC 内核 [spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py)（采用 `(B, V, N)` 转置合并访存与 `uint32` 位图压缩，较早期分步内核提速约 `6.4×`）。然而，**受控盲测给出了决定性的“证伪式发现”**：在严格保留特权线性读出层 `W_MI`（仍靠 Q-TD 梯度直接更新出口边）的情况下，不仅全能空间蓝图臂 `SpatialB_Blueprint_G4` 大幅落后于含对称回传的 `V2_Full_18`，**物理冻结全部内部可塑性学习率的 `SpatialB_FrozenInternal` 在全部 3 个世界与 `SpatialB_Blueprint_G4` 统计打平（甚至在 `mirror_b` 上微幅反超）**，且非空间均匀对照 `UniformNoSpace_Local` 在 `mirror_b` 上显著反超 `SpatialB_Blueprint_G4`。这一正面证伪直接揭示：**只要保留独立、高学率的特权读出层 `W_MI` 作为捷径，演化就会拒绝启动内部空间自组织**——从而直接催生了 Part II 彻底砍掉 `W_MI` 的无读出统一组织 [readout-free-tissue.md](readout-free-tissue.md)。

### 源码与冻结证据映射表

| 模块类别 | 仓库相对路径 | 核心职责与锁定的实证资产 |
|---|---|---|
| 2D 圆柱空间核与 L2 全融合引擎 | [spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py) | `MAX_P=64, MAX_N=128, MAX_A=8, MAX_G=8, DEFAULT_W_CAP=16.0, PHI_GOLD=0.6180339887498949`；实现圆柱高斯发育场（`blueprint` / `randpatch` / `uniform`）、`k_inner=2` 微步、`u_bar` 均值竞争、疲劳 $\theta_i \in [0, 6.0]$、Instar 收缩及全生命周期融合核 `spatial_local_rollout_fused_kernel` |
| 6 臂探针、Oracle 与 `mirror_s` | [spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py) | 定义 `StructuredRevisitWorld`（`mirror_s`）、`calibrate_mirror_s_oracle`、6 臂基因编解码（`41D / 25D / 36D / 17D / 18D`）、45 代 SNES 训练、`N=32..128` 缩放及 `cross_world_transfer` 跨世界迁移矩阵 |
| 旧照妖镜世界依赖 | [litmus_worlds.py](../../../experiments/genomic_agent/litmus_worlds.py)、[minimal_v2_benchmark.py](../../../experiments/genomic_agent/minimal_v2_benchmark.py) | 提供对照基准 `mirror_a`、`mirror_b` 与 `V2_Full_18` 配置 |
| 冻结证据与实测日志 | [spatial-readout-free-v1/README.md](../../evidence/spatial-readout-free-v1/README.md)、[spatial_local_probe_20seed.json](../../evidence/spatial-readout-free-v1/spatial_local_probe_20seed.json) | 完整 3 世界 × 6 臂 × 2 种子结果与统计检验（`765,795` 字节）；架构与符号口径见 [design.md](../../design.md) 与 [graph-parameter-terms.md](../../graph-parameter-terms.md) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 新基准 `mirror_s`（`StructuredRevisitWorld`）：严格 4 动作均衡非线性回访世界

针对 `mirror_a/b` 的动作稀疏漏洞，[spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py)（L140–370）构造了连续 3 时代结构化非线性回访世界 `StructuredRevisitWorld`：

- **规模与时代序列**：`port_dim = 16`、`action_dim = 4`、`era_lengths = (360, 360, 360)`（总长 $T=1080$ 拍，逐拍提交 `is_commit ≡ True`）。规则池为 4 动作全部 24 个全排列（`DEV_PERMS_4` 取逆序数偶排列 12 个，`EVAL_PERMS_4` 取奇排列 12 个）。Era 0 与 Era 2 共用 $r_0 \in \text{DEV\_PERMS\_4}$，Era 1 选取与 $r_0$ 在所有 4 个位置均互异的**完全错排（full derangement）** $r_1 \in \text{pool}_{\text{split}}$（强制 4 个输出动作在切换瞬间无一保留）。
- **冗余反对称三比特组合输入**：每拍独立采样三个二进制隐变量 $c_1, c_2, c_3 \in \{-1, +1\}$ 与 4 维白噪干扰 $d \in \{-1, +1\}^4$。规范输入向量在 16 个端口上分 4 组编码：
  - 端口 `0:4`：$[+c_1, -c_1, +c_1, -c_1]$；
  - 端口 `4:8`：$[+c_2, -c_2, +c_2, -c_2]$；
  - 端口 `8:12`：$[+c_3, -c_3, +c_3, -c_3]$；
  - 端口 `12:16`：$d$（4 路 Rademacher 分心噪声）。
  全向量叠加 `noise_std = 0.05` 高斯噪声并经 `port_perm` 随机打乱。
- **双异或 4 分类标签**：每拍真实类别索引为 $\text{cls} = 2\,\mathbb{I}[c_1 c_2 > 0] + \mathbb{I}[c_2 c_3 > 0] \in \{0, 1, 2, 3\}$，目标规范动作为 `act_tbl[era, cls]`。命中给 `hit_reward = +1.0`，错答给 `miss_penalty = -1.0`；因 $r_0, r_1$ 均为 `{0,1,2,3}` 的满排列且 $c_1,c_2,c_3$ 均匀独立，任意时代下 4 个目标动作精确各占 25%。
- **Oracle 天花板实测（`calibrate_mirror_s_oracle`）**：`linear_ridge_ceiling = 0.3100`、`frozen_ro64_tanh_ceiling = 0.9995`、`nonlinear_oracle_ceiling = 1.0000`、`world_perm_max_diff = 0.0`。这说明 `mirror_s` 线性不可分，但一旦具备随机非线性投影 `tanh(W x + b)` 与线性读出拟合即存在近 `1.00` 天花板（专门对照纯空间规则与读出端的作用）。

### 2.2 三世界联合演化与交叉迁移协议

- **世界队列**：同步在 `mirror_s`（$T=1080$）、`mirror_a`（$T=2160$）与 `mirror_b`（$P=16, T=1800$）三条流上独立训练与盲测。
- **演化预算与筛选**：`train_seeds = (0, 1)`、`init_pop = 96`（采样标准差 `0.90`）、`evo_gens = 45` 代对偶秩效用 Adam-SNES（`pop_pairs = 16`, `birth_reps = 2`, $B = 330$；$\sigma: 0.35 \to 0.04$, $\text{lr}: 0.14 \to 0.03$, 权重衰退 `1e-4`）。演化后从 `("init_best", "evo_mid", "evo_best", "evo_center")` 仅凭 `DEV_WORLD_SEEDS`（`5101..5105` $\times 4$ 出生重复）择优，在 `EVAL_WORLD_SEEDS`（`5201..5220` $\times 4$）盲测，并跑完整 5/6 项因果控制、$N \in \{32,48,64,96,128\}$ 零样本扩容及 4 主臂的 `3×3` 跨世界零微调迁移矩阵（`cross_world_transfer`）。

---

## 3. 完整数学公式体系（严格对照源码核验）

全图包含 $V = P + N + A$ 个节点（感官 $S=[0,P)$、内部 $I=[P, P+N)$、动作 $M=[P+N, P+N+A)$），默认 $N=64$、编译上界 `MAX_P=64, MAX_N=128, MAX_A=8, MAX_G=8`。以下方程逐行核验自 [spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py) L37–798。

### 3.1 2D 圆柱坐标发育、黄金分割交错与高斯核属性插值

内部神经元赋予 2D 圆柱流形坐标 $(z_i, c_i) \in [0.02, 0.98] \times [0, 1)$（$S^1$ 环面周期角度）与圆柱度量距离：

$$
d_{\text{cyl}}(i, j; \Delta_z) = \sqrt{(z_i - z_j - \Delta_z)^2 + \min\!\big(|c_i - c_j|,\; 1 - |c_i - c_j|\big)^2 + 10^{-12}}
$$

对于 `blueprint` 模式（$G = 4$ 个有序轴向高斯核），首先由基因组 logits 生成严格有序核中心 $\mu_{z,0} < \dots < \mu_{z,3}$ 与环形分布 $\mu_{c,k} = k / G \pmod 1$；对于 `randpatch`（$G=6$）则在每个 `birth_seed` 上独立随机重抽 6 个斑块坐标及正态性质偏移：

$$
g_k = \operatorname{softmax}(g_{z})_k, \qquad \mu_{z, k} = 0.08 + 0.84\left(\sum_{q \le k} g_q - \frac{1}{2} g_k\right) \quad (k = 0,\dots,3)
$$

神经细胞物理落点由 **15% 确定性 Fibonacci 铺底网格**（$n_{\text{bg}} = \max(1, \operatorname{round}(0.15 N))$）与 **85% 最大余数配额高斯混合采样**（$n_{\text{fg}} = N - n_{\text{bg}}$）联合构成，并在存储下标前统一施加基于黄金比例 $\phi = 0.6180339887498949$ 的交错排序 $\pi_{\text{gold}} = \operatorname{argsort}(\{(i + 0.5)\phi \bmod 1\})$（确保 25% 连续切片损伤在圆柱全域空间均匀分布）：

$$
r_{k} = \sigma_{k}\sqrt{-2\ln\!\big(\max(10^{-6},\; 1 - 0.98 u_k)\big)}, \qquad z_{\text{fg}} = \operatorname{clip}\!\big(\mu_{z,k} + r_k\cos\theta_k,\; 0.02,\; 0.98\big), \qquad c_{\text{fg}} = \big(\mu_{c,k} + r_k\sin\theta_k\big) \bmod 1
$$

随后每个神经元 $i$ 依圆柱核权重由 $G$ 个发育原型模板平滑插值出局部属性（$\alpha_i \in [0.05, 0.99]$、$\eta_{\text{int}, i} \in [0, 1.50]$、$\eta_{\text{fat}, i} \in [0, 3.00]$），当 $k_{\text{inner}} \ge 2$ 时折算单微步泄露率使总衰变严格对齐宏观单拍：

$$
\pi_{ik} = \frac{\exp\!\left(-\dfrac{d_{\text{cyl}}(z_i, c_i; \mu_{z,k}, \mu_{c,k})^2}{2\sigma_k^2}\right)}{\sum_{q=0}^{G-1}(\cdot) + 10^{-8}}, \qquad \alpha_{\text{sub}, i} = 1 - \big(\max(10^{-5},\; 1 - \alpha_i)\big)^{1 / k_{\text{inner}}}
$$

### 3.2 空间局部概率连边、出口区截断与自环含入竞争邻域

对于空间模式（`blueprint` 与 `randpatch`），突触连接概率与竞争邻域掩码依各自坐标局域生成；仅 `uniform` 均匀对照恢复全区一致随机连接：

$$
p_{IS}(i) = \exp\!\left(-\frac{z_i^2}{2\sigma_s^2}\right), \qquad p_{\text{exit}}(i) = \exp\!\left(-\frac{(1 - z_i)^2}{2\sigma_m^2}\right), \qquad p_{II}(i,j) = \exp\!\left(-\frac{d_{\text{cyl}}(i, j; \Delta_z)^2}{2 r_{\text{loc}}^2}\right)
$$

$$
\text{comp\_mask}_{ij} = \mathbb{I}\big[d_{\text{cyl}}(i, j; 0) \le r_{\text{loc}}\big] \lor \delta_{ij}, \qquad \text{comp\_w}_{ij} = \frac{\text{comp\_mask}_{ij}}{\max\!\big(1, \sum_k \text{comp\_mask}_{ik}\big)}
$$

为防止无可用感知/运动通路，若全脑无 $I \leftarrow S$ 连边则令最靠近 $z=0$ 的节点满连全部输入；出口标志 $\text{exit}_i \in \{0, 1\}$ 在随机采样后强制保底激活轴向最靠后 $z_i$ 最大的 $\max(4, \lfloor N/8 \rfloor)$ 个节点，且仅允许出口区节点参与 `I<-M` 与 `M<-I` 接口。初始骨架 $W_{\text{init}}[blk]$ 按各自实际入度 $1/\sqrt{\deg}$ 初始化（注意 `W_init[M<-I] ≡ 0`），塑形读取采用出生固化的 `inv_d = 1 / deg`。

### 3.3 `k_inner=2` 微步竞赛、`u_bar` 均值侧抑制与动态疲劳

在每个宏观环境拍 $t$ 内（默认 `k_inner = 2`），感官与上一拍动作驱动在微步间保持恒定（含上一拍有界惊奇信号 $w_{\delta, i}\tanh(\delta_{t-1})$ 与静态偏置 $b_{\text{init},i}$），内部循环输入 $i_{\text{sum}}$ 沿连续微步态 `h_sub_last` 递归展开；每个微步施加局部均值侧抑制场 `u_bar`（注意：Route-B 此处采用线性的带符号加权均值而非无读出版的半波均方根！）与动态疲劳阈值 $\theta_i \in [0, 6.0]$，经整流双曲正切激活并受损毁掩码 `lm_i` 屏蔽：

$$
u^{(\tau)}_i = s_i + \sum_{j \in I} W_{\text{eff}}[i, j]\, h^{(\tau-1)}_j + m_i + w_{\delta, i}\tanh(\delta_{t-1}) + b_{\text{init}, i}, \qquad \bar{u}^{(\tau)}_i = \sum_{k \in I} \text{comp\_w}_{ik}\, u^{(\tau)}_k
$$

$$
u^{(\tau)}_{\text{net}, i} = u^{(\tau)}_i - \gamma_{\text{inh}}\,\bar{u}^{(\tau)}_i - \theta_i, \qquad h^{(\tau)}_i = \Big((1 - \alpha_{\text{sub}, i}) h^{(\tau-1)}_i + \alpha_{\text{sub}, i}\,\max\!\big(0,\; \tanh(u^{(\tau)}_{\text{net}, i})\big)\Big)\cdot \text{lm}_i
$$

（注：当 $u_k$ 围绕对称随机特征正负对称分布时，直接取均值 $\bar{u}_i$ 易发生正负抵消，实测限制了侧抑制竞争力度。）

### 3.4 保留特权 Q-TD 读出与零权重转置内部内星可塑性

当 $t > 0$ 且开启可塑性时，先利用**特权线性读出 `M<-I`** 计算期望价值 $V_t^{\text{cur}}$ 与动作价值 TD 误差 $\delta_t$（此处完全不回传读出权重矩阵 $W_{MI}^T$ 至内部节点）：

$$
Q^{\text{cur}}_{t,m} = \sum_{i \in I} W_{\text{eff}}[m, i]\, h_{t,i}, \qquad \delta_t = \operatorname{clip}\!\Big(r_{t-1} + \gamma \sum_m \pi^{\text{cur}}_{t,m} Q^{\text{cur}}_{t,m} + \gamma v_0 - \big(Q^{\text{prev}}_{a_{t-1}} + v_0\big),\; -3,\; 3\Big)
$$

$$
v_0 \leftarrow \operatorname{clip}(v_0 + v_{\text{lr}} \delta_t,\; -3,\; 3), \qquad \theta_i \leftarrow \operatorname{clip}\!\Big((1 - \lambda_\theta)\theta_i - \eta_{\text{fat}, i}\,\delta_t\, h_{t-1, i},\; 0,\; 6.0\Big)\cdot \text{lm}_i
$$

关键架构不对称出现在权重更新阶段——**内部边（`I<-S/I/M`）与读出边（`M<-I`）采取完全不同的更新律**（裁剪上限同为 $w_{\text{cap}} = 16.0$）：
- **内部边**：采用零回传纯局部三因子调制 $\text{td\_mod} = c_0 + \tanh(\delta_t)$、神经元步长 `step_i = lr_int_i * td_mod` 与局部突触后内星稳态收缩因子 `keep_inst_i`；
- **读出端 `M<-I`（特权捷径）**：直接使用全局共享大步长 $\eta_{MI}$ 与动作探索残差因果外积 `delta * prev_a * prev_h` 更新 `W_d_mi`，既不受内星收缩约束、也不用局部 `c_0` 混合：

$$
k_w = 1 - \min\!\big(0.99,\; \rho_0 |\tanh(\delta_t)|\big), \qquad k_{\text{inst}, i} = \frac{1}{1 + 0.25\,|\eta_{\text{int}, i}\,\text{td\_mod}_t|\, e_{\text{post}, i}}
$$

$$
W_{d, i v} \leftarrow \operatorname{clip}\!\Big(k_w\, k_{\text{inst}, i}\, W_{d, i v} + k_{\text{inst}, i}\,(\eta_{\text{int}, i}\,\text{td\_mod}_t)\, E_{iv}(t-1),\; -16,\; 16\Big) \cdot A^{\text{valid}}_{iv} \quad (i \in I)
$$

$$
W_{d, m i} \leftarrow \operatorname{clip}\!\Big(k_w\, W_{d, m i} + \eta_{MI}\, \big(\delta_t\, a_{t-1, m}\, h_{t-1, i}\big),\; -16,\; 16\Big) \cdot \text{exit}_i \quad (m \in M,\; i \in I)
$$

### 3.5 拍末局部资格迹与内星活跃积分轮转

在更新后读取 `Q_after` 并经排列等变 log-softmax + Gumbel-Max 采样 $a_t$ 后，内部神经元按各自时间常数 $\alpha_i$ 累积活跃积分 $e_{\text{post}, i}$ 与内部合法边资格迹 $E_{iv}$（`I<-I` 取最末微步态 `h_sub_last`，`I<-S/M` 取宏观输入）：

$$
k_{\text{tr}, i} = \begin{cases} 1 - \alpha_i, & \texttt{use\_trace}=\text{True} \\ 0, & \texttt{use\_trace}=\text{False} \end{cases}, \qquad e_{\text{post}, i}(t) = \big(k_{\text{tr}, i}\, e_{\text{post}, i}(t-1) + \alpha_i h_{t,i}\big)\cdot \text{lm}_i
$$

$$
E_{iv}(t) = \big(k_{\text{tr}, i}\, E_{iv}(t-1) + \alpha_i\, h_{t,i}\, \text{pre}_v(t)\big)\cdot A^{\text{valid}}_{iv}, \qquad \text{pre}_v(t) = \begin{cases} x_{t,p}, & v \in S \\ h^{(k_{\text{inner}}-1)}_v, & v \in I \\ a_{t-1,m}, & v \in M \end{cases}
$$

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 固定结构与优化超参数常数

| 常数名 | 取值 | 来源与用途 |
|---|---|---|
| `MAX_P`, `MAX_N`, `MAX_A`, `MAX_G` | `64`, `128`, `8`, `8` | [spatial_local_kernel.py](../../../experiments/genomic_agent/spatial_local_kernel.py) 编译期张量上界 |
| `DEFAULT_W_CAP`, `theta` range, `PHI_GOLD` | `16.0`, `[0, 6.0]`, `0.6180339887498949` | 塑料权重硬限幅 `16.0`、神经元疲劳阈值上限 `6.0`、黄金分割交错比例 |
| `DEFAULT_K_INNER`, `DEFAULT_NEURONS`, `SCALE_NEURONS` | `2`, `64`, `(32, 48, 64, 96, 128)` | 空间模型每拍内部展开 `2` 微步（`V2_Full_18` 保持 `1` 步） |
| `DEFAULT_TRAIN_SEEDS`, `INIT_POP`, `EVO_GENS`, `POP_PAIRS`, `BIRTH_REPS`, `EVAL_REPS` | `(0, 1)`, `96`, `45`, `16`, `2`, `4` | 训练批 $B = (1 + 32)\times 2 \times 5 = 330$；演化调度 $\sigma: 0.35\to 0.04$、$\text{lr}: 0.14\to 0.03$、`weight_decay=1e-4` |

### 4.2 全局共享基因部分（Route-B 空间 4 臂与均匀对照 `UniformNoSpace_Local`）

依据 [spatial_local_probe.py](../../../experiments/genomic_agent/spatial_local_probe.py)（L410–610）：

1. **均匀无空间对照 `UniformNoSpace_Local`（`17D`）完整基因表**：

| 维 | 变量名 | 初值中心 | 精确解码公式与有效域 | 说明 |
|---|---|---|---|---|
| `0` | `p_conn_uniform` | `-0.4` | $0.05 + 0.90\,\sigma(g_0) \in (0.05, 0.95)$ | 均匀随机 `I<-I` 连边率（无坐标依赖） |
| `1` | `gamma_inh` | `-0.5` | $1.20\,\sigma(g_1) \in (0, 1.20)$ | 全局均值侧抑制系数 |
| `2` | `is_IS` | `-0.2` | $3.00\,\sigma(g_2) \in (0, 3.00)$ | `I<-S` 出生标准差尺度 |
| `3` | `is_II` | `-0.5` | $3.00\,\sigma(g_3) \in (0, 3.00)$ | `I<-I` 出生标准差尺度 |
| `4` | `is_IM` | `-1.5` | $2.00\,\sigma(g_4) \in (0, 2.00)$ | `I<-M` 出生标准差尺度 |
| `5` | `is_b` | `-1.5` | $2.00\,\sigma(g_5) \in (0, 2.00)$ | 节点固有随机偏置标准差 |
| `6` | `w_delta_std` | `-1.5` | $2.00\,\sigma(g_6) \in (0, 2.00)$ | 惊奇反馈向量标准差 |
| `7` | `lr_mi` | `0.0` | $3.00\,\tanh(0.30\,g_7) \in (-3.00, 3.00)$ | 特权线性读出 `M<-I` 学率（严格零中心） |
| `8` | `c_0` | `-1.0` | $\sigma(g_8) \in (0, 1)$ | 内部纯局部赫布基线偏置 |
| `9` | `lambda_th` | `-2.0` | $0.15\,\sigma(g_9) \in (0, 0.15)$ | 疲劳阈值每拍自然衰减率 |
| `10` | `gamma` | `-0.5` | $0.90\,\sigma(g_{10}) \in (0, 0.90)$ | Q-TD 折扣因子 |
| `11` | `v_lr` | `-1.0` | $0.30\,\sigma(g_{11}) \in (0, 0.30)$ | 奖励基线 `v_0` 学率 |
| `12` | `rho_0` | `-2.0` | $0.02\,\sigma(g_{12}) \in (0, 0.02)$ | 惊奇软遗忘衰减系数 |
| `13` | `temp` | `-1.0` | $0.04 + 0.36\,\sigma(g_{13}) \in (0.04, 0.40)$ | 策略温度 |
| `14` | `uniform_alpha` | `0.2` | $0.05 + 0.94\,\sigma(g_{14}) \in (0.05, 0.99)$ | 全脑标量泄漏率 |
| `15` | `uniform_lr_int` | `-1.5` | $1.50\,\sigma(g_{15}) \in (0, 1.50)$ | 全脑统一非负内部学率 |
| `16` | `uniform_eta_fat` | `-1.2` | $3.00\,\sigma(g_{16}) \in (0, 3.00)$ | 全脑统一疲劳调节强度 |

2. **空间 4 臂头部全局基因段（`SpatialB_Blueprint_G4`, `SpatialA_RandPatch_G6`, `SpatialB_FrozenInternal`, `SpatialB_NoFatigue` 共有）**：

| 相对槽位 | 变量名 | 初值中心 | 精确解码公式与有效域 | 条件裁剪 / 存在性 |
|---|---|---|---|---|
| `0` | `sigma_s` | `-0.5` | $0.15 + 1.35\,\sigma(g) \in (0.15, 1.50)$ | 感官入口轴向带宽 |
| `1` | `sigma_m` | `-0.5` | $0.15 + 1.35\,\sigma(g) \in (0.15, 1.50)$ | 出口区轴向带宽 |
| `2` | `r_loc` | `-0.5` | $0.10 + 0.55\,\sigma(g) \in (0.10, 0.65)$ | 圆柱局部连边与竞争半径 |
| `3` | `drift_z` | `0.0` | $0.30\,\tanh(0.40\,g) \in (-0.30, 0.30)$ | `I<-I` 前向轴向漂移偏好 |
| `4` | `gamma_inh` | `-0.5` | $1.20\,\sigma(g) \in (0, 1.20)$ | 局部均值侧抑制强度 |
| `5..9` | `is_IS, is_II, is_IM, is_b, w_delta_std` | `-0.2, -0.5, -1.5, -1.5, -1.5` | 同上 `Uniform` `[3.0, 3.0, 2.0, 2.0, 2.0] * sigmoid` | 各区块初值噪声标度 |
| `10` | `lr_mi` | `0.0` | $3.00\,\tanh(0.30\,g) \in (-3.00, 3.00)$ | 特权读出层 `M<-I` 学率（零中心） |
| 条件槽 | `c_0` | `-1.0` | $\sigma(g) \in (0, 1)$ | **`SpatialB_FrozenInternal` 省略并置 `0`** |
| 条件槽 | `lambda_th` | `-2.0` | $0.15\,\sigma(g) \in (0, 0.15)$ | **`SpatialB_NoFatigue` 省略并置 `0`** |
| 末 4 槽 | `gamma, v_lr, rho_0, temp` | `-0.5, -1.0, -2.0, -1.0` | 同 `Uniform` 对应域 | 固定次序排在头部末尾 |

（据此：头部总长度在 `Blueprint_G4 / RandPatch_G6` 为 `17` 维；在 `FrozenInternal` 因省去 `c_0` 为 `16` 维；在 `NoFatigue` 因省去 `lambda_th` 为 `16` 维。）

### 4.3 空间尾部蓝图段与随机斑块段完整映射（补齐至 `41D / 36D / 25D`）

- **`SpatialB_Blueprint_G4`（`17 + 24 = 41D`）、`SpatialB_FrozenInternal`（`16 + 20 = 36D`）、`SpatialB_NoFatigue`（`16 + 20 = 36D`）有序 $G=4$ 蓝图尾部**：

| 尾部块（长度） | 初值中心 | 精确解码公式与物理范围 | 条件消融差异 |
|---|---|---|---|
| `kern_z_logits[0..3]` (`4`) | `[0.0, 0.0, 0.0, 0.0]` | $\operatorname{softmax}(g) \to$ 有序中心 $\mu_{z,k} \in (0.08, 0.92)$ | 始终存在（默认中心均布 `[0.185, 0.395, 0.605, 0.815]`） |
| `kern_sigma[0..3]` (`4`) | `[-0.7, -0.7, -0.7, -0.7]` | $0.10 + 0.45\,\sigma(g) \in (0.10, 0.55)$ | 始终存在（初始化约 `0.25`） |
| `kern_mix_logits[0..3]` (`4`) | `[0.0, 0.0, 0.0, 0.0]` | $\operatorname{softmax}(g) \to$ 前景 85% 神经元配额权重 | 始终存在 |
| `kern_alpha[0..3]` (`4`) | `[0.8, 0.3, -0.2, 0.5]` | $0.05 + 0.94\,\sigma(g) \in (0.05, 0.99)$ | 始终存在（初始化带轻度快慢尺度分化） |
| `kern_lr_int[0..3]` (`4`) | `[-1.5, -1.5, -1.5, -1.5]` | $1.50\,\sigma(g) \in (0, 1.50)$ | **`SpatialB_FrozenInternal` 省略并置全 `0.0`** |
| `kern_eta_fat[0..3]` (`4`) | `[-1.2, -1.2, -1.2, -1.2]` | $3.00\,\sigma(g) \in (0, 3.00)$ | **`SpatialB_NoFatigue` 省略并置全 `0.0`** |

- **`SpatialA_RandPatch_G6`（`17 + 8 = 25D`）随机出生斑块尾部**：在出生随机 6 斑块模板基础上用 8 维超参生成异质分布：
  - `17`: `patch_sigma`（初值 `-0.5`）$\to 0.10 + 0.45\,\sigma(g_{17}) \in (0.10, 0.55)$；
  - `18`: `dens_conc`（初值 `-0.8`）$\to 4.00\,\sigma(g_{18}) \in (0, 4.00)$（乘以标准正态随机权重形成配额 `mix_log`）；
  - `19..20`: `alpha_mu_logit` (`0.2` -> 恒等), `alpha_disp` (`0.0` -> $2.00\,\sigma(g_{20})$)；
  - `21..22`: `lr_int_mu_logit` (`-1.5` -> 恒等), `lr_int_disp` (`0.0` -> $2.00\,\sigma(g_{22})$)；
  - `23..24`: `eta_fat_mu_logit` (`-1.2` -> 恒等), `eta_fat_disp` (`0.0` -> $2.00\,\sigma(g_{24})$)。

- **参考基线 `V2_Full_18`（`18D`）**：完全对齐 [minimal-graph-v2-litmus.md](minimal-graph-v2-litmus.md) §4.2 的 18 维对称回传 Q-TD 方案，通过 `init_v2_compact_batch`（L2 常驻核形式）并跑比较。

---

## 5. 核心实测结果、消融控制与诚实边界

以下数值均直接提取并程序化核验自 [spatial_local_probe_20seed.json](../../evidence/spatial-readout-free-v1/spatial_local_probe_20seed.json)（总耗墙钟 `513.11 s`，`mirror_s 126.36 s`、`mirror_a 190.26 s`、`mirror_b 192.73 s`）。

### 5.1 硬件预检、Oracle 门禁与 L2 核加速成果

- **核属性与 L2 加速**：全融合 `P16_N64_A4` 编译属性为 `num_regs = 96`、`shared_bytes = 3248`、`local_spill_bytes = 176`（详见 [spatial-readout-free-v1/README.md](../../evidence/spatial-readout-free-v1/README.md) L18）；在 `T=1800, k_inner=2, B=330` 下单代从分步核的 `1.3657 s/gen` 压缩至 `0.1828 s/gen`（实跑探针 `0.2121 s/gen`，加速约 **`6.4×`**）；
- **数值等价与严格等变**：三模式（`blueprint/randpatch/uniform`）`step_parity <= 3.28e-7`、`rollout_vs_pytorch logits <= 2.24e-8`、`chunk3_vs_chunk1_diff = 0.0`；全臂训练前与训练后 `dual_perm_trained` 均严格 `0.0`、`act_mismatches = 0`。

### 5.2 三世界 × 六臂隔离盲测全表（`n=20 × 4`，2 种子均值）

| 世界 (`T`) | 实验臂 (`dim`) | `overall_return` [95% Boot CI] ↑ | `commit_acc` [95% Boot CI] ↑ | `e0` / `e1` | `post` | `rev4` / `rev8` | `act` / `jac` / `th` | `SNR` (`e0/e1`) | `N32 -> N128` (`commit_acc`) |
|---|---|---|---|---|---|---|---|---|---|
| **`mirror_s`** (`1080`) | **`V2_Full_18`** (`18`) | **`+0.0628 [+0.0507, +0.0744]`** | **`0.5314 [0.5253, 0.5372]`** | `0.6176 / 0.6520` | **`0.5526`** | `0.1422 / 0.1938` | `0.999 / 1.000 / 0.000` | **`1.71 / 1.83×`** | `0.5287 -> 0.5407` |
| | `SpatialB_NoFatigue` (`36`) | `-0.1093 [-0.1200, -0.0968]` | `0.4453 [0.4400, 0.4516]` | `0.4880 / 0.4869` | `0.4444` | `0.1344 / 0.1523` | `0.714 / 0.999 / 0.000` | `1.05 / 1.05×` | `0.4413 -> 0.4494` |
| | `SpatialB_Blueprint_G4` (`41`) | `-0.1127 [-0.1223, -0.1023]` | `0.4437 [0.4389, 0.4489]` | `0.5471 / 0.4838` | `0.4260` | `0.1719 / 0.1727` | `0.560 / 0.994 / 1.067` | `1.03 / 1.03×` | `0.4335 -> 0.4469` |
| | `UniformNoSpace_Local` (`17`) | `-0.1148 [-0.1280, -0.1003]` | `0.4426 [0.4360, 0.4499]` | `0.5334 / 0.4632` | `0.4283` | **`0.2031 / 0.2047`** | `0.542 / 0.990 / 0.680` | `1.06 / 1.05×` | `0.4387 -> 0.4445` |
| | `SpatialB_FrozenInternal` (`36`) | `-0.1193 [-0.1286, -0.1090]` | `0.4403 [0.4357, 0.4455]` | `0.5459 / 0.4839` | `0.4206` | `0.1500 / 0.1883` | `0.551 / 0.998 / 0.543` | `1.00 / 1.00×` | `0.4316 -> 0.4493` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.1216 [-0.1313, -0.1117]` | `0.4392 [0.4344, 0.4442]` | `0.5096 / 0.4819` | `0.4296` | `0.1750 / 0.1828` | `0.526 / 0.996 / 0.774` | `1.02 / 1.02×` | `0.4285 -> 0.4468` |
| **`mirror_a`** (`2160`) | **`V2_Full_18`** (`18`) | **`+0.0588`** | **`0.6324`** | `0.6914 / 0.8346` | **`0.6752`** | **`0.2328 / 0.3078`** | `0.988 / 1.000 / 0.000` | — | `0.5739 -> 0.6610` |
| | `SpatialB_NoFatigue` (`36`) | `-0.0122` | `0.4725` | `0.5084 / 0.4792` | `0.4703` | `0.1969 / 0.2469` | `0.665 / 0.978 / 0.000` | — | `0.4756 -> 0.4743` |
| | `SpatialB_Blueprint_G4` (`41`) | `-0.0132` | `0.4703` | `0.5042 / 0.5049` | `0.4736` | `0.2062 / 0.2422` | `0.668 / 0.960 / 0.078` | — | `0.4625 -> 0.4682` |
| | `UniformNoSpace_Local` (`17`) | `-0.0144` | `0.4676` | `0.5202 / 0.4887` | `0.4678` | `0.2141 / 0.2641` | `0.789 / 0.986 / 0.044` | — | `0.4707 -> 0.4680` |
| | `SpatialB_FrozenInternal` (`36`) | `-0.0148` | `0.4668` | `0.5143 / 0.5077` | `0.4668` | `0.2219 / 0.2555` | `0.759 / 0.960 / 0.087` | — | `0.4640 -> 0.4698` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.0179` | `0.4598` | `0.4902 / 0.4981` | `0.4584` | `0.2266 / 0.2758` | `0.855 / 0.963 / 0.035` | — | `0.4638 -> 0.4568` |
| **`mirror_b`** (`1800`) | **`V2_Full_18`** (`18`) | **`+0.5951`** | **`0.7976`** | **`0.9848 / 0.9914`** | **`0.8077`** | **`0.2750 / 0.3250`** | `0.997 / 1.000 / 0.000` | **`2.26 / 1.82×`** | `0.7801 -> 0.8063` |
| | **`UniformNoSpace_Local`** (`17`) | **`+0.0249`** | **`0.5124`** | `0.5383 / 0.5347` | `0.5115` | `0.2453 / 0.2773` | `0.404 / 0.906 / 1.278` | `1.01 / 1.00×` | `0.5041 -> 0.5195` |
| | `SpatialB_FrozenInternal` (`36`) | `+0.0092` | `0.5046` | `0.5244 / 0.5284` | `0.5048` | `0.2266 / 0.2609` | `0.581 / 0.997 / 0.709` | `1.00 / 0.99×` | `0.4979 -> 0.5116` |
| | `SpatialB_Blueprint_G4` (`41`) | `+0.0026` | `0.5013` | `0.5114 / 0.5243` | `0.5014` | `0.2437 / 0.2758` | `0.581 / 0.982 / 1.198` | `1.00 / 1.00×` | `0.4973 -> 0.5034` |
| | `SpatialA_RandPatch_G6` (`25`) | `-0.0109` | `0.4946` | `0.5050 / 0.5089` | `0.4941` | `0.2391 / 0.2672` | `0.825 / 0.989 / 0.426` | `1.00 / 0.99×` | `0.4904 -> 0.4968` |
| | `SpatialB_NoFatigue` (`36`) | `-0.0123` | `0.4938` | `0.4935 / 0.5074` | `0.4953` | `0.2516 / 0.2727` | `0.935 / 0.997 / 0.000` | `0.99 / 0.99×` | `0.4918 -> 0.4909` |

（注：`mirror_a / mirror_b` 上的 45 代与 60 代基准分种子明细：`mirror_s` 下 `SpatialB_Blueprint_G4` 两粒种子为 `0.4423, 0.4450`，`V2_Full_18` 为 `0.4718, 0.5911`；`mirror_b` 下 `SpatialB_Blueprint_G4` 仅 `0.5003, 0.5023`，`UniformNoSpace_Local` 为 `0.5095, 0.5154`。）

### 5.3 四大证伪与负面诊断结论（配对检验 + 因果控制）

1. **核心证伪——`SpatialB_FrozenInternal` 全世界统计打平（甚至 `mirror_b` 微幅反超），揭穿特权 `W_MI` 拐杖**：
   - `SpatialB_Blueprint_G4` vs `SpatialB_FrozenInternal`：在 `mirror_s` 差值 `+0.00667 ov`（$p_{\text{exact}} = 0.2007$, $p_{\text{holm}} = 0.8027$）、`mirror_a` 差值 `+0.00156 ov`（$p_{\text{holm}} = 0.3782$）、`mirror_b` 差值 **`-0.00658 ov`**（`Blueprint` 反落后于物理冻结全部内部学习率组！$p_{\text{holm}} = 0.0762$）。
   - 查看诊断表可见原因：`SpatialB_Blueprint_G4` 的内部边缘只变动 `wd_is_rms = 0.47–1.22`、`SNR = 1.003–1.028×`（与冻结组 `1.00×` 无异）、`era0_era1_active_jaccard = 0.960–0.994`（几乎全脑无分化），而读出端 `wd_mi_rms` 却高达 **`5.98–7.54`**——演化直接把全部学习压进特权 `W_MI`（解码 `lr_mi ≈ 1.51..2.11`），完全放弃协调高维局部内部塑性！
2. **反超与空间局部消融分化**：
   - 在 `mirror_b` 上，非空间均匀对照 **`UniformNoSpace_Local` 显著反超 `SpatialB_Blueprint_G4`**（`ov +0.02235, acc +0.01117, dz = +1.54, p_holm = 4.4e-5`）与 `SpatialA_RandPatch_G6`（`p_holm = 1.6e-5`），因为在保留特权 `W_MI` 与缺乏自适应缩放的情况下，均匀连通的全局高维随机投影更利于浅层线性读出直接拟合；
   - 蓝图内部对照间，`SpatialB_Blueprint_G4` 仅在 `mirror_a`（`+0.00465 ov, p_holm = 0.0260`）与 `mirror_b`（`+0.01344 ov, p_holm = 0.0018`）优于随机斑块 `SpatialA_RandPatch_G6`，在 `mirror_b` 优于无疲劳 `SpatialB_NoFatigue`（`+0.01491 ov, p_holm = 0.0022`），但三者绝对分仍全被 `V2_Full_18` 拉开巨大鸿沟（`mirror_s -0.1755 ov, p_holm=1.6e-5`、`mirror_b -0.5926 ov, p_holm=1.6e-5`）。
3. **跨世界零微调迁移矩阵（`cross_world_transfer`）**：所有 3 个 `spatial` 组从 `mirror_s` 迁往 `mirror_b` 或逆向迁回 `mirror_s` 均在 `0.40–0.49` 左右徘徊（而 `SpatialA` 从 `mirror_a` 迁 `mirror_s` 直接跌回 `0.2491` 盲猜线）。
4. **`omit_sensory` 照妖对比与阴性控制**：
   - 三世界全部 6 臂在 `no_plasticity`（`0.2484–0.2496`）、`shuffled_reward`（`0.2390–0.2568`）、`tax_neg005`（浮动 `< 0.004`）、`lesion_25pct`（黄金交错布局稳定抗损伤）及 `dual_perm_trained == 0.0` 全面过关；
   - **`omit_sensory` 直接映照世界设计质量**：在严密 4 动作均衡的 **`mirror_s`** 中，闭眼全零输入下全员精准落到 **`0.2479–0.2490`**；而在非满秩 **`mirror_a`**（`0.3948–0.4527`）与 **`mirror_b`**（`0.3484–0.4895`）中，智能体仍能通过学习时代内 `W_MI` 动作偏置轻松拿下 35%–49%。

### 5.4 诚实边界诊断（导向 Part II 无读出重构）

本轮确立了两条决定性设计结论：(1) **必须物理切除独立特权读出层 `W_MI` 与独立 `Q-TD` 头**，迫使神经组织内部通过纯局域信号形成输入特征重构与输出竞争；(2) **必须升级竞争场与自适应步长**：用尺度不变的正半波均方根抑制 `u_rms_pos` 替代易正负相消的线性均值抑制 `u_bar`，并为纯局部边引入无动量 `Edge-RMS` 步长自标定，构成了下一篇文档 [readout-free-tissue.md](readout-free-tissue.md) 的核心突破。

---

## 6. 完整可复现命令与验证门禁

1. **纯 FP32 L2 融合 NVRTC 内核自检（含步骤/全长等价、`0.0` 双置换、$\mu$P 与速度测量）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_kernel --verify --device cuda
   ```
2. **Oracle 标定、数据流等价性与 1 代冒烟预检**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --preflight --device cuda
   ```
3. **三世界 × 6 臂 × 2 种子完整盲测复现（RTX 4060 Ti FP32，~`513 s`；脚本默认无需传 `--run`）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --device cuda --worlds mirror_s,mirror_a,mirror_b --seeds 0,1 --evo-gens 45 --init-pop 96 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --neurons 64 --no-resume --out data/spatial-local-probe/spatial_local_probe_20seed.json --ckpt data/spatial-local-probe/spatial_local_probe_ckpt.pt
   ```
4. **文档相对路径与链接检查**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py
   ```
