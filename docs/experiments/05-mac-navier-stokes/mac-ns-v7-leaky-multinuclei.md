# V7 膜电位记忆（15D）、固定点阵多核团（51D）与分卡 NVRTC 内核（`V7-Leaky / MultiNuclei` / 2026-12）

## 1. 实验定位、研究问题与源码映射

本文档记录在基础 14D 纯五核心（参见 [mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md)）于单拍脉冲 `mirror_a4`（`--input-mode pulse`）实测揭露两大动力学与结构死结后，构建的两条渐进纯净扩展与一套分卡零漂移 CUDA 工程体系：
1. **`mac_v7_leaky`（`--mem-mode leaky`, 15D）**：针对无膜记忆神经元在 `11.5` 跳半波连乘 $\max(0, \mathbf{v}_i\cdot\mathbf{u}_{j\to i})$ 下脉冲衰减归零及资格迹衰减率 $\lambda_e$ 死绑内部微步数 $D$ 的问题，引入**纯泄漏膜电位** $u_i^+$（零稳态阈值 $\theta_i$、零 `h_target`）并将资格迹改按**外拍时间常数 $\lambda_{e,\text{tick}} / D$ 实时解耦**。
2. **`mac_v7_leaky_mn`（`--mem-mode leaky --spatial-mode multinuclei`, 51D）**：针对纯随机均匀撒点缺乏脑区分化能力、前景聚集区会抽空其它体素空间的问题，恢复并净化为**“`6×6×6=216` 确定性固定间距背景点阵 + `G=3` 封闭盒高斯核团（`552` 前景节点）+ 全 `7` 项逐神经元特性原空间 RBF 平滑凸插值”**，总维度 $15 + 3\times 12 = 51\text{D}$。
3. **硬件架构分卡优化后端**：针对 RTX 4060 Ti（`sm_89`，34 SM / Windows WDDM）与 RTX PRO 6000 Blackwell（`sm_120`，188 SM / Linux）的内存与波次特性差异，独立拆分优化 NVRTC 内核模块，并保持纯 FP32（`allow_tf32=False`）数学精确一致（实测与 `legacy` 内核逐位对比 `max|dh| = 0.000e+00`）。

**源码与档案精确映射**：
- 核心联合演化引擎与多模式定义：[mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py)（覆盖 `14D / 15D / 51D` 编解码、多核团生成与 RBF 插值、PyTorch 参考步进及全套预检/训练/盲测管线）
- RTX 4060 Ti（`sm_89`）优化 NVRTC 引擎：[mac_ns_v7_kernel_sm89.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm89.py)（精确 2 切片 $q_{\text{io}}$ 谱投影、无 bank 冲突填充共享内存、片上 `sh_adv_x/y`、`PER_NEURON_PARAMS` L1 只读加载及 WDDM 防 TDR 分块策略）
- RTX PRO 6000（`sm_120`）调度后端：[mac_ns_v7_kernel_sm120.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm120.py)（全周期 `chunk_trials=3600`、`bt_candidates=(384,256,512)` 与 3 种子并行波次填满策略）
- 网格预表向量化与世界流前置模块：[mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)（`_build_p2g16_csr_tables` GPU `scatter_add_`、端口均壁广播与 GPU `_build_g2p16_precomp_f4`）与 [mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)
- 离线 CPU 回归单测：[test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)（含第 9 项 `test_v7_leaky_multinuclei_geometry_and_degeneracy` 检验 `6³` 格点、反射边界、`0.0` 退化与 CPU 双端等变）
- 本地实测产物：`data/mac-ns-fluid/pulse_runs/ns_mac_v7_leaky_mirror_a4_pulse_results.json`（`V7-Leaky 15D` 3 种子全量盲测）、`data/mac-ns-fluid/pulse_runs/ns_mac_v7_leaky_mn_mirror_a4_pulse_results.json`（`V7-Leaky-MultiNuclei 51D` 3 种子全量盲测）及各自 `s{0,1,2}.pt` 检查点（留存 `data/`，暂不入库 `docs/evidence/`）
- 关联文档：[mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md)、[docs/design.md](../../design.md)、[docs/graph-parameter-terms.md](../../graph-parameter-terms.md)

---

## 2. 任务协议与硬件分卡零漂移优化架构

### 2.1 `mirror_a4` + `--input-mode pulse` 协议
- 任务世界仍为严格 4 动作平衡且奇偶隔离的 `BalancedTemporalJoint4World`（`P=16, A=4, era_lengths=(1200,1200,1200), delay_choices=(1,2), noise_std=0.02`，详见 [mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md) 第 2 节）。
- 强制 `--input-mode pulse`：仅在每外拍首个微步 $\tau=0$ 向感知壁注入信号 $\mathbf{x}_k$ 与虚空源汇 $q_S$，后续微步 $\tau \in \{1,\dots,D-1\}$ 感官端恒零，彻底消除持续重复灌入信号对长程时间动力学与深度传播的替代效应。

### 2.2 分卡零漂移 NVRTC 数学等效优化（`sm89` / `sm120`）与向量化建表
在不改变任何 IEEE FP32 算术结果（无 fast-math、不放宽约束）的前提下，[mac_ns_v7_kernel_sm89.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm89.py) 与 [mac_ns_v7_kernel_sm120.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm120.py) 联合 [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py) 完成四项工程升级：
1. **精确 2 切片 `(ix=0, 15)` $q_{\text{io}}$ 谱投影**：利用所有感知端口位于 $x=0$（体心 `ix=0`）、动作端口位于 $x=1$（体心 `ix=15`）且内部 $1 \le i_x \le 14$ 的 $q_{\text{io}}$ 恒为零（运行时以 `io_walls_only` 严格断言，非壁面自动回落 `legacy`）这一代数恒等式，直接以 2D 变换接 1D 常量向量线性组合 `c_dct2_col0 * q0 + c_dct2_col15 * q15` 计算 3D $\hat{q}_{\text{io}}$；微步循环内部完全免除第 $f=3$ 场（`p_grid`）正反变换，仅当分块最末步（`need_p`）重建压强采样供诊断使用。
2. **无 Bank 冲突 SMEM 填充与片上平流缓存**：将每个 $16^3$ 速度场按 `PAD_X = 272`、`PAD_FIELD = 4356` 步距对齐（保持 16 字节 `float4` 向量访存，同时彻底消除 `x_fwd/x_inv` 3 路冲突与 `y_fwd/y_inv` 2 路冲突）；平流中间体 `sh_adv_x` / `sh_adv_y` 直接驻留动态共享内存，削减 `2/3` 全局 `g_adv_xy` 显存往返。
3. **分卡线程块与调度参数调优**：
   - `sm89`（RTX 4060 Ti，Windows）：优选 `bt_candidates = (512, 384, 256)` 与自适应防 WDDM 2 秒 TDR 分块 `suggest_sm89_chunk_trials(max_d_ticks)`（`D <= 16 -> 24`, `D <= 48 -> 12`, `D > 48 -> 10`）；
   - `sm120`（RTX PRO 6000 Blackwell，Linux）：无 WDDM TDR 限制，优选 `bt_candidates = (384, 256, 512)`（精确对齐 `768 = 2 × 384` 循环与单块波次调度），提供全生命周期单次启动 `suggest_sm120_chunk_trials(total_ticks=3600)` 与 `recommended_sm120_parallel_seeds() = 3`（多核并发填满 188 SM）。
4. **纯向量化流构建与 $16^3$ GPU 建表（实测提速）**：
   - `build_v7_stream` 对 `mirror_a4` 状态机预扫描后执行单次批处理张量收集：本机 RTX 4060 Ti 实测 `[101..404]` `3600` 步全流构造耗时由逐拍 `step` 循环的 **`0.9002 s` 降至 `0.2791 s`（`3.23×`，`obs_diff = 0.0`）**；
   - `_build_p2g16_csr_tables` 与 `_build_g2p16_precomp_f4` 在 [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py) 中全量改用纯 GPU `scatter_add_` / bitcast 与同构墙壁广播（`U=192` 含首次 CUDA 热身测得 `159.90 ms`）；
   - 本机 RTX 4060 Ti 上相同工作负载（`15D`, `B=768, 100 ticks, D=20`）纯 rollout 耗时由 `legacy` 的 **`1.645 s` 降至 `sm89` 的 `1.426 s`（`1.154×` 加速，与 `legacy` 输出零漂移）**。

---

## 3. 完整数学公式体系（严格对照源码核验）

全部公式严格核对自 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) 的 `decode_v7_genome`、`_sample_multinuclei_pos_mid_u`、`_interpolate_multinuclei_params` 与 `run_mac_v7_rollout_torch`。除以下新增/展开项外，未改动之 Chorin $16^3$ 散度投影、单位方向中层体力、`S/M` 虚空源汇、唯一正值胜出读出与 RPE 基线更新方程均与 [mac-ns-v7-pure-ns.md](mac-ns-v7-pure-ns.md) 第 3 节完全一致。

### 3.1 `V7-Leaky`（15D）：纯泄漏膜电位与微步实时解耦资格迹

在 `mem_mode = "leaky"` 下，为每颗神经元增加纯粹的一阶膜电位遗忘/整合状态 $u_i$（初始 $u_i(0) = 0$，绝无任何自适应偏置 $\theta_i$ 或活动靶标 `h_target`）：

$$
z_i = \sum_{r=0}^{7} W_{ir}\, g_{j_r \to i}\, h_{\text{nb}(i,r)}, \qquad u_i^+ = (1 - \lambda_{u,i})\, u_i + z_i, \qquad h_i^+ = \max\!\left(0,\, \tanh(a_{\text{act},i}\, u_i^+)\right)
$$

运动端口读出同步使用积分后的膜电位状态 $z_{\text{mot},a} = u^+_{N_{\text{mid}}+a}$（唯一正值最大胜出读出逻辑不变）。在 15D 均匀模式下，全局共享 $\lambda_u = \sigma(g_4) \in (0, 1)$；当 $\lambda_u \to 1$ 时，$u_i^+ \to z_i$ 严格退化至 14D 无膜记忆模型。

同时，为使资格迹半衰期摆脱内部展开微步数 $D$ 的倍增扭曲，将基因解码的物理对象改为外拍级更新率 $\lambda_{e,\text{tick}} \in (0, 1)$，并按微步深度实时折算：

$$
\lambda_e = \frac{\lambda_{e,\text{tick}}}{D}, \qquad e_{ir}^+ = (1 - \lambda_e)\, e_{ir} + \lambda_e\, h_i^+\!\left(g_{j_r \to i}\, h_{\text{nb}(i,r)}\right)
$$

### 3.2 `V7-Leaky-MultiNuclei`（51D）：$6\times 6\times 6$ 固定间距背景点阵 + $G=3$ 高斯核团拓扑

在 `spatial_mode = "multinuclei"`（强制要求 `mem_mode = "leaky"`）下，保持总神经元数 $N_{\text{mid}} = 768,\, A = 4,\, N_{\text{tis}} = 772$ 与 $K_{\text{syn}} = 8$ 纯欧氏局部邻域（零 `S -> M` 直连）不变，空间分布拆分为“**刚性立方背景 + 可进化立体核团**”：
1. **固定间距立方背景点阵（$N_{\text{bg}} = 6^3 = 216$，占 $28.125\%$）**：前 `216` 个中间节点确定性摆放在均匀网格点中心（相邻轴向间距恒为 $1/6$），保证封闭盒全域任意位置（尤其远离核团的接力走廊与边界附近）永不出现结构空洞：
   $$
   \mathbf{x}_{\text{bg}}(i_x, i_y, i_z) = \left(\frac{i_x + 0.5}{6},\; \frac{i_y + 0.5}{6},\; \frac{i_z + 0.5}{6}\right), \qquad i_x, i_y, i_z \in \{0,1,2,3,4,5\}
   $$
2. **$G = 3$ 封闭盒高斯核团与最大余数配额（$N_{\text{fg}} = 552$，占 $71.875\%$）**：每个核团 $g \in \{1,2,3\}$ 拥有中心坐标 $\boldsymbol{\mu}_g = \sigma(\mathbf{g}_{\mu,g}) \in (0,1)^3$、径向尺度 $\sigma_g = \exp(g_{\sigma,g}) > 0$ 与对数混比 $w_{\text{mix},g} = \exp(g_{w,g}) > 0$。第 0 代初始化时将种群每个个体的 $\boldsymbol{\mu}_g$ 独立随机均匀撒在 $[0.1, 0.9]^3$，不做人为功能分区先验硬编码。前景名额配分 $\mathbf{q} = (q_1, q_2, q_3)$ 按 $\mathbf{p} = \operatorname{softmax}(g_{w,1..3})$ 对 `552` 取整余数递补，并采用封闭盒镜像反射算子 $\mathcal{R}$ 将越界坐标严格弹回 $[0, 1]^3$：
   $$
   \tilde{\mathbf{x}}_m = \boldsymbol{\mu}_{g(m)} + \sigma_{g(m)}\,\boldsymbol{\epsilon}_m,\quad \boldsymbol{\epsilon}_m \sim \mathcal{N}(\mathbf{0}, I_3), \qquad \mathbf{x}_m = \mathcal{R}(\tilde{\mathbf{x}}_m) = 1 - \left|(\tilde{\mathbf{x}}_m \bmod 2) - 1\right|
   $$

### 3.3 全 7 项神经元特性原基因空间 RBF 凸插值与 L1 只读打包

为使核团不仅能聚拢空间密度、而且能够分化出快慢结合的功能亚群，将涉及神经生理与可塑性全部 **7 个逐神经元特性**（原始无界基因向量 $\mathbf{r} = [g_{\sigma_{w0}},\, g_{a_{\text{act}}},\, g_{c_f},\, g_{\lambda_u},\, g_{\eta_w},\, g_{\lambda_{e,\text{tick}}},\, g_{\lambda_w}] \in \mathbb{R}^7$）按所有 $N_{\text{tis}} = 772$ 个激活神经元坐标 $\mathbf{x}_i \in [0, 1]^3$ 做高斯径向基平滑插值（背景权重固定为基准值 $w_{\text{bg}} = 1$）：

$$
w_{ig} = w_{\text{mix},g}\exp\!\left(-\frac{\|\mathbf{x}_i - \boldsymbol{\mu}_g\|_2^2}{2\sigma_g^2}\right), \qquad \pi_{ig} = \frac{w_{ig}}{1 + \sum_{g'=1}^{3} w_{ig'}} \in (0, 1)
$$

$$
\mathbf{r}_i = \mathbf{r}_{\text{bg}} + \sum_{g=1}^{3} \pi_{ig}\left(\mathbf{r}_g - \mathbf{r}_{\text{bg}}\right) \in \mathbb{R}^7
$$

再按各自标度解码为神经元 $i$ 专属参数：$\sigma_{w0,i} = \exp(r_{i,0})$（生成 $W_{ir}(0) = \sigma_{w0,i}\, zw_{ir}$）、$a_{\text{act},i} = \exp(r_{i,1})$、$c_{f,i} = r_{i,2}$、$\lambda_{u,i} = \sigma(r_{i,3})$、$\eta_{w,i} = \exp(r_{i,4})$、$\lambda_{e,i} = \sigma(r_{i,5})/D$、$\lambda_{w,i} = \sigma(r_{i,6})$。该差分写作代数上严格等同凸组合 $\pi_{i,0}\mathbf{r}_{\text{bg}} + \sum_g \pi_{ig}\mathbf{r}_g$，且确保当核团 7 参基因等于背景时差分严格为零、与 15D 标量核计算输出呈现 **`0.0` 逐位精确退化等价**。工程上将展开后的逐神经元参数打包成全局 L1 只读 `__ldg` 张量 `n_p4_b (B, 772, 4)` 与 `n_p2_b (B, 772, 2)`，**不增加任何动态共享内存开销**（依然维持单 SM `<= 94 KB` 驻留），中层体力门控 `sh_has_push` 取 `max_i |c_{f,i}| != 0`。

---

## 4. 完整基因 / 超参数编码解码全表

### 4.1 `V7-Leaky` 15D 基础基因组（`0..14`，亦作 `51D` 全局 + 背景基准）

15D 划分为 `V7_LEAKY_BLOCKS = (slice(0,5), slice(5,11), slice(11,15))`。星号（`*`）标出同时属于核团 7 项逐神经元特征的维度集合 `V7_MN_BG7_IDX = (1, 2, 3, 4, 11, 12, 14)`：

| 维 | 块 | 基因标识符 | 物理/算法语义 | 初始中心 $c$（物理值） | $\sigma_{\text{init}}$ | 源码精确解码公式（`decode_v7_genome`） |
|---:|:---:|---|---|---:|---:|---|
| 0 | B0 | `d_ticks` | 每外拍物理展开微步数 $D$ | $\ln(20.0) \approx 2.995732$ ($20$) | $0.45$ | $D = \operatorname{int32}(\operatorname{clamp}(\operatorname{round}(e^{g_0}),\, 1,\, 10^6))$ |
| 1* | B0 | `sigma_w0` | 背景出生高斯权重标准差 $\sigma_{w0}$ | $\ln(4.50) \approx 1.504077$ ($4.50$) | $0.45$ | $\sigma_{w0} = e^{g_1}$ |
| 2* | B0 | `a_act` | 背景激活斜率增益 $a_{\text{act}}$ | $\ln(3.50) \approx 1.252763$ ($3.50$) | $0.45$ | $a_{\text{act}} = e^{g_2}$ |
| 3* | B0 | `c_f` | 背景中层单位方向体推力 $c_f$ | $8.00$ ($+8.00$) | $4.00$ | $c_f = g_3$（无界恒等） |
| **4*** | **B0** | **`lam_u`** | **（V7-Leaky 新增）膜电位泄漏率 $\lambda_u$** | $\operatorname{logit}(0.25) \approx -1.098612$ ($0.25$) | $0.45$ | $\lambda_u = \sigma(g_4)$（$u^+ = (1-\lambda_u)u + z$） |
| 5 | B1 | `dt` | 全局 Chorin 物理步长 $\Delta t$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $0.45$ | $\Delta t = e^{g_5}$ |
| 6 | B1 | `mu_visc` | 隐式谱粘性系数 $\mu_{\text{visc}}$ | $\ln(0.005) \approx -5.298317$ ($0.005$) | $0.45$ | $\mu_{\text{visc}} = e^{g_6}$ |
| 7 | B1 | `nu` | 流体线性阻尼率 $\nu$ | $\ln(1.50) \approx 0.405465$ ($1.50$) | $0.45$ | $\nu = e^{g_7}$ |
| 8 | B1 | `c_io_s_pos` | 感知正信号虚空源汇强度 | $25.00$ ($+25.00$) | $12.00$ | $c_{\text{io},s}^+ = g_8$ |
| 9 | B1 | `c_io_s_neg` | 感知负信号虚空源汇强度 | $-12.00$ ($-12.00$) | $8.00$ | $c_{\text{io},s}^- = g_9$ |
| 10 | B1 | `c_io_m` | 动作正激活虚空源汇强度 | $-6.00$ ($-6.00$) | $4.00$ | $c_{\text{io},m} = g_{10}$ |
| 11* | B2 | `eta_w` | 背景三因子学习率 $\eta_w$ | $\ln(0.05) \approx -2.995732$ ($0.05$) | $0.45$ | $\eta_w = e^{g_{11}}$ |
| **12*** | **B2** | **`lam_e_tick`** | **（改按外拍时间解耦）资格迹外拍率** | $\operatorname{logit}(0.20) \approx -1.386294$ ($0.20$) | $0.45$ | $\lambda_{e,\text{tick}} = \sigma(g_{12}),\quad \lambda_e = \lambda_{e,\text{tick}} / D$ |
| 13 | B2 | `lam_r` | 奖赏基线 $\bar{r}$ EMA 率 | $\operatorname{logit}(0.06) \approx -2.751535$ ($0.06$) | $0.45$ | $\lambda_r = \sigma(g_{13})$ |
| 14* | B2 | `lam_w` | 背景权重遗忘衰减率 $\lambda_w$ | $\operatorname{logit}(0.005) \approx -5.293305$ ($0.005$) | $0.45$ | $\lambda_w = \sigma(g_{14})$ |

### 4.2 `V7-Leaky-MultiNuclei` 51D 核团扩展维（`15..50` 共 6 块）

`51D` 在 `0..14` 之上为每个高斯核团 $g \in \{0, 1, 2\}$ 附加独立连锁块（`slice(15,27)`, `slice(27,39)`, `slice(39,51)`），每核占 `V7_MN_NUC_DIM = 12` 维（起始偏移 `off = 15 + 12*g`）：

| 相对偏移 | 标识符 | 物理语义 | 第 0 代初始化方式与中心 | 源码精确解码 |
|---:|---|---|---|---|
| `off + 0..2` | `nuc_{g}_mu_{x,y,z}` | 核团 3D 空间中心 $\boldsymbol{\mu}_g$ | 中心向量记 $0$；`sample_v7_init_population` 独立采样 $\mu \sim \mathcal{U}([0.1, 0.9]^3)$ 取 $\operatorname{logit}$ 写入 | $\mu_{g,\alpha} = \sigma(g_{\text{off}+\alpha}) \in (0, 1)$ |
| `off + 3` | `nuc_{g}_sigma` | 核团分布与 RBF 插值半径 $\sigma_g$ | $\ln(0.18) \approx -1.714798$（$\sigma_{\text{init}} = 0.45$） | $\sigma_g = e^{g_{\text{off}+3}}$ |
| `off + 4` | `nuc_{g}_w_mix` | 核团前景细胞配比及场权重 $w_{\text{mix},g}$ | $0.00$（即 $w_{\text{mix},g}=1.0$，$\sigma_{\text{init}} = 0.45$） | $w_{\text{mix},g} = e^{g_{\text{off}+4}}$（名额配额按 $\operatorname{softmax}$ 分配） |
| `off + 5..11` | `nuc_{g}_{trait}` | 该核团的 7 项神经元特性中心偏置 | 逐一对齐 `bg7` 的初始中心与 $\sigma_{\text{init}}$（保证中心个体精确退化等价，后代经高斯扰动自由分化） | 经过第 3.3 节 $\pi_{ig}$ 原空间凸插值后逐神经元解码为 $(\sigma_{w0,i}, a_{\text{act},i}, c_{f,i}, \lambda_{u,i}, \eta_{w,i}, \lambda_{e,i}, \lambda_{w,i})$ |

---

## 5. 全套预检硬件门禁实测与当前演化态势

### 5.1 本地 RTX 4060 Ti 4 组完整硬件预检全票实测（`2026-12-08`）

通过 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) 对 **51D `sm89` / `sm120` / `legacy`** 与 **15D `sm89`** 执行全项硬件门禁验证（除 51D 混沌密集簇 `frozen` 稳态预热微步下 `tanh.approx.f32` 与 IEEE `torch.tanh` 差异经核验后限定 `h_tol = 2e-4`、其余 `sm89` vs `legacy` 实测 `max|dh| = 0.000e+00` 比特一致外，全套阈值严格对齐）：

| 验证项目 | `51D` `multinuclei` [`sm89`] | `51D` `multinuclei` [`sm120` 核 / `legacy` 核] | `15D` `leaky uniform` [`sm89`] |
|---|---|---|---|
| **6 核 NVRTC 编译资源** | `bt=512`, `regs=72..104`, `shm=87,456..93,984 B`, **`spill=0B`**, `blks/SM=1` | `sm120`: `bt=384, regs=72..104, 0B spill`<br>`legacy`: `bt=512, regs=72..90, 0B spill` | `bt=512`, `regs=56..106`, `shm=87,456..94,000 B`, **`spill=0B`**, `blks/SM=1` |
| **流对齐与 Chorin 散度误差** | 40-step bit-exact PASS, `max\|div-(q-qbar)\|=1.20e-05` (`rel=3.19e-6`), `wall0=0.0` | 同左（全通过） | 同左（全通过） |
| **CUDA vs PyTorch (`normal / strong / frozen / long40`)** | `h = 1.96e-5 / 6.38e-6 / 1.17e-4 / 8.15e-10`<br>（`long40`: `u=3.49e-10, w=7.15e-7, vel=1.51e-9, gv=1.61e-9`） | `sm120`: `h=1.98e-5 / 6.38e-6 / 1.17e-4 / 8.15e-10`<br>`legacy`: `h=2.03e-5 / 5.96e-6 / 8.17e-5 / 8.15e-10` | `h = 6.07e-5 / 1.09e-5 / 6.46e-5 / 6.05e-9`<br>（`long40`: `u=4.66e-10, w=4.77e-7`） |
| **静态局部图统计** | `hops min=7 med=11.0 max=15`, `s_out_min=2`, `unreach=0`, `d_med=0.0948`, `d_p90=0.1667` | 同左 | `hops min=9 med=11.5 max=15`, `s_out_min=1`, `unreach=0`, `d_med=0.1124` |
| **严格数学退化等价** | `multinuclei_to_scalar (nuc7==bg7)`: **`0.0` 全零**<br>`leaky_to_none (lam_u->1)`: **`0.00e+00` 全零** | 同左 (`0.0` 全零) | `leaky_to_none (lam_u->1)`: **`0.00e+00` 全零** |
| **双端 `(S+M)` 等变与零暗自激** | `dual_perm`: `hit=0, w/u/vel/grid = 0.0`, `zm_peak=78.015`<br>`omit_sensory`: **`max\|h\|=\|u\|=\|v\|=\|e\|=0.0, hits=0`**<br>`zero_forcing`: `max\|v\|=\|h\|=\|u\|=0.0` | `dual_perm`: `0.0` (`zm=78.015 / 83.180`)<br>`omit_sensory`: **`0.0`**<br>`zero_forcing`: **`0.0`** | `dual_perm`: `0.0` (`zm_peak=35.518`)<br>`omit_sensory`: **`0.0`**<br>`zero_forcing`: **`0.0`** |
| **1-gen 实测压测 (`pop=96+96, chunk=10`)** | **`56.79 s/gen`**（RTX 4060 Ti 全 51D 多核团构图 + 推演） | — | — |

### 5.2 `V7-Leaky` 15D 3 种子 × 160 代全量盲测（`mirror_a4 + pulse`）与当前开放边界

在 Colab RTX PRO 6000（`sm_120` 核）上已完成 **`V7-Leaky` 15D 3 种子 × 160 代训练与 20 世界盲测**（`eval_wall = 12.47 s`，产物留存 `data/mac-ns-fluid/pulse_runs/ns_mac_v7_leaky_mirror_a4_pulse_results.json`）：

| 种子 (`D`, `lam_u`, `train_sec`) | `EVAL-1200 commit` (`late3_300`) | `EVAL-2400 commit` (`late3_300`) | `dead_motor` (`1200/2400`) | 因果对照（`no_plast / omitSens`） | 机制消融 (`zero_io / zero_mid / frozen / omit_cue1` `late3 Δ`) |
|---|---|---|---|---|---|
| **Seed 0** (`1`, `0.726`, `4255.8s`) | `0.25052` (`0.25612`) | `0.25093` (`0.25184`) | `0.39% / 0.25%` | `0.25721 / 0.00000` | `zIO=-0.25612` ($p=2\times 10^{-6}$), `zMid=0.0` ($p=1.0$), `frz=-0.25612` ($p=2\times 10^{-6}$), `omitC1=-0.00509` ($p=0.250$) |
| **Seed 1** (`1`, `0.995`, `4787.0s`) | `0.24410` (`0.24548`) | `0.24307` (`0.24052`) | `0.73% / 0.58%` | `0.24742 / 0.00000` | `zIO=-0.24548` ($p=2\times 10^{-6}$), `zMid=0.0` ($p=1.0$), `frz=-0.24197` ($p=2\times 10^{-6}$), `omitC1=-0.00346` ($p=0.402$) |
| **Seed 2** (`1`, `0.000`, `1959.6s`) | `0.24668` (`0.24622`) | `0.24908` (`0.24591`) | `1.57% / 0.16%` | `0.24180 / 0.00000` | `zIO=-0.24622` ($p=2\times 10^{-6}$), `zMid=-0.00161` ($p=0.500$), `frz=-0.24622` ($p=2\times 10^{-6}$), `omitC1=-0.00323` ($p=0.672$) |
| **3-Seed 均值 ($\pm\text{sd}$)** | **`0.24710 ± 0.00323`** (`0.24927 ± 0.00594`) | **`0.24769 ± 0.00411`** (`0.24609 ± 0.00566`) | **`0.39%–1.57%`** | 全员 `omitSens = 0.0` | **死电机明显抑制，但未突破 `25%` 联合异或随机线** |

**`15D V7-Leaky` 实测诊断与后续 51D 定位**：
1. **死电机缓解但演化依旧退化回 `D=1` + 静态 IO 随机映射**：相比 `14D V7-base` 脉冲版（`dead_motor = 3.96%–11.38%`, `commit = 0.23108`），`V7-Leaky` 把死电机率压低至 `0.39%–1.57%`（故得分对齐回 `0.24710`）；然而 3 颗种子在第 160 代种群内再次全面退缩至 **`D == 1` (`100.0% / 96.9% / 100.0%`)、`eta_w == 0` (`88.5% / 84.4% / 82.3%`)、`lam_w == 0` (`93.8% / 95.8% / 96.9%`)、`lam_u == 0` (`99.0% / 75.0% / 91.7%`)**，基因无界漂移至 `pop_abs_max = 8.59e9 / 4.00e10 / 1.11e10`，冠军全部收敛到 `dt = 0.0`、`zMid = 0.0` 仅靠瞬间 `c_io` 直通输出与 `no_plasticity`（`0.242–0.257`）持平，`omit_cue1` 全不显著（$p = 0.25\text{--}0.67$）。
2. **15D 阴性结论转交 51D 实测验证**：14D 与 15D 的连续阴性结果表明仅加纯泄漏膜记忆仍不足以破除“无对比非负迹 + 缺局部信用 + 半波死锁”，以下直接给出 `51D` 多核团版的完整 3 种子盲测实测。

### 5.3 `V7-Leaky-MultiNuclei` 51D 3 种子 × 160 代全量盲测实测（RTX 4060 Ti，`mirror_a4 + pulse`）

在本机 NVIDIA RTX 4060 Ti 上已完成 **`51D V7-Leaky-MultiNuclei` 3 种子 × 160 代演化与 20 世界盲测**（`eval_wall = 19.99 s`，产物留存 `data/mac-ns-fluid/pulse_runs/ns_mac_v7_leaky_mn_mirror_a4_pulse_results.json` 与 `v7_leaky_mn_mirror_a4_pulse_s{0,1,2}.pt`）：

| 种子 (`D`, `lam_u`, `train_sec`) | `EVAL-1200 commit` (`late3_300`) | `EVAL-2400 commit` (`late3_300`) | `dead_motor` (`1200/2400`) | 因果对照（`no_plast / shuf / omitSens`） | 机制消融 (`zIO / zMid / frozen / omitC1` `late3 Δ`) |
|---|---|---|---|---|---|
| **Seed 0** (`1`, `1.000`, `1083.04s`) | `0.22930` (`0.22779`) | `0.22777` (`0.22845`) | `4.95% / 5.02%` | `0.22826 / 0.22826 / 0.00000` | `zIO=-0.22779` ($p=2\times 10^{-6}$), `zMid=0.0` ($p=1.0$), `frz=-0.00730` ($p=0.588$), `omitC1=-0.00543` ($p=0.283$) |
| **Seed 1** (`1`, `0.000`, `2585.39s`) | `0.24863` (`0.24750`) | `0.24684` (`0.24757`) | `0.32% / 1.50%` | `0.25001 / 0.25001 / 0.00000` | `zIO=-0.24750` ($p=2\times 10^{-6}$), `zMid=0.0` ($p=1.0$), `frz=-0.24750` ($p=2\times 10^{-6}$), `omitC1=+0.00483` ($p=0.168$) |
| **Seed 2** (`1`, `0.000`, `1652.14s`) | `0.24714` (`0.24495`) | `0.24857` (`0.25118`) | `0.14% / 0.07%` | `0.24577 / 0.24577 / 0.00000` | `zIO=-0.24495` ($p=2\times 10^{-6}$), `zMid=0.0` ($p=1.0$), `frz=-0.24495` ($p=2\times 10^{-6}$), `omitC1=+0.00855` ($p=0.074$) |
| **3-Seed 均值 ($\pm\text{sd}$)** | **`0.24169 ± 0.01076`** (`0.24008 ± 0.01072`) | **`0.24106 ± 0.01154`** (`0.24240 ± 0.01222`) | **`0.14%–5.02%`** | 全员 `omitSens = 0.0` | **`zMid = 0.0`、全员停在 `0.25` 盲猜随机线** |

**`51D` 实测诊断与后续转折**：3 颗种子在第 160 代全部将 `d_ticks` 压成 **`1`**、且将全局背景可塑性与衰变彻底关零（**`eta_w = 0.0`, `lam_w = 0.0`**），`sigma_w0`（`4.39e9 / 5.94e18 / 9.70e20`）与 `dt`（`6.61e28 / 0.0 / 0.0`）以及种群基因模长 `pop_abs_max = 1.90e11 / 2.20e11 / 1.12e10` 同样飘飞，只靠瞬时 `c_io` 直出与 `no_plasticity` 打平；因此即使在 51D `6×6×6 + 3 核团` 空间拓扑上，**不撤掉前向半波流阻连乘、不重塑局部可塑性与归因规则就无法启动任何真实在线学习**——这直接催生了 [V8 局部信用三臂对照](mac-ns-v8-local-credit.md) 与其后的极简出端重构方案。

---

## 6. 完整可复现命令与验证门禁

以下命令严格对应 [mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py) CLI（工作目录 `f:\agi`）：

### 6.1 `sm89 / sm120 / legacy` 硬件预检（`15D` & `51D`）
```powershell
# 51D MultiNuclei 全项硬件预检（含 1-gen 吞吐压测 / sm120 核 / legacy 回退核）
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --gpu-profile sm89
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --gpu-profile sm120 --no-bench
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --gpu-profile legacy --no-bench

# 15D Leaky-Uniform 预检
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode uniform --gpu-profile sm89 --no-bench
```

### 6.2 训练与 20 世界盲测评估
```powershell
# V7-Leaky (15D) 训练与评估
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode train --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode uniform --train-seed 0 --evo-gens 160 --runs-dir data/mac-ns-fluid/pulse_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode eval --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode uniform --eval-seeds 0,1,2 --runs-dir data/mac-ns-fluid/pulse_runs

# V7-Leaky-MultiNuclei (51D) 训练与评估
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode train --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --train-seed 0 --evo-gens 160 --runs-dir data/mac-ns-fluid/pulse_runs
.\.venv\Scripts\python.exe -B experiments/genomic_agent/mac_ns_v7_pure.py --mode eval --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --eval-seeds 0,1,2 --runs-dir data/mac-ns-fluid/pulse_runs
```

### 6.3 纯 CPU 单元测试与全仓文档校验
```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md
$env:CUDA_VISIBLE_DEVICES = ""; .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
```
