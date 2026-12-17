# 实验 `celltype-graph-v3`：去微拍纯真拍（$D_b \equiv 1$）、连续肌肉闭环 2D 池塘小世界（`PondWorld`）与 `2 机身 × 3 激活 × 2 迹 × 2 可塑性` 24 臂全量实测

> **实验代号**：`celltype-graph-v3`（专题 `06-celltype-graph` V3 终版；24 臂全对称受控矩阵 `2 机身 (jelly / fish) × 3 激活 (BiTanh / PosTanh / LIF) × 2 迹 (diff / state) × 2 可塑性 (hand / mlp)`，统一纯 2 类 `Exc / Inhib`、`port_mode = typed`、`P = 16`、`A = 4` 无特权普通神经元肌力直读、$D_b \equiv 1$ 纯真拍同步闭环、全寿命 $T = 7,200$ 真拍 = 3 宏观季节 + 惯性无速度感官 + 周期平滑浓雾）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v3`，即 `--brain celltype_v3 --world pond_v3 --op meta4i_v3`）。  
> **当前状态**：**全量 24 臂 × `1,280` 代 blind-eval + Top-4 扩展加试 + 基因/成体权重/动趋向性深度审计已于 `2026-12-15` 正式收官**。纯 FP32 优化核（`v3_pond_k12_fp32_v2_warp_pipe`，严格 `--fmad=false`）在本地 `RTX 4060 Ti`、Colab `gpu-g4` 与 AutoDL `RTX 4090` 均通过全 **`388/388` 核 `0 B` spill** Stage 0 硬门禁（24 臂 PyTorch/CUDA 逐拍等价 `<= 2.04e-6`）；Colab `gpu-g4` 首批抢先跑完 7 支 `jelly` 臂并停机止损后，于 AutoDL `2×RTX 4090` 双卡并行 `3 h 39 min` 全量跑完 **24 臂 × 1,280 代 + 10 项消融 + 24 轨迹 + Top-4 加试**（实花 `¥15.72`，实例已关机释放清零）。全部 `134` 文件经 SHA-256 校验归档至 `data/celltype-graph/v3_g4_runs/`，全系列（V0–V3 共 `58` 臂）已由 [**统一接口 `interface.py`**](../../../experiments/evo/dashboard/interface.py) 与 [**模块化看板 `builder.py`**](../../../experiments/evo/dashboard/builder.py)（输出 [**离线交互曲线看板 `celltype_dashboard.html`**](../../evidence/celltype-graph-v1/celltype_dashboard.html)）统一封装呈现。

> [!IMPORTANT]
> **V3 定型五项结构裁决与全量盲测核心结论**：
> 1. **#1 `v3_jelly_bitanh_diff_mlp` 夺得全场第一（`J_life = +0.1204 ± 0.0076`, 20 世 `100%` 胜率）**，`#2 v3_jelly_postanh_state_mlp` 达 `+0.1030`，`#5 v3_fish_bitanh_state_hand`（`+0.0672`）与 `#7 v3_fish_lif_state_mlp`（`+0.0613`, `Always1 = 0.02%`）领跑游鱼；
> 2. **共享基底 + 2 类残差（`210D`）彻底打破 V2 冷启动彩票**：`mlp` 全 12 臂均值 **`+0.0555`** 相对 `hand` **`+0.0288`** 暴涨 **`+93%`**，其中 **`PosTanh × mlp` 达 `hand` 的 `3.43×`、`LIF × mlp` 达 `hand` 的 `4.40×`**（彻底打破 V1/V2 的 LIF 常亮癫痫掩体）；
> 3. **去运动神经元特权（`150D / 210D`）彻底根除 `argmax` 运动端权飘**：Top-3 运动端成体权全部收敛至 `|W_mot|max <= 0.80`；同时成体审计精确切分出 **5 臂健康稳态** vs **13 臂 $10^3$–$10^9$ bang-bang 开关权爆** vs **6 臂 600 拍早衰冻结**，并发现演化自发的 **动趋向性（食物刹车 / 毒物 `2.8×–5.4×` 加速逃离）+ 趋化转向**；
> 4. **`ZeroH` 雾期工作记忆因果证实与 `#15` 双记忆突破**：5 支 `diff` 臂在 `zero_h_fog`（入雾仅清中层 `h`）呈现统计显著跌幅（`p <= 8.2e-3`），其中 **`#15 v3_jelly_lif_diff_mlp`** 成为全场唯一同时打通 `omit_ctx (-0.0196, p=1.1e-5)` 与 `zero_h_fog (-0.0203, p=8.0e-6)` 的双记忆体且在 `1,280` 代仍陡峭爬坡（`ρ = +0.91`）。

---

## 1. 研究动机：承接 V2 12 臂机理裁决，告别离散试次与微拍分裂

在 [V2 12 臂全量盲测](celltype-graph-v2.md)（Colab `gpu-g4` 总墙钟 `2.02 h`，`196/196` 核 `0 B` spill）之后，我们获得了迄今最干净的机理基线：**`#1 v2_bitanh_diff_mlp`** 以纯减法无核团架构 + 零手工公式自由 `f_plast` 创下无流体新高 `MIX-2400 = 0.3696`（`omit_ctx = -6.77 pp p = 2.1e-5`、成体 `|W_mid|max = 0.178` 极度干净），证实了纯局部三因子赫布 + Oja 稳态刹车可以由进化从零重新发现。然而，V2 的全量审计同时锁定了**旧离散试次范式（`ep3_a4` + 微拍 $D_b$ + `argmax` 读出）自身的四道根本结构瓶颈**，直接决定了 V3 必须转向**纯真拍连续物理闭环世界 `PondWorld`**：

1. **微拍分裂（$D_b \in [1, 48]$）与 `ready` 门控割裂了时间流**：
   - V2 每个“外拍”要冻结外部世界展开 $D_b$ 个内部微步，再经 `1/D_b` 缩放与拍内 `rho_bar` 平均，只在 4 拍 1 次的 `ready` 试次结算拍给离散 `±1` 奖惩。这不仅引入 `log_d_ticks` 搜索冗余与 LPT 长尾负载不均，更让神经动力学与物理世界失去同步节奏——外部变化永远被“定格”在离散帧间，工作记忆（例如 `omit_cue1` 三拍长延迟绑定）被迫对抗僵硬的外拍节拍而始终未能破线（V2 全员 `omit_cue1` $p = 0.11\text{--}0.98$）。
   - **V3 彻底移除微拍（$D_b \equiv 1$），每拍都是真拍**：删除 `log_d_ticks`、删除外拍/微拍两层时钟、删除 `ready` 门控、删除 `1/D_b` 与 `rho_bar` 拍内平均。每一真拍 $t \in \{0, \dots, 7199\}$ 严格同步执行 `感官读池塘 → 全脑推进 1 步 → 右壁连续施力 → 池塘物理推 1 步 → 连续平滑奖惩与实时线性 RPE → 全脑统一局部更新`。
2. **`argmax` 读出、`-1.00` 哑火死刑悬崖与“特权异类运动神经元”的历史包袱**：
   - 在 V2 `#2 v2_bitanh_diff_hand` 中，成体权重审计抓获运动端把 `mot_eta_w` 推到 `486.1`、令 `|W_mot|` 一路滚雪球至 `734.2`——只因 `argmax` 对正倍乘尺度完全不变，权重爆冲零惩罚；
   - 在 V2 全部 4 支 `LIF` 臂中，离散试次对哑火施以 `-1.00` 死刑悬崖，而常亮癫痫随机蒙 4 选 1 却能稳拿 `-0.50`，把 4/4 `LIF` 臂悉数赶进 `always_1 = 56%–100%` 癫痫掩体；同时旧版为运动壁硬塞独立 `mot5`、独立 `f_plast_mot`、特殊对比公式 $d_{M,m} = \mathbb{I}[m=a] - 0.25$ 甚至异质激活函数，违背“运动神经元本质就是位于右壁 $x = 1$ 的普通神经元”的极简统一律。
   - **V3 彻底废除 `argmax`、`d_M`、`-1.00` 悬崖及全部 `j >= N_mid` 特权分支**：右壁 $A = 4$ 运动神经元与中层完全同法、同激活（`BiTanh` $(-1,1)$、`PosTanh` $[0,1)$、`LIF` $\{0,1\}$ 脉冲肌纤维经身体质量惯性自然平滑）、同 2 类 `Exc / Inhib` 分化与可塑性，仅凭空间坐标 $x = 1$ 经 $W_{\text{node}}\mathbf{z}_j$ 自主演化所需动力学，并支付平滑二次耗能 $-c_{\text{effort}}\sum_k m_k(t)^2$（对 `LIF` 精确化为单脉冲代谢耗能 $-c_{\text{effort}}\sum_k m_k(t)$）。于是暗室静止得 `0.0000`、全肌肉癫痫常亮不仅拮抗抵消（$\mathbf{F}=\mathbf{0}$）且稳亏 **`-0.0400`**（彻底摧毁癫痫掩体）、权爆过冲既耗能又撞墙飞越食物，同时全脑 `N_tis` 个神经元 100% 共享同一行前向、同一行资格迹与同一标量 $L_j \equiv \delta(t)$。
3. **多套独立随机 `20D f_plast` 的冷启动彩票**：
   - V2 中 6 支 `PLAST_MLP` 臂有 5 支 420 代未摸到坡，连夺冠的 `#1` 都空耗 `235+` 代且靠灭绝抽反的 `Exc` 才破冰，根源在于多套独立在 `[-1.5, 1.5]` 盲抽的小网同时命中正向 `L*e` 与负向 `rho^2*W` 的联合概率呈指数衰减（V2 三套独立低至 $\approx (1/8)^3 = 1/512$；即便 V3 去运动特权缩减为 `Exc / Inhib` 两类，2 套独立盲抽仍只有 $\approx (1/8)^2 = 1/64$ 且易令抽反的一类直接灭绝）。
   - **V3 引入共享基底 + 2 类零中心微幅残差**（`210D`，§4.2 待拍板），使 `Exc` 与 `Inhib` 出生即共享同一套可塑性骨架（冷启动概率回升至 $\approx 1/8$），再按两类实际职责平滑分化，同时不引入任何人工先验公式。
4. **连续 2D 物理池塘（第 1+2+3 层同上）与 `jelly` vs `fish` 双机身受控对照**：
   - 离散 `ep3_a4` 无法自然承载惯性制动、连续空间工作记忆与具身控制；V3 将 **第 1 层（平滑连续摄食避毒 + 出生盲配）+ 第 2 层（无标签 3 季节反转与乱序回访长期记忆）+ 第 3 层（质量惯性无速度感官 + 周期平滑浓雾工作记忆）** 一体融于片上 2D `PondWorld`，并在**完全相同的池塘、同 `P=16`、同 `A=4`、同物理前向阻尼**下严格对照全向水母 **`jelly`** 与差速第一视角游鱼 **`fish`**，构成全对称 **24 臂受控矩阵**。

---

## 2. 源码模块、统一接口与证据文件映射

全部 V3 源码、纯 FP32 优化核、统一 CLI 编排器、统一接口与模块化交互看板均已全量迁入三层正交平台 [experiments/evo/](../../../experiments/evo/README.md)（外环复用 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py)），严格遵循 [design.md](../../design.md) 七条死规矩与零外部依赖原则：

| 模块定位 | 文件链接 | 职责说明与实测规格 |
|---|---|---|
| **V3 连续 2D 池塘物理参考引擎** | [pond_v3.py](../../../experiments/evo/worlds/pond_v3.py) · [pond_base.py](../../../experiments/evo/worlds/pond_base.py) | 纯 FP32（`allow_tf32=False`）PyTorch 参考实现 `PondWorld`（共用底层数学与 SplitMix32 底座 `pond_base.py`）：`jelly`（全向推力）与 `fish`（各向异性水阻 + 偏航力矩 + 第一视角感官）双机身 ODE、软弹性边界 + 兜底反射、6 斑块（3A + 3B）$C^1$ 紧支四次摄食/消耗守恒核与宽嗅羽传感、确定性 SplitMix32 计数型 RNG 远端平滑再生、无标签 3 宏观季节波形与 4 口平滑季节环境通道、周期平滑浓雾包络、规范逻辑序 `dual_perm == 0.0` 读出、反演孪生对称检具与三类执行器（`(-1,1) / [0,1) / {0,1}`）参考基线控制器 |
| **V3 核心模型、`150D / 210D` 发育器与 `meta4i_v3` 驱动** | [celltype_v3.py](../../../experiments/evo/brains/celltype_v3.py) | 对标 [celltype_v2.py](../../../experiments/evo/brains/celltype_v2.py)：实现 `V3_DIM_HAND = 150`（3 块，整块 `(1, 2)`）与 `V3_DIM_MLP = 210`（4 块，共享基底 + `Exc / Inhib` 2 套零中心微幅残差统一归入整块 `Block 3`，整块 `(1, 2, 3)`）、去除 `log_d_ticks` / `mot5` / `Δf_plast_mot` / `p_j=2`、均匀 3D 盒零核团统一发育（全部 $N_{\text{tis}}$ 节点含右壁运动口同等 `g_cell` 2 类 Dale 分化）、全脑零 `j >= N_mid` 分支统一三激活 RC 方程、统一资格迹与首拍初始化实时线性 RPE、24 臂矩阵、10 项配对因果消融、12 段成体权重/动趋向性/`f_plast` 原点雅可比审计，以及以 **`d_idx=None` + `build_stream_fn`** 回调对接 `run_meta4i_v3` |
| **V3 纯 FP32 片上物理融合 NVRTC CUDA 内核** | [celltype_v3_kernel.py](../../../experiments/evo/brains/celltype_v3_kernel.py) | 零外部依赖纯 FP32（`allow_tf32=False`, `--fmad=false`）NVRTC 内核（终版 `_KERNEL_VERSION_TAG = "v3_pond_k12_fp32_v2_warp_pipe"`）：在全 `388` 核 `0 B` spill 前提下新增 32-lane warp 并行感官核 `v3_compute_sensory_warp`、两阶段流水线物理核（Stage 1 动力学预推与神经 Phase C 并发 + Stage 2 规范序再生）、$O(1)$ `v3_u_season_fast` 与 16B `float4` SMEM `s_w1_pl_v4 / s_w2_pl_v4`，`n768` 全员 `72 regs`，RTX 4060 Ti 实测较初版提速 `hand 2.09×–2.21×`、`mlp 1.48×–1.82×` |
| **V3 统一 CLI 打包、Stage 0 预检与 24 臂编排器** | [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py) | 通过 `python -m experiments.evo <subcmd> --preset v3` 支持 `preflight`（`388` 核零溢出 + 24 组合逐拍等价 + 全不变量 + 池塘参考天花板 + `gen=0` LIF 存活门禁）、`pack`、`run`（支持 `--arms jelly / fish / all` 双卡 12+12 并行断点续跑 + Top-4 扩脑/跨机身/延寿/损伤加试 + 轨迹归档）与 `summary` |
| **统一接口与模块化离线交互曲线看板** | [interface.py](../../../experiments/evo/dashboard/interface.py) · [builder.py](../../../experiments/evo/dashboard/builder.py) | 统一封装 `V0–V5.1`（原 `V0–V3` 共 `58` 臂已纳入统一注册表）运行时接口、运行归档归一化读取器、去中性化参数趋势审计、成体 $W(t)$ 分型与池塘动趋向性提取；并经模块化页面（[pages_brain.py](../../../experiments/evo/dashboard/pages_brain.py) · [pages_ops.py](../../../experiments/evo/dashboard/pages_ops.py) · [pages_world.py](../../../experiments/evo/dashboard/pages_world.py)）一键生成零外链交互看板 [celltype_dashboard.html](../../evidence/celltype-graph-v1/celltype_dashboard.html) 与冻结统一汇总 JSON [celltype_v0_v3_unified_summary.json](../../evidence/celltype-graph-v1/celltype_v0_v3_unified_summary.json) |
| **V3 & 统一看板 CPU 离线回归单测** | [test_brain_v3.py](../../../experiments/evo/tests/test_brain_v3.py) · [test_evo_dashboard.py](../../../experiments/evo/tests/test_evo_dashboard.py) | 分别覆盖 V3 模型/池塘 `9` 项全套单测（150D/210D、无特权运动神经元、双机身反演零均值、`dual_perm==0.0`、`tax_neg005`、SplitMix32 一致性与 10 消融）及统一接口/趋势审计/模块化看板生成 `7` 项单测（含原 V0–V3 `5` 项核心回归） |

---

## 3. 完整数学公式体系

### 3.1 无核团 3D 均匀组织、直接坐标分化与单条 `f_wire` Dale 发育

总节点数 $N_{\text{src}} = P + N_{\text{mid}} + A$，沿用 V2 经实证验证的纯净拓扑底座（零 3D 高斯核团、零 `Mul / Gate / Mod`、严格局部 `32 选 12`、严禁自环与 `S -> M` 直连捷径，默认 $N_{\text{mid}} = 768$，组织节点数 $N_{\text{tis}} = N_{\text{mid}} + 4$；滚动核 12-bit 索引支持 $N_{\text{mid}} \in [32, 4076]$，复用的 `v2_develop_wire_fused` 片上融合发育核受 48 KB 静态 SMEM 上限 `DEV_WIRE_MAX_N_SRC = 1920` 约束覆盖 $N_{\text{mid}} \le 1900$，超出 `1901..4076` 时发育端自动回退等价 PyTorch 路径）：

- **左壁感官面（$x = 0$，$P = 16$，$4 \times 4$ 网格，固定 `typed` 四器官区）**：每行 `4` 口对应一个固定物理器官区——行 0（端口 `0..3`）为 **A 类化学场器官**、行 1（端口 `4..7`）为 **B 类化学场器官**、行 2（端口 `8..11`）为 **近墙触须器官**、行 3（端口 `12..15`）为 **季节环境器官**；每世出生时在各 4 口器官区内独立随机洗牌 $\pi_{S,0}, \pi_{S,1}, \pi_{S,2}, \pi_{S,3} \in S_4$。
- **右壁运动面（$x = 1$，$A = 4$，$2 \times 2$ 网格，无任何特权规则）**：右壁 `4` 个运动神经元（下标 $j = N_{\text{mid}} + k,\; k \in \{0, 1, 2, 3\}$）**就是普通组织神经元**——它们与中层神经元执行完全一致的发育分化、膜积分、激活函数、资格迹与可塑性法则，唯独在空间上位于 $x = 1$ 表面且其每拍活动 $h_{t, N_{\text{mid}}+k}$ 被直接读取为机身 4 路肌纤维张力 $m_k(t)$（每世经随机置换 $\pi_M \in S_4$，对 `jelly` 叠加世界旋角 $\theta_w$ 映射至逻辑执行器）；其通过局部 `32 选 12` 形成的 `M -> I / M -> M` 传出副本反馈边亦严格遵守其自身分化出的 Dale 极性 $c_j \in \{0:\text{Exc},\; 1:\text{Inhib}\}$。

1. **全组织统一坐标分化 $g_{\text{cell}}$（`4 -> 6 -> 3`）与纯 2 类 Dale 极性（涵盖全部 $N_{\text{tis}}$ 节点）**：
   中层节点坐标由 `birth_seed` 确定性采样于均匀三维盒 $\mathbf{pos}_n = (x_n, y_n, z_n) \sim U(0.02, 0.98)^3$，左壁/右壁按固定网格定位，全 $N_{\text{src}}$ 节点同步采样对称破缺噪声 $\xi_n \sim \mathcal{N}(0, 1)$。**全部组织节点 $j \in \{0, \dots, N_{\text{tis}} - 1\}$（含右壁 4 运动神经元）**统一经 $g_{\text{cell}}$ 分化为 `Exc (0)` 或 `Inhib (1)`：

$$
\mathbf{c}_n = \bigl[\,2 x_n - 1,\; 2 y_n - 1,\; 2 z_n - 1,\; \xi_n\,\bigr] \in \mathbb{R}^4
$$

$$
\mathbf{z}_n = \tanh\!\Bigl(W^{(2)}_{\text{cell}}\tanh\!\bigl(W^{(1)}_{\text{cell}}\mathbf{c}_n + \mathbf{b}^{(1)}_{\text{cell}}\bigr) + \mathbf{b}^{(2)}_{\text{cell}}\Bigr) \in (-1, 1)^3
$$

$$
c_j = \begin{cases} 1\;(\text{Inhib}), & \text{若 } \mathbf{w}_{\text{type}} \cdot \mathbf{z}_j + b_{\text{type}} > 0 \\ 0\;(\text{Exc}), & \text{否则} \end{cases}, \qquad \forall j \in \{0, \dots, N_{\text{tis}} - 1\}
$$

2. **全组织统一逐节点 5 参线性调制（零 `a_act`、零 `mot5`）**：
   全部组织节点 $j \in \{0, \dots, N_{\text{tis}} - 1\}$ 无一例外均从 2 类基础参数 `type5[c_j]` 出发，仅叠加空间坐标分化调制 $W_{\text{node}}\mathbf{z}_j$（$W_{\text{node}} \in \mathbb{R}^{5 \times 3}$）；若右壁 $x = 1$ 运动神经元需要异于中层的时间常数或学习率，完全靠空间坐标 $2x_j - 1 = +1$ 经 $g_{\text{cell}}$ 与 $W_{\text{node}}$ 自主演化分化，绝不预插 `mot5` 特权：

$$
\text{raw5}_j = \text{type5}_{c_j} + W_{\text{node}}\,\mathbf{z}_j, \qquad \forall j \in \{0, \dots, N_{\text{tis}} - 1\}
$$

$$
\sigma_{w0,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,0}, -12, 12)\bigr), \qquad \lambda_{u,j} = \sigma\!\bigl(\operatorname{clip}(\text{raw5}_{j,1}, -15, 15)\bigr), \qquad \eta_{w,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,2}, -12, 12)\bigr)
$$

$$
\lambda_{e,j} = \sigma(\text{raw5}_{j,3}), \qquad \lambda_{w,j} = \sigma(\text{raw5}_{j,4})
$$

   后 4 项打包为 16 字节对齐 `float4` 张量 `n_p4[b, j] = [lam_u, eta_w, lam_e, lam_w]`（因 $D_b \equiv 1$，$\lambda_{e,j}$ 即每真拍资格迹衰减率，不再有微步折算）。

3. **单条 `f_wire (10 -> 5 -> 2)` 严格局部 `32 选 12` 接线与全组织统一 Dale 投影**：
   每个组织节点 $j$ 仅在欧氏最近的 $K_{\text{cand}} = 32$ 个非自环、非 `S -> M` 直连候选源节点中计算 10 维边特征 $\mathbf{e}_{i \to j} = [\mathbf{z}_i;\; \mathbf{z}_j;\; \mathbf{u}_{i \to j};\; \tilde{d}_{i \to j}] \in \mathbb{R}^{10}$：

$$
\mathbf{h}^{\text{wire}}_{i \to j} = \tanh\!\bigl(W^{(1)}_{\text{wire}}\mathbf{e}_{i \to j} + \mathbf{b}^{(1)}_{\text{wire}}\bigr) \in (-1, 1)^5
$$

$$
\Delta a_{i \to j} = \mathbf{w}^{(2)}_a \cdot \mathbf{h}^{\text{wire}}_{i \to j} + b^{(2)}_a, \qquad \Delta\mu_{i \to j} = \mathbf{w}^{(2)}_\mu \cdot \mathbf{h}^{\text{wire}}_{i \to j} + b^{(2)}_\mu, \qquad s_{i \to j} = -\gamma_d\,\tilde{d}_{i \to j} + \Delta a_{i \to j}
$$

   按 $s_{i \to j}$ 降序取 Top-$K_{\text{in}} = 12$ 入边并打包 `nb_pk = (edge_kind << 12) | src_idx`。**仅 16 个外部感官源（$i < P$）标记为实值有号 `edge_kind = 2 (Sens)`**；全部 $N_{\text{tis}}$ 个神经组织源（含中层与右壁运动源 $i = P + q$）一律标记为其自身分化极性 `edge_kind = c_q ∈ {0:Exc, 1:Inhib}` 并施加严格 Dale 非负投影：

$$
W^{(0)}_{j,r} = \frac{\Delta\mu_{i_r \to j} + \sigma_{w0,j}\,\varepsilon_{j,r}}{\sqrt{12}}, \qquad W^{(0)}_{j,r} \leftarrow \bigl|W^{(0)}_{j,r}\bigr| \quad \text{若 } \text{edge\_kind}_{j,r} \in \{\text{Exc}(0),\; \text{Inhib}(1)\}
$$

   保留 64 次确定性重抽与批量回退修复，严格保证 `s_to_m_shortcuts == 0` 与 `s_out_min >= 1`。

---

### 3.2 纯真拍（$D_b \equiv 1$）全组织统一前向方程、三激活真实肌力输出与信用闭合论证

出生时刻 $t = 0$ 前，全脑状态严格初始化为零：$u_{-1, j} = 0$、$h_{-1, j} = 0$、$p_{-1, i} = 0$、$e_{j,r}(-1) = 0$。在每一真拍 $t \in \{0, 1, \dots, T-1\}$（$T = 7,200$），执行严格因果的 **5 步同步单拍闭环**：

> **单真拍因果执行序**：`① 池塘感官读出 x_t（受 v_fog(t) 与 omit_sens / omit_ctx 控制） → ② 全脑 N_tis 神经元无差别推进 1 步得 u_t, h_t, p_t 并更新资格迹 e(t) → ③ 直接读取右壁普通神经元活动 m_k(t) = h_{t, N_mid+k} 按规范逻辑序施力并推进 PondWorld 物理 1 步得新位姿、奖惩 r(t) 与斑块消耗/再生 → ④ 首拍初始化 r_bar(0)=r_plast(0) 并算实时线性 RPE δ(t) → ⑤ 全脑 N_tis 神经元无差别局部可塑性更新 W(t+1)`。

#### Step ②：全脑 100% 无 `j >= N_mid` 特判的统一纯减法 RC 方程（零 `a_act`、零 `* lam_u`）

构造当前拍的源节点活动向量 $h^{\text{in}}_{t} \in \mathbb{R}^{N_{\text{src}}}$ 与因果前迹向量 $p^{\text{in}}_{t} \in \mathbb{R}^{N_{\text{src}}}$：
- 感官左壁源（$s \in \{0, \dots, 15\}$）：$h^{\text{in}}_{t, s} = x_{t, s}$；在 `BiTanh / PosTanh` 下 $p^{\text{in}}_{t, s} = x_{t, s}$，在 `LIF` 下先行更新有界 EMA 感官前迹 $p_{t, s} = (1 - \lambda_{\text{pre}})\, p_{t-1, s} + \lambda_{\text{pre}}\, x_{t, s}$ 并令 $p^{\text{in}}_{t, s} = p_{t, s}$；
- 组织源（$i = P + q,\; q \in \{0, \dots, N_{\text{tis}} - 1\}$，含右壁运动反馈源）：$h^{\text{in}}_{t, i} = h_{t-1, q}$、$p^{\text{in}}_{t, i} = p_{t-1, q}$（严格读取上一拍突触前输出，保无环同步因果与 `M -> I / M -> M` 传出副本延迟 1 拍回流）。

全部三种激活平台、全部 $N_{\text{tis}}$ 个组织节点（含 $j \ge N_{\text{mid}}$ 运动神经元）100% 共享同一行突触驱动与 RC 漏积分膜方程（`ablate_inhib` 开启时在全脑前向传播中跳过全部 `edge_kind == 1` 突触，肌肉张力仍直接读取 $m_k(t) = h_{t, N_{\text{mid}}+k}$）：

$$
z^{\text{drv}}_{t,j} = \sum_{\text{kind} \in \{0,\, 2\}} W_{j,r}(t)\, h^{\text{in}}_{t, i_r} - \sum_{\text{kind} = 1} W_{j,r}(t)\, h^{\text{in}}_{t, i_r}, \qquad u^{\text{pre}}_{t,j} = (1 - \lambda_{u,j})\, u_{t-1,j} + z^{\text{drv}}_{t,j}
$$

**全部组织节点 $j \in \{0, \dots, N_{\text{tis}} - 1\}$ 严格共用同一行激活非线性，且直接以 $m_k(t) = h_{t, N_{\text{mid}}+k}$（$k = 0..3$）驱动机身 4 根拮抗肌**：

- **模式 `0`：`BiTanh`（双向连续肌力 $m_k(t) \in (-1, 1)$）**：

$$
u_{t,j} = u^{\text{pre}}_{t,j}, \qquad h_{t,j} = \tanh\!\bigl(u_{t,j}\bigr) \in (-1, 1), \qquad p_{t,j} = h_{t,j}
$$

- **模式 `1`：`PosTanh`（单边 0 左侧静音平台 + 天然单向收缩拮抗肌 $m_k(t) \in [0, 1)$）**：

$$
u_{t,j} = u^{\text{pre}}_{t,j}, \qquad h_{t,j} = \max\!\bigl(0,\; \tanh(u_{t,j})\bigr) \in [0, 1), \qquad p_{t,j} = h_{t,j}
$$

- **模式 `2`：`LIF`（固定阈值 `1.0` 硬复位真脉冲 + 真脉冲肌纤维抽搐 $m_k(t) \in \{0, 1\}$）**：

$$
h_{t,j} = \mathbb{I}\!\left[u^{\text{pre}}_{t,j} > 1.0\right] \in \{0, 1\}, \qquad u_{t,j} = (1 - h_{t,j})\, u^{\text{pre}}_{t,j}, \qquad p_{t,j} = (1 - \lambda_{\text{pre}})\, p_{t-1,j} + \lambda_{\text{pre}}\, h_{t,j} \in [0, 1]
$$

  > **真脉冲运动神经元与质量惯性的天然物理耦合**：当右壁 `LIF` 运动神经元发放一记离散脉冲 $m_k(t) = 1$ 时，向质量阻尼身体（线速度惯性 $\tau_v = 8.33$ 真拍、角速度惯性 $\tau_\omega = 4.00$ 真拍）注入一记单向肌纤维抽搐推力 $+F_{\max}$（或力矩 $+\tau_{\max}$），机身自身惯性天然作为低通滤波器将脉冲发放频率 $f_k \in [0, 1]$ 平滑积分为连续游动速度 $v \approx (f_0 - f_1) F_{\max}/\gamma_\parallel$ 与连续转向；同时二次耗能精确化为单脉冲代谢成本 $c_{\text{effort}}\sum_k m_k(t)^2 \equiv c_{\text{effort}}\sum_k m_k(t)$。

#### 三激活真实运动输出的物理机制与局部信用符号闭合严密论证

由于 `s_to_m_shortcuts == 0` 且全部组织源均遵守 Dale 极性，抵达右壁运动神经元的全部 12 条入边均为纯 Dale `Exc`（$\text{sgn}=+1, W \ge 0$）或 `Inhib`（$\text{sgn}=-1, W \ge 0$）。在废除 `argmax`、`d_M` 与 `-1.00` 悬崖后，逐激活核验暗室归零、防权爆与局部信用 $\Delta W_{j,r} \propto \delta(t)\cdot \psi_{t,j}\cdot (\text{sgn}_{j,r} p^{\text{in}}_{t, i_r})$ 闭合性：

1. **三激活共守两道铁律**：
   - **严格暗室归零（`omit_sens == 0.0`）**：$x_{t,s} \equiv 0 \implies u_{t,j} \equiv 0 \implies h_{t,j} \equiv 0 \implies m_k(t) \equiv 0.0$（对 `BiTanh / PosTanh / LIF` 均逐比特成立），零位移、零漂移、零分；
   - **堵死 `argmax` 权爆与癫痫常亮掩体**：无论连续还是脉冲肌力，4 肌全饱和/常亮（$m_k \equiv 1$）不仅两对拮抗推力恰好抵消（$\mathbf{F} = \mathbf{0}, \tau_{\text{yaw}} = 0$），且每拍稳亏满额耗能 **`-0.0400`**（严格劣于静止 `0.0000`），同时权重爆冲触发满载过冲撞墙与最大活动率衰减 $\rho_{t,j}^2 W$。
2. **`BiTanh`（$m_k \in (-1, 1)$）全象限符号闭合**：
   - $m_k > 0$（正推）：推动 $u_{t,j} > 0$ 的边满足 $\text{sgn}\cdot p > 0 \implies m_k(\text{sgn}\cdot p) > 0$，$\delta > 0$ 强化正权、$\delta < 0$ 削弱之；
   - $m_k < 0$（反拉）：推动 $u_{t,j} < 0$ 的边（`Inhib` 且 $p>0$，或 `BiTanh` 负活性 `Exc` 且 $p<0$）满足 $\text{sgn}\cdot p < 0 \implies m_k(\text{sgn}\cdot p) = (-)(-) > 0$，$\delta > 0$ 增大 Dale 正权进一步拉负 $u_{t,j}$ 强化反拉，$\delta < 0$ 减小正权松开反拉；对抗边获得相反符号；
   - `diff` 迹（$\psi = \Delta m_k$）精确对刚刚发生的推力/转向变招归因，巡航稳态零漂移。
3. **`PosTanh`（$m_k \in [0, 1)$，单向收缩拮抗肌）信用闭合与负区静默诚实分析**：
   - **活跃收缩态（$m_k > 0$）完全闭环**：组织源 $p^{\text{in}} \ge 0$，故 `Exc` 边 $\text{sgn}\cdot p \ge 0$、`Inhib` 边 $\text{sgn}\cdot p \le 0$。在 `state` 下，好结果（$\delta > 0$）强化推动该肌肉收缩的 `Exc`（$\Delta W_{\text{exc}} > 0$）并去抑制 `Inhib`（$\Delta W_{\text{inh}} < 0$）；坏结果（$\delta < 0$）削弱 `Exc` 并加大 `Inhib` 刹车制动。在 `diff` 下，若超额拮抗共激活经 Oja 衰减或抑制介入而**放松**（$\Delta m_k < 0$ 降低耗能致瞬时 $\delta > 0$），则 $\delta \cdot \Delta m_k (\text{sgn}\cdot p)$ 恰使 `Exc` 减权（$\Delta W_{\text{exc}} < 0$）且 `Inhib` 增权（$\Delta W_{\text{inh}} > 0$），顺势加速逃离共激活僵局（而 `state` 下 $\psi = m_k > 0$ 会短暂逆着 Oja 上推）。
   - **单侧压入负区（$u_{t,j} \le 0 \implies m_k = 0$）的诚实物理分析（不插人为拐杖）**：
     - 当池塘化学/触须输入随位移与季节动态变化时，某肌肉被抑制静默（如“不要往毒物方向推”）恰是单向拮抗肌的正常关闭态——同对拮抗肌的另一侧（如 $m^{\text{log}}[1] > 0$）可单手沿反方向施力，在 `fish` 机身上甚至即便倒车肌或单侧偏航肌全程关闭，仍可凭前进推力 + 另一侧偏航单手覆盖全平面；但在 `jelly` 机身上若某方向肌永久关闭，则丧失该单侧方向主动推力（仅剩墙体反弹）。
     - **诚实披露的锁定风险**：若某个 `PosTanh` 运动（或中层）神经元的 `Inhib` 权在全部池塘感官状态下均永久压倒 `Exc` 权（使 $u_{t,j} \le 0$ 恒成立），则 $\psi_{t,j} \equiv 0,\; \rho_{t,j} \equiv 0$，无论 `HAND` 还是 `MLP` 均因零迹跳过而 $\Delta W_{j,r} \equiv 0$，该节点无法仅靠自身突触可塑性自救（除非上游抑制神经元受全脑可塑性调弱）。V3 严守零拐杖原则，绝不为 `PosTanh` 运动口偷插外置偏置 $b_M$ 或 `BiTanh` 特权覆盖，而是交由真实演化检验 `Exc/Inhib` 平衡、`W_node` 空间调制与 `diff / f_plast` 能否自然避免死锁，并在活体诊断中直接监控 `mot_dead_port_frac`。
4. **`LIF`（$m_k \in \{0, 1\}$，真脉冲运动神经元）信用闭合与静默熄火镜像风险**：
   - 脉冲发放（$m_k = 1$）注入机械冲量并经 $\tau_e = 1/\lambda_e$ 资格迹窗口承接身体惯性滑入食物/毒物后的 $\delta(t)$：`state` 下好结果增 `Exc` 减 `Inhib` 提高发放率、坏结果反之；**`diff` 下尤为干净**：脉冲开启（$0 \to 1, \psi = +1$）与终止（$1 \to 0, \psi = -1$）各自精准归因，而**癫痫常亮（$1 \to 1, \psi = 0$）停止累积资格迹的同时承受满额 Oja 衰减 $-\lambda_w W$ 与 `-0.040` 耗能惩罚**。
   - **诚实预警与 `gen = 0` 全节点统一健康率实测**：V3 虽彻底摧毁了 V2 的 `-0.50` 癫痫掩体，但裸单变量硬阶跃 `LIF` 在开启在线权重更新后仍存在**静默熄火镜像风险**（权略下漂即滑入 `0.0000` 零迹吸引子）。我们在 GPU 上对 `n = 192, N_mid = 768` 完全无特权的统一 `LIF`（零 `mot5`，全部 $N_{\text{tis}}$ 节点共用 `type5[0..1]` 并在池塘 `10/16` 连续感官流下推进 160 拍）进行了真实分布摸底：
     - 沿用 V2 稀疏 2-port 脉冲标定 `log_sw0 ∈ [0.0, 2.6]` 时，在池塘 10-port 连续输入下：`MID alive = 85.9% / epil = 25.5% / gold = 31.2%`，但 `MOT epil = 33.9% / cancel = 32.8% / gold_mob = 9.4% (18/192)`；
     - 将**全节点统一 `LIF` 初值**微调至 `log_sw0 ∈ [-0.5, 2.2], logit_lam_u ∈ [-2.5, 1.5]`（对中层与右壁 100% 同等，零特权覆写）后：`MID alive = 68.8% / epil = 20.8% / gold = 29.2%`，`MOT alive = 50.0% / dead = 50.0% / epil = 28.6% / mobile(|F|>0.05) = 20.3%`、**非癫痫健康游动脉冲个体达 `gold_mob = 12.0% (23/192)`**（存活可动个体中位合力 `0.967 F_max`，均值耗能 `0.0150`；同口径下统一 `PosTanh` `gold_mob = 21.4% (41/192)`、`BiTanh` `gold_mob = 16.7% (32/192)`）。V3 故意不向 `LIF` 塞入短时突触耗竭（STD）等新生物机制，以给出最纯净的单变量科学裁决。

---

### 3.3 全脑统一资格迹、首拍初始化实时线性 RPE 与两套可塑性（`HAND` vs `MLP`）

1. **全脑统一真拍资格迹（全部 $N_{\text{tis}}$ 节点零特例，零 `1/D_b`、零 `rho_bar`）**：
   定义 Dale 突触因果符号 $\text{sgn}_{j,r} = -1.0$（`edge_kind == Inhib (1)`）或 $+1.0$（`edge_kind ∈ {Exc (0), Sens (2)}`）。对全部组织节点 $j \in \{0, \dots, N_{\text{tis}} - 1\}$ 与全部入边 $r \in \{0, \dots, 11\}$：

$$
\psi_{t,j} = \begin{cases} h_{t,j}, & \text{trace\_mode} = \text{state}\;(0) \\ h_{t,j} - h_{t-1,j}, & \text{trace\_mode} = \text{diff}\;(1) \end{cases}, \qquad e_{j,r}(t) = \bigl(1 - \lambda_{e,j}\bigr)\, e_{j,r}(t-1) + \psi_{t,j}\,\bigl(\text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r}\bigr)
$$

   节点瞬时活动率直接取当前真拍输出 $\rho_{t,j} = h_{t,j}$（不再有微步均值 $\bar{\rho}_j$）。

2. **首拍初始化实时线性 RPE（保 `tax_neg005` 从 $t = 0$ 起精确不变）**：
   设当前真拍喂给可塑性模块的标量奖赏为 $r_{\text{plast}}(t)$（常规运行 $r_{\text{plast}}(t) = r(t)$；`tax_neg005` 下 $r_{\text{plast}}(t) = r(t) - 0.05$；`shuf_rew` 下为同世界基准流的时间置换序列 $r_{\text{base}}(\pi_{\text{time}}(t))$）。在**首拍 $t = 0$ 强制以首拍真实奖赏初始化基线**：

$$
\bar{r}(0) = r_{\text{plast}}(0)
$$

   对全部真拍 $t \in \{0, \dots, T-1\}$：

$$
\delta(t) = r_{\text{plast}}(t) - \bar{r}(t), \qquad \bar{r}(t+1) = \begin{cases} \bar{r}(t) + \lambda_r\,\delta(t), & \text{若 } \text{plastic} = \text{True} \\ \bar{r}(t), & \text{否则} \end{cases}
$$

   **`tax_neg005` 全生命周期精确平移不变性证明**：设 $r'_{\text{plast}}(t) = r_{\text{plast}}(t) - c$（$c = 0.05$）。
   - 基态 $t = 0$：$\bar{r}'(0) = r_{\text{plast}}(0) - c = \bar{r}(0) - c \implies \delta'(0) = 0.0 \equiv \delta(0)$（在纯 FP32 下亦为比特级精确 `0.0`），$\bar{r}'(1) = \bar{r}(1) - c$；
   - 归纳步 $t \ge 1$：若 $\bar{r}'(t) = \bar{r}(t) - c$，则 $\delta'(t) = (r_{\text{plast}}(t) - c) - (\bar{r}(t) - c) = r_{\text{plast}}(t) - \bar{r}(t) = \delta(t)$，且 $\bar{r}'(t+1) = \bar{r}(t+1) - c$。故在精确实数域对全部 $t \in \{0, \dots, T-1\}$ 恒有 $\delta'(t) \equiv \delta(t)$（纯 FP32 下因 `0.05f` 非二进分数仅可能存在 $\le 1\text{ ULP}$ 舍入，预检短程要求 `max|dW| < 1e-5` 且长程 $2^{20}$ 精确配对检验无显著差异）。

3. **全脑统一局部信用标量与两套可塑性头对头对照（`V3_PLAST_HAND = 0` vs `V3_PLAST_MLP = 1`）**：
   全脑全部 $N_{\text{tis}}$ 个组织节点（仅分 `Exc / Inhib` 2 类，无 `Motor` 第三分支）共享同一局部信用标量 $L_j(t) \equiv \delta(t)$，每真拍当 `plastic == True` 时更新（仅在 `freeze_mid_plast` 消融测试中跳过 $j < N_{\text{mid}}$）：
   - **`PLAST_HAND (0)`（`150D` 手写解析律，每真拍执行）**：

$$
W_{j,r}(t+1) = \bigl(1 - \lambda_{w,j}\,\rho_{t,j}^{2}\bigr)\, W_{j,r}(t) + \eta_{w,j}\,\tanh\!\bigl(\delta(t)\, e_{j,r}(t)\bigr)
$$

   - **`PLAST_MLP (1)`（`210D` 共享基底 + 2 类零中心微幅残差自由可塑性小网，每真拍执行）**：
     接收节点类型下标统一为自身分化细胞类 $p_j = c_j \in \{0:\text{Exc},\; 1:\text{Inhib}\}$（$\forall j \in \{0, \dots, N_{\text{tis}} - 1\}$，彻底消除 `j >= N_mid` 分支）。在运行开始前将共享基底与两类残差一次性合成两套有效权重（不占任何核内额外计算，且 SMEM 由 V2 的 `240 B` 缩减至 `160 B`）：

$$
W^{(1)}_{\text{pl},\, p} = W^{(1)}_{\text{base}} + \Delta W^{(1)}_{\text{pl},\, p} \in \mathbb{R}^{4 \times 4}, \qquad W^{(2)}_{\text{pl},\, p} = W^{(2)}_{\text{base}} + \Delta W^{(2)}_{\text{pl},\, p} \in \mathbb{R}^{4}, \qquad p \in \{0:\text{Exc},\; 1:\text{Inhib}\}
$$

     构造 4 维纯局部突触输入向量 $\mathbf{x}_{j,r}(t)$：

$$
\mathbf{x}_{j,r}(t) = \bigl[\,\delta(t)\, e_{j,r}(t),\; e_{j,r}(t),\; |e_{j,r}(t)|\, W_{j,r}(t),\; \rho_{t,j}^{2}\, W_{j,r}(t)\,\bigr] \in \mathbb{R}^4
$$

     - **比特等价零漂移快跳**：若 $e_{j,r}(t) = 0.0$ 且（$\rho_{t,j} = 0.0$ 或 $W_{j,r}(t) = 0.0$），严格跳过（$\Delta W_{j,r} = 0.0$），确保暗室精确零漂移与静默记忆边零覆写；
     - 否则按统一无发散顺序求值（保留与 V2 相同的明确括号加法序保 FP32 比特等价）：

$$
y_{j,r}(t) = \sum_{h=0}^{3} W^{(2)}_{\text{pl},\, p_j,\, h}\,\tanh\!\Bigl(\sum_{c=0}^{3} W^{(1)}_{\text{pl},\, p_j,\, h, c}\, x_{j,r,c}(t)\Bigr), \qquad W_{j,r}(t+1) = W_{j,r}(t) + \eta_{w,j}\,\tanh\!\bigl(y_{j,r}(t)\bigr)
$$

   两种模式下，每真拍更新后均对 `edge_kind ∈ {Exc (0), Inhib (1)}`（即全部组织间突触，含 `M -> I / M -> M`）执行严格 Dale 非负投影 $W_{j,r}(t+1) \leftarrow \max(0.0,\; W_{j,r}(t+1))$，仅外部感官入边 `Sens (2)` 保持实值有符号。

---

### 3.4 连续 2D 池塘小世界 `PondWorld` 完整物理与双机身受控对照（`jelly` vs `fish`）

`PondWorld` 将连续物理具身控制、平滑觅食避毒、无标签 3 季节切换与回访记忆、惯性无速度估测与周期浓雾工作记忆融为统一零拐杖闭环小世界。全寿命 $T = 7,200$ 真拍，出生位姿位于池塘中心 $\mathbf{p}_0 = (0, 0)$、初速度 $\mathbf{v}_0 = (0, 0)$、`fish` 初始朝向 $\theta_0 \sim U[-\pi, \pi)$、初角速度 $\omega_0 = 0$。

#### 1. 规范逻辑序运动读出（纯 FP32 `dual_perm == 0.0` 工程核心）

每世出生时随机抽取 4 口运动端口置换 $\pi_M \in S_4$（记录逆映射 $\pi_M^{-1}: \{0,1,2,3\} \to \{0,1,2,3\}$），将物理运动端口激活 $m[k]$（$k \in \{0,1,2,3\}$）按**规范逻辑执行器序** $a \in \{0, 1, 2, 3\}$ 重排为：

$$
m^{\text{log}}[a] = m\bigl[\pi_M^{-1}(a)\bigr], \qquad a \in \{0, 1, 2, 3\}
$$

随后全部推力、力矩与耗能计算均严格基于 $m^{\text{log}}[0..3]$ 按固定括号序执行：

$$
E_{\text{eff}}(t) = c_{\text{effort}}\Bigl(\bigl(m^{\text{log}}[0]^2 + m^{\text{log}}[1]^2\bigr) + \bigl(m^{\text{log}}[2]^2 + m^{\text{log}}[3]^2\bigr)\Bigr), \qquad c_{\text{effort}} = 0.010
$$

> **纯 FP32 精确 `dual_perm == 0.0` 证明**：在 `allow_tf32=False, --fmad=false` 下，对任意物理感官置换 $\tau_S \in S_{16}$（涵盖全部器官区内 $S_4^4$ 置换）与任意物理运动置换 $\tau_M \in S_4$：
> 1. 脑拓扑与状态重标：保持每个组织节点 `r = 0..11` 的入边槽顺序绝对不变，仅按 $\tau_S$ 重映射全部感官源下标（$i < 16 \mapsto \tau_S(i)$）并按 $\tau_M$ 重映射全部运动反馈源下标（`M -> I / M -> M` 边：$P + N_{\text{mid}} + k \mapsto P + N_{\text{mid}} + \tau_M(k)$，保持源节点原 `edge_kind = c_src` 不变），同时按 $\tau_M$ 整体重排右壁 4 行节点表（含 `node_type = c_j`、`n_p4`、`nb_pk`、`W0`）；
> 2. 世界侧端口映射更新：令新感官查表 $\pi_S'(s) = \pi_S(\tau_S^{-1}(s))$（即 $x'_{t, s} = x^{\text{raw}}_{\pi_S'(s)}(t) = x_{t, \tau_S^{-1}(s)}$）、新运动逆查表 $\pi_M^{\prime -1}(a) = \tau_M(\pi_M^{-1}(a))$。
> 则：① 脑内每个节点的 `z_drv` 对完全相同的 12 个 FP32 乘积按完全相同的顺序累加，得比特级相同的 $m'[k'] = m[\tau_M^{-1}(k')]$；② 池塘侧按规范逻辑序读取 $m^{\text{log}\prime}[a] = m'[\pi_M^{\prime -1}(a)] = m[\pi_M^{-1}(a)] = m^{\text{log}}[a]$ 比特完全一致，故推力、力矩、耗能、轨迹与奖惩按逐比特相同的 IEEE-754 指令流推进，**无须排序、无须 FP64** 即实现全程 7,200 拍 `dual_perm == 0.0`（`max_pos_diff = max_rew_diff = max_h_diff = max_W_diff = 0.0`）。

#### 2. 池塘软弹性边界与双机身受控动力学（完全同质量、同前向水阻、同推力上限）

池塘域为 $[-1, 1]^2$。软弹性缓冲壁从 $w_{\text{margin}} = 0.85$ 起连续生效（宽 `0.15` 缓冲带，刚度 $k_{\text{wall}} = 0.25$，无瞬移、无墙角死卡）：

$$
F_{\text{wall}, x}(x) = -k_{\text{wall}}\Bigl(\max(0,\; x - 0.85) - \max(0,\; -0.85 - x)\Bigr)
$$

$$
F_{\text{wall}, y}(y) = -k_{\text{wall}}\Bigl(\max(0,\; y - 0.85) - \max(0,\; -0.85 - y)\Bigr)
$$

两套机身共享完全相同的体重 $M_{\text{body}} = 1.0$、推力幅值 $F_{\max} = 0.0080$ 与前向黏性阻尼 $\gamma_\parallel = 0.12$（速度惯性时间常数 $\tau_v = 1/\gamma_\parallel \approx 8.33$ 真拍），采用无条件稳定的辛（半隐式）欧拉积分：

- **机身 A：`jelly`（全向水母，状态 $(x, y, v_x, v_y)$）**：
  每世随机抽取独立于感官角 $\psi_w$ 的世界推力基准角 $\theta_w \sim U[-\pi, \pi)$，逻辑通道 `(0, 1)` 沿 $\pm(\cos\theta_w, \sin\theta_w)$ 拮抗、`(2, 3)` 沿 $\pm(-\sin\theta_w, \cos\theta_w)$ 拮抗：

$$
F_{\parallel}(t) = F_{\max}\bigl(m^{\text{log}}[0] - m^{\text{log}}[1]\bigr), \qquad F_{\perp}(t) = F_{\max}\bigl(m^{\text{log}}[2] - m^{\text{log}}[3]\bigr)
$$

$$
F_x(t) = F_{\parallel}(t)\cos\theta_w - F_{\perp}(t)\sin\theta_w, \qquad F_y(t) = F_{\parallel}(t)\sin\theta_w + F_{\perp}(t)\cos\theta_w
$$

$$
v_{x, t+1} = (1 - \gamma_\parallel)\, v_{x, t} + F_x(t) + F_{\text{wall}, x}(x_t), \qquad v_{y, t+1} = (1 - \gamma_\parallel)\, v_{y, t} + F_y(t) + F_{\text{wall}, y}(y_t)
$$

$$
x_{t+1} = x_t + v_{x, t+1}, \qquad y_{t+1} = y_t + v_{y, t+1}
$$

- **机身 B：`fish`（差速第一视角游鱼，状态 $(x, y, \theta, v_x, v_y, \omega)$）**：
  逻辑通道 `(0, 1)` 控制前进/倒车推力 $F_{\text{fwd}}$，`(2, 3)` 控制左转(CCW)/右转(CW)偏航力矩 $\tau_{\text{yaw}}$（$I_{\text{body}} = 1.0,\; \tau_{\max} = 0.055\text{ rad/tick}^2,\; \gamma_\omega = 0.25$）；以当前朝向基 $\hat{\mathbf{f}}_t = (\cos\theta_t, \sin\theta_t)$、$\hat{\mathbf{l}}_t = (-\sin\theta_t, \cos\theta_t)$ 将世界速度投影至机身前后/侧向分量并施加各向异性水阻（前向低阻 $\gamma_\parallel = 0.12$、侧向龙骨高阻 $\gamma_\perp = 0.48 = 4\gamma_\parallel$，防侧滑漂移、逼出真转向刻弯）：

$$
v_{\parallel} = v_{x,t}\cos\theta_t + v_{y,t}\sin\theta_t, \qquad v_{\perp} = -v_{x,t}\sin\theta_t + v_{y,t}\cos\theta_t
$$

$$
F_{\text{fwd}}(t) = F_{\max}\bigl(m^{\text{log}}[0] - m^{\text{log}}[1]\bigr), \qquad \tau_{\text{yaw}}(t) = \tau_{\max}\bigl(m^{\text{log}}[2] - m^{\text{log}}[3]\bigr)
$$

$$
v_{\parallel}^{+} = (1 - \gamma_\parallel)\, v_{\parallel} + F_{\text{fwd}}(t), \qquad v_{\perp}^{+} = (1 - \gamma_\perp)\, v_{\perp}
$$

$$
v_{x, t+1} = v_{\parallel}^{+}\cos\theta_t - v_{\perp}^{+}\sin\theta_t + F_{\text{wall}, x}(x_t), \qquad v_{y, t+1} = v_{\parallel}^{+}\sin\theta_t + v_{\perp}^{+}\cos\theta_t + F_{\text{wall}, y}(y_t)
$$

$$
x_{t+1} = x_t + v_{x, t+1}, \qquad y_{t+1} = y_t + v_{y, t+1}
$$

$$
\omega_{t+1} = (1 - \gamma_\omega)\,\omega_t + \tau_{\text{yaw}}(t), \qquad \theta_{t+1} = \operatorname{wrap}_{(-\pi, \pi]}\bigl(\theta_t + \omega_{t+1}\bigr)
$$

- **安全硬边界兜底与稳定性校验**：在缓冲壁内辛欧拉线性特征值满足 $|\lambda| = \sqrt{1 - \gamma_\parallel} = \sqrt{0.88} \approx 0.938 < 1$（严格衰减不振荡）。静平衡校验：单轴双向满推拉（$2 F_{\max} = 0.016$）静平衡在 $0.85 + 0.016/0.25 = 0.914 < 1.0$；最极端 `jelly` 对角满推拉（$\theta_w = \pi/4,\; F_x = 2\sqrt{2} F_{\max} \approx 0.02263$）静平衡仍在 $0.85 + 0.02263/0.25 = 0.9405 < 1.0$。动态助跑极限校验（无硬截断测算）：单肌全速直撞（$F_{\max}$）动态峰值仅 `0.978 < 1.0`，而持续双向满推拉（$2 F_{\max}$）与对角满推拉（$2\sqrt{2} F_{\max}$）从原点极限助跑撞墙的瞬态过冲分别可达 `1.080` 与 `1.159`，因此必须配套硬边界反射兜底：若 $|x_{t+1}| > 1.0$ 则置 $x_{t+1} \leftarrow \operatorname{sign}(x_{t+1}),\; v_{x,t+1} \leftarrow -0.5 v_{x,t+1}$（$y$ 轴同），既确保正常觅食全程留在光滑缓冲带内（实测 `max|p| <= 0.906`），又在数学上铁定封死极端冲撞穿墙。

#### 3. 6 斑块平滑场（3 A + 3 B）、$C^1$ 紧支四次摄食-消耗守恒核与远端再生

池塘内恒存 $M = 3$ 个 A 类斑块（$m \in \{0, 1, 2\}$）与 $M = 3$ 个 B 类斑块（$m \in \{3, 4, 5\}$），每块具中心 $\mathbf{c}_m(t) \in [-0.74, 0.74]^2$ 与能量 $E_m(t) \in [0.15, 1.0]$：

- **$C^1$ 紧支四次摄食核（$R_{\text{eat}} = 0.48$）与能量-收益严格守恒**：
  为从数学根源彻底封死“奖励未截断而消耗截断导致外缘零消耗永久白嫖（`edge_camper`）”漏洞，**奖惩与能量消耗严格共用同一全域 $C^1$ 光滑紧支四次摄食核** $\tilde{\phi}_{\text{eat}, m}(\mathbf{p})$（在 $d = R_{\text{eat}} = 0.48$ 处核值与一阶导数均光滑归零，且省去 `tid == 0` 每拍 6 次 `expf`）：

$$
\tilde{\phi}_{\text{eat}, m}(\mathbf{p}) = \left[\max\!\left(0,\; 1 - \frac{\|\mathbf{p} - \mathbf{c}_m\|^2}{R_{\text{eat}}^2}\right)\right]^2 \in [0, 1], \qquad R_{\text{eat}} = 0.48
$$

  每真拍基于施力后新坐标 $\mathbf{p}_{t+1}$ 与当前能量 $E_m(t)$（消耗前），定义单斑块摄取量 $R_m(t) = E_m(t)\,\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{t+1})$，按成对规范序计算净奖惩：

$$
r_{\text{field}}(t) = s_{\text{val}}(t)\,\sum_{m=0}^{2}\Bigl(R_m(t) - R_{m+3}(t)\Bigr), \qquad r(t) = r_{\text{field}}(t) - E_{\text{eff}}(t)
$$

  其中 $s_{\text{val}}(t) = s_0\, u_{\text{season}}(t) \in [-1, +1]$ 为当前生态极性（每世出生抽取 $s_0 \in \{+1, -1\}$，决定季 0 是 A 甜 B 毒还是 B 甜 A 毒）。
- **出生极半径反演对称初始化（域内严守 + 纯 FP32 `omit_sens` 逐拍比特 `0.0`）**：
  $t = 0$ 时对 $m \in \{0, 1, 2\}$ 抽取初半径 $r_m \sim U[0.50, 0.74]$（严格满足 $\|\mathbf{c}_m(0)\|_\infty \le r_m \le 0.74$ 永不越出 $[-0.74, 0.74]^2$，且 $r_m \ge 0.50 > R_{\text{eat}} = 0.48$）与扇区角 $\alpha_m = \frac{m\pi}{3} + U[-0.18, 0.18]$，令基准点 $\mathbf{p}_m^{(0)} = (r_m\cos\alpha_m, r_m\sin\alpha_m)$ 并以 $1/2$ 概率随机分配 $(\mathbf{c}_m, \mathbf{c}_{m+3}) = (\mathbf{p}_m^{(0)}, -\mathbf{p}_m^{(0)})$ 或 $(-\mathbf{p}_m^{(0)}, \mathbf{p}_m^{(0)})$（全 6 斑块占据 6 个分离扇区且 A/B 随机交错，初始 $E_m(0) = 1.0$、`grow_m = 0`）。位于原点 $\mathbf{p}_0 = (0, 0)$ 时既有 $r_m > R_{\text{eat}} \implies \tilde{\phi}_{\text{eat}, m}(\mathbf{0}) \equiv 0.0$ 精确成立，又叠加 IEEE-754 反演对称，双重锁死 `omit_sens` 在每一世、每一拍严格 $r(t) \equiv 0.0$ 且零消耗零再生。
- **A/B 严格对称守恒消耗与平滑远端再生（彻底封死挂机与外缘蹭分 + 保 `no_plast` 零均值）**：
  每拍计算完 $r(t)$ 后，对**全部 6 斑块**（无论当前甜毒，100% 物理对称！）执行消耗与再生（$\kappa_{\text{eat}} = 0.030,\; E_{\min} = 0.15$）：
  - 若 `grow_m == 1`（新生平滑渐显期）：$E_m(t+1) = \min(1.0,\; E_m(t) + 0.05)$，经精确 `17` 拍无条件长满至 `1.0` 并清零 `grow_m`（且因再生点距本体 $\ge 0.75 > R_{\text{eat}} = 0.48$，不可能在再生点原地卡渐显期无限蹭分）；
  - 若 `grow_m == 0`（成熟可采食期）：

$$
E_m(t+1) = E_m(t) - \kappa_{\text{eat}}\, E_m(t)\,\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{t+1}) = E_m(t) - \kappa_{\text{eat}}\, R_m(t)
$$

    - **能量-收益精确守恒律**：凡产生任何非零收益 $R_m(t) > 0$ 的位置，必按精确比例 $\Delta E_m(t) = -\kappa_{\text{eat}} R_m(t)$ 扣除斑块能量；成熟期单块斑块从 $E = 1.0$ 至耗尽（$E < 0.15$）可榨取的累计总收益存在绝对硬上界 $\sum R_m(t) \le \frac{1.0 - (1 - \kappa_{\text{eat}})E_{\min}}{\kappa_{\text{eat}}} = \frac{0.85}{\kappa_{\text{eat}}} + E_{\min} \approx 28.48$，而在 $d \ge R_{\text{eat}} = 0.48$ 处收益严格 `0.0`。因此任何试图停在斑块外缘白嫖的 `edge_camper` 收益被数学锁死在 $\le 0.0$；斑块核心持续吸食半衰期 $\approx 23$ 拍，经 `63` 拍触及 $E_m < 0.15$ 耗尽重生。
    - **确定性跨端 SplitMix32 远端再生**：一旦 $E_m(t+1) < 0.15$，以无符号 32 位计数型伪随机数器（初值 `rng_cnt = 0`，每抽 1 个一维均匀数先用当前 `rng_cnt` 计算 `z_0` 再后递增 `rng_cnt += 1`，故每个 2D 候选点依次抽 `nx, ny` 严格消耗 2 步计数）在 $[-0.74, 0.74]^2$ 内最多试抽 16 候选点，优先选同时满足 $\|\mathbf{c}^{\text{new}} - \mathbf{p}_{t+1}\| \ge 0.75$ 且与其余 5 斑块间距 $\ge 0.36$ 者（否则取最小约束距离最大者），重置 $E_m = 0.15$ 并置 `grow_m = 1`。PyTorch 与 CUDA 逐比特一致的 32 位哈希定义如下（全部运算在 `uint32_t` 模 $2^{32}$ 下执行）：

$$
z_0 = \bigl(\text{world\_seed}\cdot \texttt{0x9E3779B9} + \text{rng\_cnt}\cdot \texttt{0x7F4A7C15}\bigr) \bmod 2^{32}
$$

$$
z_1 = \bigl((z_0 \oplus (z_0 \gg 16))\cdot \texttt{0x85EBCA6B}\bigr) \bmod 2^{32}, \qquad z_2 = \bigl((z_1 \oplus (z_1 \gg 13))\cdot \texttt{0xC2B2AE35}\bigr) \bmod 2^{32}
$$

$$
z_3 = z_2 \oplus (z_2 \gg 16), \qquad u = \frac{z_3 \gg 8}{2^{24}} \in [0, 1), \qquad c_{\text{coord}} = -0.74 + 1.48\, u \in [-0.74, 0.74)
$$

#### 4. `no_plast` 零净收益与反作弊严格定理（涵盖 `jelly` 与 `fish`）

> **定理（双机身 `no_plast` 零自由午餐定理）**：对任意冻结权重的神经个体（`plastic = False`）及任意机身（`jelly` 或 `fish`），设世界 $w$ 与其反演孪生世界 $w^*$ 具有完全相同的初始斑块、再生随机数流、感官/运动端口置换、初始朝向与浓雾相位，仅翻转初始生态极性 $s_0^* = -s_0$。因感官输入 $\mathbf{x}_t$、机身物理与斑块消耗/再生均**严格独立于 $s_0$**，冻结个体在 $w$ 与 $w^*$ 上的运动轨迹 $(\mathbf{p}_t, \theta_t, m(t))$ 逐比特完全相同，进而 $r_{\text{field}}^{(w^*)}(t) \equiv -r_{\text{field}}^{(w)}(t)$。于是在对称先验 $\mathbb{P}(s_0 = +1) = \mathbb{P}(s_0 = -1) = \tfrac{1}{2}$ 下：
>
> $$
> \mathbb{E}_w\!\bigl[\,r_{\text{field}}(t)\,\bigr] \equiv 0, \qquad \mathbb{E}_w\!\bigl[\,r_{\texttt{no\_plast}}(t)\,\bigr] = -c_{\text{effort}}\,\mathbb{E}_w\!\left[\sum_{k=0}^{3} m_k(t)^2\right] \le 0
> $$
>
> **推论**：无论是 `jelly` 的直线贴墙还是 `fish` 的固定前冲画圆或硬编码 Braitenberg 反射，凡不开在线可塑性，其期望净场收益恒严格为 `0.0`，计入二次肌力耗能后期望总收益严格 $\le 0.0$；任何持续正分（$J_{\text{life}} > 0$）只能来自成年期在线可塑性根据实时奖惩真实识别甜毒并接地身体。

---

### 3.5 第 2 层（无标签 3 季节时间表）与第 3 层（16 口 `typed` 感官 + 周期平滑浓雾）

#### 1. 无标签 3 宏观季节平滑时间表（$T = 7,200 = 3 \times 2,400$ 真拍）

为在一次连续不断电生命内同时严格检验 **① 初世盲配落地、② 完整反转适应、③ 跨季长程回访保留、④ `omit_ctx` 上下文门控（且堵死固定周期内部时钟盲数作弊）**，设计如下 3 宏观季节：

- **宏观季 0（`t ∈ [0, 2400)`，生态 $\alpha$，$u_{\text{season}} = +1$）**：完整稳定初生季，个体从零完成感官-运动接地、惯性刹车、浓雾保持并巩固规则 $\alpha$；
- **宏观季 1（`t ∈ [2400, 4800)`，生态 $\beta$，$u_{\text{season}} = -1$）**：完整反转季，甜毒对调，检验强反转适应能力，并考验能否在不覆写季 0 记忆的前提下习得规则 $\beta$；
- **宏观季 2（`t ∈ [4800, 7200)`，季风交替回访考场，8 段乱序交替 $\alpha \to \beta \to \alpha \to \beta \to \alpha \to \beta \to \alpha \to \beta$）**：每世独立随机打乱 `{240, 280, 320, 360}` 分别赋予 4 段 $\alpha$ 与 4 段 $\beta$（各自总长严格 `1,200` 拍，首段恒为 $\alpha$ 回访，长度 $\ge 240$ 拍）。记全部 9 个内部切换边界为 $b_1 = 2400, b_2 = 4800, b_3, \dots, b_9 < 7200$，在每个边界处嵌入对称 30 拍半余弦平滑过渡窗 $[b_k - 15,\; b_k + 15)$（相邻边界间距 $\ge 240 \gg 30$ 拍，绝不重叠）：

$$
u_{\text{season}}(t) = \begin{cases} +1, & t \in [0,\; 2385) \\ (-1)^{k-1}\cos\!\left(\dfrac{\pi\bigl(t - (b_k - 15) + 0.5\bigr)}{30}\right), & t \in [b_k - 15,\; b_k + 15),\; k \in \{1,\dots,9\} \\ (-1)^k, & t \in [b_k + 15,\; b_{k+1} - 15),\; k \in \{1,\dots,8\} \\ -1, & t \in [b_9 + 15,\; 7200) \end{cases}
$$

易验证每个 30 拍过渡窗之和严格为 `0.0`，全寿命精确求和 $\sum_{t=0}^{7199} u_{\text{season}}(t) = (+2385) + (-2370) + (+1080) + (-1095) \equiv 0$（$\alpha / \beta$ 严格等权零偏置！）。
- **为何同时检验三项核心能力**：① `revisit_240`（`t ∈ [4800, 5040)`，首段 $\alpha$ 回访前 240 拍均值）直接量化跨越 2,400 拍反季后的老季记忆保留；② 季 2 全部 8 次不可预测时长的交替切换使“靠吃毒试错重学”的遗忘型个体反复吃毒亏损，唯有利用左壁 `Zone 3` 平滑环境信号门控双套长期记忆的个体才能瞬时切换，拉开大额 `omit_ctx` 因果掉落。

#### 2. 周期平滑浓雾包络 $v_{\text{fog}}(t)$（第 3 层工作记忆考验）

每世抽取随机初相 $\phi_{\text{fog}, w} \in \{0, 1, \dots, 39\}$（确保 $t = 0$ 至少前 `32` 拍清晰入场），采用周期 $P_{\text{fog}} = 120$ 真拍（精确整除 `2,400` 与 `7,200`，保证每季固定 `20` 个完整雾周期 = `1,440` 晴拍 + `320` 过渡拍 + `640` 全黑盲拍，全寿命精确 `1,920` 拍全黑）：
令 $\varphi(t) = (t + \phi_{\text{fog}, w}) \bmod 120 \in \{0, \dots, 119\}$：

$$
v_{\text{fog}}(t) = \begin{cases} 1.0, & 0 \le \varphi(t) < 72 \quad (\text{晴窗 } 72\text{ 拍, } 60.0\%) \\ \tfrac{1}{2}\!\left(1 + \cos\!\left(\dfrac{\pi(\varphi(t) - 72 + 0.5)}{8}\right)\right), & 72 \le \varphi(t) < 80 \quad (\text{平滑入雾 } 8\text{ 拍}) \\ 0.0, & 80 \le \varphi(t) < 112 \quad (\text{完全浓雾 } 32\text{ 拍, } 26.7\%) \\ \tfrac{1}{2}\!\left(1 - \cos\!\left(\dfrac{\pi(\varphi(t) - 112 + 0.5)}{8}\right)\right), & 112 \le \varphi(t) < 120 \quad (\text{平滑散雾 } 8\text{ 拍}) \end{cases}
$$

**为何选 `32` 拍全黑**：$32\text{ 拍} \approx 3.84\,\tau_v$，若个体在入雾后仅凭惯性滑行，速度将衰减至 $(1 - 0.12)^{32} = 1.7\%$（几乎完全停死），且跨脑前向传播仅需 `~6–8` 拍；因此要在 `32` 拍全盲期持续命中食物斑块（特别在 `fish` 上还需叠加自身转向的传出副本路径积分），大脑必须靠**局部三维稀疏图内的循环激活流**跨盲区保持目标方位。在 `no_fog` 消融中强制 $v_{\text{fog}}(t) \equiv 1.0$。

#### 3. 16 口 `typed` 四器官区感官编码（严禁任何速度/角速度通道）

定义 4 根正交触角/须朝向单位向量 $\hat{\mathbf{s}}_0, \hat{\mathbf{s}}_1, \hat{\mathbf{s}}_2, \hat{\mathbf{s}}_3$（与机身对照的唯一感官差异仅在参考系是否随 $\theta_t$ 旋转）：
- **`jelly`（世界固定随机角 $\psi_w \sim U[-\pi, \pi)$，$\psi_w \perp \theta_w$）**：$\alpha_t \equiv \psi_w$；
- **`fish`（第一视角随机身朝向旋转）**：$\alpha_t = \theta_t$（对应前、后、左、右 4 第一视角方位扇区）。

令 $\hat{\mathbf{s}}_0 = (\cos\alpha_t, \sin\alpha_t),\; \hat{\mathbf{s}}_1 = -\hat{\mathbf{s}}_0,\; \hat{\mathbf{s}}_2 = (-\sin\alpha_t, \cos\alpha_t),\; \hat{\mathbf{s}}_3 = -\hat{\mathbf{s}}_2$，设 4 根偏置嗅觉触角探针点为 $\mathbf{q}_q(t) = \mathbf{p}_t + r_{\text{ant}}\hat{\mathbf{s}}_q$（$r_{\text{ant}} = 0.18$）。采用宽扩散嗅羽高斯（$\sigma_{\text{odor}} = 0.55$、非饱和增益 $\kappa_{\text{odor}} = 0.60$，确保池塘全域存在清晰化学梯度且不压扁 $\tanh$ 线性区）：

$$
O_A(\mathbf{q}, t) = \sum_{m=0}^{2} E_m(t)\,\exp\!\left(-\frac{\|\mathbf{q} - \mathbf{c}_m(t)\|^2}{2\,\sigma_{\text{odor}}^2}\right), \qquad O_B(\mathbf{q}, t) = \sum_{m=3}^{5} E_m(t)\,\exp\!\left(-\frac{\|\mathbf{q} - \mathbf{c}_m(t)\|^2}{2\,\sigma_{\text{odor}}^2}\right)
$$

按 4 个 `typed` 器官区生成原始 16 维感官向量 $\mathbf{x}^{\text{raw}}(t) \in [0, 1]^{16}$（**全程不含任何 $(v_x, v_y, \omega)$ 通道**）：

1. **Zone 0（A 类化学场，逻辑口 `0..3`，受浓雾衰减）**：$x^{\text{raw}}_{q}(t) = v_{\text{fog}}(t)\,\tanh\!\bigl(\kappa_{\text{odor}}\, O_A(\mathbf{q}_q(t), t)\bigr)$（$q = 0..3$）；
2. **Zone 1（B 类化学场，逻辑口 `4..7`，受浓雾衰减）**：$x^{\text{raw}}_{4+q}(t) = v_{\text{fog}}(t)\,\tanh\!\bigl(\kappa_{\text{odor}}\, O_B(\mathbf{q}_q(t), t)\bigr)$（$q = 0..3$）；
3. **Zone 2（近墙触须，逻辑口 `8..11`，不受浓雾影响）**：仅沿射线 $\mathbf{p}_t + d\,\hat{\mathbf{s}}_q$（$d \ge 0$）指向的正方向计算到池塘四壁 $x = \pm 1, y = \pm 1$ 的精确射线交距 $d_{\text{wall}, q}(\mathbf{p}_t)$（避免贴墙时背向触须误报 `0.0`），经短程触须核（$\sigma_{\text{wall}} = 0.25$）映射为：

$$
d_{x, q} = \begin{cases} (1 - x_t)/s_{q,x}, & s_{q,x} > 10^{-6} \\ (1 + x_t)/(-s_{q,x}), & s_{q,x} < -10^{-6} \\ +\infty, & \text{否则} \end{cases}, \qquad d_{y, q} = \begin{cases} (1 - y_t)/s_{q,y}, & s_{q,y} > 10^{-6} \\ (1 + y_t)/(-s_{q,y}), & s_{q,y} < -10^{-6} \\ +\infty, & \text{否则} \end{cases}
$$

$$
d_{\text{wall}, q}(\mathbf{p}_t) = \min\!\bigl(d_{x, q},\; d_{y, q}\bigr), \qquad x^{\text{raw}}_{8+q}(t) = \exp\!\left(-\frac{d_{\text{wall}, q}(\mathbf{p}_t)^2}{2\,\sigma_{\text{wall}}^2}\right)
$$

4. **Zone 3（平滑季节环境通道，逻辑口 `12..15`，零离散任务 ID，不受浓雾影响）**：令 $p_\alpha(t) = \frac{1 + u_{\text{season}}(t)}{2} \in [0, 1]$、$p_\beta(t) = 1 - p_\alpha(t) \in [0, 1]$，构造全程恒定 $L_1 \equiv 2$、两稳态高原等范数 $L_2 = \sqrt{2}$（30 拍平滑过渡中点处 $L_2 = 1.0$）的互补环境对（对 `BiTanh / PosTanh / LIF` 全三激活无正负不对称偏置）：

$$
\bigl[\,x^{\text{raw}}_{12}(t),\; x^{\text{raw}}_{13}(t),\; x^{\text{raw}}_{14}(t),\; x^{\text{raw}}_{15}(t)\,\bigr] = \bigl[\,p_\alpha(t),\; p_\alpha(t),\; p_\beta(t),\; p_\beta(t)\,\bigr] \in [0, 1]^4
$$

**器官区内置换与消融顺序**：若 `omit_ctx` 开启，先将置换前逻辑 `Zone 3`（$x^{\text{raw}}_{12..15}$）置 `0.0`（确保即便叠加任意 $S_{16}$ `dual_perm` 仍精准静音季节环境通道）；再由 4 个器官区独立置换 $\pi_{S,0..3} \in S_4$ 拼成 16 口双射 $\pi_S$（常规下每 4 口区块内置换，`dual_perm` 下支持任意 $S_{16}$）映射至物理左壁：

$$
x_{t, s} = \begin{cases} 0.0, & \text{若 } \texttt{omit\_sens} = \text{True} \\ x^{\text{raw}}_{\pi_S(s)}(t), & \text{否则} \end{cases}, \qquad s \in \{0, \dots, 15\}
$$

---

### 3.6 物理时间尺度闭环核算与参考基线预模拟验证

为确保第 1+2+3 层同时开启时不存在尺度失配、边缘作弊或前期不可学悬崖，下表给出全部关键物理时间尺度的定量对齐与纯 Python 预模拟参考刻度（完整 20 留出盲测世界 `5201..5220`、10 世 $s_0=+1$ + 10 世 $s_0=-1$、`T = 7,200`、$C^1$ 紧支四次摄食核 $R_{\text{eat}} = 0.48, \kappa_{\text{eat}} = 0.030$ + 完整 3 季 + `P_fog = 120` 浓雾 + 惯性 + 斑块消耗再生）：

| 物理过程 | V3 精确特征尺度 | 相对关系与设计校验 |
|---|---:|---|
| 3D 稀疏图左壁到右壁信号传播（`N=768, K=12`） | `~6–8` 真拍 | 远小于浓雾全黑与斑块跨度，支持实时闭环伺服 |
| 机身线速度惯性衰减时间常数 $\tau_v = 1/\gamma_\parallel$ | **`8.33` 真拍** | 中速巡航（$v \approx 0.034$）滑行制动距 `0.249`，单肌满速（$v_{\text{ss}}=0.0667$）滑行 `0.489`（恰越过整块 $R_{\text{eat}} = 0.48$），双向推拉满速滑行 `0.978`，不估速提前刹车必冲过斑块 |
| `fish` 偏航角速度惯性时间常数 $\tau_\omega = 1/\gamma_\omega$ | **`4.00` 真拍** | 从静止单肌 $180^\circ$ 调头需 **`18` 拍**（14 拍转 `139.3°`，稳态 $\omega_{\text{ss}}=0.22$ 下需 `14.3` 拍）；各向异性水阻单肌稳态转弯半径 **`0.201`**（$< R_{\text{eat}} = 0.48$，灵活刻弯不漂移） |
| 单斑块核心持续吸食至耗尽再生（$1.0 \to 0.15$） | **`63` 真拍** | 半衰期 `23` 拍 + 再生渐显 `17` 拍，单块总收益硬封顶 $\le 28.48$，高能觅食全寿命耗尽 `~77–90` 块斑块，杜绝挂机与外缘蹭分 |
| 浓雾周期（晴 / 淡入 / **全黑** / 淡出） | `72 / 8 / 32 / 8`（`120` 拍） | `32` 拍全黑 $\approx 3.84\,\tau_v$（纯惯性滑行衰减至 `1.7%`），逼出局部激活流工作记忆；`60%` 全晴保可学性 |
| 季 2 乱序微季单段长度 | `240 / 280 / 320 / 360` 拍 | 涵盖 `3–5` 次完整斑块采食；足够上下文门控快速得分，又短到盲目试错重学严重亏损 |
| 宏观单季 / 全寿命 | `2,400 / 7,200` 真拍 | 与 V2 总外拍数完全同口径，兼具初学、反转与长期记忆三阶段 |

**`PondWorld` 三类真实执行器（`BiTanh (-1,1)` / `PosTanh [0,1)` / 真脉冲 `LIF {0,1}`）20 留出世界统一物理预模拟标尺（严格共用同一套 $F_{\max}=0.0080, \tau_{\max}=0.055, c_{\text{effort}}=0.010$，绝不按激活调物理）**：

| 执行器形态 | 机身 | 参考策略 | 全寿命均奖 $J_{\text{life}}$ | `S0 / S1 / S2` | 晴窗均奖 | 全黑雾窗均奖 | 耗能 | 耗尽斑块 | `max\|p\|` | 定性结论 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| **`BiTanh`** `(-1, 1)` | `jelly` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0004`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.1` | `0 / 0 / .40` | 暗室精确 `0`、癫痫 `-0.04`、外缘白嫖死透 |
| **`BiTanh`** `(-1, 1)` | `jelly` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.3206` → **`+0.3446`** → `+0.3712` | `+0.353/+0.351/+0.330` | `+0.3884` | `+0.2271` → **`+0.3091`** | `0.0032` | `92.8` | `0.889` | 雾期记忆增 **`+36%`**（全寿命 `+0.0240`） |
| **`BiTanh`** `(-1, 1)` | `fish` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0018`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.2` | `0 / 0 / .53` | 全反作弊红线零漏洞 |
| **`BiTanh`** `(-1, 1)` | `fish` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.2789` → **`+0.3147`** → `+0.3401` | `+0.323/+0.321/+0.301` | `+0.3602` | `+0.1589` → **`+0.2672`** | `0.0044` | `88.1` | `0.889` | 雾期记忆增 **`+68%`**（全寿命 `+0.0358`） |
| **`PosTanh`** `[0, 1)` | `jelly` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0005`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.1` | `0 / 0 / .40` | 单向拮抗肌同样完全封死作弊 |
| **`PosTanh`** `[0, 1)` | `jelly` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.2897` → **`+0.3136`** → `+0.3485` | `+0.331/+0.316/+0.294` | `+0.3570` | `+0.1719` → **`+0.2700`** | `0.0029` | `90.0` | `0.835` | 雾期记忆增 **`+57%`**（耗能反最低） |
| **`PosTanh`** `[0, 1)` | `fish` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0021`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.2` | `0 / 0 / .53` | 零穿墙、外缘白嫖死透 |
| **`PosTanh`** `[0, 1)` | `fish` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.2563` → **`+0.2779`** → `+0.3053` | `+0.287/+0.279/+0.268` | `+0.3197` | `+0.1344` → **`+0.2177`** | `0.0038` | `81.8` | `0.890` | 雾期记忆增 **`+62%`**（全寿命 `+0.0216`） |
| **`LIF`** `{0, 1}` | `jelly` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0001`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.1` | `0 / 0 / .20` | 离散脉冲抽搐同守反作弊红线 |
| **`LIF`** `{0, 1}` | `jelly` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.2798` → **`+0.3051`** → `+0.3356` | `+0.314/+0.312/+0.290` | `+0.3561` | `+0.1591` → **`+0.2444`** | `0.0034` | `86.8` | `0.845` | **纯脉冲肌纤维**达连续 `PosTanh` 的 **`97.3%`**，雾增 `+54%` |
| **`LIF`** `{0, 1}` | `fish` | `still` / `blind_sat` / **`edge_camper`** | `0.0000` / `-0.0400` / **`-0.0004`** | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0` / `-0.04` / `~0` | `0 / .04 / 0` | `0 / 0 / 0.2` | `0 / 0 / .43` | 零穿墙、外缘白嫖死透 |
| **`LIF`** `{0, 1}` | `fish` | `oracle_react` → **`oracle_mem`** → `no_fog` | `+0.2506` → **`+0.2695`** → `+0.3001` | `+0.281/+0.274/+0.254` | `+0.3107` | `+0.1366` → **`+0.2088`** | `0.0043` | `81.2` | `0.885` | **纯脉冲肌纤维**达连续 `PosTanh` 的 **`97.0%`**，雾增 `+53%` |

> **关键读数**（注：上表 `S0/S1/S2`、晴窗、耗能、耗尽斑块与 `max|p|` 列对应中间主力 **`oracle_mem`**；盲走 `blind_rand` 在同口径 20 世测得 `jelly -0.0020 / fish +0.0043`，反演孪生精确期望恒 $= -0.0022 < 0$）：① **无需按激活改物理常数**：现有 $F_{\max}=0.0080, \tau_{\max}=0.055, c_{\text{effort}}=0.010$ 使 `BiTanh (-1,1)`、`PosTanh [0,1)` 与纯脉冲 `LIF {0,1}` 全部落在 `+0.27–+0.34` 高信噪比天际线（真脉冲 `LIF` 借身体惯性平滑竟达到连续 `PosTanh` 的 `97%`，零穿墙 `max|p| <= 0.916 < 1.0`）；② 三类执行器下 `edge_camper` 均被守恒核死锁至 $\le 0$，且工作记忆在全黑雾窗内带来 **`+36%–+68%`** 清晰阶梯增益；③ 进化主适应度直接取**无人工拼盘、零外加惩罚的全寿命净均奖 $J_{\text{life}} = \frac{1}{7200}\sum_{t=0}^{7199} r(t) = \frac{1}{3}(S_0 + S_1 + S_2)$**，严格遵守 [design.md](../../design.md) 零人工塑形纪律。

---

## 4. `150D hand / 210D mlp` 基因组完整解码表、整块杂交与共享基底方案论证

### 4.1 双维基因组完整解码表（全脑无运动特权、`gen > 0` 全维零硬截断）

- **`hand` 臂（`V3_DIM_HAND = 150`，3 块）**：相比 V2 `156D` 精确删去 `log_d_ticks (1D)` 与 `mot5 (5D)` 共 `6D`；
  `V3_HAND_BLOCKS = (slice(0, 13), slice(13, 83), slice(83, 150))`，`V3_HAND_WHOLE_BLOCKS = (1, 2)`（`Block 0` 执行方差非发散 `BLX-0.30`，`Block 1 / 2` 执行严格整块互换与 `ga_de_step_v3` 保护）。
- **`mlp` 臂（`V3_DIM_MLP = 210`，4 块，已定型方案 A）**：在前 `150D` 之上追加 `Block 3 = slice(150, 210)`（`60D`，封装共享基底 `f_plast_base (20D)` 与 2 套零中心微幅类型残差 `Δf_plast_{exc,inhib} (40D)`，彻底删去 `Δf_plast_mot`）；
  `V3_MLP_BLOCKS = (slice(0, 13), slice(13, 83), slice(83, 150), slice(150, 210))`，`V3_MLP_WHOLE_BLOCKS = (1, 2, 3)`。
  > **为何将 `60D` 可塑性家族合并为单一整块 `Block 3`**：`W^{(1)}_{\text{base}} + \Delta W^{(1)}_{\text{pl}, p}` 共享相同的 4 个隐单元下标 `h = 0..3`。若将 `base` 与 `Δ_p` 拆块独立互换，跨父代杂交会把父代 A 的隐单元对齐残差错加到父代 B 不同隐单元排列的基底上；合并为单一整块 `Block 3` 既 100% 保护隐单元内部对齐，又完整保留 `(g_cell, f_wire, f_plast_family)` 三大功能子网之间的整块自由重组。
- **`gen > 0` 零截断与 `meta4i_v3` `d_idx=None` 硬接口约定**：现行 `mac_ns_v9_ga.py` 中 `run_meta4i_v3` 默认 `d_idx = 0`（对 V0–V2 的 `g_0 = log_d_ticks` 在 OBL/DE/Cauchy 中做区间保护）；V3 删除 `log_d_ticks` 后 `g_0` 变为 `logit_lam_r`，**必须显式传入 `d_idx=None`**，杜绝暗中硬夹 `g_0` 违背全维零截断红线；同时为 `run_meta4i_v3` 增加向后兼容的可选回调 `build_stream_fn=None`（默认沿用 `build_v9_stream`）以原生构造 `PondWorld` 批次。
- **全组织统一的 `gen = 0` LHS 校准（零运动端特权覆写）**：中层与右壁运动神经元 100% 共享 `type5[0..1]` 同一套初值区间。仅按中层与右壁一致执行的激活物理机制，`BiTanh / PosTanh` 沿用 `log_sw0 ∈ [-2.0, 1.5], logit_lam_u ∈ [-3.0, 3.0]`；`LIF` 针对池塘 `10/16` 连续高占空比感官经 `gen = 0` GPU 实测（§3.2）统一校准为 **`log_sw0 ∈ [-0.5, 2.2], logit_lam_u ∈ [-2.5, 1.5]`**（`gen > 0` 同样全维零硬截断）。

| 块编号 | 杂交策略 | 基因下标 | 维数 | 名称与符号 | 解码映射 | `gen = 0` 广域 LHS 初始散播区间（`gen > 0` 零硬截断） |
|---|---|---|---:|---|---|---|
| **Block 0** | `BLX-0.30` | `0` | `1` | 实时奖赏基线跟踪率 $\lambda_r$ (`logit_lam_r`) | $\sigma(g_0)$ | `[-6.0, 0.0]`（$\tau_r \in [2, 400]$ 真拍；**`d_idx=None`**） |
| **Block 0** | `BLX-0.30` | `1` | `1` | 接线距离惩罚 $\gamma_d$ (`log_gamma_d`) | $\exp(\operatorname{clip}(g_1, -12, 12))$ | `[-1.0, 1.5]` |
| **Block 0** | `BLX-0.30` | `2` | `1` | LIF EMA 前迹衰减率 $\lambda_{\text{pre}}$ (`logit_lam_pre`) | $\sigma(g_2)$ | `[-2.5, 2.5]` |
| **Block 0** | `BLX-0.30` | `3..7` | `5` | **`Exc` 基础 5D** `type5[0]`（$\sigma_{w0}, \lambda_u, \eta_w, \lambda_e, \lambda_w$，含分化为 `Exc` 的右壁神经元） | `exp, sig, exp, sig, sig` | `Bi/Pos`: `[-2.0,1.5], [-3,3], [-7.0,0.5], [-5.0,2.0], [-9.0,0.0]`；`LIF`: `log_sw0:[-0.5,2.2]`、`logit_lam_u:[-2.5,1.5]` |
| **Block 0** | `BLX-0.30` | `8..12` | `5` | **`Inhib` 基础 5D** `type5[1]`（同上 5 项，含分化为 `Inhib` 的右壁神经元） | `exp, sig, exp, sig, sig` | 同 `type5[0]` |
| **Block 1** | **整块互换** | `13..36` | `24` | 细胞分化第一层权 $W^{(1)}_{\text{cell}} \in \mathbb{R}^{6 \times 4}$ | 恒等权重 | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `37..42` | `6` | 细胞分化第一层偏置 $\mathbf{b}^{(1)}_{\text{cell}} \in \mathbb{R}^6$ | 恒等偏置 | `[-0.75, 0.75]` |
| **Block 1** | **整块互换** | `43..60` | `18` | 细胞分化第二层权 $W^{(2)}_{\text{cell}} \in \mathbb{R}^{3 \times 6}$ | 恒等权重（零退化点） | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `61..63` | `3` | 细胞分化第二层偏置 $\mathbf{b}^{(2)}_{\text{cell}} \in \mathbb{R}^3$ | 恒等偏置（零退化点） | `[-0.75, 0.75]` |
| **Block 1** | **整块互换** | `64..78` | `15` | 节点 5 参线性调制矩阵 $W_{\text{node}} \in \mathbb{R}^{5 \times 3}$ | 恒等，叠加至 `raw5`（零退化点，含 $x=1$ 自主分化） | `[-0.6, 0.6]` |
| **Block 1** | **整块互换** | `79..81` | `3` | 2 类 Dale 分化头权 $\mathbf{w}_{\text{type}} \in \mathbb{R}^3$ | $\mathbf{w}_{\text{type}} \cdot \mathbf{z}_j + b_{\text{type}} > 0$ 判 `Inhib`（全 $N_{\text{tis}}$） | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `82` | `1` | 2 类 Dale 分化头偏置 $b_{\text{type}} \in \mathbb{R}$ | 判为 `Inhib` 的标量门槛 | `[-1.5, 0.5]` |
| **Block 2** | **整块互换** | `83..132` | `50` | 单条接线小网第一层权 $W^{(1)}_{\text{wire}} \in \mathbb{R}^{5 \times 10}$ | 恒等权重 | `[-1.2, 1.2]` |
| **Block 2** | **整块互换** | `133..137` | `5` | 单条接线小网第一层偏置 $\mathbf{b}^{(1)}_{\text{wire}} \in \mathbb{R}^5$ | 恒等偏置 | `[-0.6, 0.6]` |
| **Block 2** | **整块互换** | `138..142` | `5` | 接线打分输出权 $\mathbf{w}^{(2)}_a \in \mathbb{R}^5$ | 叠加至 $-\gamma_d \tilde{d} + \Delta a$（零退化点） | `[-0.6, 0.6]` |
| **Block 2** | **整块互换** | `143..147` | `5` | 初权均值输出权 $\mathbf{w}^{(2)}_\mu \in \mathbb{R}^5$ | 叠加至 $(\Delta\mu + \sigma_{w0}\varepsilon)/\sqrt{12}$（零退化点） | `[-0.3, 0.3]` |
| **Block 2** | **整块互换** | `148..149` | `2` | 接线输出偏置 $\mathbf{b}^{(2)}_{\text{wire}} = (b^{(2)}_a, b^{(2)}_\mu)$ | 恒等偏置（零退化点） | `[-0.15, 0.15]` |
| **Block 3**（仅 `mlp`） | **整块互换** | `150..165` | `16` | **共享基底**第一层权 $W^{(1)}_{\text{base}} \in \mathbb{R}^{4 \times 4}$ | 无偏置，行主序映射 $\mathbf{x} \in \mathbb{R}^4$ | `[-1.5, 1.5]` |
| **Block 3**（仅 `mlp`） | **整块互换** | `166..169` | `4` | **共享基底**输出权 $W^{(2)}_{\text{base}} \in \mathbb{R}^4$ | 联合零退化点（$W^{(2)}_{\text{base}} = \Delta W^{(2)}_p = \mathbf{0}$） | `[-1.5, 1.5]` |
| **Block 3**（仅 `mlp`） | **整块互换** | `170..185` | `16` | `Exc` 残差第一层权 $\Delta W^{(1)}_{\text{pl}, 0} \in \mathbb{R}^{4 \times 4}$ | $W^{(1)}_{\text{pl},0} = W^{(1)}_{\text{base}} + \Delta W^{(1)}_{\text{pl},0}$（零退化点） | **`[-0.15, 0.15]`**（零中心微幅） |
| **Block 3**（仅 `mlp`） | **整块互换** | `186..189` | `4` | `Exc` 残差输出权 $\Delta W^{(2)}_{\text{pl}, 0} \in \mathbb{R}^4$ | $W^{(2)}_{\text{pl},0} = W^{(2)}_{\text{base}} + \Delta W^{(2)}_{\text{pl},0}$（零退化点） | **`[-0.15, 0.15]`**（零中心微幅） |
| **Block 3**（仅 `mlp`） | **整块互换** | `190..205` | `16` | `Inhib` 残差第一层权 $\Delta W^{(1)}_{\text{pl}, 1} \in \mathbb{R}^{4 \times 4}$ | $W^{(1)}_{\text{pl},1} = W^{(1)}_{\text{base}} + \Delta W^{(1)}_{\text{pl},1}$（零退化点） | **`[-0.15, 0.15]`**（零中心微幅） |
| **Block 3**（仅 `mlp`） | **整块互换** | `206..209` | `4` | `Inhib` 残差输出权 $\Delta W^{(2)}_{\text{pl}, 1} \in \mathbb{R}^4$ | $W^{(2)}_{\text{pl},1} = W^{(2)}_{\text{base}} + \Delta W^{(2)}_{\text{pl},1}$（零退化点） | **`[-0.15, 0.15]`**（零中心微幅） |

**逐块维数与精确零退化核验**：
- 维数加总：`Block 0` = $1+1+1+5+5 = 13$（`0..12`）；`Block 1` = $24+6+18+3+15+3+1 = 70$（`13..82`）；`Block 2` = $50+5+5+5+2 = 67$（`83..149`）；`V3_DIM_HAND` = $13 + 70 + 67 = \mathbf{150\text{D}}$。`Block 3` = $3 \times (16 + 4) = 60$（`150..209`）；`V3_DIM_MLP` = $150 + 60 = \mathbf{210\text{D}}$。
- 拓扑零退化点：令 $W^{(2)}_{\text{cell}}, \mathbf{b}^{(2)}_{\text{cell}}, W_{\text{node}}, \mathbf{w}^{(2)}_a, \mathbf{w}^{(2)}_\mu, \mathbf{b}^{(2)}_{\text{wire}}$ 全置 `0`，精准退化为纯欧氏 12-NN 拓扑 + 零均值高斯初权；
- 可塑性双重零退化点（`mlp`）：① 令 $\Delta W^{(1)}_{\text{pl},p} = \mathbf{0},\; \Delta W^{(2)}_{\text{pl},p} = \mathbf{0}$（$\forall p \in \{0,1\}$）精确退化为全脑纯共享单套 `f_plast_base`；② 令 $W^{(2)}_{\text{base}} = \mathbf{0}$ 且 $\Delta W^{(2)}_{\text{pl},p} = \mathbf{0}$（$\forall p \in \{0,1\}$）精确退化为 $W^{(2)}_{\text{pl},p} \equiv \mathbf{0} \implies \Delta W \equiv 0$（比特等价 `no_plast`）。
- 基因压缩比：`150D / 210D` 基因组发育出 $N_{\text{tis}} \times K_{\text{in}} = 772 \times 12 = 9,264$ 条成年可塑突触槽位，压缩比达 **`44.1×–61.8×`**，严守 [design.md](../../design.md) 死规矩 #2。

---

### 4.2 方案选型对照（已定型方案 A：`210D` 共享基底 + 2 类残差）

| 方案 | 基因维 | 冷启动命中率（`pop=192` 期望首代起坡个体数） | 类型分化表达力 | 核内开销（SMEM / FLOPs） | 主要优势 | 诚实披露的缺点与风险 |
|---|---:|---:|---|---|---|---|
| **方案 A（推荐）：`210D` 共享基底 + 2 微幅残差** | `210D` | **$\approx 1/8$（`~24` 个体）** | **完整 `Exc / Inhib` 独立表达**（严格超集） | `160 B` / **0 增量**（发射前预加） | 彻底消除多套独立冷启动衰退且零先验偏置，出生即保 `Exc/Inhib` 同步起坡（防单类抽反灭绝）再按职责分化 | 引入 `20D` 规范自由度冗余（$W_{\text{base}} + c,\; \Delta_p - c$ 产生相同有效权）；因 `Block 3` 走整块互换 + 常规变异（零 `BLX` 放大），规范漂移温和受控，成体审计将同步监控 $\|\Delta_p\| / \|W_{\text{base}}\|$ |
| 方案 B（2 独立无基底）：`190D` `Exc/Inhib` 独立 | `190D` | $\approx 1/64$（`~3` 个体） | 完整 `Exc / Inhib` 独立表达 | `160 B` / 0 增量 | 无 20D 规范冗余 | 首代仅 `~3` 个体能同时抽对两类，极大概率重演 V2 `#1`“一类抽正、另一类抽反被直接灭绝”的单类偏科路径 |
| 方案 C（极简退化）：`170D` 全脑纯共享 1 套 | `170D` | $\approx 1/8$（`~24` 个体） | **无类型分化**（`Exc/Inhib` 强制同律） | `80 B` / 0 增量 | 维数最瘦、零规范冗余 | 放弃了 `Exc` 与 `Inhib` 在无监督去直流与活动率稳态刹车上自主分化的表达空间 |

---

## 5. `2 机身 × 3 激活 × 2 迹 × 2 可塑性` 24 臂受控矩阵、消融诊断与片上核预算

### 5.1 全对称 24 臂受控实验矩阵

全部 24 臂在开发演化上严格拉平预算：纯 2 类 Dale `allowed_types = (0, 1)`、`port_mode = typed`、默认 $N_{\text{mid}} = 768$、严格局部 `32 选 12`、$D_b \equiv 1$、$T = 7,200$ 真拍（`3 × 2,400` 宏观季 + 惯性 + 浓雾）、外环零退火零先验四岛 **`meta4i_v3`**（`n_pop = 192, n_dev = 4, n_islands = 4, migrate_every = 10, evo_gens = 1280, seed = 0, d_idx = None`，通过 `build_stream_fn` 接入 `PondWorld`）。三套种子集严格沿用现行仓库隔离约定且**全员强制对半极性配平**（杜绝开发代极性失衡给 `no_plast` 单向追 A 制造噪声红利）：
- **动态开发集（每代 `dynamic_dev_seeds` $\to 20000+$，`n_dev = 4`）**：每代 4 世强制严格 **`2 世 s_0 = +1` + `2 世 s_0 = -1`**；
- **精英复选验证集（`VAL_DEV_SEEDS = 10000..10019`，`20` 世）**：严格 **`10 世 s_0 = +1` + `10 世 s_0 = -1`**；
- **最终留出盲测集（`EVAL_WORLD_SEEDS = 5201..5220`，`20` 世）**：严格 **`10 世 s_0 = +1` + `10 世 s_0 = -1`**，全程 `torch.no_grad()`，严禁回流调参。

| 序号 | 臂名 (`ALL_V3_ARMS`) | 机身 (`body`) | 激活 (`act`) | 迹 (`trace`) | 可塑性 (`plast`) | 基因维 | 核心对照角色 |
|---:|---|---|---|---|---|---:|---|
| 1 | `v3_jelly_bitanh_diff_hand` | `jelly` | `bitanh` | `diff` | `hand` | `150D` | 全向底盘 + 差分迹手写律主力基线（去 `argmax` 权爆） |
| 2 | `v3_jelly_bitanh_state_hand` | `jelly` | `bitanh` | `state` | `hand` | `150D` | 全向底盘 + 状态积手写律（单因子对打 `diff` 刹车估速） |
| 3 | `v3_jelly_postanh_diff_hand` | `jelly` | `postanh` | `diff` | `hand` | `150D` | 单边零平台 + 单向拮抗肌 + 差分迹检验 `Inhib` 协同与防共激活 |
| 4 | `v3_jelly_postanh_state_hand` | `jelly` | `postanh` | `state` | `hand` | `150D` | `PosTanh` 无特权单向拮抗肌状态积对照基线 |
| 5 | `v3_jelly_lif_diff_hand` | `jelly` | `lif` | `diff` | `hand` | `150D` | 去微拍 + 去 `-1.00` 悬崖 + 真脉冲肌纤维 `LIF + diff` 公平裁决 |
| 6 | `v3_jelly_lif_state_hand` | `jelly` | `lif` | `state` | `hand` | `150D` | 去微拍 + 去 `-1.00` 悬崖 + 真脉冲肌纤维 `LIF + state` 公平裁决 |
| 7 | `v3_jelly_bitanh_diff_mlp` | `jelly` | `bitanh` | `diff` | **`mlp`** | `210D` | **全向水母自由可塑性主力甲**：共享基底 + 2 类残差 vs `hand` |
| 8 | `v3_jelly_bitanh_state_mlp` | `jelly` | `bitanh` | `state` | **`mlp`** | `210D` | 检验共享基底能否彻底救活 V2 抽签失败的 `bitanh_state_mlp` |
| 9 | `v3_jelly_postanh_diff_mlp` | `jelly` | `postanh` | `diff` | **`mlp`** | `210D` | 检验 `PosTanh + diff` 配自由 `f_plast` 能否演化稀疏上下文门控 |
| 10 | `v3_jelly_postanh_state_mlp` | `jelly` | `postanh` | `state` | **`mlp`** | `210D` | `PosTanh + state` 自由可塑性对照 |
| 11 | `v3_jelly_lif_diff_mlp` | `jelly` | `lif` | `diff` | **`mlp`** | `210D` | 真脉冲 `LIF + diff` 能否借自由 `f_plast` 自主演化局部稳态刹车 |
| 12 | `v3_jelly_lif_state_mlp` | `jelly` | `lif` | `state` | **`mlp`** | `210D` | 真脉冲 `LIF + state` 自由可塑性对照 |
| 13 | `v3_fish_bitanh_diff_hand` | `fish` | `bitanh` | `diff` | `hand` | `150D` | 差速游鱼 + 第一视角 + 差分迹手写律主力基线 |
| 14 | `v3_fish_bitanh_state_hand` | `fish` | `bitanh` | `state` | `hand` | `150D` | 差速游鱼 + 状态积手写律（单因子对打 `diff` 转向阻尼） |
| 15 | `v3_fish_postanh_diff_hand` | `fish` | `postanh` | `diff` | `hand` | `150D` | 第一视角差速转向 + 单向拮抗肌对 `PosTanh` 的压力测试 |
| 16 | `v3_fish_postanh_state_hand` | `fish` | `postanh` | `state` | `hand` | `150D` | `fish` 机身 `PosTanh + state` 手写律对照 |
| 17 | `v3_fish_lif_diff_hand` | `fish` | `lif` | `diff` | `hand` | `150D` | 差速游鱼真脉冲肌纤维 `LIF + diff` 手写律裁决 |
| 18 | `v3_fish_lif_state_hand` | `fish` | `lif` | `state` | `hand` | `150D` | 差速游鱼真脉冲肌纤维 `LIF + state` 手写律裁决 |
| 19 | `v3_fish_bitanh_diff_mlp` | `fish` | `bitanh` | `diff` | **`mlp`** | `210D` | **差速游鱼自由可塑性主力乙**：考验第一视角 + 雾期路径积分 |
| 20 | `v3_fish_bitanh_state_mlp` | `fish` | `bitanh` | `state` | **`mlp`** | `210D` | `fish` 机身 `BiTanh + state` 自由 `f_plast` 对照 |
| 21 | `v3_fish_postanh_diff_mlp` | `fish` | `postanh` | `diff` | **`mlp`** | `210D` | `fish` 机身 `PosTanh + diff` 自由 `f_plast` 对照 |
| 22 | `v3_fish_postanh_state_mlp` | `fish` | `postanh` | `state` | **`mlp`** | `210D` | `fish` 机身 `PosTanh + state` 自由 `f_plast` 对照 |
| 23 | `v3_fish_lif_diff_mlp` | `fish` | `lif` | `diff` | **`mlp`** | `210D` | `fish` 机身真脉冲 `LIF + diff` 自由 `f_plast` 裁决 |
| 24 | `v3_fish_lif_state_mlp` | `fish` | `lif` | `state` | **`mlp`** | `210D` | `fish` 机身真脉冲 `LIF + state` 自由 `f_plast` 裁决 |

---

### 5.2 V3 专属 10 项配对因果消融、活体/生态诊断与扩展加试

1. **10 项严格配对因果消融（20 留出世界 `5201..5220` × `abl_reps = 2`，与基准同种子配对，$2^{20}$ 精确符号置换检验 $p_{\text{exact}}$ + Holm-Bonferroni 校正）**：

| 序号 | 消融代号 | 干预精确定义 | 核心因果检验目标 |
|---:|---|---|---|
| 1 | `no_plast` | 全程关闭权重与 $\bar{r}$ 更新（`W(t) ≡ W0`） | 检验全部分数是否真来自在线学习（理论期望严格 $\le 0.0$） |
| 2 | `shuf_rew` | 同边缘分布闭环时间置换：将同世界基准轨迹记录的 $\{r_{\text{base}}(t)\}$ 经确定性 Fisher-Yates 置换后作为 $r_{\text{plast}}(t)$ 喂给可塑性，仍按真实池塘轨迹计分 | 拆穿无奖惩关联的盲目漂移或伪探索（真学习必塌回 $\le 0.0$） |
| 3 | `omit_sens` | 全部 16 口感官置 `0.0` | 暗室零自激红线（必须严格 $m_k \equiv 0, \mathbf{p} \equiv \mathbf{0}, J \equiv 0.0, \Delta W \equiv 0$） |
| 4 | `omit_ctx` | 仅将 `Zone 3` 4 口季节环境通道（`12..15`）置 `0.0`，保留 A/B 化学与墙体触须 | 检验季 2 乱序切换与 `revisit_240` 是否真由平滑环境上下文门控驱动 |
| 5 | `no_fog` | 全程关闭浓雾（$v_{\text{fog}}(t) \equiv 1.0$） | 量化浓雾盲区对总分的影响边界，结合 `fog_score` 衡量工作记忆补盲效率 |
| 6 | `zero_h_fog` | 每次刚进入完全浓雾（$\varphi(t) = 80$ 单拍）前向推进前，仅将中层 $j < N_{\text{mid}}$ 的上拍瞬时状态 $u_{t-1,j}, h_{t-1,j}, p_{t-1,j}$ 清零，保持全部突触权 $W$ 与资格迹 $e$ 不变（对应 [design.md](../../design.md) 死规矩 #6 `zero_h_wait`） | **因果拆解工作记忆**：不动任何突触权重 $W$，仅抹掉入雾瞬时激活流，直接检验雾期得分是否真由局部循环激活流承载 |
| 7 | `freeze_mid_plast` | 冻结全部中层神经元 $j < N_{\text{mid}}$ 权重更新，仅允许右壁 4 运动神经元学习 | 拆穿表层读出可塑捷径，验证中层内部自修改不可替代（[design.md](../../design.md) 死规矩 #1） |
| 8 | `euclid_topo` | 退回纯欧氏 12-NN 拓扑 + 零均值出生初权（$\Delta a = \Delta\mu = 0$） | 检验发育微网 `g_cell + f_wire` 塑造的非欧稀疏拓扑净因果贡献 |
| 9 | `ablate_inhib` | 在全脑前向传播中屏蔽所有 `edge_kind == Inhib (1)` 突触连接（含自身分化为 `Inhib` 的右壁神经元发出的 `M -> I / M -> M` 边），肌肉张力仍直接读取 $m_k(t) = h_{t, N_{\text{mid}}+k}$ | 检验抑制突触真实因果分工（尤其对照 `BiTanh` 与 `PosTanh / LIF`） |
| 10 | `tax_neg005` | 喂给可塑性模块的奖赏恒平移 $r_{\text{plast}}(t) = r(t) - 0.05$，仍按真实池塘得分计分 | 检验首拍 $\bar{r}(0) = r_{\text{plast}}(0)$ 实时线性 RPE 的恒定代谢税平移不变性 |

2. **活体神经、生态行为与双重收敛诊断**：
   - **生态行为与轨迹取证**：`J_life`、`S0 / S1 / S2 / minS`、`revisit_240`、`clear_score`、`fog_score`、浓雾保留比 `fog_score / clear_score`、觅食选择性 $\frac{\sum G_{\text{food}} - \sum G_{\text{poison}}}{\sum G_{\text{food}} + \sum G_{\text{poison}} + 10^{-6}}$、`patches_depleted`、平均速度 `mean_speed`、贴墙占比 `wall_hit_frac`（$|x|>0.85 \lor |y|>0.85$）、平均肌力耗能 `effort_cost`、`motor_sat_frac`（$|m_k| > 0.95$）、**`mot_dead_port_frac`**（专门监测无特权 `PosTanh / LIF` 下是否存在静默锁死运动口）与右壁 4 神经元分化类型 `mot_types [c_0..c_3]`；并为每臂代表性留出世界落盘降采样轨迹快照 `(x, y, θ, c_m, E_m, v_fog, u_season, m, r)` 用于离线 2D 池塘轨迹/制动/雾期保持可视化；
   - **神经动力学与基因/成体双重收敛审计**：沿用 V2 全套指标——`active_s2m_node_counts [Exc, Inhib]`、`s2m_total_active`、`alive_frac`、`firing_density`、**`always_1_frac`**、`sat_frac`、`neg_neg_frac`、`dw_active_frac`、`ctx_sens_diff`；同步审计 1280 代种群 `pop_pmax`、逐块 `std`、末段斜率、`f_plast` 原点雅可比 $\nabla_{\mathbf{x}} f_{\text{plast}}^{(p)}(\mathbf{0})$ 与残差分化比 $\|\Delta f_{\text{plast},p}\| / \|f_{\text{plast,base}}\|$（$p \in \{\text{Exc}, \text{Inhib}\}$），以及单个体 7,200 拍分成 12 段 × 600 拍的成体 `|W_mid| / |W_mot|`、`|\Delta W_{600}|` 与分段得分曲线。
3. **Top-4 扩展加试（`jelly` Top-2 + `fish` Top-2）**：
   - **零样本跨脑扩容**：$N_{\text{mid}} \in \{384, 768, 1152\}$（`0.5× / 1.0× / 1.5×`）零重训直接迁移；
   - **零样本跨机身迁移**：将 `jelly` 冠军直接装入 `fish` 机身、将 `fish` 冠军直接装入 `jelly` 机身（因接口完全同构 `P=16, A=4`，检验进化出的在线局部可塑性规则是否具跨具身形态泛化性）；
   - **长程稳态与抗损验证**：`2×` 长寿命（$T = 14,400$ 真拍）防饱和检验 + 出生后随机永久失活 `25%` 中层神经元的鲁棒性测试（严守 [design.md](../../design.md) 死规矩 #6）。

---

### 5.3 Stage 0 预检硬门禁（`--mode preflight`，任一失败立刻中止）

1. **全 `388` 核严格 `0 B` 局部溢出门禁**：覆盖 `N_mid ∈ {192, 384, 768, 1152} × 2 bodies × 3 act × 2 trace × 2 plast × plastic (0/1) × no_abl (0/1)` 共 `384` 滚动变体（`240` 独立 `.cubin`）+ `4` 尺度 `dev_wire_fused`，强制逐核 `cuFuncGetAttribute` 校验 `local_spill_bytes == 0`、`0 < num_regs <= 255`、`active_blks_per_sm >= 1`；
2. **PyTorch vs On-Chip CUDA 全 24 组合逐拍等价**：`verify_v3_cuda_parity`（包含 SplitMix32 斑块再生坐标逐比特一致、全 24 臂 `max_pos_diff < 1e-5`、`max_rew_diff < 1e-5`、`max_W_diff < 1e-5`、`chunk_state_diff == 0.0`）；
3. **核心物理与反作弊硬不变量（`preflight_verify_v3`）**：
   - `150D / 210D` 拓扑零退化 + `210D` 双重可塑性零退化（`Δ=0` 纯共享与 `W2_base=ΔW2=0` 退化 `no_plast`）；
   - 运动神经元无特权一致性校验（全部 $N_{\text{tis}}$ 节点共享 `g_cell / type5 / act_mode / f_plast`，`M -> I / M -> M` 边严格服从源节点 Dale 非负约束）；
   - 全 24 组合暗室 `omit_sens` 严格 `m == 0.0, pos == (0,0), r == 0.0, dW == 0.0`；
   - 双机身 `dual_perm == 0.0`（纯 FP32 下同时任意 $S_{16}$ 感官置换 + $S_4$ 运动置换，断言 `max_pos_diff = max_rew_diff = max_h_diff = max_W_diff = 0.0`）；
   - 双机身 `no_plast` 反演孪生精准对称（$\frac{1}{2}(r_{\text{field}}^{(w)} + r_{\text{field}}^{(w^*)}) \equiv 0.0$ 逐拍比特零差且总分严格 $\le 0.0$）；
   - `tax_neg005` 首拍 $\delta'(0) \equiv 0.0$ 比特一致与短程权重差 `< 1e-5`；
   - `s_to_m_shortcuts == 0`、`s_out_min >= 1`、严格 Dale $W \ge 0$ 与 `Inhib` 负号资格迹核验；
   - `PondWorld` 三类执行器参考刻度与反作弊自检（`BiTanh / PosTanh / LIF` 全员 `still == 0.0`、`blind_sat == -0.040`、`edge_camper <= 0.0`、`oracle_mem >= +0.25`、`max|p| <= 1.0`）；
   - `gen = 0` 全节点统一 `LIF` 健康度门禁（`mid_alive >= 0.40`、`mid_gold >= 0.15`、`mot_alive >= 0.30`、`gold_mob >= 0.08`）及跨 $N_{\text{mid}} \in \{384, 768, 1152\}$ 扩脑冒烟通过。

---

### 5.4 纯 FP32 NVRTC 片上物理核（`v2_warp_pipe`）与实机运行算力核算

#### 1. 片上 `PondWorld` 融合滚动核（`run_v3_rollout_cuda`）实现与实测优化规格

严格继承 [celltype_v2_kernel.py](../../../experiments/evo/brains/celltype_v2_kernel.py) 的零依赖纯 FP32（`allow_tf32=False, --fmad=false`、禁用 `--use_fast_math`）与全寄存器常驻骨架（默认 $N_{\text{mid}} = 768 \implies N_{\text{tis}} = 772, \text{bt} = 800, \text{reg\_mode} = 1$；$N_{\text{mid}} = 1152$ 沿用 `(768, 640, 512, 384)` 阶梯回退），并因运动神经元彻底去特权而使**整个神经热循环（前向 RC、三激活、资格迹、可塑性）实现 100% 零 `j >= N_mid` 分支**。最终线上收官采用优化核 **`_KERNEL_VERSION_TAG = "v3_pond_k12_fp32_v2_warp_pipe"`**：

- **SMEM 占用（`1 block = 1 organism`）**：
  - 神经网络双缓冲激活 `s_h[2][N_SRC]`（$N_{\text{mid}} = 768 \implies 6,304\text{ B}$；`LIF` 另加 `s_p[2][N_SRC]`）；
  - **2 套预合并 `f_plast` 权重 `s_w1_pl_v4[8] + s_w2_pl_v4[2]`**（仅 `mlp`：16 字节 `float4` 向量化协作加载，精确 **`160 B`**，按 `pl_id = node_type[b, j] ∈ {0, 1}` 零分支直索引）；
  - **片上 `PondWorld` 状态区 `s_pond`（精确 `336 B`）**：位姿速度 `(x, y, vx, vy, th, om)` + 6 斑块 `(cx, cy, E, grow_mask, rng_cnt)` + 世内常量 + 全套统计累计器。
- **`v2_warp_pipe` 纯 FP32 无损四大内核优化**：
  1. **32 路 Warp 并行感官核 `v3_compute_sensory_warp`**：把原先串行在 `tid == 0` 上的 `24 expf + 4 wall expf + 8 tanhf` 拆成 warp-parallel 并行计算并保持严格规范顺序写回，同时在单拍内通过 `v3_u_season_fast` 将 Season 2 分段判定降为 $O(1)$；
  2. **两阶段物理流水线与神经 Phase C 并发**：`v3_step_pond_stage1_warp`（动力学预推与吃食）与神经网络最后可塑性更新阶段并发隐藏、`v3_step_pond_stage2_warp` 随后规范序执行 SplitMix32 远端再生，消除全局串行气泡；
  3. **纯 IEEE-754 `--fmad=false` 严守**：经直接消融淘汰了超误差的 PTX `tanh.approx.f32`（`MUFU.TANH` 破坏 `< 1e-5` 等价），坚持 exact FP32 `tanhf` + `--fmad=false`；
  4. **零 `0 B` spill 验证**：`N_mid = 768` 全变体仅用 **`<= 72 regs`**，全 `388/388` 核（`384` 滚动变体 + `4` 尺度 `dev_wire_fused`）`local_spill_bytes == 0`。本机 RTX 4060 Ti 实测相对初版 `v1` 提速 **`hand 2.09×–2.21×`、`mlp 1.48×–1.82×`**。

#### 2. 实际算力调度、Stage 0 硬门禁与 24 臂耗时账单

1. **Colab `gpu-g4`（`RTX PRO 6000 sm_120`）首批试跑与止损保留**：首批以初版核跑完 `7` 支 `jelly` 臂并抢救断点归档后停机释放；
2. **AutoDL `2×RTX 4090 (sm_89, 128 SMs, 23.5 GB VRAM)` 双卡并行全量重跑（最终正式采信盘）**：
   - **Stage 0 预检（`2026-12-15 02:54`）**：`388/388` 核 `0 B` spill（`max_regs = 122`, `n768 <= 72 regs`, `max_smem = 19,404 B`）；`24/24` 组合 PyTorch/CUDA 逐拍等价 **`max_pos = 4.77e-7, max_rew = 2.04e-6, max_W = 1.18e-6, respawn = 0.0, chunk = 0.0`**（`18.31 s`）；`core_invariants` & `pond_baselines` 全过；`gen = 0` LIF 存活门禁实测 **`mid_alive = 78.65%, mid_gold = 57.81%, mot_alive = 50.0%, gold_mob = 26.04%`**；
   - **24 臂 × 1,280 代全量完训（`02:54:08 → 06:33:17`，墙钟 `3 h 39 min`）**：GPU 0 跑完 12 支 `jelly` + GPU 1 跑完 12 支 `fish`，单臂演化速度 **`hand 0.46–1.21 s/gen`（均 `0.72 s/gen`）**、**`mlp 0.89–1.25 s/gen`（均 `1.07 s/gen`）**；全包实际云端费用 **`¥15.72`**，全部 `134` 核心产物经 SHA-256 校验落盘本机 [data/celltype-graph/v3_g4_runs/](../../../data/README.md) 后已关机释放实例清零。

---

## 6. 24 臂 × 1,280 代全量盲测、Top-4 加试与三重深度审计

> 本节全部数值由 [`interface.py`](../../../experiments/evo/dashboard/interface.py) 从本机 `data/celltype-graph/v3_g4_runs/` 真实产物直接导出核验；全量交互曲线、成体 12 段曲线与 24 臂 2D 池塘回放见 [**`celltype_dashboard.html`**](../../evidence/celltype-graph-v1/celltype_dashboard.html)。

### 6.1 全对称 24 臂 `1,280` 代留出盲测总榜单（`EVAL 5201..5220`, $T = 7,200$）

| 排名 | 实验臂 (`arm`) | 因子 (`机身/激活/迹/塑`) | **`J_life ± std`** (`[minW, maxW], 失败率`) | `S0 / S1 / S2` | **`Rev240`** | `Fog / Clr` | `NoPl` | `OmitCtx` | **`ZeroH`** | `FrzM` | `Euc` | `AblI` | `Fire / Alw1 / Inh%` | 演化趋势 | 成体 `W(t)` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **1** | **`v3_jelly_bitanh_diff_mlp`** | `jel / bi / diff / mlp` | **`+0.1204±0.0076`** (`[+.103,+.139], 0%`) | `+.139/+.139/+.084` | `+.0420` | `+.125/+.118` | `-.035` | `-.0005` | `-.0069` | **`-.145***`** | **`-.157***`** | `-.090***` | `99.2% / 0.0% / 45%` | 伪平台·参数漂 | **健康稳态 (`53`)** |
| **2** | **`v3_jelly_postanh_state_mlp`** | `jel / pos / state / mlp` | **`+0.1030±0.0124`** (`[+.079,+.125], 0%`) | `+.124/+.116/+.069` | `+.0431` | `+.105/+.102` | `-.029` | `-.0043` | `-.0084**` | `-.104***` | `-.039***` | `-.003` | `44.1% / 0.0% / 7%` | **仍在爬坡** | **健康稳态 (`105`)** |
| **3** | **`v3_jelly_bitanh_state_mlp`** | `jel / bi / state / mlp` | **`+0.0918±0.0127`** (`[+.055,+.111], 0%`) | `+.111/+.099/+.066` | `+.0448` | `+.095/+.090` | `-.037` | `+.0046` | `+.0006` | `-.100***` | `-.108***` | `-.042***` | `77.5% / 0.0% / 23%` | 收敛/慢尾 | 权爆 (`1.6e5`) |
| 4 | `v3_jelly_bitanh_state_hand` | `jel / bi / state / hand` | `+0.0798±0.0532` (`[-.001,+.150], 5%`) | `+.095/+.084/+.061` | `+.0301` | `+.082/+.078` | `-.020` | `-.0019` | `-.0106*` | `-.046***` | `-.050***` | `-.078***` | `91.4% / 0.0% / 49%` | 收敛/慢尾 | 权爆 (`1.6e5`) |
| **5** | **`v3_fish_bitanh_state_hand`** | `fish / bi / state / hand` | **`+0.0672±0.0388`** (`[-.019,+.112], 10%`) | `+.068/+.066/+.068` | **`+.0557`** | `+.067/+.067` | `-.019` | `-.0012` | `-.0082` | `-.043***` | `-.047***` | `-.070***` | `67.6% / 2.4% / 39%` | 收敛/慢尾 | 权爆 (`1.0e8`) |
| 6 | `v3_jelly_bitanh_diff_hand` | `jel / bi / diff / hand` | `+0.0643±0.0187` (`[+.026,+.096], 0%`) | `+.077/+.072/+.044` | `+.0147` | `+.064/+.064` | `-.040` | `+.0075` | `+.0069` | `-.091***` | `-.087***` | `-.061***` | `96.2% / 0.1% / 34%` | **仍在爬坡** | **健康稳态 (`55`)** |
| **7** | **`v3_fish_lif_state_mlp`** | `fish / lif / state / mlp` | **`+0.0613±0.0437`** (`[-.010,+.116], 5%`) | `+.069/+.071/+.043` | `+.0230` | `+.062/+.061` | `-.040` | `+.0035` | `-.0032` | `-.031***` | `-.012` | `-.009` | **`14.4% / 0.0% / 18%`** | 收敛/慢尾 | 权爆 (`1.1e9`) |
| 8 | `v3_fish_bitanh_state_mlp` | `fish / bi / state / mlp` | `+0.0509±0.0129` (`[+.023,+.069], 0%`) | `+.062/+.059/+.032` | `+.0073` | `+.050/+.052` | `-.041` | `-.0065` | `-.0044` | `-.067***` | `-.071***` | `-.063***` | `52.9% / 0.0% / 45%` | 收敛/慢尾 | 权爆 (`1.0e3`) |
| 9 | `v3_fish_postanh_state_mlp` | `fish / pos / state / mlp` | `+0.0458±0.0464` (`[-.009,+.123], 20%`) | `+.052/+.059/+.026` | `+.0129` | `+.048/+.045` | `-.031` | `-.0033` | `-.0005` | `-.002` | `-.003` | `-.002` | `65.6% / 0.0% / 17%` | 收敛/慢尾 | 后期冻结 (`17`) |
| 10 | `v3_fish_postanh_diff_mlp` | `fish / pos / diff / mlp` | `+0.0457±0.0455` (`[-.004,+.131], 15%`) | `+.050/+.058/+.029` | `+.0192` | `+.044/+.046` | `-.031` | `-.0025` | **`-.0347***`** | `-.038***` | `-.048***` | `-.001` | `54.6% / 0.0% / 19%` | 伪平台·参数漂 | 后期冻结 (`1.1`) |
| 11 | `v3_fish_bitanh_diff_mlp` | `fish / bi / diff / mlp` | `+0.0437±0.0351` (`[-.011,+.089], 20%`) | `+.054/+.050/+.028` | `+.0151` | `+.044/+.044` | `-.028` | `-.0004` | **`-.0207**`** | `-.010*` | `-.013*` | `-.044***` | `98.3% / 22.1% / 72%` | 收敛/慢尾 | **健康稳态 (`2.7`)** |
| 12 | `v3_jelly_lif_state_mlp` | `jel / lif / state / mlp` | `+0.0424±0.0095` (`[+.028,+.056], 0%`) | `+.052/+.047/+.028` | `+.0124` | `+.048/+.040` | `-.036` | `-.0042` | `-.0063` | `-.056***` | `-.035***` | `-.041***` | `16.2% / 0.0% / 49%` | 伪平台·参数漂 | 权爆 (`1.4e5`) |
| 13 | `v3_fish_bitanh_diff_hand` | `fish / bi / diff / hand` | `+0.0397±0.0193` (`[+.008,+.072], 0%`) | `+.032/+.051/+.037` | `+.0181` | `+.040/+.040` | `-.023` | `-.0010` | **`-.0261***`** | `-.063***` | `-.044***` | `-.049***` | `93.8% / 0.6% / 59%` | 收敛/慢尾 | 权爆 (`2.0e7`) |
| 14 | `v3_fish_lif_diff_mlp` | `fish / lif / diff / mlp` | `+0.0283±0.0270` (`[-.008,+.088], 10%`) | `+.036/+.028/+.021` | `+.0166` | `+.032/+.027` | `-.030` | `-.0024` | **`-.0242**`** | `-.042***` | `-.008` | `-.007` | `14.9% / 0.0% / 34%` | 收敛/慢尾 | 后期冻结 (`56`) |
| **15** | **`v3_jelly_lif_diff_mlp`** | `jel / lif / diff / mlp` | `+0.0280±0.0125` (`[+.008,+.048], 0%`) | `+.046/+.028/+.010` | `-.0127` | `+.028/+.027` | `-.040` | **`-.0196***`** | **`-.0203***`** | `-.042***` | `+.005` | `+.000` | `26.5% / 0.0% / 0%` | **仍在爬坡 (`ρ=+.91`)** | **健康稳态 (`1.8`)** |
| 16 | `v3_jelly_postanh_state_hand` | `jel / pos / state / hand` | `+0.0198±0.0105` (`[+.005,+.043], 0%`) | `+.027/+.020/+.012` | `+.0165` | `+.020/+.020` | `-.000` | `-.0052` | `-.0036` | `-.022***` | `-.022***` | `-.026***` | `52.7% / 14.8% / 45%` | 收敛/慢尾 | 权爆 (`3.3e4`) |
| 17 | `v3_fish_postanh_state_hand` | `fish / pos / state / hand` | `+0.0180±0.0272` (`[-.010,+.084], 40%`) | `+.016/+.024/+.014` | `+.0144` | `+.019/+.017` | `-.000` | `-.0014` | `+.0015` | `-.019**` | `-.019**` | `-.032***` | `32.6% / 0.4% / 27%` | 收敛/慢尾 | 权爆 (`4.2e8`) |
| 18 | `v3_fish_postanh_diff_hand` | `fish / pos / diff / hand` | `+0.0157±0.0334` (`[-.005,+.104], 65%`) | `+.014/+.019/+.014` | `+.0151` | `+.017/+.015` | `-.023` | `-.0032*` | `-.0064` | `-.014` | `-.001` | `-.006` | `21.7% / 0.0% / 31%` | 收敛/慢尾 | 权爆 (`2.8e3`) |
| 19 | `v3_fish_lif_state_hand` | `fish / lif / state / hand` | `+0.0149±0.0294` (`[-.005,+.081], 55%`) | `+.015/+.018/+.012` | `+.0057` | `+.016/+.014` | `-.000` | `+.0013` | `+.0012` | `-.016` | `-.016` | `-.033***` | `23.8% / 6.6% / 30%` | 收敛/慢尾 | 权爆 (`3.0e8`) |
| 20 | `v3_fish_lif_diff_hand` | `fish / lif / diff / hand` | `+0.0125±0.0299` (`[-.006,+.109], 60%`) | `+.010/+.015/+.012` | `+.0093` | `+.013/+.012` | `-.024` | `-.0014` | `-.0072` | `-.009*` | `+.001` | `-.003` | `4.2% / 0.0% / 44%` | 伪平台·参数漂 | 权爆 (`1.4e5`) |
| 21 | `v3_jelly_lif_diff_hand` | `jel / lif / diff / hand` | `+0.0057±0.0050` (`[-.000,+.017], 5%`) | `+.017/+.000/-.000` | `+.0018` | `+.006/+.005` | `-.040` | `+.0002` | `-.0006` | `-.003***` | `+.000` | `+.000` | `1.5% / 0.0% / 0%` | 停滞基线 | 权爆 (`1.0e4`) |
| 22 | `v3_jelly_postanh_diff_hand` | `jel / pos / diff / hand` | `+0.0043±0.0047` (`[-.004,+.014], 25%`) | `+.011/+.003/-.000` | `+.0011` | `+.006/+.004` | `-.039` | `+.0004` | `+.0033` | `-.006***` | `-.004**` | `-.002*` | `29.7% / 0.0% / 48%` | 停滞基线 | 后期冻结 (`11`) |
| **23** | **`v3_jelly_postanh_diff_mlp`** | `jel / pos / diff / mlp` | `+0.0042±0.0029` (`[-.000,+.009], 5%`) | `+.012/+.000/+.000` | `-.0003` | `+.005/+.004` | `-.040` | `-.0001` | `-.0007` | `-.005***` | `-.005***` | `+.000` | `53.1% / 0.0% / 30%` | 停滞基线 | 后期冻结 (`1.2`) |
| 24 | `v3_jelly_lif_state_hand` | `jel / lif / state / hand` | `+0.0032±0.0020` (`[-.001,+.007], 10%`) | `+.009/+.001/-.000` | `-.0000` | `+.004/+.003` | `-.038` | `-.0028***` | `-.0001` | `-.012***` | `-.003***` | `+.000` | `0.6% / 0.0% / 14%` | 停滞基线 | 后期冻结 (`1.5`) |

> 注：全部 24 臂 `omit_sens == 0.0000`（严格暗室零自激）；全 24 臂 `shuf_rew` 落至 `-0.041..+0.002`（其中 `#1 -0.0070`）；`no_fog` 下 Top-4 维持 `+0.123 / +0.104 / +0.091 / +0.080`；`tax_neg005` 全员精确不变或 `p >= 0.14` 零显著偏移；`* / ** / ***` 分别表示 $2^{20}$ 精确置换 $p_{\text{exact}} < 0.05 / 0.01 / 0.001$。

---

### 6.2 `2 × 3 × 2 × 2` 因子主效应与交互作用裁决

| 因子与水平 | 臂数 | 均分 `J_life` | 中位数 | 最高分 | 交互效应与核心读数 |
|---|---:|---:|---:|---:|---|
| **`plast`: `mlp` (`210D`) vs `hand` (`150D`)** | `12` vs `12` | **`+0.0555`** vs `+0.0288` | **`+0.0457`** vs `+0.0169` | **`+0.1204`** vs `+0.0798` | **`mlp` 总体碾压 `+93%`**，共享基底使 11/12 支 `mlp` 臂超越 `+0.028` 破坡（仅 `#23` 失败） |
| **`act`: `bitanh` vs `postanh` vs `lif`** | `8 / 8 / 8` | **`+0.0697`** / `+0.0321` / `+0.0246` | **`+0.0657`** / `+0.0189` / `+0.0215` | **`+0.1204`** / `+0.1030` / `+0.0613` | `mlp` 对各激活交互放大：**`BiTanh 0.0628→0.0767 (+22%)`**、**`PosTanh 0.0145→0.0497 (3.43×)`**、**`LIF 0.0091→0.0400 (4.40×)`** |
| **`trace`: `state` vs `diff`** | `12` vs `12` | **`+0.0499`** vs `+0.0344` | **`+0.0483`** vs `+0.0282` | `+0.1030` vs **`+0.1204`** | `state` 整体更易启动但易冲入 bang-bang 权爆；`diff` 拿走**最高峰 (`#1`)** 并包揽**全部 5 个显著 `ZeroH` 工作记忆臂** |
| **`body`: `jelly` vs `fish`** | `12` vs `12` | **`+0.0473`** vs `+0.0370` | `+0.0352` vs **`+0.0417`** | **`+0.1204`** vs `+0.0672` | `jelly` 天花板更高（全向即吃），`fish` 因第一视角差速转向暴露“局部出生盲配失败（10%–65% 零分世界）” |

---

### 6.3 Top-4 冠军扩展加试（跨脑体量 / 跨机身迁移 / 2× 延寿 / 25% 损伤）

| 排名 | 冠军臂 (`arm`) | **`N = 384 / 768 / 1152`** 零样本扩脑 | **跨机身迁移 (`source → target`)** | **2× 延寿 (`T = 14,400`)** | **25% 中层损伤 (`ret%`, $p$)** |
|---:|---|---:|---|---:|---:|
| **1** | **`v3_jelly_bitanh_diff_mlp`** | `+0.1147 / +0.1204 /` **`+0.1216`** | `jelly → fish`: **`+0.0405`** (`rev=+0.0156, fog=+0.0433`) | **`+0.1194`** (`前半+0.1205 → 后半+0.1182`, `Δ=-0.0023`) | **`+0.1182`** (**`98.2%`**, $p=0.40$) |
| **2** | **`v3_jelly_postanh_state_mlp`** | `+0.1003 / +0.1030 / +0.1036` | `jelly → fish`: `+0.0172` (`rev=+0.0006, fog=+0.0190`) | **`+0.1053`** (`+0.1070 → +0.1037`, `Δ=-0.0033`) | `+0.0884` (`85.8%`, $p=0.0001$) |
| **5** | **`v3_fish_bitanh_state_hand`** | `+0.0618 / +0.0672 / +0.0615` | `fish → jelly`: **`+0.0441`** (`rev=+0.0074, fog=+0.0432`) | **`+0.0702`** (`+0.0685 → +0.0718`, `Δ=+0.0033`) | **`+0.0645`** (**`96.0%`**, $p=0.47$) |
| **7** | **`v3_fish_lif_state_mlp`** | `+0.0620 / +0.0613 / +0.0595` | `fish → jelly`: `-0.0099` (`rev=-0.0134, fog=-0.0093`) | **`+0.0629`** (`+0.0635 → +0.0624`, `Δ=-0.0011`) | `+0.0548` (`89.3%`, $p=0.15$) |

- **零样本扩脑与延寿高度稳定**：Top-4 跨 $N_{\text{mid}} \in \{384, 768, 1152\}$（`0.5×–1.5×`）及寿命倍增至 `14,400` 拍时无一饱和崩盘（前后半段差仅 `-0.0033..+0.0033`）；`#1` 与 `#5` 随机损毁 25% 中层神经元仍保持 **`98.2% / 96.0%`** 分数；
- **跨具身迁移双向成立**：`#1`（水母演化出）直接装入 `fish` 拿 **`+0.0405`**、`#5`（游鱼演化出）直接装入 `jelly` 拿 **`+0.0441`**，证实局部发育与在线 `f_plast` 规则具备超越单一躯体构造的通用控制迁移动力学（`#7` 稀疏 `14.4%` LIF 特化游鱼前向节拍故跨体未泛化）。

---

### 6.4 基因趋势、成体 $W(t)$ 三类体制、`f_plast` 动趋向性与诚实边界剖析

1. **演化去中性化趋势审计（辨别“真到顶”与“假平台仍在漂”）**：
   - **仍在爬坡 (`3` 臂)**：`#2 v3_jelly_postanh_state_mlp`（后半程 `elite_ema +0.0180, ρ = +0.77`，`exc_eta_w ρ = +0.81`）、`#6 v3_jelly_bitanh_diff_hand`（`+0.0448, ρ = +0.71`）、**`#15 v3_jelly_lif_diff_mlp`（`+0.0220, ρ = +0.91`，`lam_pre: 0.978 → 0.517` 持续慢化）**——均在 `1,280` 代时仍处于上升通道；
   - **假平台·有效参数还在定向漂移 (`4` 臂)**：如 `#1 v3_jelly_bitanh_diff_mlp`（`fp_delta_exc_ratio ρ = +0.77, fp_eff_diff_ratio ρ = +0.73` 在微调 `Exc/Inhib` 分工）、`#10`、`#12`、`#20`；
   - **收敛/慢尾 (`13` 臂)** & **滞留基线 (`4` 臂：`#21–#24`)**：全部 24 臂均被 `BLX-0.30` 稳控在 `pmax <= 74.6`（零中性维暴冲），`#15` 与 `#2` 已出现 `Exc/Inhib` `f_plast` 残差从共享基底分化至 `diff_ratio = 0.125–0.198`。
2. **成体 $7,200$ 拍权重 $W(t)$ 生命周期清晰分裂为 3 种物理体制**：
   - **健康稳态 (`5` 臂：`#1, #2, #6, #11, #15`)**：`#1` 7,200 拍全寿命中层均权稳定在 `0.354–0.557`（`max = 46–53`），**彻底根治 V2 `#2` `argmax` 遗留的运动端权爆（`#1 |W_mot|max = 0.661`、`#2 = 0.300`、`#3 = 0.803`）**；`#15` 更维持在 `|W_mid|max = 1.76, |W_mot|max = 1.21`；
   - **Bang-Bang 数字开关权爆 (`13` 臂)**：`#3, #4, #5, #7, #8, #12, #13, #16–#21` 将学习率推至高达 `exc_eta_w = 1.63e5`、`lam_w → 0`，令 `W_mid` 飙升至 `1.0e3–1.12e9`——利用 `tanh / LIF` 饱和非线性把突触变成离散 `±1 / 0/1` 开关以换取抗衰减；同时证明**仅靠自由 `f_plast` 并不保证不爆权**（`#7` 等利用正号 `+ρ²W` 自我放大）；
   - **600 拍后期冻结 (`6` 臂：`#9, #10, #14, #22–#24`)**：段 11 `|ΔW| / 段 0 <= 0.023`；其中 `#23 v3_jelly_postanh_diff_mlp` 在 `t ≈ 600` 后撞墙停摆（`wall_frac = 82%, mean_speed = 0.000, dw11/dw0 = 0.001`），因反号 `oj = [+4.38, -0.31, -2.56, -1.53]` 在单边 `PosTanh` 下锁死为原地负反馈。
3. **`f_plast` 自发学会的生理定律：动趋向性刹车（Orthokinesis）+ 趋化转向（Chemotaxis）**：
   - 提取 24 臂代表世界（`stride = 12`）轨迹运动学揭示：**Top-3 `mlp` 臂均把 `f_plast` 原点雅可比稳定收束至 `[-2.37..-3.99 δ·e, +0.67..+1.21 e, -0.80..-4.95 |e|W, -0.81..-1.36 ρ²W]`（`#1, #2`）**；该局部律令智能体在进入食物区时立即减速进食（`#1` 食物弦速 `0.0091`），而在误入毒物区瞬间激起全局高 `δ·e` 刷新权重以 **`3.81×`（`0.0345`）** 急速甩尾逃离，并叠加上游 `cos(→food) = +0.313`（`#9` 达 `+0.453`）主动趋化转向。
   - **LIF 与 `ZeroH` 双记忆突破**：取消微拍与 `-1.00` 悬崖后，**`#7 v3_fish_lif_state_mlp`（`+0.0613`, `Fire = 14.4%, Always1 = 0.02%`）** 与 **`#15 v3_jelly_lif_diff_mlp`（`+0.0280`, `Fire = 26.5%, Always1 = 0.00%`）** 彻底脱离癫痫锁死（V2 为 `56%–100%`）；尤其 **`#15`** 演化出全局正负双边门控与深层循环慢积分，成为 24 臂唯一同时依赖 `Zone 3` 上下文（`OmitCtx -0.0196, p=1.1e-5`）与入雾前连续激活工作记忆（`ZeroH -0.0203, p=8.0e-6`）的个体；其余 `4` 支显著 `ZeroH` 臂（`#10 -0.0347, #13 -0.0261, #14 -0.0242, #11 -0.0207`）全部落在 `diff` 迹家族，实锤工作记忆确由中层局部激活流动承载。
4. **两条待解核心短板（指导后续演进）**：
   - **`S2` 季节乱序切换门控普遍偏弱**：即使 `#1` 与 `#2` 在全季拿到 `+0.139/+0.139` 与 `+0.124/+0.116`，`S2` 仅 `+0.084 / +0.069`、`OmitCtx` 仅 `-0.0005 / -0.0043`（依赖“就地撞吃再反悔”的单季节重学习惯性，只有 `#5 fish` 将 `Rev240` 保到 `+0.0557`、`#15` 真正走 `Zone 3` 门控）；
   - **`fish` 出生种子双峰失败**：多臂 `fish` 存在 `10%–65%` 的留出世界因随机出生接线初态极劣拿零分（而正常世界可达 `+0.08..+0.13`），拉低 `fish` 均分至 `jelly` 下方。

---

## 7. 精确复现、统一接口与通用曲线看板命令

```powershell
# 1. 运行 V3 + 统一接口与看板全部 CPU 离线回归单测（9 + 7 = 16 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v3.py experiments/evo/tests/test_evo_dashboard.py

# 2. 本地 RTX 4060 Ti (sm_89) 执行 Stage 0 硬门禁（388/388 核 0 B spill + 24 组合逐拍等价 + 物理不变量 + gen=0 LIF 存活）
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v3

# 3. 打包 GPU 自包含运行包（零测试、零密钥）与运行 24 臂 × 1,280 代队列（支持双卡 jelly/fish 切分）
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v3
# 单卡全量：python3 -uB -m experiments.evo run --preset v3 --runs-dir data/celltype-graph/v3_g4_runs
# 双卡并行：python3 -uB -m experiments.evo run --preset v3 --arms jelly & python3 -uB -m experiments.evo run --preset v3 --arms fish

# 4. 通过统一 CLI 与看板接口查看全系列清单、V3 兼容性、收敛状态与成体机制审计（纯 CPU）
.\.venv\Scripts\python.exe -B -m experiments.evo list
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v3
.\.venv\Scripts\python.exe -B -m experiments.evo.dashboard.interface inspect --version v3

# 5. 一键从归档目录重算通用离线交互曲线看板与冻结统一汇总 JSON（零外链 CDN）
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3 --out docs/evidence/celltype-graph-v1/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v1/celltype_v0_v3_unified_summary.json
```
