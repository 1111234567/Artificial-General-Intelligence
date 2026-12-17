# 实验 `celltype-graph-v2`：全员统一纯减法（`156D hand / 216D mlp`）、每外拍三类独立 `f_plast` 与 `3 激活 × 2 迹 × 2 可塑性` 12 臂对照

> **实验代号**：`celltype-graph-v2`（专题 `06-celltype-graph` V2 终版；12 臂受控矩阵 `3 激活 × 2 迹 × 2 可塑性`，统一 `allowed_types = (Exc, Inhib)`、`port_mode = typed`、`world = ep3_a4`、`input_mode = pulse`、`ro4_direct` 直接读出）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v2`，即 `--brain celltype_v2 --world ep3_a4 --op meta4i_v3`）。  
> **当前状态**：**Colab `gpu-g4`（`RTX PRO 6000 Blackwell sm_120`）双卡 Stage 0 全 `196/196` 核 `0 B` spill 预检及全部 12 臂 × 420 代盲测 + Top-4 扩展加试已于 `2026-12-14` 全量收官**（总墙钟 `7,290 s` ≈ `2.02 h`，`56` 核心运行产物经 100% SHA-256 校验 `75e67e0e...` 归档至本机 `data/celltype-graph/v2_g4_runs/` 并已停机清零云端算力）：**#1 `v2_bitanh_diff_mlp` 创无流体全专题新高 `MIX-2400 = 0.3696`（`minEp = 0.2571`、`omit_ctx = -6.77 pp p = 2.1e-5`）**，首次在零手工公式下由纯自由 `f_plast` 自发重新演化出三因子赫布 + Oja 稳态刹车、420 代末仍陡峭爬升且成体权重 `|W_mid|max = 0.178` 极度干净收敛；同时诚实实锤三类独立 `20D f_plast` 的 $\approx 1/512$ 冷启动概率彩票（其余 5/6 `mlp` 臂未破线）以及裸单变量硬阶跃 LIF 在在线可塑性下的零宽临界刀刃（4/4 LIF 臂退避至 `56%–100%` 常亮癫痫掩体）。

---

## 1. 研究动机：V1 10 臂实测、V1 LIF 6 大 Bug 反事实取证、全员减法与自由可塑性 `f_plast`

在 [V1 10 臂全量盲测](celltype-graph-v1.md)（Colab `gpu-g4` 总墙钟 `1.41 h`）与随后的全仓 LIF 逐行代码/反事实取证之后，本版 **V2 终版**将“双层大减法”贯彻到底，并正面引入无偏置自由演化的每外拍局部可塑性小网 `f_plast`，构建严格对称的 **12 臂受控矩阵**：

1. **承接 V1 10 臂实测——纯 2 类 Dale E/I 夺冠，5 类与 4 核团存在搜索冗余**：
   - 严格 Dale 正负权分家 + 独立类型参数的 2 类臂 **`v1_bitanh_ei`** 跑出无流体专题新高 **`MIX-2400 = 0.3281`**（`minEp = 0.2010`、零样本 `mirror_a4 = 0.4129`、跨 $N \in \{384, 768, 1152\}$ 稳居 `0.3108–0.3281`），并在全项目首次实锤抑制神经元真因果分工（`99 Exc + 93 Inhib`，单敲 `ablate_inhib -5.20 pp, p = 4.0e-6`、`freeze_mid_plast -6.82 pp`、首次无流体 `omit_ctx -1.70 pp, p = 0.0271`）；
   - 相比之下，开放 5 类（`Mul / Gate / Mod`）反而因早期纯 `Exc` 抢跑把其余 4 类全数灭绝（`v1_bitanh_5type` 在岗 `s2m = [217, 0, 0, 0, 0]`、`minEp = 0.0388`）；同时零新增参数的差分赫布迹 `diff` 在 `PosTanh` 两对严格单因子对照中稳定带来 **`+0.9 pp`** 净收益（`0.3063 vs 0.2968`、`0.3035 vs 0.2946`），但 V1 尚未在夺冠的 `BiTanh` 与 `LIF` 上接入 `diff` 迹。
2. **V1 LIF 6 大实现 Bug 反事实取证——V1 并未给 LIF 公平测试**：
   对 `v1_lif_ei / v1_lif_5type / v1_lif_5type_perm` 逐行审计与单因子反事实复测锁定了把 V1 LIF 活活钉死在 25% 随机线且成体权爆至 `868–212k` 的 **6 项具体实现缺陷**：
   - **Bug 1（出生即 83%–88% 脑死悬崖）**：`ep3_a4` 每拍仅 `2/16` 感官口激活且 `pulse` 仅注入 1 微步，V1 的凸漏积分 $u^{\text{pre}} = (1-\alpha) u + \alpha z$ 将 1 微步脉冲再乘 $\alpha$ 缩水，叠加通用宽 LHS 初始化，导致 `gen = 0` 有 `82.8%–88.0%` 个体直接半路熄火拿 `-1.00` 死刑，仅 `3.6%–4.7%` 落在可调区（Goldilocks），幸存者几乎全是出生即常亮癫痫（`always_1 = 74.7%`）；
   - **Bug 2（`a_act × W` 共线冗余与熵棘轮）**：不仅在 LIF 硬阈值 `a_act * u > 1.0` 中 `a_act` 与权重尺度完全共线（触发单侧 `-1.00` 死刑悬崖 + `-0.50` 平原的熵棘轮），在 `BiTanh` 与 `PosTanh` 中 `a_act` 同样与入边权幅值 $W$ 线性共线；
   - **Bug 3（最隐蔽死穴：4 选 1 偏态 `tanh(kappa_delta * (r - r_bar))` × 非负迹 × Dale 钳位 → 逼出 88% 反赫布自杀）**：4 动作随机基线有 `25%` 命中（`+1.5`）和 `75%` 错答（`-0.5`）。`kappa_delta` 飘大后外层 `tanh` 将正负两端双双压死在 `±1`，期望坍塌为 $\mathbb{E}[\delta] = 0.25(+1) + 0.75(-1) = -0.50 < 0$；对非负 `Exc` 边迹（$e \ge 0$）叠加 Dale $W \ge 0$ 钳位，凡 $\beta_{\text{glob}} > 0$ 必将权重砸零脑死（单因子反事实仅将 `v1_lif_5type_perm` 的 $\beta_{\text{glob}}$ 翻正立刻触发 `84.2%` 脑死、`fire_end = 0.000`），迫使 `88%` 个体翻成 $\beta_{\text{glob}} < 0$（错答强化、对答削弱的反赫布自杀器并引爆权重至 `212k`）；
   - **Bug 4（无归一化前迹 `p_mid` 致 97.6% 迹饱和）**：V1 的 $p \leftarrow (1 - \lambda_{\text{pre}}) p + h$ 缺少 `* lam_pre` EMA 归一化，高发放下 $p$ 飙至 $1/\lambda_{\text{pre}}$、$|e|$ 冲至 `37..2,180`，导致 `97.6%` 活跃边落入 $|\tanh(L e)| > 0.99$ 饱和死区；
   - **Bug 5（拍末瞬时 `rho` 漏检 Oja 衰减）**：V1 仅取最末微步 $\tau = D_b - 1$ 瞬时脉冲 $h$ 计算衰减 $(1 - \lambda_w \rho^2)$，造成 `20.0%` 在前 $D_b - 1$ 微步放过电的非零迹 LIF 节点触发精确零衰减漏检；
   - **Bug 6（`Inhib` 资格迹符号反向 + 缺 `diff` 迹）**：`Inhib` 以负号 `-W h` 进入前向膜电位，但其资格迹仍与 `Exc` 同号，导致强化抑制正权 $W \ge 0$ 时因果梯度方向相反；且 V1 三支 LIF 臂均未配差分赫布迹 `diff`。
3. **全员同步大减法（`455D -> 156D hand`）+ 每外拍三类独立自由 `f_plast`（`216D mlp`）**：
   - **全员统一砍掉 `a_act`（固定 $a_{\text{act}} \equiv 1.0$）与输入前 `* lam_u`**：`BiTanh / PosTanh / LIF` 三路激活 100% 共享完全同一行 RC 漏积分膜方程 $u^{\text{pre}}_j = (1 - \lambda_{u,j}) u_j + z^{\text{drv}}_j$，彼此唯一差别压缩至 **1 行激活非线性**，做到绝对公平的头对头物理对照；同时每类基础参数由 `6D` 进一步精简为 `5D`（`[log_sw0, logit_lam_u, log_eta_w, logit_lam_e_tick, logit_lam_w]`），`W_node` 由 `6×3 = 18D` 精简为 `5×3 = 15D`，彻底移除 4 个 3D 高斯核团（`44D`）、`Mul / Gate / Mod`、`kappa_delta`、`beta_glob` 与 `3` 条冗余 `f_wire`，将手写可塑性底盘由 V1 的 `455D` 锐减 **`65.7%`** 至 **`156D`**。
     > **关键概念澄清——分块杂交的本质**：本系列沿用的**分块杂交（Whole-Block Crossover）**是指按功能子网将**细胞分化微网（Block 1）**、**单条接线微网（Block 2）**与**三类独立自由可塑性微网（Block 3/4/5，仅 `mlp` 臂）**各自整块跨父代互换（`V2_HAND_WHOLE_BLOCKS = (1, 2)`、`V2_MLP_WHOLE_BLOCKS = (1, 2, 3, 4, 5)`）、严禁拆碎 MLP 内部隐藏单元对齐，**而非**复制 `4` 条同构并行 `f_wire` 凑块数。
   - **每外拍三类独立纯自由 `3 × 20D = 60D f_plast`（`PLAST_MLP`，`216D`）头对头对打手写解析律（`PLAST_HAND`，`156D`）**：`Exc`、`Inhib` 与 `Motor`（接收零和对比 `delta * d_M` 且无 $\psi_j$ 调制）三类神经元职责与信用信号截然不同，因此与 `type5[0] / type5[1] / mot5` 一一对应配备 3 套独立无偏置 `4 -> 4 (tanh) -> 1` 自由局部可塑性小网 $f_{\text{plast}}^{(p)}$（$p \in \{0:\text{Exc}, 1:\text{Inhib}, 2:\text{Motor}\}$）。在**全部 7,200 外拍每一拍**以 4 维纯局部量 $\mathbf{x} = [L e,\; e,\; |e| W,\; \bar{\rho}^2 W]$ 自主分化各类型专属的无监督赫布表征塑造、奖赏调制与稳态权衰减（静默边 `e == 0 && rho_bar == 0` 严格零漂移跳过，保证暗室精确归零与静默突触绝对锁定；$W^{(2)}_{\text{pl},p} = \mathbf{0}$ 精确退化为 `no_plast`）。

---

## 2. 代码模块与文件映射

本版全部源码、内核、编排器与离线单测均已全量迁入三层正交平台 [experiments/evo/](../../../experiments/evo/README.md)（世界流复用 [pulse_worlds.py](../../../experiments/evo/worlds/pulse_worlds.py)，外环复用 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py)）：

| 模块定位 | 路径 | 职责说明 |
|---|---|---|
| **V2 核心模型、`156D / 216D` 无核团发育器与 `meta4i_v3` 驱动** | [celltype_v2.py](../../../experiments/evo/brains/celltype_v2.py) | 实现 `V2_DIM_HAND = 156`（3 块）与 `V2_DIM_MLP = 216`（6 块，含 `Block 3..5` 共 3 套独立 `20D f_plast_{exc,inhib,mot}`）双维基因组、`V2_HAND_WHOLE_BLOCKS = (1, 2)` / `V2_MLP_WHOLE_BLOCKS = (1, 2, 3, 4, 5)` 整块分块杂交、均匀 3D 盒零核团发育（产出 `node_type ∈ {0:Exc, 1:Inhib, 2:Motor}`）、全三激活统一 `u_pre = (1-lam_u)*u + z_drv`（零 `a_act`）、Dale `Inhib` 负号迹、整拍均率 `rho_bar`、无偏线性 RPE、`PLAST_HAND` / 每外拍三类独立 `PLAST_MLP`、12 臂矩阵、9 项配对消融、活体诊断（含 `always_1_frac`）与 `gen=0` LIF 存活/Goldilocks 率检查 |
| **V2 深度优化纯 FP32 零依赖 NVRTC CUDA 内核** | [celltype_v2_kernel.py](../../../experiments/evo/brains/celltype_v2_kernel.py) | 零外部依赖（`ctypes` 直调 `nvrtc` + `nvcuda`）、严格 IEEE-754 FP32（`allow_tf32=False`、`--fmad=false`）、原子 SHA-256 `.cubin` 缓存（`v2_celltypes_k12_fp32_v2`）；含单路融合发育核 `run_v2_develop_wire_cuda`（`get_v2_dev_wire_attrs`）与深度优化 2 类双缓冲滚动核 `run_v2_rollout_cuda`（单一 `float4` `n_p4` 加载、`edge_flags` 单 `uint32_t` 位掩码 + 纯 12-bit `pk6[6]` + 无乘号取反、线程 `0..59` 一次性协作加载 `240 B` SMEM `s_w1_pl[48] + s_w2_pl[12]` 并按 `pl_id = node_type[j]` 零分支直索引、无发散统一展开 `v2_eval_fplast`、`h_prev_j` 编译期裁剪消除 `postanh_state_mlp` 8 B 溢出晋升 `reg_mode=1`），强制全部 `192` 个滚动核变体（`120` 独立 `.cubin`，`N∈{192,384,768,1152} × 3 act × 2 trace × 2 plast × pl0/1 × no_abl0/1`）+ `4` 尺度 `dev_wire_fused` 共 `196` 核严格 `local_spill_bytes == 0` |
| **V2 统一 CLI 打包、Stage 0 预检与 12 臂队列编排器** | [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py) | 通过 `python -m experiments.evo <subcmd> --preset v2` 支持 `preflight`（`hand` & `mlp` 全核零溢出门禁 + `verify_v2_cuda_parity` + `preflight_verify_v2` + `gen=0` LIF 存活/Goldilocks 率硬门禁）、`pack`（最小传递闭包 `celltype_v2_g4_pack.tar.gz` + `AUTODL_4090_LAUNCH_COMMANDS.md` + `manifest.json`）、`run`（12 臂 420 代断点续跑队列，支持 `--arms hand / mlp` 分组 + Top-3 扩展加试 `mirror_a4 / mirror_b4 SNR / N∈{384,768,1152}`）与 `summary`（离线榜单重建） |
| **V2 CPU 离线回归单测** | [test_brain_v2.py](../../../experiments/evo/tests/test_brain_v2.py) | 覆盖 `156D / 216D` 双维分块与 `V2_MLP_WHOLE_BLOCKS = (1, 2, 3, 4, 5)`、精确零退化与 `W2_pl == 0` 退化 `no_plast`、`Exc / Inhib / Motor` 三套 `f_plast` 独立不串扰、零核团均匀发育与 `s_to_m==0 / s_out_min>=1`、全三激活无 `a_act` 与无 `* lam_u` 统一 RC 积分、Dale `Inhib` 负号资格迹与无偏线性 RPE、每外拍 `f_plast` 非奖励拍活跃更新/静默边精确 `0.0`、3×2×2 暗室归零与 `dual_perm == 0.0`、`tax_neg005`、9 项消融、跨 $N_{\text{mid}}$ 扩脑、`meta4i_v3` 仿射不变性及 12 臂统一 CLI/打包辅助函数 |

---

## 3. 完整数学公式体系（100% 对齐 `celltype_v2.py` 与 `celltype_v2_kernel.py`）

### 3.1 无核团 3D 均匀组织、直接坐标分化（`4 -> 6 -> 3`）与单条 `f_wire` Dale 发育

总节点数 $N_{\text{src}} = P + N_{\text{mid}} + A$，其中感官左壁 $P = 16$（固定于 $x = 0$ 的 $4 \times 4$ 网格，采用 `typed` 固定器官区：`0..9` 观测器官区内洗牌、`10..15` 上下文器官区内洗牌）、运动右壁 $A = 4$（固定于 $x = 1$ 的 $2 \times 2$ 网格，`ro4_direct` 直接读出）、默认中层 $N_{\text{mid}} = 768$（动态支持任意 $N_{\text{mid}} \ge 32$），组织节点数 $N_{\text{tis}} = N_{\text{mid}} + 4$。

1. **无核团 3D 均匀组织与直接坐标分化 $g_{\text{cell}}$（`4 -> 6 -> 3`）**：
   中层节点三维坐标由 `birth_seed` 确定性采样于均匀三维盒 $\mathbf{pos}_n = (x_n, y_n, z_n) \sim U(0.02, 0.98)^3$，全 $N_{\text{src}}$ 节点同步采样对称破缺噪声 $\xi_n \sim \mathcal{N}(0, 1)$。将归一化三维坐标与破缺噪声拼成 4 维输入 $\mathbf{c}_n$ 送入 $g_{\text{cell}}$ 生成 3 维细胞身份 $\mathbf{z}_n \in (-1, 1)^3$，并按纯 2 类 Dale 规则分化为 `Exc (0)` 或 `Inhib (1)`：

$$
\mathbf{c}_n = \bigl[\,2 x_n - 1,\; 2 y_n - 1,\; 2 z_n - 1,\; \xi_n\,\bigr] \in \mathbb{R}^4
$$

$$
\mathbf{z}_n = \tanh\!\Bigl(W^{(2)}_{\text{cell}}\tanh\!\bigl(W^{(1)}_{\text{cell}}\mathbf{c}_n + \mathbf{b}^{(1)}_{\text{cell}}\bigr) + \mathbf{b}^{(2)}_{\text{cell}}\Bigr) \in (-1, 1)^3
$$

$$
c_j = \begin{cases} 1\;(\text{Inhib}), & \text{若 } \mathbf{w}_{\text{type}} \cdot \mathbf{z}_j + b_{\text{type}} > 0 \text{ 且允许 Inhib} \\ 0\;(\text{Exc}), & \text{否则} \end{cases}, \qquad j \in \{0, \dots, N_{\text{mid}} - 1\}
$$

2. **逐节点 5 参线性调制（全员砍除 `a_act`）**：
   每个组织节点 $j \in \{0, \dots, N_{\text{tis}} - 1\}$ 从其所属独立 `5D` 基础参数（`type5[0]` 对应 `Exc`、`type5[1]` 对应 `Inhib`、`mot5` 对应运动口）出发，仅叠加 $W_{\text{node}}\mathbf{z}_j$（$W_{\text{node}} \in \mathbb{R}^{5 \times 3}$）：

$$
\text{raw5}_j = \text{base5}_j + W_{\text{node}}\,\mathbf{z}_j, \qquad \text{base5}_j = \begin{cases} \text{type5}_{c_j}, & j < N_{\text{mid}} \\ \text{mot5}, & j \ge N_{\text{mid}} \end{cases}
$$

   5 项逐节点物理量精确解码如下（后 4 项打包进单一 16 字节对齐 `float4` 张量 `n_p4 = [lam_u, eta_w, lam_e_tick, lam_w]`）：

$$
\sigma_{w0,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,0}, -12, 12)\bigr), \qquad \lambda_{u,j} = \sigma\!\bigl(\operatorname{clip}(\text{raw5}_{j,1}, -15, 15)\bigr), \qquad \eta_{w,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,2}, -12, 12)\bigr)
$$

$$
\lambda_{e,\text{tick},j} = \sigma(\text{raw5}_{j,3}), \qquad \lambda_{w,j} = \sigma(\text{raw5}_{j,4})
$$

3. **单条 `f_wire (10 -> 5 -> 2)` 严格局部 `32 选 12` 接线与 Dale 约束**：
   每个组织节点 $j$ 仅从欧氏最近的 $K_{\text{cand}} = 32$ 个非自环、非 `S -> M` 直连候选源节点（当 $j \ge N_{\text{mid}}$ 时严格跳过 $i < P$）中构建 10 维边特征 $\mathbf{e}_{i \to j} = [\mathbf{z}_i;\; \mathbf{z}_j;\; \mathbf{u}_{i \to j};\; \tilde{d}_{i \to j}] \in \mathbb{R}^{10}$，经单条浅层接线小网 $f_{\text{wire}}$ 输出打分修正与初权均值 $(\Delta a_{i \to j}, \Delta\mu_{i \to j})$：

$$
\mathbf{h}^{\text{wire}}_{i \to j} = \tanh\!\bigl(W^{(1)}_{\text{wire}}\mathbf{e}_{i \to j} + \mathbf{b}^{(1)}_{\text{wire}}\bigr) \in (-1, 1)^5
$$

$$
\Delta a_{i \to j} = \mathbf{w}^{(2)}_a \cdot \mathbf{h}^{\text{wire}}_{i \to j} + b^{(2)}_a, \qquad \Delta\mu_{i \to j} = \mathbf{w}^{(2)}_\mu \cdot \mathbf{h}^{\text{wire}}_{i \to j} + b^{(2)}_\mu, \qquad s_{i \to j} = -\gamma_d\,\tilde{d}_{i \to j} + \Delta a_{i \to j}
$$

   按 $s_{i \to j}$ 降序选出 Top-$K_{\text{in}} = 12$ 条局部入边，打包 `nb_pk = (edge_kind << 12) | src_idx`（`edge_kind ∈ {0: Exc, 1: Inhib, 2: Sens/Mot}`）；初权与 Dale 非负投影为：

$$
W^{(0)}_{j,r} = \frac{\Delta\mu_{i_r \to j} + \sigma_{w0,j}\,\varepsilon_{j,r}}{\sqrt{12}}, \qquad W^{(0)}_{j,r} \leftarrow \bigl|W^{(0)}_{j,r}\bigr| \quad \text{若 } \text{edge\_kind}_{j,r} \in \{\text{Exc}(0),\; \text{Inhib}(1)\}
$$

   同时保留确定性重抽与零同步修复确保 `s_out_min >= 1`。当末层权偏 $W^{(2)}_{\text{cell}}, \mathbf{b}^{(2)}_{\text{cell}}, W_{\text{node}}, \mathbf{w}^{(2)}_a, \mathbf{w}^{(2)}_\mu, \mathbf{b}^{(2)}_{\text{wire}}$ 全置零时，精确退化为纯欧氏 12-NN 拓扑与零均值初权。

---

### 3.2 全三激活统一纯减法 RC 前向方程（零 `a_act`、零 `* lam_u`）

每个外拍 $k$ 展开 $D_b = \operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ 个微步（`pulse` 模式下仅 $\tau = 0$ 注入 $\mathbf{x}_k$，其余 $\tau \ge 1$ 感官输入置零）。全部三种激活模式共享完全同一行突触驱动与 RC 漏积分膜方程（`ablate_inhib` 开启时跳过 `edge_kind == 1`）：

$$
z^{\text{drv}}_j = \sum_{\text{kind} \in \{\text{Exc}(0),\;\text{Sens/Mot}(2)\}} W_{j,r}\, h_{i_r} - \sum_{\text{kind} = \text{Inhib}(1)} W_{j,r}\, h_{i_r}, \qquad u^{\text{pre}}_j = (1 - \lambda_{u,j})\, u_j + z^{\text{drv}}_j
$$

三种激活平台仅在以下 **1 行非线性**存在区别（全员固定 $a_{\text{act}} \equiv 1.0$）：

- **模式 `0`：`BiTanh`（双向连续）**：

$$
u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \tanh\!\bigl(u_j^{+}\bigr), \qquad p_j^{+} = h_j^{+}
$$

- **模式 `1`：`PosTanh`（单边 0 左侧静音平台）**：

$$
u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \max\!\bigl(0,\; \tanh(u_j^{+})\bigr), \qquad p_j^{+} = h_j^{+}
$$

- **模式 `2`：`LIF`（固定阈值 `1.0` 硬复位脉冲 + 有界 EMA 前迹）**：
  - 中层节点（$j < N_{\text{mid}}$，固定阈值 $\theta \equiv 1.0$、严格有界 $p_j^{+} \in [0, 1]$）：

$$
h_j^{+} = \mathbb{I}\!\left[u^{\text{pre}}_j > 1.0\right] \in \{0, 1\}, \qquad u_j^{+} = (1 - h_j^{+})\, u^{\text{pre}}_j, \qquad p_j^{+} = (1 - \lambda_{\text{pre}})\, p_j + \lambda_{\text{pre}}\, h_j^{+}
$$

  - 运动右壁节点（$j \ge N_{\text{mid}}$，非脉冲泄漏积分防平票）：

$$
u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \max\!\bigl(0,\; \tanh(u_j^{+})\bigr), \qquad p_j^{+} = h_j^{+}
$$

  - 感官左壁前迹（$s < 16$，`LIF` 模式下于微步 $\tau$ 收集 $p^{\text{prev}}$ 之前更新，保留 $\pm 1$ 极性；非 `LIF` 直接 $p_s = s_{\text{cur}}$）：

$$
p_s^{+} = (1 - \lambda_{\text{pre}})\, p_s + \lambda_{\text{pre}}\, s_{\text{cur}}
$$

---

### 3.3 Dale 符号对齐资格迹、整拍均率 $\bar{\rho}_j$、无偏线性 RPE 与两套可塑性（`PLAST_HAND` vs `PLAST_MLP`）

1. **外拍解耦资格迹（Dale `sgn_r` 符号对齐 + 整拍均率累加）**：
   每个外拍首微步 $\tau = 0$ 执行迹衰减 $e_{j,r} \leftarrow (1 - \lambda_{e,\text{tick},j})\, e_{j,r}$ 并将拍内活动累加器清零 $\rho^{\text{acc}}_j \leftarrow 0$。定义突触 Dale 因果符号：

$$
\text{sgn}_{j,r} = \begin{cases} -1.0, & \text{edge\_kind}_{j,r} = \text{Inhib}(1) \\ +1.0, & \text{edge\_kind}_{j,r} \in \{\text{Exc}(0),\; \text{Sens/Mot}(2)\} \end{cases}
$$

   在每个微步 $\tau \in \{0, \dots, D_b - 1\}$ 内（$p^{\text{prev}}_{i_r}$ 为本微步更新前源节点前迹）：
   - 中层节点（$j < N_{\text{mid}}$）：

$$
\psi_j = \begin{cases} h_j^{+}, & \text{trace\_mode} = \text{state}(0) \\ h_j^{+} - h_j, & \text{trace\_mode} = \text{diff}(1) \end{cases}, \qquad e_{j,r} \mathrel{+}= \frac{\psi_j}{D_b}\,\bigl(\text{sgn}_{j,r}\, p^{\text{prev}}_{i_r}\bigr), \qquad \rho^{\text{acc}}_j \mathrel{+}= h_j^{+}
$$

   - 运动节点（$j \ge N_{\text{mid}}$，同样无 `a_act`）：

$$
e_{j,r} \mathrel{+}= \frac{1}{D_b}\,\bigl(\text{sgn}_{j,r}\, p^{\text{prev}}_{i_r}\bigr), \qquad \rho^{\text{acc}}_j \mathrel{+}= \tanh\!\bigl(u_j^{+}\bigr)
$$

   微步结束后计算整拍均率 $\bar{\rho}_j = \rho^{\text{acc}}_j / D_b$。

2. **严格唯一最大 `ro4_direct` 读出与无偏线性 RPE**：
   读取运动右壁 $\mathbf{u}_M \in \mathbb{R}^4$：若 $\max_m |u_{M,m}| = 0$、存在非有限值或最大值不唯一（`tie_cnt != 1`，无条件保证精确 $M_4$ 置换等变与严格暗室归零 `omit_sens == 0.0`），则判哑火 `act = -1`；否则取唯一最大值 $a = \arg\max_m u_{M,m}$ 并令 $d_{M,m} = \mathbb{I}[m = a] - 0.25$。

   每外拍末的局部信用标量 $L_j$ 统一定义如下：
   - 若 `ready & valid_act`：$\delta = r_{\text{eff}} - \bar{r}$（`plastic` 开启时 $\bar{r}^{+} = \bar{r} + \lambda_r\,\delta$），$L_j = \delta$（$j < N_{\text{mid}}$）或 $L_j = \delta\, d_{M,\, j - N_{\text{mid}}}$（$j \ge N_{\text{mid}}$）；
   - 否则（非结算拍或死电机）：$\delta = 0.0$、$L_j = 0.0$（严禁更新 $\bar{r}$）。

3. **两套可塑性模式头对头对照（`V2_PLAST_HAND = 0` vs `V2_PLAST_MLP = 1`）**：
   - **`PLAST_HAND (0)`（仅结算拍更新，`ready & valid_act & plastic`）**：

$$
W_{j,r}^{+} = \bigl(1 - \lambda_{w,j}\,\bar{\rho}_j^{2}\bigr)\, W_{j,r} + \eta_{w,j}\,\tanh\!\bigl(L_j\, e_{j,r}\bigr)
$$

   - **`PLAST_MLP (1)`（每外拍全跑！全部 `7,200` 拍当 `plastic == True` 时每拍执行，按接收节点类型 $p_j \in \{0:\text{Exc},\; 1:\text{Inhib},\; 2:\text{Motor}\}$ 独立调用对应无偏置 `4 -> 4 (tanh) -> 1` `20D` 自由小网 $f_{\text{plast}}^{(p_j)}$）**：
     构造 4 维纯局部突触输入向量 $\mathbf{x}_{j,r}$：

$$
\mathbf{x}_{j,r} = \bigl[\,L_j\, e_{j,r},\; e_{j,r},\; |e_{j,r}|\, W_{j,r},\; \bar{\rho}_j^{2}\, W_{j,r}\,\bigr] \in \mathbb{R}^4, \qquad p_j = \begin{cases} c_j \in \{0, 1\}, & j < N_{\text{mid}} \\ 2\;(\text{Motor}), & j \ge N_{\text{mid}} \end{cases}
$$

     - **零漂移快速跳过（100% 比特等价）**：若 $e_{j,r} = 0.0$ 且 $\bar{\rho}_j = 0.0$，严格跳过该边（$\Delta W_{j,r} = 0.0$），既保证暗室零漂移又天然保护静默记忆边零覆写；
     - 否则由该节点类型专属的无偏置 20 参浅层 MLP $f_{\text{plast}}^{(p_j)}$ 输出有界权重增量：

$$
y_{j,r} = \sum_{h=0}^{3} W^{(2)}_{\text{pl},\,p_j,\,h}\,\tanh\!\Bigl(\sum_{c=0}^{3} W^{(1)}_{\text{pl},\,p_j,\,h,c}\, x_{j,r,c}\Bigr), \qquad W_{j,r}^{+} = W_{j,r} + \eta_{w,j}\,\tanh\!\bigl(y_{j,r}\bigr)
$$

   两种模式下 `freeze_mid_plast` 均跳过中层 $j < N_{\text{mid}}$ 权重更新；更新后均仅对中层 `Exc (0)` 与 `Inhib (1)` 边执行 Dale 非负投影 $W_{j,r}^{+} \leftarrow \max(0, W_{j,r}^{+})$。注意 `PLAST_MLP` 不使用 $\lambda_{w,j}$（权稳态衰减由 $x_{j,r,3} = \bar{\rho}_j^{2} W_{j,r}$ 与 $x_{j,r,2} = |e_{j,r}| W_{j,r}$ 按类型自由演化），且当全部 $W^{(2)}_{\text{pl},p} = \mathbf{0}$ 时严格零退化为 `no_plast`。

---

## 4. `156D hand / 216D mlp` 基因组完整解码表与整块分块杂交

本版按可塑性模式采用精确对齐的双维基因组（较 V1 `455D` 分别精简 `65.7%` 与 `52.5%`）：
- **`hand` 臂（`V2_DIM_HAND = 156`，3 块）**：`V2_HAND_BLOCKS = (slice(0, 19), slice(19, 89), slice(89, 156))`，`V2_HAND_WHOLE_BLOCKS = (1, 2)`；
- **`mlp` 臂（`V2_DIM_MLP = 216`，6 块，`V2_N_PLAST_TYPES = 3`）**：`V2_MLP_BLOCKS = (slice(0, 19), slice(19, 89), slice(89, 156), slice(156, 176), slice(176, 196), slice(196, 216))`，**`V2_MLP_WHOLE_BLOCKS = (1, 2, 3, 4, 5)`**（`Block 1` 细胞分化微网、`Block 2` 接线微网与 `Block 3 / 4 / 5` 三套类型专属可塑性微网各自实行严格整块互换与 `ga_de_step_v3` 保护，`Block 0` 执行 `BLX-0.30`）；
- **`gen = 0` 广域 LHS 校准（`gen > 0` 全维零硬截断）**：`BiTanh / PosTanh` 将 `log_sw0` 设于 `[-2.0, 1.5]`；`LIF` 仅在 `gen = 0` 将 `log_sw0` 校准为 `[0.0, 2.6]`、`logit_lam_u` 校准为 `[-2.5, 1.5]`。

| 块编号 | 杂交策略 | 基因下标 | 维数 | 名称与符号 | 解码映射 | 广域 LHS 初始散播区间（`gen > 0` 零硬截断） |
|---|---|---|---|---|---|---|
| **Block 0** | `BLX-0.30` | `0` | `1` | 微步深 $D_b$ (`log_d_ticks`) | $\operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ | $[\ln 2,\; \ln 48] \to [2, 48]$ |
| **Block 0** | `BLX-0.30` | `1` | `1` | 奖赏基线跟踪率 $\lambda_r$ (`logit_lam_r`) | $\sigma(g_1)$ | `[-4.5, 1.0]` |
| **Block 0** | `BLX-0.30` | `2` | `1` | 接线距离惩罚 $\gamma_d$ (`log_gamma_d`) | $\exp(\operatorname{clip}(g_2, -12, 12))$ | `[-1.0, 1.5]` |
| **Block 0** | `BLX-0.30` | `3` | `1` | LIF EMA 前迹衰减率 $\lambda_{\text{pre}}$ (`logit_lam_pre`) | $\sigma(g_3)$ | `[-2.5, 2.5]` |
| **Block 0** | `BLX-0.30` | `4..8` | `5` | **`Exc` 基础 5D 参数** `type5[0]`（$\sigma_{w0}, \lambda_u, \eta_w, \lambda_{e,\text{tick}}, \lambda_w$） | `exp, sig, exp, sig, sig` | `Bi/Pos`: `[-2.0,1.5], [-3,3], [-5.5,1.5], [-4,4], [-7,1]`；`LIF`: `log_sw0:[0.0,2.6]`、`logit_lam_u:[-2.5,1.5]` |
| **Block 0** | `BLX-0.30` | `9..13` | `5` | **`Inhib` 基础 5D 参数** `type5[1]`（同上 5 项） | `exp, sig, exp, sig, sig` | 同 `type5[0]` |
| **Block 0** | `BLX-0.30` | `14..18` | `5` | **运动右壁基础 5D 参数** `mot5`（同上 5 项） | `exp, sig, exp, sig, sig` | 同 `type5[0]` |
| **Block 1** | **整块互换** | `19..42` | `24` | 细胞分化第一层权 $W^{(1)}_{\text{cell}} \in \mathbb{R}^{6 \times 4}$ | 恒等权重 | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `43..48` | `6` | 细胞分化第一层偏置 $\mathbf{b}^{(1)}_{\text{cell}} \in \mathbb{R}^6$ | 恒等偏置 | `[-0.75, 0.75]` |
| **Block 1** | **整块互换** | `49..66` | `18` | 细胞分化第二层权 $W^{(2)}_{\text{cell}} \in \mathbb{R}^{3 \times 6}$ | 恒等权重（零退化点） | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `67..69` | `3` | 细胞分化第二层偏置 $\mathbf{b}^{(2)}_{\text{cell}} \in \mathbb{R}^3$ | 恒等偏置（零退化点） | `[-0.75, 0.75]` |
| **Block 1** | **整块互换** | `70..84` | `15` | 节点 5 参线性调制矩阵 $W_{\text{node}} \in \mathbb{R}^{5 \times 3}$ | 恒等，叠加至 `raw5`（零退化点） | `[-0.6, 0.6]` |
| **Block 1** | **整块互换** | `85..87` | `3` | 2 类 Dale 分化头权 $\mathbf{w}_{\text{type}} \in \mathbb{R}^3$ | $\mathbf{w}_{\text{type}} \cdot \mathbf{z}_j + b_{\text{type}} > 0$ 判 `Inhib` | `[-1.5, 1.5]` |
| **Block 1** | **整块互换** | `88` | `1` | 2 类 Dale 分化头偏置 $b_{\text{type}} \in \mathbb{R}$ | 判为 `Inhib` 的标量门槛 | `[-1.5, 0.5]` |
| **Block 2** | **整块互换** | `89..138` | `50` | 单条接线小网第一层权 $W^{(1)}_{\text{wire}} \in \mathbb{R}^{5 \times 10}$ | 恒等权重 | `[-1.2, 1.2]` |
| **Block 2** | **整块互换** | `139..143` | `5` | 单条接线小网第一层偏置 $\mathbf{b}^{(1)}_{\text{wire}} \in \mathbb{R}^5$ | 恒等偏置 | `[-0.6, 0.6]` |
| **Block 2** | **整块互换** | `144..148` | `5` | 接线打分输出权 $\mathbf{w}^{(2)}_a \in \mathbb{R}^5$ | 叠加至 $-\gamma_d \tilde{d} + \Delta a$（零退化点） | `[-0.6, 0.6]` |
| **Block 2** | **整块互换** | `149..153` | `5` | 初权均值输出权 $\mathbf{w}^{(2)}_\mu \in \mathbb{R}^5$ | 叠加至 $(\Delta\mu + \sigma_{w0}\varepsilon)/\sqrt{12}$（零退化点） | `[-0.3, 0.3]` |
| **Block 2** | **整块互换** | `154..155` | `2` | 接线输出偏置 $\mathbf{b}^{(2)}_{\text{wire}} = (b^{(2)}_a, b^{(2)}_\mu)$ | 恒等偏置（零退化点） | `[-0.15, 0.15]` |
| **Block 3**（仅 `mlp`） | **整块互换** | `156..171` | `16` | `Exc` 专属可塑性第一层权 $W^{(1)}_{\text{pl},0} \in \mathbb{R}^{4 \times 4}$ | 无偏置，行主序映射 $\mathbf{x} \in \mathbb{R}^4$ | `[-1.5, 1.5]` |
| **Block 3**（仅 `mlp`） | **整块互换** | `172..175` | `4` | `Exc` 专属可塑性输出权 $W^{(2)}_{\text{pl},0} \in \mathbb{R}^4$ | 零退化点（$W^{(2)}_{\text{pl},0} = \mathbf{0}$） | `[-1.5, 1.5]` |
| **Block 4**（仅 `mlp`） | **整块互换** | `176..191` | `16` | `Inhib` 专属可塑性第一层权 $W^{(1)}_{\text{pl},1} \in \mathbb{R}^{4 \times 4}$ | 无偏置，行主序映射 $\mathbf{x} \in \mathbb{R}^4$ | `[-1.5, 1.5]` |
| **Block 4**（仅 `mlp`） | **整块互换** | `192..195` | `4` | `Inhib` 专属可塑性输出权 $W^{(2)}_{\text{pl},1} \in \mathbb{R}^4$ | 零退化点（$W^{(2)}_{\text{pl},1} = \mathbf{0}$） | `[-1.5, 1.5]` |
| **Block 5**（仅 `mlp`） | **整块互换** | `196..211` | `16` | `Motor` 专属可塑性第一层权 $W^{(1)}_{\text{pl},2} \in \mathbb{R}^{4 \times 4}$ | 无偏置，行主序映射 $\mathbf{x} \in \mathbb{R}^4$ | `[-1.5, 1.5]` |
| **Block 5**（仅 `mlp`） | **整块互换** | `212..215` | `4` | `Motor` 专属可塑性输出权 $W^{(2)}_{\text{pl},2} \in \mathbb{R}^4$ | 零退化点（$W^{(2)}_{\text{pl},2} = \mathbf{0}$） | `[-1.5, 1.5]` |

---

## 5. `3 激活 × 2 迹 × 2 可塑性` 12 臂受控矩阵、深度零漂移内核优化与内置取证

### 5.1 全量 12 臂受控实验矩阵

全部 12 臂统一采用纯 2 类 Dale `allowed_types = (0, 1)`（`Exc + Inhib`）、固定器官区 `port_mode = typed`、直接 4 口读出 `ro4_direct`、主世界 `world = ep3_a4`、`input_mode = pulse`、中层 $N_{\text{mid}} = 768$、严格局部 `32 选 12`、外环 `meta4i_v3`（`BLX-0.30`，`n_pop = 192, n_dev = 4, era_len = 2400, evo_gens = 420, seed = 0`），并在 12 臂收官后自动挑选 `MIX-2400` Top-3 补跑 **`mirror_a4` 零样本迁移**、**`mirror_b4` 13/16 噪海内部 SNR** 及 **$N_{\text{mid}} \in \{384, 768, 1152\}$ 零样本跨脑缩放**：

| 序号 | 臂名 (`ALL_V2_ARMS`) | 激活 (`act_mode`) | 资格迹 (`trace_mode`) | 可塑性 (`plast_mode`) | 基因维 | 核心科学验证问题 |
|---:|---|---|---|---|---:|---|
| 1 | `v2_bitanh_diff_hand` | `bitanh` (`0`) | `diff` (`1`) | `hand` (`0`) | `156D` | `BiTanh` 无 `a_act` / 无 `*lam_u` 统一减法 + 差分赫布迹手写律 |
| 2 | `v2_bitanh_state_hand` | `bitanh` (`0`) | `state` (`0`) | `hand` (`0`) | `156D` | 统一减法无核团底盘对标 V1 冠军 `v1_bitanh_ei (0.3281)` 基线 |
| 3 | `v2_postanh_diff_hand` | `postanh` (`1`) | `diff` (`1`) | `hand` (`0`) | `156D` | Dale 负号迹 + 无偏线性 RPE 检验能否救活 `PosTanh` 抑制类 |
| 4 | `v2_postanh_state_hand` | `postanh` (`1`) | `state` (`0`) | `hand` (`0`) | `156D` | 检验去除 `tanh(kappa*delta)` 负偏置后是否根治 V1 `PosTanh` 权塌缩 |
| 5 | `v2_lif_diff_hand` | `lif` (`2`) | `diff` (`1`) | `hand` (`0`) | `156D` | 6 大 Bug 减法修复后零拐杖脉冲 `LIF + diff` 手写律裁决 |
| 6 | `v2_lif_state_hand` | `lif` (`2`) | `state` (`0`) | `hand` (`0`) | `156D` | 6 大 Bug 减法修复后经典脉冲 R-STDP 状态积手写律裁决 |
| 7 | `v2_bitanh_diff_mlp` | `bitanh` (`0`) | `diff` (`1`) | **`mlp` (`1`)** | `216D` | `BiTanh + diff` 配每外拍三类独立 `f_plast_{exc,inhib,mot}` |
| 8 | `v2_bitanh_state_mlp` | `bitanh` (`0`) | `state` (`0`) | **`mlp` (`1`)** | `216D` | `BiTanh + state` 配每外拍三类独立 `f_plast_{exc,inhib,mot}` |
| 9 | `v2_postanh_diff_mlp` | `postanh` (`1`) | `diff` (`1`) | **`mlp` (`1`)** | `216D` | `PosTanh + diff` 配每外拍三类独立 `f_plast`（非奖励拍无监督去噪） |
| 10 | `v2_postanh_state_mlp` | `postanh` (`1`) | `state` (`0`) | **`mlp` (`1`)** | `216D` | `PosTanh + state` 配每外拍三类独立 `f_plast_{exc,inhib,mot}` |
| 11 | `v2_lif_diff_mlp` | `lif` (`2`) | `diff` (`1`) | **`mlp` (`1`)** | `216D` | **脉冲自由律主推甲**：修复后 `LIF + diff` + 三类独立 `f_plast` |
| 12 | `v2_lif_state_mlp` | `lif` (`2`) | `state` (`0`) | **`mlp` (`1`)** | `216D` | **脉冲自由律主推乙**：修复后 `LIF + state` + 三类独立 `f_plast` |

### 5.2 全链路严格零数值漂移深度优化与 RTX 4060 Ti 实测 A/B 数据（`196/196` 核 `0 B` spill、`0.0e+00` 漂移）

为让每外拍全跑三类独立 `f_plast` 在 12 臂 `420` 代满血演化中保持极高吞吐且严格维持纯 FP32（`allow_tf32=False, --fmad=false`）比特等价，我们对内核、发育、流构建与调度全链路进行了剖析与 ABBA 交错 A/B 验证（**只保留实测正提速、零漂移且 `0 B` spill 的优化，其余全部回退淘汰**）：

1. **NVRTC 内核层保留优化（[celltype_v2_kernel.py](../../../experiments/evo/brains/celltype_v2_kernel.py)，`_KERNEL_VERSION_TAG = "v2_celltypes_k12_fp32_v2"`）**：
   - **单一 16B 对齐 `float4` 加载 `n_p4` + 双缓冲 SMEM**：彻底删除 `n_p1` 与 `a_act`，合并为 `n_p4 = [lam_u, eta_w, lam_e_tick, lam_w]` 并在拍循环外预计算 `decay_u = 1 - lam_u` 与 `decay_e = 1 - lam_e_tick`；沿用每微步 `1` 次 `__syncthreads()` 双缓冲与编译期特化；
   - **`edge_flags` 单 `uint32_t` 位掩码 + 纯 12-bit `pk6[6]` + 无乘号符号翻转**：在 `REG_MODE=1` 下将 12 条边的 `TYPE_INHIB`（`bits 0..11`）与 `TYPE_EXC|TYPE_INHIB` Dale 标志（`bits 16..27`）压入单个 `uint32_t`，纯 `src_idx` 压入 `6 × uint32_t`（`ushort2`）省 6 个寄存器，并以 `if (is_inh) term = -term` 消除微步循环与 Dale 截断中的移位解包和 `sgn_r` 乘法，同时避免 `REG_MODE=0` 资格迹重复 `LDG`；
   - **`240 B` SMEM 常驻 3 套 `f_plast` + 无发散统一展开 `v2_eval_fplast`**：线程 `0..59` 一次性协作载入 `s_w1_pl[48] + s_w2_pl[12]`（按类型索引零 bank conflict），每线程循环外仅读 1 次 `pl_id = (j >= N_mid) ? 2 : node_type[b, j]`；入口对 `er == 0 && (rho_sq == 0 || wr == 0)` 零漂移剪枝，仅按 `er == 0`（4 乘捷径）与块一致 `has_L` 计算 `z0..z3` 后汇合至**单条统一展开** `((w2[0]*tanhf(z0)+w2[1]*tanhf(z1))+w2[2]*tanhf(z2))+w2[3]*tanhf(z3)`，根治混合 `LIF/PosTanh` warp 的 8 次 `tanhf()` 串行发散；
   - **编译期裁剪 `h_prev_j`（`#if PLASTIC && (TRACE_MODE == TRACE_DIFF)`）**：直接消除 `postanh_state_mlp` 在 `N = 384 / 768` 原有的 `8 B` 局部溢出，使其由 `reg_mode=2`（L2 `__ldg`）晋升为 **`reg_mode=1` 全寄存器常驻**（`72 regs, 0 B spill`，`N=384` 达 `2 blk/SM`）；
   - **双架构 `sm_89 / sm_120` 全核零溢出与单次发射**：全部 **`196` 个核**（`192` 滚动变体 / `120` 独立 `.cubin` + `4` 尺度 `dev_wire_fused`）在本机 RTX 4060 Ti（`sm_89`）与 Colab `gpu-g4`（`RTX PRO 6000 Blackwell sm_120`, CUDA 13.0）上均严格实测 **`local_spill_bytes == 0`**。其中在实机 `sm_120` Stage 0 首次探测中发现 CUDA 13.0 `ptxas` 在 `N = 1152, bt = 768` 下受 `80`-reg 上限触发 3 支 `PLAST_MLP` 核 `8 B` 局部溢出，通过在 `_select_launch_plan` 中对 `nt > 1024` 补充 `(768, 640, 512, 384)` 阶梯回退（`bt = 640` 保持 `max_iters = 2`、`max_regs = 88`、`0 B` spill）彻底根治；最终 `sm_120` 上 `N = 192: max_regs = 103, blk/sm >= 2`、`N = 384: max_regs = 72, blk/sm >= 2`、`N = 768: max_regs = 72, smem = 6384B hand / 6620B mlp / 13060B lif_mlp`、`N = 1152: max_regs = 88, smem = 19204B`、`dev_wire_fused: 72 regs, 3 blk/sm`，且 `suggest_v2_chunk_trials == 7200`（全生命周期单次发射、零中途写回）、`suggest_v2_max_eval_b == 3072 (N<=768) / 1536 (N=1152)`，整代 `B = 384 × 4 = 1536` 单波合发。
2. **主机 / 发育 / 流构建 / 调度层保留优化（[celltype_v2.py](../../../experiments/evo/brains/celltype_v2.py)）**：
   - **LPT 降序 `D_b` 发射排序（`eval_v2_candidates(..., sort_lpt=True)`）**：按 `g_d_ticks` 降序发射 GPU 计算再逆置换还原分数（`LPT_ON == LPT_OFF` 严格 `0.0` 比特等价），在 `sm_120` 188 SM 单波 `B=1536` 下消除 `D_b = 48` 长尾气泡；
   - **零重建流适配器 `_adapt_v9_stream_to_v2`**：复用 `meta4i_v3` 已构建的 `world_ref` 与 GPU 侧 `target/ready/phase`，仅做 4 端口 `inv_pp[:, :4]` 反置换，消除每代重复重建 `ThreeEpisodePulseJoint4World`；
   - **`develop_v2_batch` 与 `eval_v2_candidates` 深度优化**：预组装 GPU 种子模板缓存 `(pos_src, c_in, eps_w)`（上限 `512`）+ 墙面坐标缓存 + 轻量纯接线投机批重抽（`_probe_v2_wire_only`, `sched_steps=(1,2,4,8...)`）+ 批量回退重修（`_repair_missing_sensory_edges_batch`，`67` 个体 `431.5 -> 51–93 ms`）+ CPU 侧波次 `chunk_trials` 预计算与跨波延迟单次 `.cpu()` 同步。
3. **RTX 4060 Ti (`sm_89`) 同口径 ABBA 交错 A/B 实测汇总（全部 `torch.equal=True` / `0.0e+00` 漂移）**：

| 优化环节与实测口径 | 优化前基线 | 优化后实测 | 实测提速比 | 数值漂移与硬件形态 |
|---|---:|---:|---:|---|
| 内核 `bitanh_state_mlp`（`N=768, B=192, K=200, D=12`） | `36.32 ms` (min) | **`27.24 ms`** (min) | **`1.33×`** min / `1.10×` med | `0.0e+00`，`72 regs, 0 B spill` |
| 内核 `bitanh_diff_mlp`（同上） | `38.40 ms` (min) | **`30.12 ms`** (min) | **`1.28×`** min / `1.07×` med | `0.0e+00`，`72 regs, 0 B spill` |
| 内核 `postanh_state_mlp`（`m2 -> m1`，同上） | `39.31 ms` (min) | **`26.71 ms`** (min) | **`1.47×`** min / **`1.46×`** med | `0.0e+00`，晋升 `reg_mode=1, 72 regs, 0 B` |
| 内核 `postanh_diff_mlp`（同上） | `37.85 ms` (min) | **`23.89 ms`** (min) | **`1.58×`** min / **`1.29×`** med | `0.0e+00`，仅 `1.10×` 于 `postanh_diff_hand` |
| 内核 `lif_state_mlp`（同上） | `20.54 ms` (min) | **`15.56 ms`** (min) | **`1.32×`** min / `1.16×` med | `0.0e+00`，`72 regs, 0 B spill` |
| 内核 `lif_diff_mlp`（同上） | `22.36 ms` (min) | **`14.67 ms`** (min) | **`1.52×`** min / `1.17×` med | `0.0e+00`，仅 **`1.09×`** 于 `lif_diff_hand (13.48 ms)` |
| 内核多尺度 `N=384 postanh_state_mlp`（`m2 -> m1`） | `55.04 ms` (min) | **`21.50 ms`** (min) | **`2.56×`** min / **`1.61×`** med | `0.0e+00`，`reg_mode=1, 2 blk/SM, 0 B` |
| 内核多尺度 `N=384 lif_diff_mlp` | `28.49 ms` (min) | **`15.15 ms`** (min) | **`1.88×`** min / `1.26×` med | `0.0e+00`，`72 regs, 2 blk/SM, 0 B` |
| 零重建流适配 `_adapt_v9_stream_to_v2`（`ep3_a4` / `mirror_a4`） | `97.8 / 96.5 ms` | **`4.2 / 2.0 ms`** | **`27.4×` / `33.1×`** | `0.0e+00`（满血整代 `70.0 -> 2.7 ms`, **`25.7×`**） |
| 满血发育 `develop_v2_batch`（`pop=384, n_dev=4, N=768`） | `4,119.1 ms` | **`1,078.7 ms`** | **`3.82×`** | `0.0e+00`（`stream+dev`: `4,189.1 -> 1,081.4 ms`, **`3.87×`**） |
| 满血单代总耗时（`lif_diff_mlp, T=7200`，仅主机+发育优化） | `17,458.2 ms` | **`14,409.9 ms`** | **`1.21×`** | `0.0e+00`（叠加内核 v2 优化后进一步显著压缩；`LPT` 在 `T=1800` 额外 `1.02×`） |

   - **实测 MLP 相对 HAND 开销**：经上述无发散统一展开与 `edge_flags` 优化后，每外拍三类独立 `f_plast`（`216D mlp`）相对手写律（`156D hand`）的核内耗时比已由初版的 `1.6×–2.2×` 压缩至 **`1.09×–1.38×`**（`lif_diff_mlp` 仅 `1.09×`、`postanh_diff_mlp` 仅 `1.10×`）。
   - **经 A/B 实测淘汰并回退的候选**：内核侧 `fuse_obs_sync`（触发 `8–40 B` spill）、`__noinline__ v2_eval_fplast`（`0.40×`）、统一 `#pragma unroll 1`（`0.69×`）、内层 `x3==0` 发散分支（`0.74×–0.97×`）、`dev_wire` 改 `bt=384 / kcut=8 / 去 SMEM z`（`0.78×–0.97×`，保留原 `17.92 ms, 54 regs, 4 blk/SM` 基线）；主机侧 `B=1 _decode_summary` GPU 化（`42.5 ms` 慢于 CPU `13.4 ms`）与 `s_out_cnt` `scatter_add_` / `16× eq.sum`（`16.5 / 45.0 ms` 慢于 `nonzero+bincount 3.16 ms`）。

### 5.3 9 项配对因果消融、活体诊断与 Stage 0 预检硬门禁

1. **9 项配对因果消融**（同世界、同 `[:abl_reps]` 配对基准执行 $2^{20}$ 精确符号置换检验 $p_{\text{exact}}$）：
   `no_plast`、`shuf_rew`、`omit_sens`、`omit_ctx`、`omit_cue1`、`euclid_topo`、`freeze_mid_plast`、`ablate_inhib`、`tax_neg005`。
2. **活体动力学与连通性诊断（`measure_v2_live_diagnostics`）**：
   `active_s2m_node_counts [Exc, Inhib]`、`s2m_total_active`、`alive_frac`、`firing_density`、**`always_1_frac`**（专门监测 LIF 常亮 `1` 癫痫锁死）、`sat_frac`、`neg_neg_frac`、`dw_active_frac`、`ctx_ready_rel_diff`。
3. **Stage 0 预检专项硬门禁（`--mode preflight`）**：
   - 全核零溢出：`N ∈ {192, 384, 768, 1152} × 3 act × 2 trace × 2 plast × pl0/1 × no_abl0/1`（共 `192` 个滚动核变体 / `120` 独立 `.cubin`）+ `4` 尺度 `dev_wire_fused`（共 `196` 核）全部 `local_spill_bytes == 0`、`0 < num_regs <= 255`、`active_blks_per_sm >= 1`；
   - PyTorch vs CUDA 全组合等价：`verify_v2_cuda_parity`（`max_hit_diff == 0`）；
   - 核心不变量（`preflight_verify_v2`）：`156D / 216D` 零退化、`W2_pl == 0` 退化 `no_plast`、`Exc / Inhib / Motor` 三套独立 `f_plast` 互不串扰、`PLAST_MLP` 非奖励拍确有更新且静默边精确 `0.0`、`s_to_m == 0`、`s_out_min >= 1`、3×2×2 暗室严格 `0.0`、`dual_perm == 0.0`、`tax_neg005` 精确不变、Dale `Inhib` 负号迹校验、跨 `N ∈ {384, 768, 1152}` 扩脑；
   - `gen = 0` LIF 存活/Goldilocks 率硬门禁（`measure_v2_gen0_lif_survival`：`alive >= 0.30, goldilocks >= 0.10, dead <= 0.70`），确认彻底打破 V1 88% 出生脑死悬崖。

---

## 6. Colab `gpu-g4`（`sm_120`）全量 12 臂 × 420 代盲测、收敛审计与扩展加试

### 6.1 Stage 0 实机预检与运行归档（双卡全 `196/196` 核 `0 B` spill）

在正式开跑前，Colab `gpu-g4`（`NVIDIA RTX PRO 6000 Blackwell Server Edition, sm_120, 188 SMs, 95.0 GB VRAM, PyTorch 2.14.1+cu130`）通过全部 Stage 0 硬门禁（单次耗时仅 **`10.8–11.2 s`**）：

- **全核零溢出**：`196/196` 核（`192` 滚动变体 / `120` 独立 `.cubin` + `4` 尺度 `dev_wire_fused`）全员 `local_spill_bytes == 0`、`max_regs = 103`（`N=768` 全员 `<= 72 regs`、`N=1152` 最高 `88 regs`）；
- **PyTorch vs CUDA 全组合对齐**：`132` 项测试案 `max_hit_diff = 0`、`max_diff = 4.292e-06`、`dual_perm = 0.0`；
- **全 12 模式不变量**：暗室 `dark = 0`、Dale `>= 0`、`dual_perm(hit=0, h=0.0, w=0.0, p=0.0)`、分块 `chunk = 0.0`、`PLAST_MLP` 非奖励拍 `nonrew_dW = 0.0013` / 静默边 `silent_dW = 0.0` / `W2_pl == 0` 退化 `0.0` / 三套 `f_plast` 独立性 `0.0`、Dale `Inhib` 负号资格迹 `e_exc_max = +3.8181, e_inh_min = -2.5393`；
- **`gen = 0` LIF 存活/Goldilocks 率门禁（`n = 192, N = 768`, `0.16–0.17 s`）**：`alive = 51.6%`（V1 仅 `12.0%–17.2%`）、`goldilocks = 26.6%`（V1 仅 `3.6%–4.7%`）、`dead = 48.4%`、`epileptic = 27.6%`、`plastic_act = 62.5%`，确认彻底打破 V1 的 `83%–88%` 出生脑死悬崖。

正式 12 臂 × 420 代（`pop = 192, n_dev = 4, era_len = 2400, N_mid = 768, seed = 0`）按 `diff`（Phase 1，`3,650 s = 60.83 min`，含前 3 支加试）与 `state`（Phase 2，`3,640 s = 60.67 min`，含 `v2_bitanh_state_hand` 加试）两阶段无缝跑完，总墙钟 **`7,290 s` ≈ `2.02 h`**（12 臂纯演化 + 9 项消融累计 `118.10 min = 1.97 h`，单臂仅 **`6.31–13.43 min`** / **`0.90–1.92 s/gen`**）。全部 `56` 份核心产物（含打包归档 `celltype_v2_g4_results.tar.gz`, `2,154,801 B`, `sha256 = 75e67e0ed64def0e97cec754e4e45ab73747b78d1722d0d59640961faa942269`）连同双阶段主日志与状态文件（共 `60` 文件）已 100% SHA-256 校验落盘至本机 `data/celltype-graph/v2_g4_runs/`，云端实例已即刻停机清零。

---

### 6.2 全量 12 臂 420 代盲测主榜与活体动力学（`ep3_a4`, `N_mid = 768`, 20 留出盲测世界）

按留出盲测 `MIX-2400` 降序排列（`V1` 历史冠军基线 `v1_bitanh_ei = 0.3281`，4 动作随机基线 `0.2500`）：

| 排名 | 实验臂 (`arm`) | 基因维 | `MIX-1200` | **`MIX-2400`** | `Sw24` | `Ep0 / Ep1 / Ep2` | **`minEp`** | 用时 (`s/g`) | 在岗 `s2m [E, I]` | 发放密度 | `always_1` | `sat` | `ctxDiff` |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| **1** | **`v2_bitanh_diff_mlp`** | `216D` | `0.3482` | **`0.3696`** | **`0.3673`** | `0.382 / 0.358 / 0.366` | **`0.2571`** | `13.43m (1.92)` | `[0, 759]` | `0.983` | **`0.0006`** | **`0.0121`** | `0.878` |
| **2** | **`v2_bitanh_diff_hand`** | `156D` | `0.3487` | **`0.3634`** | `0.3628` | `0.372 / 0.365 / 0.351` | `0.2400` | `9.29m (1.33)` | `[0, 746]` | `0.991` | `0.0088` | `0.0680` | `1.149` |
| **3** | **`v2_bitanh_state_hand`** | `156D` | `0.3301` | **`0.3569`** | `0.3540` | `0.382 / 0.326 / 0.357` | `0.2421` | `8.08m (1.15)` | **`[34, 695]`** | `0.996` | `0.0298` | `0.1947` | `1.272` |
| 4 | `v2_postanh_diff_hand` | `156D` | `0.2880` | `0.3032` | `0.3037` | `0.294 / 0.285 / 0.327` | `0.1589` | `7.18m (1.03)` | `[688, 0]` | `0.999` | `0.8339` | `0.9267` | `0.000` |
| 5 | `v2_postanh_state_hand` | `156D` | `0.2915` | `0.3016` | `0.3039` | `0.291 / 0.306 / 0.300` | `0.0820` | `6.31m (0.90)` | `[701, 3]` | `0.994` | `0.1917` | `0.2566` | `0.014` |
| 6 | `v2_postanh_diff_mlp` | `216D` | `0.2520` | `0.2550` | `0.2547` | `0.270 / 0.237 / 0.256` | `0.1701` | `10.60m (1.51)` | `[760, 0]` | `0.344` | `0.0100` | `0.0201` | `0.054` |
| 7 | `v2_lif_state_mlp` | `216D` | `0.2458` | `0.2538` | `0.2535` | `0.249 / 0.258 / 0.254` | `0.2260` | `12.03m (1.72)` | `[245, 357]` | `0.567` | **`0.5638`** | `0.5670` | `0.048` |
| 8 | `v2_postanh_state_mlp` | `216D` | `0.2439` | `0.2522` | `0.2503` | `0.243 / 0.254 / 0.260` | `0.2268` | `11.66m (1.67)` | `[716, 0]` | `0.999` | `0.7953` | `0.9001` | `0.001` |
| 9 | `v2_lif_diff_mlp` | `216D` | `0.2544` | `0.2517` | `0.2498` | `0.254 / 0.249 / 0.251` | `0.2249` | `11.51m (1.64)` | `[719, 0]` | `0.999` | **`1.0000`** | `0.9989` | `0.000` |
| 10 | `v2_lif_diff_hand` | `156D` | `0.2465` | `0.2516` | `0.2498` | `0.249 / 0.256 / 0.251` | `0.2236` | `7.06m (1.01)` | `[612, 48]` | `0.898` | **`0.8941`** | `0.8983` | `0.081` |
| 11 | `v2_bitanh_state_mlp` | `216D` | `0.2445` | `0.2501` | `0.2476` | `0.249 / 0.248 / 0.252` | `0.2179` | `13.07m (1.87)` | `[561, 6]` | `0.730` | `0.0115` | `0.0341` | `0.697` |
| 12 | `v2_lif_state_hand` | `156D` | `0.2470` | `0.2484` | `0.2463` | `0.243 / 0.247 / 0.256` | `0.2228` | `7.88m (1.13)` | `[768, 0]` | `0.976` | **`0.9775`** | `0.9756` | `0.000` |

> **主榜首轮关键读数**：全部 12 臂 `dead_motor_frac_2400 == 0.00`；前三名全部由 **`BiTanh`** 包揽且**全线大幅击穿 V1 最高纪录 `0.3281`**（`+2.88 pp` 至 **`+4.15 pp`**），`minEp` 首次突破 `0.25` 达到 **`0.2571`**（三情节均在 `0.358–0.382`，极度均衡）。值得注意的是，在 `BiTanh` 上 `#1 / #2` 自发演化成纯 `Inhib` 负反馈网络（`s2m = [0, 759] / [0, 746]`），`#3` 演化出真 E/I 混合（`[34, 695]`）；而 `PosTanh` 两支 `hand` 臂（`0.3032 / 0.3016`）仍全盘淘汰抑制类（`[688, 0] / [701, 3]`）；所有 4 支 `LIF` 臂均停留在 `0.2484–0.2538` 随机线且 `always_1` 高达 `56.4%–100.0%`。

---

### 6.3 9 项配对因果消融明细（`ep3_a4`, `20` 留出世界，$2^{20}$ 精确符号置换检验）

表中各列报告 `delta = abl - base`（配对 20 盲测世界差值）及括号内精确检验 $p_{\text{exact}}$；`tax_neg005` 列报告 `max_world_abs_diff` 与 $p_{\text{exact}}$（全部 12 臂 `omit_sens` 均严格 `0.0000`，`dead_motor_frac = 1.00`，无任何暗室漏泄）：

| 排名 | 实验臂 | `no_plast` | `shuf_rew` | `freeze_mid` | `euclid_topo` | **`omit_ctx`** | `omit_cue1` | `ablate_inhib` | `tax_neg005` |
|---:|---|---|---|---|---|---|---|---|---|
| **1** | **`v2_bitanh_diff_mlp`** | **`-0.1278` (`2e-6`)** | **`-0.1192` (`2e-6`)** | **`-0.1215` (`2e-6`)** | **`-0.0899` (`1.7e-5`)** | **`-0.0677` (`2.1e-5`)** | `+0.0010` (`0.93`) | `-0.3760` (`2e-6`) | `0.0` (`p=1.0`) |
| **2** | **`v2_bitanh_diff_hand`** | **`-0.1036` (`2e-6`)** | **`-0.0975` (`2e-6`)** | **`-0.0958` (`2e-6`)** | **`-0.0774` (`2e-6`)** | **`-0.0401` (`8.0e-6`)** | `+0.0153` (`0.11`) | `-0.3525` (`2e-6`) | `0.0` (`p=1.0`) |
| **3** | **`v2_bitanh_state_hand`** | **`-0.1036` (`2e-6`)** | **`-0.1089` (`2e-6`)** | **`-0.1036` (`2e-6`)** | **`-0.0938` (`2e-6`)** | **`-0.0512` (`1.0e-5`)** | `-0.0002` (`0.98`) | **`-0.3167` (`2e-6`)** | `0.043` (`p=0.82`) |
| 4 | `v2_postanh_diff_hand` | `-0.0608` (`1.1e-5`) | `-0.0580` (`1.2e-4`) | `-0.0590` (`6.5e-5`) | `-0.0542` (`4.8e-5`) | `-0.0094` (`0.22`) | `-0.0032` (`0.29`) | `+0.0000` (`1.00`) | `0.0` (`p=1.0`) |
| 5 | `v2_postanh_state_hand` | `-0.0453` (`6.7e-4`) | `-0.0438` (`9.1e-4`) | `-0.0461` (`1.7e-3`) | `-0.0202` (`0.030`) | `-0.0014` (`0.63`) | `-0.0005` (`0.91`) | `-0.0003` (`0.81`) | `0.0` (`p=1.0`) |
| 6 | `v2_postanh_diff_mlp` | `-0.0034` (`0.62`) | `-0.0015` (`0.63`) | `-0.0033` (`0.65`) | `+0.0018` (`0.81`) | `-0.0043` (`0.55`) | `-0.0033` (`0.63`) | `+0.0000` (`1.00`) | `0.038` (`p=0.07`) |
| 7 | `v2_lif_state_mlp` | `+0.0022` (`0.70`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `-0.0005` (`0.93`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0012` (`0.69`) | `0.0` (`p=1.0`) |
| 8 | `v2_postanh_state_mlp` | `+0.0026` (`0.45`) | `+0.0003` (`0.25`) | `-0.0003` (`0.88`) | `+0.0002` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `+0.0000` (`1.00`) | `0.0` (`p=1.0`) |
| 9 | `v2_lif_diff_mlp` | `-0.0006` (`0.87`) | `-0.0007` (`0.68`) | `-0.0041` (`0.17`) | `-0.0031` (`0.46`) | `-0.0015` (`0.34`) | `-0.0009` (`0.59`) | `+0.0000` (`1.00`) | `9.5e-4` (`p=0.50`) |
| 10 | `v2_lif_diff_hand` | `+0.0048` (`0.14`) | `+0.0014` (`0.65`) | `-0.0016` (`0.15`) | `+0.0041` (`0.25`) | `-0.0002` (`0.81`) | `+0.0000` (`1.00`) | `+0.0009` (`0.79`) | `0.0` (`p=1.0`) |
| 11 | `v2_bitanh_state_mlp` | `-0.0041` (`0.46`) | `-0.0015` (`0.66`) | `-0.0010` (`0.77`) | `+0.0038` (`0.47`) | `+0.0008` (`0.69`) | `-0.0043` (`0.16`) | `-0.0031` (`0.33`) | `6.7e-3` (`p=0.50`) |
| 12 | `v2_lif_state_hand` | `+0.0019` (`0.54`) | `+0.0003` (`0.74`) | `-0.0025` (`0.21`) | `-0.0004` (`0.88`) | `+0.0001` (`0.62`) | `+0.0001` (`0.38`) | `+0.0000` (`1.00`) | `0.0` (`p=1.0`) |

> **因果取证三大亮点与边界**：
> 1. **上下文门控实现历史性跃升**：前三强 `omit_ctx` 全员高度显著，其中 **`#1 v2_bitanh_diff_mlp` 单敲上下文口暴跌 `-6.77 pp (p = 2.1e-5)`**（较 V1 冠军 `-1.70 pp` 放大近 **4 倍**，`#3` 达 `-5.12 pp`、`#2` 达 `-4.01 pp`），证实去核团减法 + `BiTanh` + `diff / f_plast` 让网络真正学会利用 1-tick 上下文脉冲区分 3 个互斥情节；
> 2. **100% 真中层塑料 + 非欧拓扑承重**：Top-5 的 `no_plast / shuf_rew / freeze_mid_plast` 均全数打回 `~25%` 随机线（`#1` `freeze_mid = -12.15 pp`, `euclid_topo = -8.99 pp`），没有任何表层读出作弊；同时全部 12 臂 `tax_neg005` 均不显著（`p >= 0.069`，8/12 臂精确 `0.0`，`#3` 仅因 `7,200` 拍混沌递推中 1 ULP FP32 `r_bar` 舍入在单个世界越过 1 次 `argmax` 边界，均值差 `+0.00106, p = 0.82`）；
> 3. **未突破的物理红线**：即便在 `#1–#3` 强上下文臂上，**`omit_cue1` 仍全部不显著**（`p = 0.11–0.98`），说明当前模型解开的是 **`CTX × CUE2`** 条件路由而非三拍长延迟的 `CUE1 × CUE2` 双线索异或；`PosTanh` 两臂 `omit_ctx` 亦全不显著（`p >= 0.22`）。

---

### 6.4 全 12 臂基因演化收敛（420 代）与成体一生在线收敛（7,200 拍）双重审计

遵照跨代复盘硬规矩，以下同时对全部 12 臂做 **① 种群基因演化收敛（420 代 `meta4i_v3` `BLX-0.30`、分块 `std`、末段斜率与演化出的 `f_plast` 局部雅可比）** 与 **② 单个体成体一生权重/精度轨迹（20 盲测世界 × 12 段每段 600 拍 `W(t)` 与准确率）** 逐臂拆解：

| 排名 | 实验臂 | $D_b$ | `pmax` | `all_std` (`isl`) | 基因末段 `el (g240→300→360→420)` | 成体 `\|W_mid\|` (`med/max`) | 成体 `\|W_mot\|` (`med/max`) | 600拍漂移 `\|ΔW\| (w1→w2→w12)` | 成体盲测精度 `E0始→E0末→E1末→E2末` | 收敛与健康判型 |
|---:|---|---:|---:|---:|---|---|---|---|---|---|
| **1** | **`v2_bitanh_diff_mlp`** | `23` | `23.7` | `0.76 (0.29)` | `-0.335 → -0.205 → -0.169` (**`+0.0365` 陡升**) | **`0.077 / 0.178`** | **`0.016 / 0.061`** | **`0.0844 → 0.0016 → 0.0002`** | `0.280 → 0.338 → 0.362 → 0.360` | **基因未封顶（g270 破冰仍陡爬）· 成体最干净收敛** |
| **2** | **`v2_bitanh_diff_hand`** | `18` | `27.4` | `0.72 (0.20)` | `-0.142 → -0.146 → -0.145` (`+0.0007` 平台) | `0.124 / 0.341` | **`68.3 / 734.2`** | `0.5555 → 0.1221 → 0.0264` | `0.322 → 0.370 → 0.350 → 0.361` | **基因已收平台（g10 破冰）· 抓获运动端权飘 `argmax` 漏洞** |
| **3** | **`v2_bitanh_state_hand`** | `11` | `16.3` | `0.74 (0.24)` | `-0.162 → -0.156 → -0.166` (`-0.0096` 平台) | **`0.073 / 0.912`** | **`0.008 / 0.047`** | **`0.5218 → 0.0042 → 0.0004`** | `0.293 → 0.342 → 0.361 → 0.349` | **基因已收平台（g5 破冰）· 成体干净收敛** |
| 4 | `v2_postanh_diff_hand` | `11` | `18.6` | `0.79 (0.20)` | `-0.314 → -0.310 → -0.303` (`+0.0064` 缓升) | `0.069 / 2.017` | `0.244 / 0.414` | `3.0446 → 0.0015 → 0.0005` | `0.245 → 0.300 → 0.311 → 0.289` | 基因已近平台（g25 破冰）· 成体干净收敛 |
| 5 | `v2_postanh_state_hand` | `6` | `30.4` | `1.56 (0.69)` | `-0.344 → -0.344 → -0.345` (`-0.0012` 平台) | `0.070 / 4.162` | `0.009 / 0.026` | `0.4910 → 0.0026 → 0.0003` | `0.312 → 0.296 → 0.301 → 0.309` | 基因早平（g55 破冰，中层 `eta_w = 6e-6` 极小）· 成体有界 |
| 6 | `v2_postanh_diff_mlp` | `6` | `18.3` | `1.85 (0.85)` | `-0.419 → -0.420 → -0.440` (`-0.0195` 未破) | `0.000 / 38.59` | `0.000 / 171.0` | `0.3613 → 0.0698 → 0.0216` | `0.255 → 0.255 → 0.257 → 0.246` | 420 代未摸到坡（`f_plast` 块 `std = 1.64–2.27`） |
| 7 | `v2_lif_state_mlp` | `3` | `25.4` | `1.86 (0.79)` | `-0.452 → -0.452 → -0.454` (`-0.0014` 未破) | `8.41 / 7225` | `345 / 10831` | **`91.76 → 90.17 → 88.22`** | `0.256 → 0.255 → 0.244 → 0.256` | 未破线 · `Inh` 错符号致成体权重持续爆涨至 `10k+` |
| 8 | `v2_postanh_state_mlp` | `27` | `19.2` | `1.49 (0.55)` | `-0.451 → -0.453 → -0.446` (`+0.0069` 未破) | `5.45 / 12.61` | `2.25 / 2.68` | `0.3922 → 0.3525 → 0.3711` | `0.256 → 0.255 → 0.244 → 0.256` | 未破线 · 成体每拍持续无方向漂移 |
| 9 | `v2_lif_diff_mlp` | `20` | `20.1` | `1.85 (0.79)` | `-0.452 → -0.452 → -0.454` (`-0.0013` 未破) | `0.003 / 352.6` | `1.60 / 42.17` | `5.1585 → 3.6368 → 1.0955` | `0.255 → 0.255 → 0.244 → 0.261` | 未破线 · `always_1 = 100%` 癫痫锁死 |
| 10 | `v2_lif_diff_hand` | `8` | `29.1` | `2.30 (1.05)` | `-0.449 → -0.449 → -0.450` (`-0.0008` 未破) | `1.62 / 20.98` | `0.000 / 0.110` | `0.0285 → 0.0137 → 0.0032` | `0.252 → 0.241 → 0.272 → 0.253` | 未破线 · `always_1 = 89.4%` 癫痫稳态（`lu_E ≈ 0`） |
| 11 | `v2_bitanh_state_mlp` | `3` | `28.1` | `1.68 (0.68)` | `-0.444 → -0.444 → -0.444` (`+0.0007` 未破) | `0.027 / 461.8` | `0.352 / 5.945` | `0.1291 → 0.0533 → 0.0125` | `0.250 → 0.248 → 0.244 → 0.253` | 未破线 · `Mot` 抽到反赫布 `-2.41 L*e` |
| 12 | `v2_lif_state_hand` | `4` | `29.0` | `2.36 (1.09)` | `-0.449 → -0.449 → -0.450` (`-0.0003` 未破) | `0.000 / 1204` | `0.000 / 0.113` | `28.95 → 0.4289 → 0.1603` | `0.256 → 0.255 → 0.244 → 0.256` | 未破线 · `always_1 = 97.8%` 且出生中层权已达 `928` |

**基因与成体双重拆解的 4 项硬核发现**：

1. **`BLX-0.30` 全线守住基因边界**：全部 12 臂 420 代 `pop_pmax = 16.3–30.4`（零基因爆冲）；其中破局 4 臂（`#1–#4`）拓扑与分化微网高度收束（`B1_cell std = 0.43–0.52`、`B2_wire std = 0.36–0.80`），而未破局 7 臂全块 `std = 1.49–2.36` 仍在高维高原漫游。
2. **`#1 v2_bitanh_diff_mlp` 靠纯自由进化从零“重新发明”了三因子赫布 + Oja 稳态刹车，且 420 代远未封顶**：
   - 在原点处对 `#1` 演化出的三套无偏置 `4 -> 4 -> 1` 自由小网求局部雅可比 $\nabla_{\mathbf{x}} f_{\text{plast}}^{(p)}(\mathbf{0}) = [\,L e,\; e,\; |e| W,\; \bar{\rho}^2 W\,]$：
     - **`Inh`（在岗 `759/759`）**：**`[+9.22, -1.20, +2.05, -14.40]`**（强正向三因子奖惩赫布 `+9.22 L*e` + 强 Oja 活动率稳态负反馈刹车 `-14.40 rho^2*W` + 轻度无监督去直流 `-1.20 e`）；
     - **`Mot`（4 运动口）**：**`[+17.32, +0.10, -3.94, -4.40]`**（极强正向奖惩学习 `+17.32 L*e` + 双重稳态阻尼 `-3.94 |e|W - 4.40 rho^2*W`）；
     - **`Exc`（在岗 `0/759`）**：**`[-7.67, -12.85, -6.43, +3.03]`**（因随机初态抽到反赫布 `-7.67 L*e` 与正反馈 `+3.03 rho^2*W`，演化直接令 `Exc` 灭绝并留下 `B3_plE std = 2.16` 漂移，同时把活体 `B4_plI = 0.87 / B5_plM = 0.44` 锁紧！）。
   - 该臂在平坦荒漠里盲搜了 **`235+` 代**，直到 `gen ~240–270` 才撞上正向可塑性坡道，随后 `150` 代直线反超全场，末段 `g360 -> 420` 仍以 `+0.0365` 陡升；同时成体 7,200 拍权重极度健康（`|W_mid|max: 0.188 -> 0.178`, `|W_mot|max: 0.100 -> 0.061`, `|ΔW_600|: 0.0844 -> 0.0016 -> 0.0002`）。
3. **成体权重审计抓获 `#2 v2_bitanh_diff_hand` 隐藏的运动端 `argmax` 尺度漏洞**：尽管 `#2` 盲测高居 `0.3634` 且中层权重极干净（`|W_mid|max = 0.341`），其运动端却把学习率推至 `mot_eta_w = 486.1`、衰减压至 `mot_lam_w = 2.17e-5`，利用 `ro4_direct` 仅看 `argmax`（对正倍乘尺度不变）让 `|W_mot|` 一路滚雪球至中位数 `68.3`、峰值 `734.2`（末段 600 拍仍在以 `|ΔW_600| = 0.0264` 漂移）。相比之下 `#1 (mlp)` 与 `#3 (state_hand)` 的运动端权重均稳定收束在 `<= 0.061`。
4. **修复 `tanh(kappa*delta)` `-0.50` 偏置成功救治 `PosTanh` 权重塌缩**：V1 中 `PosTanh + state` 因 4 选 1 偏态负偏置存在严重权重塌缩，V2 回归无偏线性 RPE 后 `#5 v2_postanh_state_hand`（`0.3016`）成体中层与运动权重完全稳定有界（`4.16 / 0.026`），与 `#4 v2_postanh_diff_hand`（`0.3032`）基本打平。

---

### 6.5 Top-4 扩展加试（`mirror_a4` 零样本迁移、`mirror_b4` 13/16 噪海内部 SNR 与 `N ∈ {384, 768, 1152}` 跨脑缩放）

| 排名 | 实验臂 | **`mirror_a4`** (`no_plast / omit_s`) | `mirror_a4` `E0 / E1` | `mirror_b4` 精度 | **`mirror_b4` 内部 SNR** (`w_snr`) | **零样本扩脑 `N = 384 / 768 / 1152`** | `Δ384 / Δ1152` |
|---:|---|---:|---|---:|---:|---|---:|
| **1** | **`v2_bitanh_diff_mlp`** | **`0.4397`** (`0.2453 / 0.0000`) | `0.6003 / 0.5136` | `0.2510` | `1.52×` (`+1.82 dB`, `1.31×`) | `0.3589 / 0.3696 / 0.3550` | `-1.07 / -1.46 pp` |
| **2** | **`v2_bitanh_diff_hand`** | **`0.4536`** (`0.2497 / 0.0000`) | `0.6307 / 0.4506` | `0.2544` | `2.39×` (`+3.79 dB`, `2.09×`) | **`0.3686 / 0.3634 / 0.3611`** | `+0.53 / -0.22 pp` |
| **3** | **`v2_bitanh_state_hand`** | **`0.4524`** (`0.2509 / 0.0000`) | `0.6167 / 0.5200` | `0.2501` | `1.04×` (`+0.17 dB`, `0.97×`) | `0.3545 / 0.3569 / 0.3488` | `-0.24 / -0.81 pp` |
| 4 | `v2_postanh_diff_hand` | `0.3175` (`0.2495 / 0.0000`) | `0.4232 / 0.2767` | `0.2491` | **`4.96×` (`+6.95 dB`, `15.74×`)** | `0.2982 / 0.3032 / 0.2986` | `-0.50 / -0.45 pp` |

- **零样本 `mirror_a4` 刷新无流体最高**：`#2`（`0.4536`）、`#3`（`0.4524`）与 `#1`（`0.4397`）全面超越 V1 冠军 `v1_bitanh_ei`（`0.4129`），且全部 `no_plast ≈ 0.25 / omit_sens = 0.0000`；`#1` 与 `#3` 在 Era 1 切换后仍保持 `0.5136 / 0.5200` 高位。
- **跨体量零样本扩脑极其稳健**：零重训直接把发育基因组投射到 `0.5× (384)` 与 `1.5× (1152)` 中层规模时，Top-4 精度波动仅 **`-1.46 pp` 至 `+0.53 pp`**，`dead_motor_frac` 全为 `0.00`。
- **`mirror_b4` 高噪边界依然未破**：`#4 v2_postanh_diff_hand` 仍能靠单边零平台 + `diff` 迹把权重信噪比拉至 **`15.74×`**（内部激活 `SNR = 4.96× / +6.95 dB`），但全部 4 臂行为准确率仍停在 `0.2491–0.2544`。

---

## 7. 诚实科学诊断：两道结构性根因与下一代（V3）收口方向

V2 12 臂对照给出了迄今为止最干净、无混淆的物理答案：**全员统一纯减法（`156D`）本身直接把 `BiTanh` 推升 `+3.5 pp`，自由演化 `f_plast` 更在零手工公式下以 `0.3696` 与 `omit_ctx = -6.77 pp` 刷新全线新高；但同时精准暴露了必须正视的两道结构性死穴**：

1. **为什么 6 支 `PLAST_MLP` 臂里 5 支没破线，连最强的 `#1` 都空耗 240 代？——三套独立随机 `20D f_plast` 的 $\approx 1/512$ 冷启动彩票**：
   - `PLAST_HAND` 出生时天然自带正号三因子赫布 + 负号 Oja 衰减，所以 `#2 / #3` 第 **`5–10` 代**就立刻踏上梯度爬坡；
   - 而 V2 给 `Exc / Inhib / Motor` 分别配置了 3 套完全独立、在 `[-1.5, 1.5]` 均匀盲抽的 `20D` 无偏置小网。单套随机小网同时抽中“正向 $L e$ 学习 + 负向 $\bar{\rho}^2 W$ 稳态刹车 + 非破坏性无监督项”的概率约 $1/8$，3 套独立同时命中或撞出恰好匹配活跃细胞类型的概率跌至 **$\approx (1/8)^3 = 1/512$**——这也完美解释了为什么 `#1` 在 `gen 1..235` 寸步未进，且破冰时靠的只是恰好 `Inh` 与 `Mot` 两套抽对、同时把抽反的 `Exc` 直接灭绝！
   - **下一代治本思路（零先验且不放弃类型分化）**：改为 **“1 套共享基底 `f_plast_base (20D)` + 3 套零中心微幅类型残差 `Δf_plast_{exc,inhib,mot}`”**（或大幅压缩 `f_plast` 至 `2` 隐单元 / 一阶+二阶低维基），使全脑只要先撞对 1 套共通学习骨架即可瞬间启动学习，再由各类型残差按需分化，既保留纯自由发现能力又消除 $p^3$ 指数冷启动运气依赖。
2. **为什么修完 6 大 Bug、`gen = 0` 存活率拉到 51.6% 后，4 支 LIF 臂依然全部躺死在 `25%`？——裸单变量硬阶跃 LIF 在在线可塑性下的零宽临界刀刃**：
   - 对比 `BiTanh`（全区间平滑有梯度、无论权重大小都在线性-饱和过渡带稳定存活）与裸硬阶跃 LIF（$\mathbb{I}[u^{\text{pre}} > 1.0]$）：LIF 的活跃传播要求网络分支比 $\sigma \approx 1$，但**一旦开启在线权更新 $W(t)$，权重微幅下漂立刻引发全网链式熄火吃 `-1.00` 脑死重罚，而把权重推高让全网掉进 `always_1 = 56%–100%` 常亮癫痫却能稳稳保住 `-0.50` 不死**。于是 `4/4` LIF 臂全部被演化赶进癫痫掩体，脉冲时序编码彻底丧失，连 `lif_state_mlp / lif_state_hand` 都伴随权重爆涨至 `1,204–10,831`。
   - **下一代治本思路**：若继续推进硬脉冲 LIF，**必须为其自身动力学补上零目标发放率、纯物理局部的负反馈刹车**——例如短时突触囊泡耗竭（STD, $x_{\text{res}}^+ = x_{\text{res}} + \lambda_{\text{rec}}(1 - x_{\text{res}}) - u_{\text{rel}} x_{\text{res}} h$）或物理不应期自适应，把零宽的 $\sigma = 1$ 临界刀刃撑开成宽广的自组织临界带（SOC），彻底堵死 `always_1 = 100%` 癫痫掩体；在此之前，**`BiTanh + diff + 自由 f_plast` 是当前无流体稀疏图最扎实、潜力远未见顶的绝对主力线**（`#1` 在 `420` 代仍在陡升，且还未解决 `omit_cue1` 长延迟绑定与运动端稳态）。

---

## 8. 精确复现与 Colab `gpu-g4` 启动命令

```powershell
# 1. 运行本专题 V2 离线 CPU 回归单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v2.py

# 2. 本地 RTX 4060 Ti (sm_89) 执行 Stage 0 全核零溢出（hand + mlp）、CUDA 对齐、不变量与 gen=0 LIF 存活率预检
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v2

# 3. 打包 Colab gpu-g4 最小自包含代码包（零测试、零密钥，同时生成 AUTODL_4090_LAUNCH_COMMANDS.md 与 manifest.json）
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v2

# 4. 在 Colab gpu-g4 (sm_120) 上运行完整 12 臂 420 代队列 + Top-3 扩展加试（历史归档位于 data/celltype-graph/v2_g4_runs/）
python3 -uB -m experiments.evo run --preset v2 --runs-dir data/celltype-graph/v2_g4_runs

# 5. 双卡 G4 6+6 并行切分（G4 #1 跑 6 支 hand 臂，G4 #2 跑 6 支 mlp 臂）
# python3 -uB -m experiments.evo run --preset v2 --arms hand
# python3 -uB -m experiments.evo run --preset v2 --arms mlp

# 6. 从已有运行目录离线重算并打印 12 臂统一汇总榜单（celltype_v2_g4_summary.json，纯 CPU 可运行）
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v2 --runs-dir data/celltype-graph/v2_g4_runs
```
