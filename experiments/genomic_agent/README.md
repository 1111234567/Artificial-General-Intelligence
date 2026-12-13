# `experiments/genomic_agent`（`genomic-agent-v1` / `v2` / `v3`）

基因发育异构体实验包：验证压缩发育基因组长出异构神经细胞群后，在不断电、无阶段提示的连续因果世界中**关闭全部反向传播、靠局部自我改写适应新环境与保留旧能力**，并在 `v2` / `v3` 中对不同架构施行**严格整数同参数量对齐**与**统一 `6,332` 突触槽位**检验。

## 模块结构

- **`2026-12-13` 无流体多细胞类型稀疏有向图 V0 套件（`06-celltype-graph`，完整 12 臂公式与盲测见 [`celltype-graph-v0.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v0.md)）**：
  - `celltype_v0_model.py`：彻底去除 3D 流体，实现 `425D` 七块拼图基因组（`canonicalize_nuclei_by_x` + `g_cell` + `W_type/b_type` + 4 路并行 `f_wire`）、动态 $N_{\text{mid}}$ 接收端 `32 选 12` 稀疏图发育、5 类极简神经元（`Drive / Mul / Gate / Inhib / Mod`）纯 FP32 参考前向与可塑性、固定感官器官区（`typed` vs `full_perm`）、三套动作读出（`ro4_direct / ro2_sign / ro4_wta`）、12 项配对因果消融与 `meta4i_v3` 驱动。
  - `celltype_v0_kernel.py`：零外部依赖纯 FP32（`allow_tf32=False`, `--fmad=false`）NVRTC CUDA 内核后端，支持 `sm_89` / `sm_120` 与任意 $N_{\text{mid}} \in \{192, 384, 768, 1152\}$（18/18 核 `0 B` spill，43 案对齐 `max_hit_diff=0, max_diff=4.77e-7`）。
  - `celltype_v0_g4.py`：Stage 0 六大硬门禁预检、Colab `gpu-g4` 最小自包含打包器与 12 臂 360 代 + Top-3 扩展加试（`mirror_a4 / mirror_b4 SNR / N={384,768,1152}`）断点编排器（G4 全量实测 Top-5 达 `0.3033–0.3109`，完整归档于 `data/celltype-graph/v0_g4_runs/`）。
  - `tests/test_celltype_v0.py`（12 项）：覆盖 `425D` 维数/零退化/规范排序、5 类细胞机制、三读出暗室归零/`tax_neg005`/`dual_perm==0.0`、动态缩放、`meta4i_v3` 仿射不变性与配对消融回归的纯 CPU 离线单测。
- **`2026-12-06`–`09` 交错网格 Navier-Stokes 与闭环/封闭盒/虚空源汇/五核心/局部信用套件（`mac-ns-fluid-v1`，证据报告与统一 HTML 看板见 [mac-ns-fluid-v1](../../docs/evidence/mac-ns-fluid-v1/README.md)）**：
  - `mac_ns_interface.py`：面向 V2/V3/V4/V6/V7 的统一 8 变体注册表与版本无关执行接口（`MacNSVariantSpec` / `MacNSAdapter` / `assert_variant_dual_perm_equivariance`），统一封装 `8³` / `16³` 初始化、CUDA/Torch 自动滚动、检查点读取与细胞中心物理场快照提取（含按边界精准计算的散度/三维涡量/方向散度）。
  - `mac_ns_dashboard.py`：基于 `mac_ns_interface` 的通用 `8³`/`16³` 3D 轨迹提取与零硬编码交互 HTML 生成器，单次提取全 `23` 个 V7/V6/V4/V3/V2 个体生成统一看板 [flow_3d_unified.html](../../docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html)（支持多任务世界联动、阶段筛选、Top-K 有效长边突触连线、V6/V7 IO 源/汇光晕、边界物理分化粒子、实时 `|∇×v|` 涡量与双染色切换）。
  - `mac_ns_v2_abc.py`：`384` 线程/块、`2 blocks/SM`、`0B spill` 融合 NVRTC 内核（RTX 4060 Ti 实测 `8.29 M ticks/s`），实现开环三臂受控对照 `Arm A`（23D 绝对感官压 `c_in * P2G(|obs|)`）、`Arm B`（24D 带符号 `c_sgn * P2G(obs)`）与 `Arm C`（36D 输运扩散双极被动染料 `C+ / C-`），含 Speciated SHADE 与 `frozen_fluid / zero_dye` 消融套件。
  - `mac_ns_v3_neuforce.py`：在 Arm A 上彻底移除感官壁压力源（`S_p=0`、删除 `c_in`），恢复激活 $h^+$ 与抑制 $h^-$ 神经元通过 `P2G` 注入流体三维体力（`c_f_pos, c_f_neg, j_sat` 共 25D），首次证实真双向流体因果耦合（冻结流场/撤力后三种子齐垮塌）。
  - `mac_ns_v4_box.py`：在 V3 基础上对 `[0, 1]^3` 六壁边界实施纯净单因子替换（三轴混杂 `DST-I / DCT-II` 频谱投影强制六面法向零速、清零 `(0,0,0)` 常风模态与欧氏有界 `K_SYN=32`），根除 `y/z` 周期均匀直流风（RTX 4060 Ti 全 `5` 核 `0B spill`, `4.276 M ticks/s`），并已完成 3 种子完整盲测与策略分裂诊断。
  - `mac_ns_v5_box768.py`：将闭盒体积密度扩展至 `N_mid=768, K_SYN=8`（探索高分辨率封闭盒，3 种子冷启动停在 `val≈-0.49`）。
  - `mac_ns_v6_ioflow.py` / `mac_ns_v6_grid16.py`：在保留刚壁封闭盒与中层体力的前提下，于 `S(x=0)/M(x=1)` 端加入 4 个无界连续性体积源/汇基因（29D），覆盖 `8³ (192/K=32, 768/K=8)` 与 `16×16×16` 动态 SMEM（`512` 线程/块、`0B spill`）NVRTC 核；现已扩展 `--world mirror_a / mirror_a4`、`--input-mode {clamped,pulse}` 单拍脉冲模式、`omit_cue1 / frozen_fluid` 因果消融，以及 `mac_ns_v6_grid16.py` 中向量化 GPU `scatter_add_` P2G CSR / bitcast G2P 建表与 `box768_k8_local_g16` 纯局部 8-NN 64 次断链重抽。
  - `mac_ns_v7_pure.py`：剔除 11 类稳态与尺度补丁的纯净五核心 16³ MAC NS（`768/K=8/16³` Chorin 投影、`max(0, tanh)`、半波 `max(0, v·u)`、1 阶局部可塑性与唯一正值胜出读出），集成平衡 4 动作 `BalancedTemporalJoint4World`（`mirror_a4`）与 `--input-mode {clamped,pulse}`；同步实现 `V7-Leaky`（15D，纯泄漏膜电位 + 实时解耦资格迹 $\lambda_e = \lambda_{e,\text{tick}} / D$）与 `V7-Leaky-MultiNuclei`（51D，`6×6×6=216` 固定间距立方背景点阵 + `G=3` 封闭盒高斯核团 + 7 项逐神经元特性原空间 RBF 平滑凸插值）。
  - `mac_ns_v7_kernel_sm89.py` / `mac_ns_v7_kernel_sm120.py`：硬件架构分卡纯 FP32 优化 NVRTC 后端（精确 2-切片 `(ix=0,15)` `q_io` 投影、无 bank 冲突 `PAD_X=272 / PAD_FIELD=4356`、片上平流、`PER_NEURON_PARAMS` L1 `__ldg` 打包、`0B spill`；`sm89` 针对 RTX 4060 Ti WDDM TDR 分块调优，`sm120` 针对 188-SM RTX PRO 6000 全周期 `chunk_trials=3600` + 3 种子并行波次调度）。
- **`2026-12-10`–`12` V10-A 416D 串-并浅层拼图发育与 V9 51D 出端演化 + `ep3_a4` + 零退火零先验四岛 GA (`meta4i_v3`) 套件（文档见 [`mac-ns-v10a-puzzle-dev.md`](../../docs/experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) · [`mac-ns-v9-outgoing.md`](../../docs/experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md)）**：
  - `mac_ns_v10a_puzzle.py` / `mac_ns_v10a_g4.py`：在 100% 沿用 V9 物理热循环与 `0 B` spill NVRTC 内核（逐个体 `geom_id_b` 索引，微步 0% 额外开销）的基础上，实现 `416D` 七块拼图发育基因组（4 个按 `x` 排序高斯核团 + `6→6→3` 细胞分化微网 $g_{\text{cell}}$ + 4 条并行 `10→5→2` 接线小网 $f_{\text{wire}}^{(0..3)}$）、全图 `24 选 8` 拓扑发育、强制块级拼图杂交 + `mixability` 监控、跨 4 世界尺度自适应闭式岭热启 + 15 步近端 L2 瓶颈回写与 8 臂因果+发育消融（Colab `gpu-g4` 两轮 360 代实测：`v10a_ga = 0.3017 (v2) / 0.2986 (v3)`, `euclid_topo -5.38% / -4.61% (p<=1.3e-5)`；`v10a_wb = 0.2921 (v2) / 0.2917 (v3)`, `minEp=0.1660 / 0.1772`, `euclid_topo -3.84% / -4.32% (p<=6e-6)`）。
  - `mac_ns_v9_outgoing.py` / `mac_ns_v9_ga.py` / `mac_ns_v9_kernel.py` / `mac_ns_v9_kernel_g4.py` / `mac_ns_v9_g4.py`：零护栏、无 `D <= 64` 截断与无 Softmax/Oja/RMS 包装的 V7 51D 多核团纯 FP32 基底；边权改挂发送者出端 $W_{i \to k_r}$，`x=1` 两对称口直读双符号象限动作并设 `Arm A (act)` vs `Arm B (rpe)` 对照；内置 **`ep3_a4`** 3 情节入口脉冲世界、纯 5 步教科书 GA（`run_textbook_ga`）与零退火零分数先验四岛 **`meta4i_v3`**（前 `12.5%` 验证精英 + `8.3%` 中位数准入新人 + 锦标赛 + `12.5%` 上半区最远点多样性 + `ga_de_step_v3` 整块 MLP 保护）及 `gpu-g4` (`sm_120`, `REG_MID_OUT`, `0B spill`) 专核（两轮 360 代双臂盲测 `v2: 0.2415 / 0.2586`、`v3: 0.2526 / 0.2576`）。
  - `mac_ns_v8_credit.py` / `mac_ns_v8_kernel.py` / `mac_ns_v8_kernel_4060ti.py` / `mac_ns_v8_kernel_l4.py` / `mac_ns_v8_kernel_g4.py` / `mac_ns_v8_4060ti.py` / `mac_ns_v8_l4.py` / `mac_ns_v8_g4.py`：基于 51D 多核团基底的局部信用分配三臂对照（**Arm A `54D`** / **Arm B `56D` 奖励回波** / **Arm C `56D` EqProp 双相微推**，支持 RTX 4060 Ti、Colab L4 与 Colab `gpu-g4` `sm_120` 独立入口，全变体 `0B spill`、`(S+M)` 双置换 `0.00e+00`；已完成原 `mirror_a4` 15 种子与新版 `ep3_a4` 双轮 360 代全三臂盲测：`v2` `0.3113 / 0.3488 / 0.3521`、`v3` `0.3226 / 0.3218 / 0.3375`）。
  - `tests/test_mac_ns_v10a_puzzle.py`（7 项）与 `tests/test_mac_ns_fluid.py`（16 项）：共 23 项纯 CPU 离线回归单测，覆盖 V10-A 416D 发育/零退化/重排/拼图杂交/瓶颈回写、V2–V9 证据与源码不变量以及 `meta4i_v3` 仿射不变性。
- **`2026-12-05` 极简非对称 3D 层流矢量场与 18D Speciated SHADE 前序套件（`laminar-fluid-18d-v1`，证据报告见 [laminar-fluid-18d-v1](../../docs/evidence/laminar-fluid-18d-v1/README.md)）**：
  - `laminar_fluid_kernel.py`：彻底砍除标量密度 `rho`、质量守恒平流、压力梯度 `c_p`、对称流体图 `fl_nb` 与 `0.05` 截断，重构 `TPN=4` sub-warp 寄存器常驻 NVRTC 内核（`3D_Laminar_{Pl,NP}_{Fast,Diag}` 在 `sm_89` 与 `sm_120` 均达 `regs=72, 0B spill`, `dual_perm_max_diff=0.0`, `s_to_m_shortcuts=0`），实现有向层流黏性混合、无界带符号正/抑双驱动与流速门控可塑性。
  - `highres_fluid_genetics.py`：18D 3 物理连锁块正交参数化、Speciated SHADE（`n_pop=48`, `evo_gens=80`, `era_len=2400`）、动态重抽 `dev` + 静态 `VAL_DEV_SEEDS` 选冠、双轨盲测（`3×2400` 与 `3×1200`）与 `scripts.scheduler` 双卡 LPT 动态工作窃取。
- **`2026-12-05` 无界演化高分辨率 3D 稀疏空间流场前序对照套件（`highres-fluid-v1`，证据报告见 [highres-fluid-v1](../../docs/evidence/highres-fluid-v1/README.md)）**：
  - `highres_fluid_kernel.py`：纯 FP32（`allow_tf32=False`、`dual_perm_max_diff = 0.0`）高分辨率组织（`N_mid=192, K_SYN=32, K_FL<=32, s_to_m_shortcuts=0`）、全自然数学域无上下界参数与每体自适应微步深 `d_ticks >= 1`、8 个零溢出（`0B spill`）高速 v2 NVRTC 内核（严格守恒 `sum rho_i == N_tis`）。
  - `highres_fluid_probe.py`：`mirror_s_long` 与 `mirror_b4` 双世界 `5` 臂对照（`3D_Fluid_Matched` vs `2D_Fluid_HighRes / 2D_NoFluid_HighRes / 2D_Fluid_MultiNuclei / 2D_Fluid_EvolvedNoise`），支持 `--worlds` 分卡并行、预检、因果控制与端口置换验证。
  - `kernel_fluid_kernel.py` / `kernel_fluid_probe.py`：Stage-1 固定浅深 `D=8, N_mid=64` 流形原型（提供无坐标边界周期几何原语给 `highres_fluid_kernel.py` 复用；`7` 臂断点留存于 `data/kernel-fluid-probe/`，详情见 `highres-fluid-v1` 附录）。
- **`2026-12-04` 零补丁三方程流场证伪玩具与真步进稠密有向图基线（[minimal-flow-toy-v1](../../docs/evidence/minimal-flow-toy-v1/README.md) / [true-step-act-wb-v1](../../docs/evidence/true-step-act-wb-v1/README.md)）**：
  - `minimal_flow_toy.py`：单文件自包含三方程守恒流场 + `DelayedVetoRevisitWorld`（`D_TRIAL=6, 2700` 拍，奇偶置换隔离）9 臂对比（5 支纯零反传 + 4 支 `BPTTBoot` 初权预热）。
  - `unified_tissue_kernel.py` / `unified_tissue_probe.py`：稠密全连无自环 `act(W h + b)` + 全局 Rademacher 节点微扰真步进（$D \in \{1, 4, 8\}$、`RewTick / AllTick`、`PosTanh / BiTanh`）`6/6` 零溢出核与双世界 6 臂及 `freeze_middle` 因果定位基准。
- **`2026-12-03` 无读出统一空间组织与空间高斯蓝图前沿套件（`spatial-readout-free-v1`，证据全表见 [spatial-readout-free-v1 证据报告](../../docs/evidence/spatial-readout-free-v1/README.md)，理论公式见 [设计主文档](../../docs/design.md)，全量符号定义见 [参数与符号总定义表](../../docs/graph-parameter-terms.md)）**：
  - `readout_free_kernel.py`：纯 FP32（`allow_tf32=False`、`dual_perm_max_diff = 0.0`）统一阵列 `N_tot = N_int + A` 全融合 NVRTC 步核与 L2 滚动核（`readout_free_rollout_fused_kernel`，彻底废除 `W_MI` 与 `Q-head`、实装正半波稀疏侧抑制 `u_rms_pos`、`k_inner=2` 微步竞赛、内星归一化 `keep_inst`、逐边 `Edge-RMS` 及 `NP` / 纯局域 `Hebb` 双机制）。
  - `readout_free_probe.py`：包含严密 4 动作均衡 `3 信号 + 13 噪` 重试金石 `RotatingSubspace4ClassWorld`（`mirror_b4`），统筹 `mirror_s`、`mirror_s_long` 与 `mirror_b4` 六臂全自动 Oracle 门禁、预检、演化、因果控制、缩放及跨世界迁移评测。
  - `spatial_local_kernel.py`：Route-B 2D 圆柱坐标 $(z_i, c_i) \in [0, 1] \times S^1$、$G=4$ 有序高斯蓝图 / $G=6$ 随机斑块发育、32 位边位图与 L2 常驻全融合核（`spatial_local_rollout_fused_kernel`，提速 ~`6.4×`）。
  - `spatial_local_probe.py`：包含 4 动作平衡 `StructuredRevisitWorld`（`mirror_s`），用于 Route-B 空间局域探针六臂对比（实证揭穿特权 `W_MI` 读出拐杖与旧 `mirror_a/b` 盲猜漏洞）。
- **`2026-12-03` 照妖镜世界 A/B 与 1 跳对称 `Q-TD` 参考底盘套件（`minimal-graph-v2`，证据全表见 [minimal-graph-v2 证据报告](../../docs/evidence/minimal-graph-v2/README.md)）**：
  - `litmus_worlds.py`：实现时序分心异或 `TemporalXORDistractorWorld`（`mirror_a`）与高维噪海子空间漂移 `SubspaceDriftWorld`（`mirror_b`）及全自动化 Oracle 天花板标定脚本。
  - `minimal_v2_kernel.py`：纯 FP32 5 步严格因果步核（纯线性泄漏 `W + b + tanh` + `tanh(prev_delta)` 反馈 + 零偏置 `Q-TD` + 1 跳对称信用 `m_i` + 0 新增参解析迹 `e_ij` + 逐边一二阶矩元可塑性）。
  - `minimal_v2_benchmark.py`：`V2_Full_18` 等 5 支微调消融臂与 `ReadoutOnly_12 / NoRec_8_diag` 在 `mirror_a` 与 `mirror_b` 的完整对照评测与 `N=32..128` 零样本扩容驱动。
- **`2026-12-03` 去生物化极简图减法与底牌实证套件（`minimal-graph-v1`，证据全表见 [minimal-graph-v1 证据报告](../../docs/evidence/minimal-graph-v1/README.md)）**：
  - `minimal_cuda_kernel.py`：纯 FP32（`allow_tf32=False`）单遍因果 NVRTC 融合步核（`minimal_step_fused_kernel` + `mixed_revisit_world_step_kernel`，无多余生物模拟、全 `(P+N+A)` 有向图 `W_eff = W_init + W_d`、感官幅度门控 `|s_sum_i|`、去直流 `h_ema`、零参纯突触自价值 `V_t + v_0`、`sorted_sum` 双端精确置换等变）。
  - `minimal_ablation_study.py`：Study 1 — 10 臂逐项减法消融（`Full_21` vs `Sub_no_gate19 / Sub_no_elig20 / Sub_no_ema20 / Sub_no_temp20 / Sub_v0_only21 / Sub_single_W21 / Sub_homo21 / Bare_16 / Ctrl_random`），确定 `5` 根承重墙并证实资格迹 `E` 与 `1D z_i` 可删。
  - `minimal_compact_study.py`：Study 2 — 6 臂 × 5 种子压缩与水库对照（`Combo_homo_noE_20 -> Compact_16 -> Compact_15_fixT -> Compact_14_noDec -> ReadoutOnly_12 -> Ultra_9_shared`），含完整 9 项活体控制组，发现 `ReadoutOnly_12` 与 `Compact_15_fixT` 打平及 `rho_0` 长程防饱和价值。
  - `minimal_floor_study.py`：Study 3 — 8 参严格无循环基线 `NoRec_8_diag`（`valid[I<-I]=valid[I<-M]=0`、`W_init[M<-I]=0`、`lr[I<-*]=0`）头对头对比 Study 2 `ReadoutOnly_12` 与 `Compact_15_fixT`，含 Exp 1 盲测、9 项因果控制、零样本 Exp 2、4× 长寿命饱和分析与 `N=32..128` 扩容曲线。
  - `tests/test_minimal_graph.py`：5 项极简图核心不变式与 NVRTC 等价离线/GPU 单测。
- **`genomic-agent-v3`（`2026-12-02` 四方程生物 RC 重建，待接替；阶段 1.5 历史报告已标作废）**：
  - `v3_genome.py` / `v3_organism.py` / `v3_cuda_kernel.py` / `v3_run_experiments.py`：保留 `280p` 无坐标 `L=12` GRN、单胞体 `K=12` Dale 分流 ODE、`H_e=6` 边 MLP 与 NVRTC 融合核（对应阶段 1.5 历史快照见 [genomic-agent-v3 历史归档](../../docs/evidence/genomic-agent-v3/README.md)）。
- **`genomic-agent-v2`（严格同参数量版本与完整消融缩放套件；全员成年脑均为 `64` 节点稀疏循环神经图 + `6,332` 单迹突触，非前馈 MLP）**：
  - `iso_genome.py`：`MorphogenHeteroGenome`（仅出生时算一次连续 4D 空间坐标解码器，成年完全不用）、`DiscreteLowRankHeteroGenome`（`K=6` 离散低秩原型）、`CollapsedMorphogenHomoGenome`（同结构仅强行把隐向量取全脑均值、直接检验“分化”本身净贡献）、`IsoParamHomoRichRuleGenome`（`homo_rich_rule`，全脑同质循环图、把多余基因参数全花在非线性局部突触改写与调质公式上）。四者在 `"base"` 档均严格等于 **`280` 基因参数**，`Morphogen` / `Collapsed` / `HomoRichRule` 在 `"small" / "base" / "large"` 均精确对齐 **`140 / 280 / 560`**，开发时均按 `birth_seed` 从零重抽 **`6,332`** 突触槽。
  - `v2_organism.py`：单迹局部突触 `W_rec_delta / W_act_delta`（移除 `v1` 隐藏快慢双迹）、精度归一化端口等变惊奇标量、`detach_pred_from_h` 预测头梯度隔离选项、`zero_h_on_delay` 与细胞敲除 `lesion_mask` 因果钩子。
  - `multi_scale_world.py`：共享 `_BaseMultiEraCausalWorld` 基座与 `MultiScaleCausalWorld`（5 时代 `840` 拍，带随机 `(1, 2, 4)` 拍黑窗工作记忆检验）及 `ContinualRevisit6EraWorld`（`555` 拍 6 时代无重置反复回访流 `r0 -> r1 -> r0 -> r2 -> r1 -> r0`）。
  - `v2_evolve.py` / `v2_evaluate.py` / `v2_ablate_and_scale.py`：零深拷贝张量复用胚胎期混合训练（`DEV_WORLD_SEEDS = 5101..5105`）、`EVAL_WORLD_SEEDS = 5201..5220` 全盲 `n=20` 评测、`exp2a~exp3b` 一键复现驱动，正式汇总见 [genomic-agent-v2 证据报告](../../docs/evidence/genomic-agent-v2/README.md)。
  - [单元测试说明](tests/README.md)（[test_celltype_v0.py](tests/test_celltype_v0.py) + [test_mac_ns_v10a_puzzle.py](tests/test_mac_ns_v10a_puzzle.py) + [test_mac_ns_fluid.py](tests/test_mac_ns_fluid.py) + [test_highres_fluid_genetics.py](tests/test_highres_fluid_genetics.py) + [test_fluid_and_tissue_probes.py](tests/test_fluid_and_tissue_probes.py) + [test_minimal_graph.py](tests/test_minimal_graph.py) + [test_genomic_agent_v3.py](tests/test_genomic_agent_v3.py) + [test_genomic_agent_v2.py](tests/test_genomic_agent_v2.py) + 只读 [test_genomic_agent.py](tests/test_genomic_agent.py)）。
- **`genomic-agent-v1`（已冻结首轮原型基线，保持只读不改动）**：
  - `world.py` / `genome.py` / `organism.py` / `evolve.py` / `evaluate.py` / `tests/test_genomic_agent.py`：首轮 `674` vs `69` 参数原型，正式结果见 [genomic-agent-v1 证据报告](../../docs/evidence/genomic-agent-v1/README.md)。

## 常用运行命令

```powershell
# 运行 genomic_agent 全套离线单测（9 套共 75 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent

# 运行 2026-12-13 新专题 06-celltype-graph V0 预检与打包（CUDA）
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.celltype_v0_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.genomic_agent.celltype_v0_g4 --mode pack

# 用统一接口生成 23 模型统一 3D 交互看板
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_dashboard --preset all --out docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html

# 运行 2026-12-06–11 MAC Navier-Stokes V2–V10-A 分卡预检、训练与评测（CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v10a_puzzle --mode preflight --arm wb --world ep3_a4 --gpu-profile sm89
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v10a_g4 --mode pack
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v9_outgoing --mode preflight --arm a --world ep3_a4 --gpu-profile sm89 --no-bench
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v9_outgoing --mode train --arm a --world ep3_a4 --optimizer ga --gpu-profile sm89
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v9_g4 --mode pack
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v8_g4 --mode pack
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v8_4060ti --mode preflight --arms a,b,c
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v8_l4 --mode pack --arms a,b,c --seeds 0,1,2
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v7_pure --mode preflight --world mirror_a4
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v7_pure --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode uniform --gpu-profile sm89 --no-bench
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v7_pure --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --gpu-profile sm89
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_ioflow --mode preflight --topo box192_k32
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode preflight --topo box768_k8_local_g16 --world mirror_a --no-bench
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode train --topo box768_k8_local_g16 --world mirror_a --train-seed 0 --chunk-trials 10
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode eval --topo box768_k8_local_g16 --world mirror_a --eval-seeds 0 --chunk-trials 10
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v5_box768 --mode preflight
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode preflight
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode train --train-seed 0
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode preflight
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --preflight-only

# 运行 2026-12-05 18D 极简非对称 3D 层流预检与双卡 LPT 演化（laminar-fluid-18d-v1）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers local --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume

# 运行 2026-12-05 无界高分辨率 3D 稀疏空间流场预检与双世界运行（highres-fluid-v1）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --no-resume
# （前导 Stage-1 原型内核等价与探针）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_kernel --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_probe --preflight --run --device cuda

# 运行 2026-12-04 零补丁三方程玩具流场与真步进稠密图基线
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --run --device cuda --out data/minimal-flow-toy/minimal_flow_toy_results.json
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_kernel --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --run --device cuda --no-resume

# 运行 2026-12-03 无读出统一空间组织（mirror_s / mirror_s_long / mirror_b4；--preflight 仅预检，完整运行勿加 --preflight）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_kernel --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --device cuda --no-resume

# 运行 Route-B 空间高斯蓝图探针与 minimal-graph-v2 照妖镜基准（--preflight / --verify 仅预检，full run 默认走 CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_kernel --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.spatial_local_probe --device cuda --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --verify
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_v2_benchmark --world both --seeds 0,1,2 --no-resume

# 运行 2026-12-03 三轮去生物化极简减法与底牌受控研究（CUDA，纯 FP32）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda

# 运行 v2 基础主线评测（Compositional 或 MultiScale）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind v1_compositional --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_evaluate --world-kind multiscale --device cuda

# 运行 v2 Stage 2+3 全套消融、亚群敲除、6 时代回访与跨体量缩放（exp2a~exp3b）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda
```
