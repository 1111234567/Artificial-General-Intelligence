# 8×8×8 交错网格 Navier-Stokes 与闭环/封闭盒子流体神经网络演化证据（`mac-ns-fluid-v1`）

> **正式实验公式与源码文档**：本目录仅归档冻结 JSON 与交互式 HTML 可视化面板（受 `.gitattributes` 字节保护）。本系列各代完整独立实验文档见：
> [V0–V1 基线](../../experiments/05-mac-navier-stokes/mac-ns-v0-v1-baseline.md) · [V2 开环对照](../../experiments/05-mac-navier-stokes/mac-ns-v2-open-loop.md) · [V3 闭环体力](../../experiments/05-mac-navier-stokes/mac-ns-v3-neuforce.md) · [V4 封闭盒](../../experiments/05-mac-navier-stokes/mac-ns-v4-closed-box.md) · [V5 768/K=8](../../experiments/05-mac-navier-stokes/mac-ns-v5-box768.md) · [V6 虚空源汇 192](../../experiments/05-mac-navier-stokes/mac-ns-v6-ioflow-192.md) · [V6 16³ 与 Mirror A 审计](../../experiments/05-mac-navier-stokes/mac-ns-v6-grid16-mirror-a-audit.md) · [V7 Pure-NS 纯公式重跑](../../experiments/05-mac-navier-stokes/mac-ns-v7-pure-ns.md) · [V7-Leaky 膜记忆与 51D 多核团扩展](../../experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md)。

> 本证据包归档 `2026-12-06`–`2026-12-07` 在 `mirror_s_long` 基准上沿 **V0（`h_bar` 中心化）→ V1（图 FVM / MAC NS）→ V2（开环 `A/B/C`）→ V3（闭环神经元体力）→ V4（六壁刚性封闭盒 `[0, 1]^3`）→ V5（`768/K=8` 高密度封闭盒探索）→ V6（29D S/M 虚空源汇封闭盒与收敛深度诊断）** 的完整实证结果与统一交互式可视化面板。
>
> - **源码模块**：[mac_ns_interface.py](../../../experiments/genomic_agent/mac_ns_interface.py)（统一 8 变体接口/注册表）、[mac_ns_dashboard.py](../../../experiments/genomic_agent/mac_ns_dashboard.py)（统一 23 模型 3D 看板生成器）、[mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py)、[mac_ns_v3_neuforce.py](../../../experiments/genomic_agent/mac_ns_v3_neuforce.py)、[mac_ns_v4_box.py](../../../experiments/genomic_agent/mac_ns_v4_box.py)、[mac_ns_v5_box768.py](../../../experiments/genomic_agent/mac_ns_v5_box768.py)、[mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)、[mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)、[mac_ns_v7_pure.py](../../../experiments/genomic_agent/mac_ns_v7_pure.py)、[mac_ns_v7_kernel_sm89.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm89.py)、[mac_ns_v7_kernel_sm120.py](../../../experiments/genomic_agent/mac_ns_v7_kernel_sm120.py)、[test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)；
> - **前序对比**：减法 18D 层流基准 [laminar-fluid-18d-v1](../laminar-fluid-18d-v1/README.md)、对称密度流场 [highres-fluid-v1](../highres-fluid-v1/README.md)、稠密直连基线 [true-step-act-wb-v1](../true-step-act-wb-v1/README.md)；
> - **交互式可视化面板**：[收敛曲线看板 `convergence_curves.html`](convergence_curves.html)、[统一 23 模型 3D 流场对比浏览器 `flow_3d_unified.html`](flow_3d_unified.html)（合并覆盖 V7 `16³` Pure-NS + V6 `16³` / Mirror A / Mirror S + V4 + V3 + V2 A/B/C）、[V6 收敛与空间/时间深度诊断看板 `v6_convergence_depth.html`](v6_convergence_depth.html)。

---

## 一、五阶段受控演化主线与核心实证结论

> 实验统一测试世界为 `mirror_s_long`（`P=16, A=4, N_mid=192, K_SYN=32`，严格禁止 `S -> M` 直连捷径，`EVAL=5201..5220, n=20, eval_reps=4`）；前导 V0/V1 单组使用 `evo_gens=60, n_pop=48, train_seed=0`，V2/V3 主受控实验使用 `evo_gens=80, n_pop=96, 3 seeds (0/1/2)` 并以每时代末 `25%` 外部只读 `score_mask`（`per_era_late_25pct`，绝不向智能体或流体泄露 `era_id`）作为单适应度目标。

### 1.1 前导消融（V0：慢均值 `h_bar` 中心化与双极激活对照）

为定位层流基线后半区断流与负抑制通道丢失问题，先开展两组 SHADE 前导消融（`train_seed=0, evo_gens=60, n_pop=48`）：

| 阶段 / 实验臂 | 解码微步 `D` | `Eval 1200` `ret` `[95% Boot CI]` | `Eval 1200` `acc` `[CI]` (`e0 / e1 / e2`, `rev4`) | `Eval 2400` `ret` `[CI]` | `Eval 2400` `acc` `[CI]` (`e0 / e1 / e2`, `rev4`) | 因果控制 (`no_plast / shuf_rew`) |
|---|---|---|---|---|---|---|
| `control_bneg` | `39` | `-0.29000` `[-0.30198, -0.27806]` | `0.35500` `[0.34901, 0.36097]` (`0.36625/0.37213/0.39550`, `0.17188`) | `-0.22775` `[-0.24298, -0.21317]` | `0.38613` `[0.37851, 0.39341]` (`0.38037/0.42275/0.41538`, `0.16250`) | `0.24344 / 0.24731` |
| **`hbar_only`** | `87` | **`-0.13891`** `[-0.14785, -0.12915]` | **`0.43055`** `[0.42608, 0.43542]` (`0.46625/0.45975/0.47538`, `0.14688`) | **`-0.08938`** `[-0.10009, -0.07848]` | **`0.45531`** `[0.44995, 0.46076]` (`0.47775/0.47425/0.49488`, `0.16250`) | `0.24696 / 0.25007` |
| `hbar_qctr` | `52` | `-0.23340` `[-0.25445, -0.21303]` | `0.38330` `[0.37277, 0.39349]` (`0.39337/0.41825/0.41675`, `0.15000`) | `-0.21090` `[-0.22834, -0.19339]` | `0.39455` `[0.38583, 0.40331]` (`0.41538/0.40625/0.38363`, `0.21563`) | `0.24291 / 0.24735` |
| `bipolar_raw` | `34` | `-0.36799` `[-0.38307, -0.35257]` | `0.31600` `[0.30847, 0.32372]` (`0.33850/0.32938/0.34263`, `0.23125`) | `-0.35212` `[-0.36244, -0.34177]` | `0.32394` `[0.31878, 0.32912]` (`0.34700/0.32963/0.32138`, `0.19687`) | `0.24912 / 0.25433` |
| `bipolar_sym_th` | `72` | `-0.42718` `[-0.43682, -0.41800]` | `0.28641` `[0.28159, 0.29100]` (`0.28850/0.29913/0.30475`, `0.25000`) | `-0.42129` `[-0.42926, -0.41423]` | `0.28936` `[0.28537, 0.29289]` (`0.31100/0.27563/0.31088`, `0.27187`) | `0.24810 / 0.25338` |

- **结论**：引入单节点慢滑均值 `h_bar` 去中心化（`hbar_only`）直接带来大幅提升（`Eval 1200` `0.35500 -> 0.43055`、`Eval 2400` `0.38613 -> 0.45531`），显著优于 `hbar_qctr` 与直接放开双极突触传输的 `bipolar_raw` / `bipolar_sym_th`。

---

### 1.2 第一代 Navier-Stokes 流体对照（V1：图 FVM NS vs 8×8×8 交错网格 MAC NS）

在 `hbar_only` 基础上分别接入图有限体积压强-速度耦合流体（`19D`，[ns_bleed_hbar_results.json](ns_bleed_hbar_results.json)）与 `[0, 1]_x × T^2` 上的 8×8×8 交错网格 MAC Navier-Stokes 频谱投影求解器（`20D`，[ns_mac_hbar_results.json](ns_mac_hbar_results.json)）：

- **数学预检全过**：
  - 图 FVM 校验：`skew_err = 1.192e-07`, `mass_err = 3.576e-07`, `max_row_sum = 1.00000012`，双端 `(S+M)` 联合置换 `dual_perm = 0.0`；
  - 8×8×8 MAC 频谱校验：`ortho_err = 5.960e-08`, `skew_err = 3.436e-09`, `mass_err = 6.852e-09`, `div_uniform_int = 0.0`, `lin_grad_err = 0.0`, `visc_res_max = 9.537e-07`, `max_energy_ratio = 0.98251`, `stress_div_cs1e6 = 9.688e-05`, 双端 `(S+M)` 联合置换 `dual_perm = 0.0`。

| 实验臂 (`D`) | `Eval 1200` `ret` `[CI]` | `Eval 1200` `acc` `[CI]` (`e0 / e1 / e2`, `rev4`) | `Eval 2400` `ret` `[CI]` | `Eval 2400` `acc` `[CI]` (`e0 / e1 / e2`, `rev4`) | `no_plast / shuf_rew` & `tax_-0.05` (`acc`) |
|---|---|---|---|---|---|
| `ns_hbar_vhat` (`26`) | `-0.03420` `[-0.04712, -0.02191]` | `0.48290` `[0.47644, 0.48905]` (`0.55337/0.56400/0.59000`, `0.17500`) | **`+0.06208`** `[0.04987, 0.07482]` | **`0.53104`** `[0.52493, 0.53741]` (`0.56662/0.58075/0.60350`, `0.15937`) | `0.24812 / 0.25252` · `0.48215 -> 0.48426` |
| `ns_hbar_decoupled` (`89`) | `-0.04835` `[-0.06557, -0.03192]` | `0.47582` `[0.46721, 0.48404]` (`0.51062/0.51863/0.55500`, `0.12812`) | `+0.03991` `[0.02976, 0.04976]` | `0.51995` `[0.51488, 0.52488]` (`0.54113/0.57562/0.57525`, `0.14688`) | `0.24857 / 0.24799` · `0.47915 -> 0.47572` |
| **`mac_ns_hbar_vhat` (`72`)** | **`-0.01924`** `[-0.03527, -0.00272]` | **`0.49038`** `[0.48236, 0.49864]` (`0.53550/0.55525/0.57200`, `0.10938`) | `+0.05756` `[0.04351, 0.07153]` | `0.52878` `[0.52176, 0.53576]` (`0.57900/0.56512/0.58338`, `0.15000`) | `0.24661 / 0.25024` · `0.49151 -> 0.49944` |
| `mac_ns_hbar_decoupled` (`65`) | `-0.04656` `[-0.06287, -0.02994]` | `0.47672` `[0.46857, 0.48503]` (`0.51950/0.55712/0.54813`, `0.14688`) | `+0.03264` `[0.01870, 0.04621]` | `0.51632` `[0.50935, 0.52311]` (`0.55112/0.55087/0.57000`, `0.19687`) | `0.24637 / 0.25157` · `0.47478 -> 0.48067` |

- **里程碑**：首次将 `mirror_s_long` 跨全部盲测世界 `Eval 2400` 的平均 `commit_acc` 推过 `0.53`、净平均回报 `overall_return` 转正（`+0.06208 / +0.05756`），同时严格通过去可塑性、奖赏置乱与 `-0.05` 代谢税平移不变性检验。

---

### 1.3 V2 三臂受控研究（`mac_ns_v2_abc.py`, `Arm A / B / C`, 3 种子 × 80 代）与开环退化诊断

基于高吞吐重构内核（`384` 线程/块、`2 blocks/SM`、`0B spill`，RTX 4060 Ti 实测 **`8.28 / 8.29 / 6.475 M ticks/s`**，相对 V1 提速 `3.44× / 3.45× / 2.69×`），对比三种感官驱动流体构型（`n_pop=96, evo_gens=80, seeds=[0,1,2]`，见 [ns_mac_v2_abc_results.json](ns_mac_v2_abc_results.json)）：

- **Arm A (`mac_v2_abs`, 23D)**：纯感官壁正压强泵 `c_in * P2G(|obs|)`（无染料、无神经元体力）。
- **Arm B (`mac_v2_signed`, 24D)**：新增无界带符号源/汇 `c_sgn * P2G(obs)`。
- **Arm C (`mac_v2_dye`, 36D)**：在 MAC 网格上输运扩散双非负被动化学染色场 `C+`（`relu(obs)`）与 `C-`（`relu(-obs)`），调质突触可塑性与偏置门控。

| 实验臂 (`dim`, 速度) | `Eval 1200` `commit_acc` / `late3_300` (`[CI]`, 三种子 `s0/s1/s2`) | `Eval 2400` `commit_acc` / `late3_300` (`[CI]`, 三种子 `s0/s1/s2`, `rev4`) | 机制冻结消融 (`Eval 1200 late3`, `s0/s1/s2`) |
|---|---|---|---|
| **Arm A (`23D`, `8.28 M/s`)** | `0.46638` / `0.55092` `[0.54434, 0.55745]` (`0.56371/0.53319/0.55586`) | `0.51597` / `0.57226` `[0.56625, 0.57812]` (`0.58299/0.54571/0.58808`, `rev4=0.13333`) | `frozen_fluid`: `0.55643 / 0.54386 / 0.56979` |
| **Arm B (`24D`, `8.29 M/s`)** | `0.46086` / `0.54578` `[0.54036, 0.55125]` (`0.55143/0.54378/0.54213`) | `0.50932` / `0.58455` `[0.57536, 0.59331]` (`0.58072/0.58734/0.58560`, `rev4=0.14792`) | `frozen_fluid`: `0.55214 / 0.54640 / 0.54500` · `zero_csgn`: `0.56456 / 0.55244 / 0.54011` |
| **Arm C (`36D`, `6.48 M/s`)** | `0.47204` / **`0.56308`** `[0.55689, 0.56983]` (`0.54756/0.55036/0.59132`) | `0.52877` / **`0.59654`** `[0.59064, 0.60226]` (`0.57213/0.59066/0.62682`, `rev4=0.13958`) | `frozen_fluid`: `0.56926 / 0.54319 / 0.59253` · `zero_dye_all`: `0.56153 / 0.53232 / 0.46669` |

- **配对显著性检验（$n=20$ 世界，2-tailed 精确配对置换）**：
  - `C vs A`：`Eval 1200 late3` `+0.01216`（`d_z=+0.5851, p=0.017328`）；`Eval 2400 late3` **`+0.02428`** `[+0.01685, +0.03191]`（`d_z=+1.3669, p=1.7e-05`），`commit_acc` `+0.01280`（`p=1.1e-05`）；
  - `B vs A`：`Eval 2400 late3` `+0.01229`（`d_z=+0.6616, p=0.009342`），但总体 `commit_acc` 略低 `-0.00664`（`p=0.032328`）。
- **关键机制穿孔（为什么 V2 的流场是“开环退化”？）**：
  - 冻结流场 `frozen_fluid_1200` 下，**Arm A/B/C 的 `late3` 基本不跌甚至微升**（例如 `A: 0.55092 -> 0.55669`, `C_s2: 0.59132 -> 0.59253`），而在 `C_s2` 置零染料 `zero_dye_all_1200` 时骤跌 `0.59253 -> 0.46669`（`zero_dye_u_only`: `0.50204`）。这证明在 V2 中**仅有感官壁开环泵压并没有进入神经网络实时计算的因果回路**，Arm C 的涨分主要来自输入染色的额外门控信号而非物理流体耦合；同时从 [convergence_curves.html](convergence_curves.html) 与 [统一 3D 流场看板 `flow_3d_unified.html`](flow_3d_unified.html)（`V2 Arm C / B / A` 分组）可见进化 `80` 代与 `1200/2400` 生命后期均仍在爬坡，尚未收死。

---

### 1.4 V3 闭环神经体力流体（`mac_ns_v3_neuforce.py`, 25D）与 3D 稀疏/周期风诊断

针对 V2 诊断，**彻底移除感官壁压力源**（`S_p = 0`、删除 `c_in`），恢复神经元激活状态 $h_i^+$ 与抑制态 $h_i^-$ 通过 `P2G` 向 8×8×8 流体注入三维体力（受无界 `c_f_pos, c_f_neg` 与通量饱和 `j_sat` 控制，共 `23 - 1 + 3 = 25D`），流体压强完全由体内 $-\nabla\cdot\vec{v}$ 自发产生（[ns_mac_v3_neuforce_results.json](ns_mac_v3_neuforce_results.json)，RTX 4060 Ti `3.144 M ticks/s`）：

| 指标 / 控制组 | `Eval 1200`（`3 seeds` 汇总） | `Eval 2400`（`3 seeds` 汇总） | 分种子细节 (`s0 / s1 / s2`) |
|---|---|---|---|
| **完整闭环 V3（`25D`）** | `ret=-0.11878` `[-0.14066, -0.09593]` · `acc=0.44061` · `late3=0.52273` | `ret=-0.03725` `[-0.05570, -0.01875]` · `acc=0.48138` · `late3=0.53222` | `Eval 1200 late3`: `0.48938 / 0.56133 / 0.51747` (`Eval 2400`: `0.49115 / 0.56447 / 0.54103`), `rev4=0.16458 / 0.14375` |
| **配对对照 `vs Arm A`** | `acc -0.02577` (`p=8.4e-05`) · `late3 -0.02819` (`d_z=-0.8203, p=0.001978`) | `acc -0.03459` (`p=2e-06`) · `late3 -0.04004` (`d_z=-1.2679, p=2.1e-05`) | — |
| **因果控制（`Eval 1200 reps2`）** | `no_plasticity`: `0.24733 / 0.25435 / 0.25306` | `shuffled_reward`: `0.24921 / 0.25542 / 0.25452` | 全数精确退回四选一随机基线 |
| **消融：`frozen_fluid_1200`** | `late3`: **`0.23701 / 0.23540 / 0.30044`** | `commit_acc`: **`0.24342 / 0.24014 / 0.27499`** | **真因果耦合证实**：冻结流场后三个种子全面垮塌至近随机 |
| **消融：`zero_force_1200`** | `late3`: **`0.25210 / 0.23935 / 0.30168`** | `commit_acc`: **`0.25361 / 0.24057 / 0.27998`** | 撤除神经元体力与冻结流体几乎等价垮塌 |
| **消融：`zero_cfneg_1200`** | `late3`: `0.48917 / 0.55939 / 0.52247` | `commit_acc`: `0.41679 / 0.47743 / 0.43569` | `s0/s1/s2` 几乎完全依赖正向 `c_f_pos`（`+2.76 / +3.62 / +9.40`），抑制态体力项影响微弱 |

- **借助 3D 可视化面板（[flow_3d_unified.html](flow_3d_unified.html) `V3` 分组）定位的 V3 两大物理病根**：
  1. **3D 体素稀疏与 `h_target` 极低**：`196` 个组织单元（`seed=5201`）分布在 8×8×8 共 `512` 个网格单元中，导致 **`343/512`（`67.0%`）网格单元空置**（`169/512` 有占用），加之演化将稳态目标激活压到极低的 `h_target = 0.02533 / 0.01595 / 0.01755`，空间邻近单元很难形成精细局部涡旋交互。
  2. **周期性 `y/z` 边界允许无阻尼 `(0,0,0)` 全域均匀横向风模态**：在 `[0, 1]_x × T^2` 半周期域内，横向速度场 `(vy, vz)` 穿过 `y=0/1` 和 `z=0/1` 首尾瞬时传送，使得零波数直流模态 `k=(0,0,0)` 的不可压散度零、拉普拉斯粘滞耗散也为零。结果在 **`V3_s0 / V3_s1 / V3_s2` 末帧（`k=3600`）** 中三个 V3 种子全域平均风向对齐余弦分别高达 **`mean_cos = 0.98931 / 0.98730 / 0.96590`**（且 `mid_depth_vx_contrast` 在 `s0` 仅 `1e-05`），退化为一个**“绕环面吹的全局均匀风门控开关”**，导致总分反落后于开环 V2 且局部涡流表达力无法释放。

---

### 1.5 V4 六壁刚性封闭盒子 `[0, 1]^3` 完整实测与三类演化分裂（`mac_ns_v4_box.py`, 25D）

针对 V3 的物理根因，实施**单因子纯拓扑与边界条件改造**（保持 `25D` 基因组与 `S_p=0` 神经元体力不变，[ns_mac_v4_box_results.json](ns_mac_v4_box_results.json)）：
1. 将 `[0, 1]_x × T^2` 替换为六面刚性不可穿透滑移封闭盒 `[0, 1]^3`：`vx(x=0,1)=0`（`DST-I_x × DCT-II_y × DCT-II_z`），`vy(y=0,1)=0`（`DCT-II_x × DST-I_y × DCT-II_z`），`vz(z=0,1)=0`（`DCT-II_x × DCT-II_y × DST-I_z`），压强 `p` 全轴 Neumann `DCT-II`，物理移除速度场 `(0,0,0)` 常风模态；
2. `K_SYN=32` 突触邻域构建与 `P2G / 半拉格朗日回溯 / G2P` 全部改为欧氏有界钳位，严禁跨越盒壁传送（实测 `s_to_m_shortcuts = 0`）。

- **RTX 4060 Ti 完整预检与基准（全部通过）**：
  - `5` 组融合 NVRTC 内核全 `spill = 0 B`（`v4_pl1_dg0_fr0`: `regs=80, shm=30616 B, blks/SM=2`）；CUDA vs PyTorch 逐拍等价（`hit_diff = 0, w <= 4.29e-06, wall0 = 0.0`）；`dual_perm (S+M)`: `hit_diff = 0, w <= 7.15e-07, vel <= 7.45e-08, grid <= 9.69e-08`；`zero_forcing_null = 0.0`；
  - **基准吞吐与评测耗时**：`D=72 (384 rollouts)` **`23.278 s`（`4.276 M ticks/s`）**，`init96 (384)` **`6.886 s`**，3 种子 × 80 代全盲测总耗时 **`239.04 s`**。

| 汇总口径 / 对比项 | `Eval 1200`（`3 seeds` 均值 `[95% Boot CI]`） | `Eval 2400`（`3 seeds` 均值 `[95% Boot CI]`） | 统计配对结论（$n=20$ 世界，2-tailed 精确置换） |
|---|---|---|---|
| **完整封闭盒 V4（`25D`）** | `ret=-0.22731` `[-0.23729, -0.21736]` · `acc=0.38635` `[0.38136, 0.39132]` · **`late3=0.44557`** `[0.43693, 0.45416]` (`e0/e1/e2=0.44517/0.45200/0.45292`, `rev4=0.17396`) | `ret=-0.16040` `[-0.17272, -0.14798]` · `acc=0.41980` `[0.41364, 0.42601]` · **`late3=0.47223`** `[0.46403, 0.48036]` (`e0/e1/e2=0.48079/0.48208/0.47504`, `rev4=0.17083`) | 三种子 `1200 late3 = 0.43431 / 0.46278 / 0.43963`；`2400 late3 = 0.46678 / 0.47715 / 0.47275` |
| **配对对照 `V4 vs V3`** | `ret -0.11539` (`p=2e-6`) · `acc -0.05769` (`p=2e-6`) · **`late3 -0.07881`** (`d_z=-1.8993, p=2e-6`) · `rev4 +0.00313` (`p=0.905`) | `ret -0.12701` (`p=2e-6`) · `acc -0.06350` (`p=2e-6`) · **`late3 -0.06113`** (`d_z=-1.6466, p=6e-6`) · `rev4 +0.03542` (`d_z=+0.4576, p=0.0637`) | 封掉周期 `(0,0,0)` 全局均匀风后整体精度显著低于 V3，暴露了封闭盒反压干扰下的策略分裂 |
| **配对对照 `V4 vs Arm A`** | `acc -0.08004` (`p=2e-6`) · **`late3 -0.10535`** (`d_z=-4.1750, p=2e-6`) | `acc -0.09617` (`p=2e-6`) · **`late3 -0.10003`** (`d_z=-4.6061, p=2e-6`) | 距开环对照 `Arm A` 仍有约 `10 pp` 差距 |

- **三颗种子逐个体力学/因果解剖（揭示封闭盒下的“三种策略分裂”，可在 [flow_3d_unified.html](flow_3d_unified.html) 一键对照）**：

| 种子 (`D`) | `1200 / 2400 late3` (`dead%`) | `frz / zeroF / zeroNeg` (`1200 late3 Δ`) | 流场物理指标 (`vx_E / sp_div / curl_rms / dir_disp`) | 真实行为与逃逸根因诊断 |
|---|---|---|---|---|
| **`V4_s0`** (`56`) | `0.43431 / 0.46678` (`5.36% / 15.71%`) | **`+0.00475` (`p=0.394`)** / `+0.00276` (`p=0.634`) / `+0.00276` | `33.0%` / `1.13229` / `0.00001` / `0.93451` | **流场旁路逃逸**：演化把 `beta_flow_pl` 压低至 `0.0940`、`c_f=(-1.197, +1.182)`，冻结/撤力几乎零影响，纯靠突触可塑性得分 |
| **`V4_s1`** (`45`) | **`0.46278 / 0.47715`** (`0.0% / 0.0%`) | **`-0.21982` (`p=2e-6`)** / **`-0.21886` (`p=2e-6`)** / `+0.00407` (`p=0.539`) | **`55.2%`** / **`0.06749`** / **`0.00000`** / `0.45183` | **真用流体但坍缩为 1D x-喷流**：唯一真依赖流场干活的种子，但演化出高粘滞 `nu=1.0` 与极端 `v_sat_pl=2.53e9`，把三维流动压扁成沿 x 轴来回吹的准一维风 |
| **`V4_s2`** (`64`) | `0.43963 / 0.47275` (`2.65% / 6.26%`) | `-0.00742` (`p=0.256`) / `-0.00956` (`p=0.119`) / `-0.01733` (`p=0.012`) | **`21.1%`** / **`0.95908`** / **`0.25677`** / `0.94132` | **真 3D 封闭盒涡旋但被降权旁路**：自发维持高旋转三维涡旋与三维均匀散度，但 `beta_flow_pl=0.2964` 较保守以躲避六面刚壁回波干扰 |

  - **因果底线全部守住**：三颗种子在 `no_plasticity`（`0.24958 / 0.25461 / 0.25356`）与 `shuffled_reward`（`0.25128 / 0.25044 / 0.25325`）下全部精确落回四选一随机基线 `0.25`，并通过 `offset_-0.05 / +0.50` 奖励平移检验。
  - **物理诊断结论**：V3 之所以能拿 `0.5227 / 0.5613`，是因为周期边界把整盒均匀 `y/z` 环风当作无回弹全域工作记忆总线；当 V4 关进六壁刚性盒后，`192` 个稀疏中层神经元驱动小流体产生的局部回流极易相互打架（壁面反射压强杂波 + 低填充率），促使 SHADE 分裂为“调低 `beta_flow_pl` 绕开流体”（`s0/s2`）或“退化回准 1D 轴向风”（`s1`）。这为下一步在封闭盒中提升神经体密度、对齐局部读写尺度与抑噪耦合提供了最直接的三维实证依据。

---

### 1.6 V5 高密度探索（`768/K=8`）与 V6 虚空源汇封闭盒（`29D, 192/K=32, 3 种子 × 160 代`）及深度收敛诊断

为解决 V4 封闭盒内无净通量回流的死结，先尝试将密度推高到 `768/K=8`（[mac_ns_v5_box768.py](../../../experiments/genomic_agent/mac_ns_v5_box768.py)）：3 颗探索种子（`box768_s1/s2/s3`）均卡在冷启动退化区（验证分 `final_val_dev_score = -0.49178 / -0.49006 / -0.49733`，`D = 1 / 16 / 1`）。随后提出 **V6 边界虚空源/汇机制**（[mac_ns_v6_ioflow.py](../../../experiments/genomic_agent/mac_ns_v6_ioflow.py)，29D，同时已备好 16³ 高分辨率版本 [mac_ns_v6_grid16.py](../../../experiments/genomic_agent/mac_ns_v6_grid16.py)）：中层仍保留 `P2G` 神经体力与阻尼，仅在左右边界的 `S(x=0)` 与 `M(x=1)` 注入连续性体积源/汇 `c_io_s_{pos,neg}` / `c_io_m_{pos,neg}`（4 个无界独立基因）。3 种子 × 160 代于 `NVIDIA RTX PRO 6000` 完成训练与全盲测（[ns_mac_v6_box192_k32_results.json](ns_mac_v6_box192_k32_results.json)，耗时 `1445.61 / 1140.12 / 812.71 s`）：

| 汇总口径 / 对比项 | `Eval 1200`（`3 seeds` 均值 `[95% Boot CI]`） | `Eval 2400`（`3 seeds` 均值 `[95% Boot CI]`） | 分种子实测与控制 (`s0 / s1 / s2`) |
|---|---|---|---|
| **完整 V6 (`box192_k32, 29D`)** | `ret=-0.06068` `[-0.07431, -0.04840]` · `acc=0.46966` `[0.46284, 0.47580]` · **`late3=0.56328`** `[0.55278, 0.57330]` (`std=0.00827`, `e0/e1/e2=0.56042/0.57250/0.56929`, `rev4=0.15937`) | `ret=+0.03847` `[0.02583, 0.05113]` · `acc=0.51924` `[0.51292, 0.52557]` · **`late3=0.59848`** `[0.59007, 0.60647]` (`std=0.00466`, `e0/e1/e2=0.59029/0.61029/0.60904`, `rev4=0.11563`) | `1200 late3 = 0.55633 / 0.57243 / 0.56108`；`2400 late3 = 0.59397 / 0.59820 / 0.60328` |
| **因果底线（`Eval 1200 reps2`）** | `no_plasticity`: `0.24654 / 0.24877 / 0.24972` | `shuffled_reward`: `0.24887 / 0.24782 / 0.24994` | 三种子全部精确回归四选一随机线 `0.25` |

- **机制消融与三大流型解剖（见 [统一 3D 看板](flow_3d_unified.html) `V6` 分组与 [深度诊断看板](v6_convergence_depth.html)）**：

| 种子 (`D`) | `1200 / 2400 late3` | `zero_io` / `zero_mid` / `zero_all` (`1200 late3 Δ`) | 空间 routing & 逐拍波前 (`tau95 / D`, 尾空转) | 机理结论 |
|---|---|---|---|---|
| **`V6_s0`** (`46`) | `0.55633 / 0.59397` | **`-0.22621`** (`p=2e-6`) / `-0.00753` (`p=0.444`) / `-0.21638` (`p=2e-6`) | `d_eff=0.2924`, `fwd_eff=87.4%`, Markov `12.85` 跳 (`zIO=50.43`), DAG `6.76`, 到 M 50% 第 `7` 拍, `tau95=24/46` (`45.65%`) | 温和涡旋 (`curl=0.1614`)，但中层体力几乎闲置 |
| **`V6_s1`** (`80`) | `0.57243 / 0.59820` | **`-0.24682`** (`p=2e-6`) / `-0.00932` (`p=0.348`) / `-0.24071` (`p=2e-6`) | `d_eff=0.2920`, `fwd_eff=89.9%`, Markov `11.48` 跳 (`zIO=79.35`), DAG `6.68`, 到 M 50% 第 `14` 拍, `tau95=34/80` (`56.25%`) | 关闭流场塑性 (`bfpl=0`)，纯靠流速方向对齐边 |
| **`V6_s2`** (`31`) | `0.56108 / 0.60328` | **`-0.24500`** (`p=2e-6`) / `-0.00063` (`p=0.940`) / `-0.24500` (`p=2e-6`) | `d_eff=0.2852`, `fwd_eff=93.1%`, Markov `10.56` 跳 (`zIO=67.54`), DAG `6.58`, 到 M 50% 第 `7` 拍, `tau95=20/31` (`32.26%`) | 退化为瞬时 Stokes 势流指南针（`nu=0.99, gp=0.99, mu=607.6, curl=0`） |

- **定位到的双重核心问题**：① **为何仍然选长边且中层体力退场**：在 `192/K=32` 中几何边长中位数 `0.2978`、90% 分位 `0.4148`（无权 `S->M` 仅 **`3.621`** 跳），3 种子将 `l_syn` 放大至 `287.2 / 18621.2 / 0.5317` 保留全扇入抄近路；光靠两端 IO 压差已把 `87.4%–93.1%` 有效边扭成前向，中层体力 `zero_mid` 全无统计影响。② **空间浅且后半拍空转**：有效 DAG 仅 `6.6–6.8` 跳，且 `mirror_s_long` 任务本身零跨试次记忆、12 端口冗余直出输入信号，造成波形前 `7–14` 拍抵壁、`tau95` 在 `20–34` 拍封顶，尾部 `32%–56%` 拍数空转，指向下一阶段“纯局部 `768/K=8/16³` 深图 + 需要跨时间工作记忆的 `mirror_a` 基准”。

---

## 二、统一接口与交互式 HTML 面板说明

本证据目录保留 `3` 份零外部重型计算依赖、共用统一离线交互工作台 UI（三页顶部导航互通 + 深浅色主题切换）的纯本地交互式 HTML 面板（双击浏览器即可运行），全部 3D 流场模型均通过通用 Python 代码接口生成：

1. **[统一 3D 流场对比浏览器 `flow_3d_unified.html`](flow_3d_unified.html)**（由通用抽取与渲染器 [mac_ns_dashboard.py](../../../experiments/genomic_agent/mac_ns_dashboard.py) 调用统一变体注册表 [mac_ns_interface.py](../../../experiments/genomic_agent/mac_ns_interface.py) 自动构建）：
   - **单页/双屏横向对比全套 `23` 个演化个体**：覆盖 **V7 纯净 16³ NS（`V7_0`）**、**V6 16³ / 8³ Mirror A（`V6G16_0 / V6A_0..2`）**、**V6 虚空源汇 Mirror S（`V6_2..0`）**、**V4 六壁封闭盒（`V4_2..0`）**、**V3 闭环周期（`V3_1 / V3_2 / V3_0`）**、**V2 Arm C 双染色（`C_2 / C_0 / C_1`）**、**V2 Arm B（`B_0..2`）** 与 **V2 Arm A 开环对照（`A_0..2`）**，支持 `8³`/`16³` 跨尺度同台双屏对比、多世界轨迹联动、深浅主题、全寿命 `32` 关键帧 **60fps 连续插值回放**、章节循环与 2D 正交切片检验；
   - **按物理边界与 V6/V7 机制精准渲染**：对 `closed_box`（V4/V6/V7）启用六壁刚性框与边界钳位粒子碰撞，对 `periodic_yz`（V2/V3）显示虚线周期边与绕环面粒子回卷；支持静态流线丝带 / 动态粒子、**Top-K 有效长边突触连线**（`40/80/160`）、**V6/V7 IO 源/汇光晕**、实时三维涡量 `|∇×v|` 标量层、帧间差分 Δ、Arm C 双染色开关及逐个体因果消融（含 V7 `omit_S`）摘要面板。
2. **[V6 全尺度收敛与深度诊断看板 `v6_convergence_depth.html`](v6_convergence_depth.html)**：四分页拆解 `160` 代演化轨迹、`3600 / 7200` 试次生命期 `x` 剖面、`l_syn` 长边衰减与 Markov/DAG 跳数深度，以及试次内逐拍 `tau=0..D-1` CUDA 精确波前扩散与饱和统计。
3. **[收敛曲线看板 `convergence_curves.html`](convergence_curves.html)**：交互切换 V0–V2 各代进化适应度轨迹、1200 / 2400 试次生命期内滑窗准确率收敛曲线以及前导消融对照。

---

## 三、归档产物与 SHA-256 校验清单

| 文件 | 用途说明 | 精确字节数 | SHA-256 校验码 |
|---|---|---:|---|
| [neg_weight_shade_ablation_results.json](neg_weight_shade_ablation_results.json) | V0 前导：`control_bneg / hbar_only / hbar_qctr` 盲测与控制 | `46,367` | `20b3d4932366d4e7a9d3114ea786086a97d5c0fc207cc8cb1b09366e549f0324` |
| [bipolar_tanh_shade_results.json](bipolar_tanh_shade_results.json) | V0 前导：`bipolar_raw / bipolar_sym_th` 双极消融对比 | `41,410` | `8c56ede2b275ce4941f13fe5b1f653d5502a9fb5577f1c6d4876eeea38abc8ae` |
| [ns_bleed_hbar_results.json](ns_bleed_hbar_results.json) | V1：图 FVM NS + `h_bar` 双臂盲测、FVM 校验与税平移审计 | `46,106` | `48e5e4328755f25bac648bbfb6272d3940a01851f6a2e2a95eb32e2d8da861a7` |
| [ns_mac_hbar_results.json](ns_mac_hbar_results.json) | V1：8×8×8 MAC NS + `h_bar` 双臂盲测与频谱数学检验 | `63,604` | `01417db6e9144d1dc1ba9f3ef66c4c98d7234ba8b37de9c264a3ffd31a600912` |
| [ns_mac_v2_abc_results.json](ns_mac_v2_abc_results.json) | V2：3 种子 Arm A/B/C 吞吐基准、留出盲测与 `frozen_fluid/zero_dye` 消融 | `338,473` | `73316113fe17b6d41282e4d57598af5c97f57024a629f4b34f611ade710db722` |
| [ns_mac_v3_neuforce_results.json](ns_mac_v3_neuforce_results.json) | V3：闭环神经体力 25D 3 种子盲测、对 Arm A 配对置换与因果崩塌证据 | `91,644` | `88a1bf80f8266649474c906d7ef4eacc1a9b3f9cdaeab00bdbd67666d2b07473` |
| [ns_mac_v4_box_results.json](ns_mac_v4_box_results.json) | V4：六壁封闭盒 `[0, 1]^3` 25D 3 种子完整盲测、配对 V3/Arm A、涡量与消融证据 | `97,465` | `f6fab30a33e0f694ff25d5c211baf24e6227a55903b291461d24196e0bfc282a` |
| [ns_mac_v6_box192_k32_results.json](ns_mac_v6_box192_k32_results.json) | V6：S/M 虚空源汇封闭盒 29D `192/K=32` 3 种子 × 160 代全盲测与 `zero_io/zero_mid` 消融证据 | `107,579` | `d425348f01b1f72ebeaa087ccccf341edd2d8bfbfe7c33bcec44cdfdbe547a0c` |
| [convergence_curves.html](convergence_curves.html) | V0–V2 基因进化与个体生命滑窗收敛曲线交互面板（离线交互工作台版） | `135,381` | `ae43fb2af9aba227e808fbb85bee3bbb7c30445a659db3403ad673ba9cc8a1d9` |
| [v6_convergence_depth.html](v6_convergence_depth.html) | V6 160 代演化收敛、轴向剖面、长边跳数深度与 `tau` 波前专项诊断看板（离线工作台 + 联动准星） | `232,222` | `f27e0670b6a1dac2109d91474bf7a1523241a2385aa99538fa5f017eade71ef3` |
| [flow_3d_unified.html](flow_3d_unified.html) | V7 (`16³`) + V6 (`16³/Mirror A/Mirror S`) + V4 + V3 + V2 (`A/B/C`) 全 `23` 模型统一 3D 流场/涡量/IO 源汇/长边/60fps 双屏对比浏览器 | `4,223,010` | `96f264ea8dc31e71c5751c39432fff77d079f5b20a44be10093aeb53aa57376f` |

---

## 四、复现命令与离线单测验证

1. **运行离线 CPU 单元测试（共 `8` 项，校验 8 JSON 完整性、3 HTML 与统一 23 模型载荷、`mac_ns_interface` 八变体统一执行/双置换与渲染器、解码不变式、V4 封闭盒几何与壁面零速，以及 Mirror A 流与 `box768_k8_local_g16` 纯局部连通重抽）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
2. **用统一接口重抽 23 模型并重新渲染交互式 3D HTML 看板**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_dashboard --preset all --out docs/evidence/mac-ns-fluid-v1/flow_3d_unified.html
   ```
3. **在 CUDA GPU 上复现 V2 / V3 / V4 / V5 / V6 预检、吞吐基准、训练与评测**（默认读写被 `.gitignore` 忽略的 `data/mac-ns-fluid/`）：
   ```powershell
   # V2 (Arm A/B/C) 预检与评测
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --preflight-only
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --eval-all

   # V3 (闭环周期 y/z) 预检与评测
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode preflight
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode eval

   # V4 (六壁封闭盒 [0,1]^3) 预检、单种子训练与评测
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode preflight
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode train --train-seed 0
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode eval

   # V5 (768/K=8) 与 V6 (虚空源汇 8^3 / 16^3 及 Mirror A) 预检、训练与评测
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v5_box768 --mode preflight
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_ioflow --mode preflight --topo box192_k32
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_ioflow --mode eval --topo box192_k32
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode preflight --no-bench
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode preflight --topo box768_k8_local_g16 --world mirror_a --no-bench
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode train --topo box768_k8_local_g16 --world mirror_a --train-seed 0 --chunk-trials 10
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode eval --topo box768_k8_local_g16 --world mirror_a --eval-seeds 0 --chunk-trials 10
   ```
