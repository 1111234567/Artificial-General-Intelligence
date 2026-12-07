# 8×8×8 交错网格 Navier-Stokes 与闭环/封闭盒子流体神经网络演化证据（`mac-ns-fluid-v1`）

> 本证据包归档 `2026-12-06`–`2026-12-07` 在 `mirror_s_long` 基准（`N_mid=192, K_SYN=32, s_to_m_shortcuts=0`、动态 `dev` Speciated SHADE）上从**稳态中心化前导消融（V0）**、**图 FVM 与首次 8×8×8 MAC NS（V1）**、**开环三臂受控对照 `A/B/C`（V2）**、**移除感官壁压力源并恢复神经元体力的闭环流体神经网络（V3）**，直至**3D 稀疏性与 `y/z` 周期直流风根因诊断及六壁封闭盒子 `[0, 1]^3` 预检验证（V4）**的全部实证结果与交互式可视化面板。
>
> - **源码模块**：[mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py)、[mac_ns_v3_neuforce.py](../../../experiments/genomic_agent/mac_ns_v3_neuforce.py)、[mac_ns_v4_box.py](../../../experiments/genomic_agent/mac_ns_v4_box.py)、[test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py)；
> - **前序对比**：减法 18D 层流基准 [laminar-fluid-18d-v1](../laminar-fluid-18d-v1/README.md)、对称密度流场 [highres-fluid-v1](../highres-fluid-v1/README.md)、稠密直连基线 [true-step-act-wb-v1](../true-step-act-wb-v1/README.md)；
> - **交互式可视化面板**：[收敛曲线看板 `convergence_curves.html`](convergence_curves.html)、[V2 开环 3D 流场查看器 `flow_3d_viewer.html`](flow_3d_viewer.html)、[V3 闭环 3D 流场查看器 `flow_3d_neuforce.html`](flow_3d_neuforce.html)。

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
  - 冻结流场 `frozen_fluid_1200` 下，**Arm A/B/C 的 `late3` 基本不跌甚至微升**（例如 `A: 0.55092 -> 0.55669`, `C_s2: 0.59132 -> 0.59253`），而在 `C_s2` 置零染料 `zero_dye_all_1200` 时骤跌 `0.59253 -> 0.46669`（`zero_dye_u_only`: `0.50204`）。这证明在 V2 中**仅有感官壁开环泵压并没有进入神经网络实时计算的因果回路**，Arm C 的涨分主要来自输入染色的额外门控信号而非物理流体耦合；同时从 [convergence_curves.html](convergence_curves.html) 与 [flow_3d_viewer.html](flow_3d_viewer.html) 可见进化 `80` 代与 `1200/2400` 生命后期均仍在爬坡，尚未收死。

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

- **借助 3D 可视化面板（[flow_3d_neuforce.html](flow_3d_neuforce.html)）定位的 V3 两大物理病根**：
  1. **3D 体素稀疏与 `h_target` 极低**：`196` 个组织单元（`seed=5201`）分布在 8×8×8 共 `512` 个网格单元中，导致 **`343/512`（`67.0%`）网格单元空置**（`169/512` 有占用），加之演化将稳态目标激活压到极低的 `h_target = 0.02533 / 0.01595 / 0.01755`，空间邻近单元很难形成精细局部涡旋交互。
  2. **周期性 `y/z` 边界允许无阻尼 `(0,0,0)` 全域均匀横向风模态**：在 `[0, 1]_x × T^2` 半周期域内，横向速度场 `(vy, vz)` 穿过 `y=0/1` 和 `z=0/1` 首尾瞬时传送，使得零波数直流模态 `k=(0,0,0)` 的不可压散度零、拉普拉斯粘滞耗散也为零。结果在 **`flow_3d_neuforce.html` 末帧（`k=3600`）** 中三个 V3 种子全域平均风向对齐余弦分别高达 **`mean_cos = 0.98931 / 0.98730 / 0.96590`**（且 `mid_depth_vx_contrast` 在 `s0` 仅 `1e-05`），退化为一个**“绕环面吹的全局均匀风门控开关”**，导致总分反落后于开环 V2 且局部涡流表达力无法释放。

---

### 1.5 V4 六壁刚性封闭盒子 `[0, 1]^3`（`mac_ns_v4_box.py`, 25D — 预检全部通过，训练进行中）

针对 V3 的物理根因，实施**单因子纯拓扑与边界条件改造**（同为 `25D` 基因组）：
1. 将 `[0, 1]_x × T^2` 替换为六面刚性不可穿透滑移封闭盒 `[0, 1]^3`：`vx` 在 `x=0,1` 强制为零（`DST-I_x × DCT-II_y × DCT-II_z`），`vy` 在 `y=0,1` 强制为零（`DCT-II_x × DST-I_y × DCT-II_z`），`vz` 在 `z=0,1` 强制为零（`DCT-II_x × DCT-II_y × DST-I_z`），压强 `p` 全轴 Neumann `DCT-II`，速度场零 `(0,0,0)` 常风模态被物理根除；
2. `K_SYN=32` 突触邻域构建与 `P2G / 半拉格朗日回溯 / G2P` 全部改为欧氏有界钳位，严禁跨越盒壁传送（实测 `s_to_m_shortcuts = 0`）。

- **RTX 4060 Ti 完整预检结果（全部通过）**：
  - **5 组融合 NVRTC 内核**：全部 **`spill = 0 B`**（主核 `v4_pl1_dg0_fr0`: `regs=80, shm=30616 B, blks/SM=2`）；
  - **CUDA vs PyTorch 逐拍严格等价**（`pos_pos / neg_neg / mixed` 三工况）：`hit_diff = 0`, `w_diff <= 4.29e-06`, `vel_diff <= 4.62e-07`, `gp_diff <= 7.26e-08`, `gv_diff <= 5.89e-07`, 盒壁零法向速度 `wall0 = 0.0e+00`；
  - **纯 FP32 双端 `(S+M)` 置换等变与零激励不变性**：`dual_perm (S+M)`: `hit_diff = 0, w = 7.15e-07, vel = 7.45e-08, grid = 9.69e-08`；`zero_forcing_null`: `max(|grid, vel|) = 0.0e+00`；
  - **未训练 3D 封闭盒即时破除均匀风退化**：三轴能量均衡分散于 `E(x/y/z) = (0.356 / 0.313 / 0.331)`、`sp_dir_div = 1.0183`、`curl_rms = 0.1903`、`div_rms = 0.0093`；40 拍静默自检 `max_h=9.0218e-02, max_v=1.5408e-03, max_p=1.0756e-03`；
  - **吞吐基准**：`D=72 (384 rollouts)` `24.376 s`（**`4.083 M ticks/s`**），`init-dist (384)` `7.189 s`。
- **训练状态**：V4 3 种子 `80` 代 SHADE 演化正在后台持续运行，待训练与留出集评测完成后将在后续提交补充最终实测对比数据。

---

## 二、交互式可视化面板说明

本证据目录直接随仓保留 `3` 个零外部网络依赖的纯本地单文件交互式 HTML 面板（双击浏览器本地打开即可使用）：

1. **[收敛曲线看板 `convergence_curves.html`](convergence_curves.html)**：交互切换各代进化适应度轨迹、1200 / 2400 试次生命期内滑窗准确率收敛曲线以及前导消融 vs V1/V2 对照。
2. **[V2 开环 3D 流场查看器 `flow_3d_viewer.html`](flow_3d_viewer.html)**：支持视角旋转缩放、时间轴进度条拖动与模型切换（`control_bneg / hbar_only / V1 / V2 A,B,C`），直观观测感官壁压强泵与被动染料分布。
3. **[V3 闭环 3D 流场查看器 `flow_3d_neuforce.html`](flow_3d_neuforce.html)**：同屏对比开环对照 `A_0` 与闭环种子 `V3_0 / V3_1 / V3_2` 全生命期 32 个关键帧的速度矢量、压强等值与消融指标（直观揭示周期环面上的全域均匀风现象）。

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
| [convergence_curves.html](convergence_curves.html) | 基因进化与个体生命滑窗收敛曲线交互面板 | `113,062` | `f7918f727225ab969e464b382b98d4d164195297157ba8de46b8b13605398d0b` |
| [flow_3d_viewer.html](flow_3d_viewer.html) | V0–V2 3D 流场时间进度交互可视化页面 | `1,146,425` | `184b3309ac7393ebac475354c30525b0810dda76bc289a81cafe6f4cc565d23d` |
| [flow_3d_neuforce.html](flow_3d_neuforce.html) | V3 闭环神经体力 3D 流场对比与均匀风诊断面板 | `481,052` | `ad8ca15c32d90ff5bedc5718948721930e5135c7404dbf59a06c03c786da093f` |

---

## 四、复现命令与离线单测验证

1. **运行离线 CPU 单元测试（校验 6 JSON 完整性、3 HTML 有效性、解码不变式、V4 封闭盒几何/壁面零速度/`zero_forcing`、纯 FP32 `(S+M)` 双置换与因果开关）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
2. **在 CUDA GPU 上复现 V2 / V3 / V4 预检、吞吐基准、训练与评测**（默认读写被 `.gitignore` 忽略的 `data/mac-ns-fluid/`）：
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
   ```
