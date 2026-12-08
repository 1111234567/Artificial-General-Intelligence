# MAC Navier-Stokes 六壁刚性封闭盒与策略三路分化：`[0, 1]^3` 三轴对称 `DST-I / DCT-II` 流体演化实证（V4 / 2026-12-07）

## 1. 实验定位、研究问题与源码/证据映射

**V4 阶段**（源码 [`mac_ns_v4_box.py`](../../../experiments/genomic_agent/mac_ns_v4_box.py)，代号 `mac_v4_box`，`25D`）旨在执行一次严格的**纯边界拓扑与欧氏几何单因子控制实验**——针对 [V3 闭环神经体力研究](mac-ns-v3-neuforce.md) 中暴露的“$y/z$ 周期边界允许无阻尼 `(0,0,0)` 全域均匀横向风替代局域涡旋”这一物理漏洞，保持 `25D` 基因组维度、`S_p = 0`、闭环神经元因果通量体力 $\mathbf{f}_{\text{neu},i}$、SHADE 超参数及 `mirror_s_long` 任务流完全不变，仅做两处物理封闭改造：

1. **将半周期域 $[0,1]_x \times \mathbb{T}^2_{y,z}$ 彻底封闭为六面刚性不可穿透边界盒 $[0, 1]^3$**：用三轴全对称的交错 `DST-I / DCT-II` 频谱求解器替代 $y/z$ 周期 `DFT-8`，强制全部六个盒壁法向速度严格为零（$v_x|_{x=0,1} = v_y|_{y=0,1} = v_z|_{z=0,1} = 0$，切向为自由滑移对称条件 `DCT-II`），在**数学谱模态层面物理彻底根除 `(0,0,0)` 全域均匀常风**；
2. **欧氏有界突触几何与网格插值**：$K_{\text{SYN}}=32$ 邻域距离、P2G 力/阻尼散射、半拉格朗日回溯与 G2P 速度采样全部改用无折返的欧氏有界坐标与边界钳位（禁止任何穿越 $y/z$ 壁面的环面瞬时传送，且强制 `s_to_m_shortcuts = 0`）。

实验同时回答：当退路“均匀风总线”被物理封死后，`N_mid = 192` 的稀疏局部闭环流体在封闭盒反压波回弹环境下能否演化出真三维涡旋并取得更高的跨时代再访适应性能？

| 文件路径 | 映射内容 | 位置 / 字节数 | 链接 |
|---|---|---|---|
| `experiments/genomic_agent/mac_ns_v4_box.py` | V4 25D 编解码、欧氏盒拓扑、六壁交错 `DST-I / DCT-II` NVRTC 内核、涡量/空间多样性指标与评测 | `3737` 行（解码 `L88–200`，欧氏几何 `L260–390`，核函数 `L540–1764`，诊断 `L2532–2900`） | [mac_ns_v4_box.py](../../../experiments/genomic_agent/mac_ns_v4_box.py) |
| `experiments/genomic_agent/mac_ns_v3_neuforce.py` / `mac_ns_v2_abc.py` | V3 对照基线参考及共享 SHADE 工具/评估协议组件 | 公共依赖模块 | [mac_ns_v3_neuforce.py](../../../experiments/genomic_agent/mac_ns_v3_neuforce.py) / [mac_ns_v2_abc.py](../../../experiments/genomic_agent/mac_ns_v2_abc.py) |
| `docs/evidence/mac-ns-fluid-v1/ns_mac_v4_box_results.json` | V4 `25D` 3 种子完整盲测、配对 `vs V3` 与 `vs Arm A`、涡量/能量分散诊断及 3 路机制消融 | `97,465 B` | [ns_mac_v4_box_results.json](../../evidence/mac-ns-fluid-v1/ns_mac_v4_box_results.json) |
| `docs/evidence/mac-ns-fluid-v1/README.md` | 第 `1.5` 节 V4 封闭盒实测、预检数值与 `V4_s0 / s1 / s2` 三向演化分裂剖析 | 第 `91–117` 行 | [证据包 README](../../evidence/mac-ns-fluid-v1/README.md) |
| `experiments/genomic_agent/tests/test_mac_ns_fluid.py` | V4 解码不变式、欧氏零捷径、盒壁零速、`zero_forcing_null` 与统一渲染接口单测 | 第 `107–450` 行 | [test_mac_ns_fluid.py](../../../experiments/genomic_agent/tests/test_mac_ns_fluid.py) |

---

## 2. 任务世界与评测协议形式化定义

### 2.1 `mirror_s_long` 任务流、只读掩码与 SHADE 演化协议

为保证跨代单因子严格可比性，V4 沿用与 [V2](mac-ns-v2-open-loop.md) 及 [V3](mac-ns-v3-neuforce.md) 完全相同的任务流、适应度掩码及 SHADE 演化协议：
- **任务流**：`mirror_s_long`（$P=16$ 位于 $x=0$ 面 $4\times 4$ 格点、$A=4$ 位于 $x=1$ 面 $2\times 2$ 格点、$N_{\text{mid}}=192$ 均匀散落于 $[0,1]^3$、$K_{\text{SYN}}=32$ 禁止 `S->M` 直连；无标签 `r0 -> r1 -> r0` 错排切换，`L_era=1200` / `2400`，$\sigma=0.05$，`r_hit=+1.0, r_miss=-1.0, r_off=0.0`）；
- **适应度与 SHADE 配置**：`per_era_late_25pct` 只读掩码（每时代末 $25\%$，`chunk_trials=1200`, `max_d_ticks=96`），Speciated SHADE（`n_pop=96, evo_gens=80, train_seed in {0, 1, 2}, V4_BLOCKS = (0..7, 7..13, 13..25)`）；验证选优集 `VAL_DEV_SEEDS = 10000..10019`（20 世界 × 2 诞生种子），盲测集 `EVAL_WORLD_SEEDS = 5201..5220`（$n=20$, `eval_reps=4`），并同时进行对 **V3** 与 **V2 Arm A** 的双尾精确配对置换检验。

### 2.2 V4 新增三维封闭盒体物理诊断指标

除沿用 V3 的 3 路因果消融（`frozen_fluid_1200`、`zero_force_1200`、`zero_cfneg_1200`）与 `no_plasticity / shuffled_reward / offset_audit` 外，V4 在 `_compute_box_vorticity_and_energy` 与 `_compute_spatial_dir_diversity`（`mac_ns_v4_box.py:2532-2580`）中新增 5 项三维封闭盒流场形态定量指标：
1. **三轴动能分配比 `(vx_energy_frac, vy_energy_frac, vz_energy_frac)`**：在末端墙壁位置补零拼接（如 `vx` 在 `x=1` 面拼零壁面）插值至 512 个单元中心 $\mathbf{u}_{\text{cell}}$ 后，计算 $E_\alpha / (E_x + E_y + E_z)$（$\alpha \in \{x,y,z\}$），直接区分“1D x-喷流”（$E_x \gg E_{y,z}$）与“真 3D 流动”（三轴占比均衡）；
2. **盒内离散中心涡量 RMS（`curl_rms`）**：在内部 $6\times 6\times 6$ 网格中心上按 $h=1/8,\ (2h)^{-1} = 4.0$ 计算三维旋度 $\boldsymbol{\omega} = \nabla \times \mathbf{u}_{\text{cell}}$ 的均方根（`curl_rms = 0` 代表纯无旋势流或准一维平推流）；
3. **跨神经元空间流向多样性（`spatial_dir_diversity`）**：测量瞬时全体组织神经元所处位置流速方向与全场平均流速矢量之余弦偏离均值 $1 - \frac{1}{N_{\text{tis}}} \sum_i \cos(\mathbf{v}_i, \bar{\mathbf{v}})$，接近 `1.0` 代表内部存在多向回流与局部涡胞，接近 `0.0` 代表全场平直同向吹拂。

---

## 3. 完整数学公式体系（严格对照源码核验）

### 3.1 封闭盒欧氏突触拓扑与六面边壁有界 P2G / G2P / 回溯插值

与 V1–V3 的 $\mathbb{T}^2_{y,z}$ 环面折返不同，V4 在计算 $K_{\text{SYN}} = 32$ 传入突触时严格采用 $[0, 1]^3$ 内的**纯粹三维欧氏距离**（`mac_ns_v4_box.py:281-291`），无任何周期镜像包裹：

$$
\mathbf{d}_{ji} = \mathbf{p}_i - \mathbf{p}_j \in [-1, 1]^3, \qquad r_{ji}^2 = \|\mathbf{d}_{ji}\|_2^2, \qquad \hat{\mathbf{u}}_{ji} = \frac{\mathbf{d}_{ji}}{\max(\|\mathbf{d}_{ji}\|_2, 10^{-8})}
$$

神经突触整合、局域因果通量 $\mathbf{j}_i$、有符号推力/阻尼劈裂（`push_i`, `fd_i`）、以及 Step B 先阻尼后加力与饱和可塑性均与 V3 第 3 节数学完全同构。唯一的物理空间差异在于**全部网格插值（P2G 散射、Step B 半拉格朗日回溯、Step E G2P 采样）对 $x, y, z$ 三轴一视同仁执行刚性盒壁钳位与壁面法向零条件**（`mac_ns_v4_box.py:585-745, 1250-1310, 1553-1566`）：

$$
\mathbf{x}_{\text{adv}} = \operatorname{clip}_{[0, 1]^3}\!\left(\mathbf{x}_{\text{face}} - \mu_{\text{adv}}\mathbf{u}_{\text{face}}\right), \qquad \mathbf{p}_{\text{G2P}, \alpha} \mapsto \operatorname{clip}_{[0.0625,\, 0.9375]}(p_\alpha)\quad (\text{沿分量 } v_\alpha \text{ 采样时})
$$

其中 `get_vx(i,j,k)=0`（当 $i\le 0$ 或 $i\ge 8$）、`get_vy(i,j,k)=0`（当 $j\le 0$ 或 $j\ge 8$）、`get_vz(i,j,k)=0`（当 $k\le 0$ 或 $k\ge 8$），切向索引被硬钳位至 `[0, 7]` 内部格心区间，保证刚性盒壁上法向速度绝对不可穿透且不会跨壁瞬移。

### 3.2 六壁封闭盒三轴对称交错 `DST-I / DCT-II` 频谱特征空间与边值定理

令交错网格在 $8\times 8\times 8$ 单元上定义三轴各自的正交离散变换基：`Q_dst1` 对应 $7$ 个内部法向面（$i_\alpha \in \{1..7\}$，强制端点 $i_\alpha=0$ 与幽灵壁 $i_\alpha=8$ 上速度为 $0$，即 Dirichlet 零法向壁速条件），`Q_dct2` 对应 $8$ 个沿盒壁两侧作偶对称延拓的切向分量或单元中心压强（Neumann 自由滑移切向 / 压强零法向梯度 $\partial_n p = 0$）。**所有三轴不再出现周期 `DFT-8`**（`mac_ns_v4_box.py:1316-1545`）：

$$
\begin{cases}
v_x: & \text{DST-I}_x \otimes \text{DCT-II}_y \otimes \text{DCT-II}_z,\quad k_x \in \{1..7\},\ k_y,k_z \in \{0..7\},\quad v_x|_{x=0,1} = 0,\ \partial_y v_x|_{y=0,1} = \partial_z v_x|_{z=0,1} = 0 \\
v_y: & \text{DCT-II}_x \otimes \text{DST-I}_y \otimes \text{DCT-II}_z,\quad k_y \in \{1..7\},\ k_x,k_z \in \{0..7\},\quad v_y|_{y=0,1} = 0,\ \partial_x v_y|_{x=0,1} = \partial_z v_y|_{z=0,1} = 0 \\
v_z: & \text{DCT-II}_x \otimes \text{DCT-II}_y \otimes \text{DST-I}_z,\quad k_z \in \{1..7\},\ k_x,k_y \in \{0..7\},\quad v_z|_{z=0,1} = 0,\ \partial_x v_z|_{x=0,1} = \partial_y v_z|_{y=0,1} = 0 \\
p:   & \text{DCT-II}_x \otimes \text{DCT-II}_y \otimes \text{DCT-II}_z,\quad k_x,k_y,k_z \in \{0..7\},\quad \nabla p \cdot \mathbf{n}\big|_{\partial [0,1]^3} = 0
\end{cases}
$$

在融合 `Step B`（含 $(1-\nu)e^{-d_\alpha}$ 与神经体力面均值 $f_\alpha$）及零感官源 $p^* = (1-\gamma_p)p$ 后，`Step C+D` 首先在三维频域中施加以精确拉普拉斯特征值为分母的隐式粘滞扩散：

$$
\hat{v}_x^{\text{visc}}(k_x,k_y,k_z) = \frac{\hat{v}_x^*}{1 + \mu_{\text{visc}}\big(\lambda_D(k_x) + \lambda_N(k_y) + \lambda_N(k_z)\big)}, \qquad \hat{v}_y^{\text{visc}} = \frac{\hat{v}_y^*}{1 + \mu_{\text{visc}}\big(\lambda_N(k_x) + \lambda_D(k_y) + \lambda_N(k_z)\big)}, \qquad \hat{v}_z^{\text{visc}} = \frac{\hat{v}_z^*}{1 + \mu_{\text{visc}}\big(\lambda_N(k_x) + \lambda_N(k_y) + \lambda_D(k_z)\big)}
$$

其中任意合法速度分量模态均强制包含至少一个 `DST-I` 轴波数 $k_\alpha \ge 1$（`kx=0` 时 $\hat{v}_x \equiv 0$、`ky=0` 时 $\hat{v}_y \equiv 0$、`kz=0` 时 $\hat{v}_z \equiv 0$），**因此三维速度场的特征值严格正定**（$\lambda_{\min} = \lambda_D(1) = 256\sin^2(\pi/16) \approx 9.746 > 0$）：**`(0,0,0)` 全域均匀横向平推风模态在物理与代数意义上同时被完全剔除**！

### 3.3 全对称三维交错频谱散度、双分支 Helmholtz 投影与壁面反压扣除

在 Step C+D 第 4 步（`mac_ns_v4_box.py:1411-1434`），利用一阶正弦—余弦交错求导谱特征值 $d^{\text{eig}}(m) = 16\sin(\pi m / 16)\ (m = 1..7)$，三轴交错离散散度在频域化简为完全对称的对角内积：

$$
\hat{d}(k_x, k_y, k_z) = \mathbb{I}(k_x \ge 1)\,d^{\text{eig}}(k_x)\,\hat{v}_x^{\text{visc}} + \mathbb{I}(k_y \ge 1)\,d^{\text{eig}}(k_y)\,\hat{v}_y^{\text{visc}} + \mathbb{I}(k_z \ge 1)\,d^{\text{eig}}(k_z)\,\hat{v}_z^{\text{visc}}
$$

随后以 $\lambda_{\text{box}}(k_x,k_y,k_z) = \lambda_N(k_x) + \lambda_N(k_y) + \lambda_N(k_z)$（由于 $\lambda_D(m) = \lambda_N(m)$ 对 $m \ge 1$ 恒等，故任意轴求导后散度平方恰好对角化为 $\lambda_{\text{box}}$！）求解双分支 Helmholtz 势 $\hat{q}$ 并在 $k_u \ge 1$ 上回扣三维频谱梯度（$g_{\text{sc}} = \min(c_s, 1)$）：

$$
\hat{q}(k_x,k_y,k_z) =
\begin{cases}
\dfrac{\hat{p}^* - c_s \hat{d}}{1 + c_s^2\lambda_{\text{box}}} \quad (\mathbf{k}=\mathbf{0} \text{ 时 } \hat{q}_{\mathbf{0}} = \hat{p}^*_{\mathbf{0}}), & c_s \le 1 \\[6pt]
\dfrac{\hat{p}^*/c_s - \hat{d}}{c_s^{-2} + \lambda_{\text{box}}} \quad (\mathbf{k}=\mathbf{0} \text{ 时 } \hat{q}_{\mathbf{0}} = 0), & c_s > 1
\end{cases}
\qquad \hat{v}_u^{\text{new}} = \mathbb{I}(k_u \ge 1)\left(\hat{v}_u^{\text{visc}} + g_{\text{sc}}\,d^{\text{eig}}(k_u)\,\hat{q}\right),\ u \in \{x,y,z\}
$$

经过 `x_inv -> y_inv -> z_inv` 三轴逆变换写回物理面速度时，再次显式对 $i_x=0$ 的 `vx`、$i_y=0$ 的 `vy` 与 $i_z=0$ 的 `vz` 壁面零置清扫（`mac_ns_v4_box.py:1508-1539`），最终保证所有 6 个边壁法向速度精度严格为 `0.0`（即预检断言 `wall0 = 0.0`）。

### 3.4 封闭盒涡量、能分比与神经空间多样性的精确形式化定义

按 `mac_ns_v4_box.py:2532-2580`，对任意 $8\times 8\times 8$ 面速度场末尾补零边壁后插值到单元中心速度 $\mathbf{u}_c$，盒内离散旋度及空间流向分散度定义为：

$$
\|\nabla \times \mathbf{u}_c\|_{\text{RMS}} = \sqrt{\frac{1}{6^3}\sum_{i,j,k \in [1,6]} \left[ (4\Delta_y u_z - 4\Delta_z u_y)^2 + (4\Delta_z u_x - 4\Delta_x u_z)^2 + (4\Delta_x u_y - 4\Delta_y u_x)^2 \right]}
$$

$$
\text{spatial\_dir\_diversity} = 1 - \frac{1}{N_{\text{tis}}}\sum_{i=0}^{N_{\text{tis}}-1} \frac{\mathbf{v}_i \cdot \bar{\mathbf{v}}}{\max(\|\mathbf{v}_i\|_2, 10^{-12})\,\max(\|\bar{\mathbf{v}}\|_2, 10^{-12})}
$$

---

## 4. 完整基因 / 超参数编码解码全表

V4 采用与 [V3](mac-ns-v3-neuforce.md) **完全同构的 25D 基因空间、初始化中心、解码器与表型向量映射**（`V4_DIM = 25`, `V4_BLOCKS = (slice(0, 7), slice(7, 13), slice(13, 25))`），以确保演化对比的严格单因子物理纯粹性（全部区别仅源于欧氏盒内拓扑与六壁封闭 `DST-I / DCT-II` 流体边界条件）。固定结构常数同为 $P=16, A=4, N_{\text{mid}}=192, K_{\text{SYN}}=32$、$8\times 8\times 8$ 网格（$h=0.125$）、`BLOCK_THREADS=384, EDGES_PER_T=16, EH_REGS=12` 及 SHADE (`n_pop=96, evo_gens=80, max_d_ticks=96`)。

| 索引 | 基因名 | 精确解码公式（源码 `mac_ns_v4_box.py:124-200`） | 初始化中心 `make_v4_init_center` | 表型向量映射 |
|---:|---|---|---|---|
| `0` | `d_ticks` | $D_{\text{raw}} = \max(1, \operatorname{round}(e^{g_0})),\ D = \min(D_{\text{raw}}, 10^6)$（门禁 $\le 96$） | $\ln(20.0)$ | $\tanh(0.5 \ln \max(D, 10^{-12}))$ |
| `1` | `sigma_w0` | $\sigma_{w0} = \exp(g_1)$ | $\ln(1.10)$ | $\tanh(0.5 \ln \max(\sigma_{w0}, 10^{-12}))$ |
| `2` | `lam_u` | $\lambda_u = \sigma(g_2)$ | $\operatorname{logit}(0.60)$ | $\lambda_u$ |
| `3` | `h_target` | $h_{\text{target}} = \exp(g_3)$ | $\ln(0.05)$ | $\tanh(0.5 \ln \max(h_{\text{target}}, 10^{-12}))$ |
| `4` | `eta_th_trial` | $\eta_{\theta,\text{trial}} = \exp(g_4),\quad \eta_\theta = \eta_{\theta,\text{trial}} / D$ | $\ln(0.035)$ | $\tanh(0.5 \ln \max(\eta_{\theta,\text{trial}}, 10^{-12}))$ |
| `5` | `lam_th_trial` | $\lambda_{\theta,\text{trial}} = \sigma(g_5),\quad \lambda_\theta = 1 - (1 - \lambda_{\theta,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.01)$ | $\lambda_{\theta,\text{trial}}$ |
| `6` | `l_syn` | $l_{\text{syn}} = \max(10^{-6}, \exp(g_6))$（用于欧氏 $[0,1]^3$ 突触衰减） | $\ln(0.45)$ | $\tanh(0.5 \ln \max(l_{\text{syn}}, 10^{-12}))$ |
| `7` | `headroom` | $H = \max(10^{-12}, e^{g_7}),\ w_{\text{scale}} = \sigma_{w0}(1+H),\ z_{\text{init,std}} = \frac{1}{2}\ln(1+\frac{2}{H})$ | $\ln(3.00)$ | $\tanh(0.5 \ln \max(H, 10^{-12}))$ |
| `8` | `lr_abs` | $\text{lr}_{\text{abs}} = \exp(g_8),\quad \eta_w = \text{lr}_{\text{abs}} / \max(w_{\text{scale}}, 10^{-20})$ | $\ln(0.50)$ | $\tanh(0.5 \ln \max(\text{lr}_{\text{abs}}, 10^{-12}))$ |
| `9` | `lam_c_trial` | $\lambda_{c,\text{trial}} = \sigma(g_9),\quad \lambda_c = 1 - (1 - \lambda_{c,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.75)$ | $\lambda_{c,\text{trial}}$ |
| `10` | `lam_e_trial` | $\lambda_{e,\text{trial}} = \sigma(g_{10}),\quad \lambda_e = 1 - (1 - \lambda_{e,\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.55)$ | $\lambda_{e,\text{trial}}$ |
| `11` | `lam_hbar_trial` | $\lambda_{\bar{h},\text{trial}} = \sigma(g_{11}),\quad \lambda_{\bar{h}} = 1 - (1 - \lambda_{\bar{h},\text{trial}}^c)^{1/D}$ | $\operatorname{logit}(0.08)$ | $\lambda_{\bar{h},\text{trial}}$ |
| `12` | `lam_r` | $\lambda_r = \sigma(g_{12})$ | $\operatorname{logit}(0.06)$ | $\lambda_r$ |
| `13` | `nu` | $\nu = \sigma(g_{13})$ | $\operatorname{logit}(0.18)$ | $\nu$ |
| `14` | `gamma_p` | $\gamma_p = \sigma(g_{14})$ | $\operatorname{logit}(0.10)$ | $\gamma_p$ |
| `15` | `c_s` | $c_s = \exp(g_{15})$ | $\ln(0.15)$ | $\tanh(0.5 \ln \max(c_s, 10^{-12}))$ |
| `16` | `mu_visc` | $\mu_{\text{visc}} = \exp(g_{16})$ | $\ln(0.005)$ | $\tanh(0.5 \ln \max(\mu_{\text{visc}}, 10^{-12}))$ |
| `17` | `mu_adv` | $\mu_{\text{adv}} = \exp(g_{17})$ | $\ln(0.10)$ | $\tanh(0.5 \ln \max(\mu_{\text{adv}}, 10^{-12}))$ |
| `18` | `c_f_pos` | $c_{f,+} = g_{18} \in \mathbb{R}$（正推力 / 负多孔阻尼） | `1.50` | $\tanh(0.5\, c_{f,+})$ |
| `19` | `c_f_neg` | $c_{f,-} = g_{19} \in \mathbb{R}$（抑制态 $h^-$ 推力 / 阻尼） | `0.00` | $\tanh(0.5\, c_{f,-})$ |
| `20` | `j_sat` | $j_{\text{sat}} = \exp(g_{20}) > 0$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(j_{\text{sat}}, 10^{-12}))$ |
| `21` | `c_alpha` | $c_\alpha = g_{21} \in \mathbb{R}$ | `2.00` | $\tanh(0.5\, c_\alpha)$ |
| `22` | `v_sat` | $v_{\text{sat}} = \exp(g_{22}) > 0$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat}}, 10^{-12}))$ |
| `23` | `v_sat_pl` | $v_{\text{sat,pl}} = \exp(g_{23}) > 0$ | $\ln(1.00)$ | $\tanh(0.5 \ln \max(v_{\text{sat,pl}}, 10^{-12}))$ |
| `24` | `beta_flow_pl` | $\beta_{\text{flow,pl}} = \sigma(g_{24}) \in (0, 1)$ | $\operatorname{logit}(0.80)$ | $\beta_{\text{flow,pl}}$ |

### 三颗 V4 演化冠军个体解码关键参数实测对比（暴露三向策略分化）

| 种子 (`D`) | 训练耗时 (`s`) | `final_val_dev` | `h_target` | `l_syn` | `w_scale` | `nu` | `gamma_p` | `c_s` | `mu_visc` | `mu_adv` | `c_f_pos` | `c_f_neg` | `j_sat` | `c_alpha` | `v_sat` | `v_sat_pl` | `beta_flow_pl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V4_s0`** (`56`) | 2838.05 | -0.11328 | 0.1235 | 4.10 | **6600.4** | 0.0034 | 0.8782 | **4136.25** | 0.0026 | 0.00007 | `-1.1966` | `+1.1824` | **4.28e6** | +8.759 | 204.52 | 0.0019 | **`0.0940`** |
| **`V4_s1`** (`45`) | 1685.54 | -0.06256 | **3.3e-5** | 0.91 | 0.0026 | **0.999991** | 0.4324 | 0.0020 | **5.282** | 0.00082 | **`+9.5727`** | `-1.8362` | 0.0155 | +1.426 | 0.0 | **2.53e9** | **`0.7756`** |
| **`V4_s2`** (`64`) | 2521.38 | -0.11850 | 0.1044 | 5.36 | 216.44 | 0.8322 | 0.0461 | 30.29 | 0.0729 | 0.4746 | **`+1.8340`** | **`+1.9301`** | 0.6068 | +1.716 | 0.0732 | 35.17 | **`0.2964`** |

---

## 5. 核心实测结果、消融控制与诚实边界

### 5.1 硬件预检、吞吐加速与总体盲测对比（vs V3 与 vs V2 Arm A）

尽管 V4 将 $y,z$ 两轴 `DFT-8` 替换为 `DCT-II / DST-I` 对称蝶形且增加盒内钳位，反而提升了共享内存蝶形规整度：`5` 组 NVRTC 内核全数 `spill = 0 B`（`v4_pl1_dg0_fr0`: `regs=80, shm=30616 B, blks/SM=2`）；CUDA vs PyTorch 等价性在三态机制下全通过（`hit_diff = 0, w <= 4.29e-6, wall0 = 0.0`）；`dual_perm (S+M)` 等价 `hit_diff = 0, w <= 7.15e-7, vel <= 7.45e-8, grid <= 9.69e-8`；`zero_forcing_null = 0.0`。RTX 4060 Ti 基准吞吐达 **`4.276 M ticks/s`**（`D=72, 384`: **`23.278 s`**，`init96`: `6.886 s`，显著快于 V3 的 `31.659 s`），全盲测与消融墙钟共 `239.04 s`。

| 汇总口径 / 配对比较 | `Eval 1200`（3 种子汇总 `[95% CI]`） | `Eval 2400`（3 种子汇总 `[95% CI]`） | 关键统计与方向解释 |
|---|---|---|---|
| **V4 封闭盒汇总 (`25D`)** | `ret=-0.22731` `[-0.23729, -0.21736]` · `acc=0.38635` `[0.38136, 0.39132]` · **`late3=0.44557`** `[0.43693, 0.45416]` (`e0/e1/e2=0.44517/0.45200/0.45292`, `rev4=0.17396`) | `ret=-0.16040` `[-0.17272, -0.14798]` · `acc=0.41980` `[0.41364, 0.42601]` · **`late3=0.47223`** `[0.46403, 0.48036]` (`e0/e1/e2=0.48079/0.48208/0.47504`, `rev4=0.17083`) | 三种子 `1200 late3 = 0.43431 / 0.46278 / 0.43963`；`2400 late3 = 0.46678 / 0.47715 / 0.47275` |
| **配对 `V4 vs V3`** | `ret -0.11539` ($p=2\times 10^{-6}$) · `acc -0.05769` ($p=2\times 10^{-6}$) · **`late3 -0.07881`** ($d_z=-1.8993,\ p=2\times 10^{-6}$) · `rev4 +0.00313` ($p=0.905$) | `ret -0.12701` ($p=2\times 10^{-6}$) · `acc -0.06350` ($p=2\times 10^{-6}$) · **`late3 -0.06113`** ($d_z=-1.6466,\ p=6\times 10^{-6}$) · `rev4 +0.03542` ($d_z=+0.4576,\ p=0.0637$) | 封死周期均匀风总分显著落后 V3 `6.1–7.9 pp`，仅 `2400 revisit_first4_acc` 出现微弱正向提示（`+0.03542, p=0.0637`） |
| **配对 `V4 vs Arm A`** | `ret -0.16007` ($p=2\times 10^{-6}$) · `acc -0.08004` ($p=2\times 10^{-6}$) · **`late3 -0.10535`** ($d_z=-4.1750,\ p=2\times 10^{-6}$) | `ret -0.19234` ($p=2\times 10^{-6}$) · `acc -0.09617` ($p=2\times 10^{-6}$) · **`late3 -0.10003`** ($d_z=-4.6061,\ p=2\times 10^{-6}$) · `rev4 +0.03750` ($p=0.0572$) | 总体精度距开环对照组 Arm A 约有 `10 pp` 差距 |

### 5.2 核心物理现象剖析：封闭盒压力反压下的三种演化策略分裂

逐种子结合因果消融与封闭盒三维流场诊断（`ns_mac_v4_box_results.json`），揭示了 3 颗独立随机种子在 `[0, 1]^3` 刚壁约束下**极其鲜明的三向策略分化**：

| 种子 (`D`) | `1200 / 2400 late3` (`acc`, `dead%`) | 因果底线 (`no_plast / shuf`) | `frozen_fluid_1200` (`Δ late3`, $p$) | `zero_force_1200` (`Δ late3`, $p$) | `zero_cfneg_1200` (`Δ late3`, $p$) | 流场物理态 (`vx/vy/vz E%`, `curl_rms`, `sp_div`, `trans_spd`, `cos_0to1`) | 平移审计 `late3` (`0/-0.05/+0.50`) |
|---|---|---|---|---|---|---|---|
| **`V4_s0`** (`56`) | `0.43431 / 0.46678` (`0.3662 / 0.3993`, `5.36% / 15.71%`) | `0.25251 / 0.24764` (`late3: 0.2496/0.2513`) | `+0.00475` (`p=0.394`) | `+0.00276` (`p=0.634`) | `+0.00276` (`p=0.634`) | `33.0% / 31.5% / 35.5%`, **`curl=1e-5`**, `sp_div=1.13229`, `trans=0.0`, `cos01=0.5334` | `0.43767 / 0.42611 / 0.42939` |
| **`V4_s1`** (`45`) | **`0.46278 / 0.47715`** (`0.4065 / 0.4331`, `0.00% / 0.00%`) | `0.25387 / 0.25256` (`late3: 0.2546/0.2504`) | **`-0.21982`** (`p=2e-6`, `dz=-5.7085`) | **`-0.21886`** (`p=2e-6`, `dz=-5.2701`) | `+0.00407` (`p=0.539`) | **`55.2%` / `31.1%` / `13.7%`**, **`curl=0.00000`**, **`sp_div=0.06749`**, `trans=0.0`, `cos01=0.5649` | `0.47317 / 0.47628 / 0.46464` |
| **`V4_s2`** (`64`) | `0.43963 / 0.47275` (`0.3864 / 0.4269`, `2.65% / 6.26%`) | `0.25242 / 0.25210` (`late3: 0.2536/0.2533`) | `-0.00742` (`p=0.256`) | `-0.00956` (`p=0.119`) | **`-0.01733`** (`p=0.01189`, `dz=-0.6035`) | **`21.1% / 38.9% / 40.0%`**, **`curl=0.25677`**, **`sp_div=0.95908`**, **`trans=0.02480`**, **`cos01=0.979984`** | `0.42969 / 0.43142 / 0.44578` |

1. **`V4_s0`（流场旁路逃逸解）**：通过把 `j_sat` 放大到 `4.28e6`、`v_sat` 到 `204.5`、`c_s` 到 `4136.25` 并将 `beta_flow_pl` 压至 `0.0940`，`V4_s0` 使流体体力与流场调制彻底退化为零（`curl_rms = 1e-5`, `div_rms = 0.0`, `transverse_speed_mean = 0.0`），因此在 `frozen_fluid`（`+0.00475, p=0.394`）和 `zero_force`（`+0.00276, p=0.634`）下丝毫不动摇，完全依靠 `w_scale = 6600.4` 的纯突触可塑性得分；
2. **`V4_s1`（真实强因果依赖但坍缩成准 1D 轴向喷流）**：`V4_s1` 是唯二保留流场依赖（`frozen_fluid` 暴跌 **`-0.21982`**, `p=2e-6`；`zero_force` 暴跌 **`-0.21886`**, `p=2e-6`）且得分最高（`1200 late3 = 0.46278`）的种子，然而其将 $\nu$ 拉到 `0.999991`、$\mu_{\text{visc}}$ 至 `5.282`、$v_{\text{sat,pl}}$ 至 **`2.53e9`**（有效屏蔽了流场对学习速率的调制，只用流速做方向聚焦），把整个三维封闭盒流动压扁成沿 $x$ 轴来回往复的准一维轴向推流：`vx_energy_frac = 0.55167`、`curl_rms = 0.00000`、`spatial_dir_diversity = 0.06749`、`mid_v_dir_trial_dispersion = 0.45183`；
3. **`V4_s2`（自发诞生真 3D 封闭盒涡旋，却因边壁反压杂波被迫降权旁路）**：`V4_s2` 是唯一一个在六面刚壁封闭盒中真正维持**强三维旋转涡旋**的种子——**`curl_rms = 0.25677`**、三轴动能均衡分布 **`(21.1%, 38.9%, 40.0%)`**、高空间方向分散 **`spatial_dir_diversity = 0.95908`**、跨试次横向流速 `transverse_speed_mean = 0.02480`，并且时代 0 切向时代 1 时三维涡胞分布发生几乎正交重构（**`flow_era_cos_dist_0to1 = 0.979984`**）！更微妙的是，`V4_s2` 将 `c_f_pos = +1.834` 与 `c_f_neg = +1.930` 同时设为正推力（唯一具有正的抑制态推力的个体），当敲除 `zero_cfneg_1200` 打破涡旋正负力平衡时，其 `late3` **显著下跌 `-0.01733` ($p = 0.01189$)**；但由于 `N_mid = 192` 下 `343/512` 体素空置导致稀疏局部点源激励的封闭盒碰撞反压波充满高频振荡干扰，SHADE 为自保不得不将 `beta_flow_pl` 降至 `0.2964` 并抬高 `v_sat_pl = 35.17`，使 `frozen_fluid`（`-0.00742, p=0.256`）与 `zero_force`（`-0.00956, p=0.119`）的主效应在统计上未能彻底拉大。

### 5.3 诚实边界与研究路线推进意义

V4 的实测结果十分诚实地说明了两点边界：**第一**，简单地将 `V3` 的 `(0,0,0)` 全局均匀环风关进 `[0,1]^3` 六面刚壁，并没有自动提升 `mirror_s_long` 准确率——相反因为 `N_mid = 192` 的体素太稀疏、封闭盒中又没有跨边界净通量出入口导致局部小涡流相互反压打架，SHADE 反而倒退 `6.1–7.9 pp` 且三颗种子各自走向“逃逸旁路 / 坍缩 1D 喷流 / 降权 3D 涡旋”。**第二**，这一否定性实证诊断了下一阶段突破的全部物理关键：必须在封闭盒中提升神经体密度与局部邻接交互（后续 V5 `768/K=8` 与 `box768_k8_local_g16`），或者允许感官与动作边界端口通过连续性虚空源/汇建立贯通盒体的定向压差场（后续 V6 `mac_ns_v6_ioflow.py`），并进一步转向真正需要跨时间工作记忆的 `mirror_a` 基准。

---

## 6. 完整可复现命令与验证门禁

1. **离线 CPU 单元测试（校验 V4 25D 解码、`[0,1]^3` 欧氏零 `S->M` 捷径、壁面法向零速、`zero_forcing_null` 与统一 `flow_3d_unified.html` 中的 `V4_0 / V4_1 / V4_2` 渲染）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_mac_ns_fluid.py
   ```
2. **CUDA GPU 上复现 V4 预检、基准吞吐、训练与完整盲测/消融**（需 GPU 空闲，读写 `data/mac-ns-fluid/`）：
   ```powershell
   # 预检（5 组内核 0B spill + wall0=0.0 + CUDA vs PyTorch 等价 + 双置换 + zero_forcing_null）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode preflight

   # 吞吐基准测试
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode bench

   # 单种子 80 代训练（train_seed in 0, 1, 2）
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode train --train-seed 0

   # 3 种子完整盲测、配对 V3 / Arm A、三维涡量/能量分散诊断与消融
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode eval
   ```
3. **只读核验 V4 冻结 JSON 中三颗种子的三路分化指标**：
   ```powershell
   @'
   import json
   from pathlib import Path
   d = json.loads(Path("docs/evidence/mac-ns-fluid-v1/ns_mac_v4_box_results.json").read_text(encoding="utf-8"))
   for s in ("0", "1", "2"):
       ps = d["per_seed"][s]
       md = ps["mac_flow_diag_E1_val4"]
       ab = {k: (v["delta_vs_full"]["diff_mean"], v["delta_vs_full"]["p_exact"]) for k, v in ps["mechanism_ablations_1200_reps4"].items()}
       print(f"V4_s{s} D={ps['decoded_genome']['d_ticks']} 1200_late3={ps['eval_1200']['late3_mean_acc_300']['mean']:.5f} curl={md['curl_rms']} vx_E={md['vx_energy_frac']} sp_div={md['spatial_dir_diversity']} ab={ab}")
   '@ | .\.venv\Scripts\python.exe -
   ```
4. **文档规范与相对路径核验**：
   ```powershell
   .\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/experiments/05-mac-navier-stokes/mac-ns-v4-closed-box.md
   ```
