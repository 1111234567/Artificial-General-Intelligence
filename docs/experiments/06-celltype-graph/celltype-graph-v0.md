# 实验 `celltype-graph-v0`：去流场纯稀疏有向图、5 类极简神经元、固定器官区与三读出 12 臂对照（阶段 06 V0）

> **实验代号**：`celltype-graph-v0`（新专题 `06-celltype-graph` V0；12 臂全矩阵 `a1..a6 / b1..b4 / c1..c2`，`world = ep3_a4`，`input_mode = pulse`）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v0`，即 `--brain celltype_v0 --world ep3_a4 --op meta4i_v3`）。  
> **当前状态**：**已完成完整纯 FP32 参考模型与零依赖 NVRTC CUDA 核落地、12 项离线 CPU 单测、双卡（Colab `gpu-g4` `RTX PRO 6000 Blackwell sm_120` 与本机 `RTX 4060 Ti sm_89`）Stage 0 全部 18 核 `0 B` spill 预检，以及 Colab `gpu-g4` 上 `360` 代 × `12` 臂 + Top-3 扩展加试（`mirror_a4`、`mirror_b4` SNR、`N ∈ {384, 768, 1152}` 零样本扩脑）全量盲测与本地 SHA-256 归档（`2026-12-13`）**。

---

## 1. 研究动机与脱离 3D 流体后的核心假说

在阶段 05（[MAC Navier-Stokes V8–V10-A](../05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md)）完成 `meta4i_v2` 与零退火零先验 `meta4i_v3` 两轮 360 代七臂盲测后，全线消融给出两条决定性证据：
1. **3D MAC Navier-Stokes 流场并未提供统计显著的独立增益**：V8 / V9 / V10-A 两轮全 7 臂的 `frozen_fluid` 消融均值差均接近零或无正向显著，流场求解却占据了 60%–87% 的算力开销；
2. **非欧发育拓扑（V10-A 拼图）本身是真承重墙**：在 51D 裸核 V9 卡死 `25%` 随机线的同一物理引擎上，仅靠 416D 七块拼图发育（`g_cell` + 4 路并行 `f_wire`）就将得分抬升至 `0.2986–0.3017`，而退回欧氏连线 `euclid_topo` 两轮均暴跌 `-3.84% .. -5.38% (p <= 1.3e-5)`。

因此，本专题（**`06-celltype-graph`**）正式脱离 3D 流体路线，立项 **V0** 围绕四个干净可证伪的问题展开 12 臂单因子对照实验：
1. **彻底去掉 3D 流体，纯稀疏有向图能否打平甚至反超带流场的 V10-A？**
2. **把单颗神经元复杂补丁替换为 5 类极简神经元（`Drive / Mul / Gate / Inhib / Mod`），进化能否自发分化出真实分工，还是会淘汰/隔离非 `Drive` 细胞？**
3. **固定 3D 感官器官区（`typed`：左壁划出固定上下文器官 `10..15` 与观测器官 `0..9`）对比 16 端口全随机洗牌（`full_perm`），能否化解“空间坐标发育与端口类型全洗牌的底层冲突”？**
4. **三套动作读出（直接 4 口 `ro4_direct`、双口双符号 `ro2_sign`、代数 Soft-WTA 采样 `ro4_wta`）在同一套 425D 发育底盘上谁更强、谁更稳？**

---

## 2. 代码模块与文件映射

本专题源码与单测已全量迁入三层正交平台 [experiments/evo/](../../../experiments/evo/README.md)，不修改任何历史 `mac_ns_*`、证据档案或 `pulse_game` 代码：

| 模块定位 | 路径 | 职责说明 |
|---|---|---|
| **核心模型、425D 发育器、世界流与 `meta4i_v3` 驱动** | [celltype_v0.py](../../../experiments/evo/brains/celltype_v0.py) | 实现 `425D` 七块基因组编解码、`canonicalize_nuclei_by_x`、动态 $N_{\text{mid}}$ 3D 发育（`32 选 12` 接收端入边）、5 类神经元前向与可塑性纯 FP32 参考实现、`typed / full_perm` 世界流生成（通过 [pulse_worlds.py](../../../experiments/evo/worlds/pulse_worlds.py) 与 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py) 对接正交世界与演化外环）、12 项配对因果消融与 `node_frac / edge_frac / ctx_zone_types / obs_zone_types` 诊断 |
| **纯 FP32 零依赖 NVRTC CUDA 内核** | [celltype_v0_kernel.py](../../../experiments/evo/brains/celltype_v0_kernel.py) | 零外部依赖（`ctypes` 直调 `nvrtc` + `nvcuda`）、严格 IEEE-754 FP32（`allow_tf32=False`、`--fmad=false`）、原子 SHA-256 `.cubin` 缓存、三档寄存器/L2 自适应核（支持任意 $N_{\text{mid}} \in \{192, 384, 768, 1152\}$）、强制校验 `local_spill_bytes == 0` |
| **统一 CLI 打包、预检与 12 臂队列编排器** | [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py) | 通过 `python -m experiments.evo <subcmd> --preset v0` 实现 `pack`、`preflight`（Stage 0 六大硬门禁）、`run`（12 臂断点续跑队列 + Top-3 扩展加试 `mirror_a4 / mirror_b4 SNR / N={384,768,1152}` 缩放 + 统一榜单汇总）与 `summary` |
| **CPU 离线回归单测（12 项）** | [test_brain_v0.py](../../../experiments/evo/tests/test_brain_v0.py) | 覆盖 `425D` 维数与零退化、`canonicalize_nuclei_by_x` `0.0` 等价、5 类神经元机制与 `Inhib>=0 / Mod` 成年冻结、三套读出暗室归零与 `tax_neg005` 平移不变、`dual_perm == 0.0`、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3` 仿射不变性与整块保护、配对消融回归与统一 CLI/打包辅助 |

---

## 3. 完整数学公式体系（100% 对齐 `celltype_v0.py` 与 `celltype_v0_kernel.py`）

### 3.1 3D 盒子几何、动态 $N_{\text{mid}}$ 空间发育与器官区布局

全图总节点 $N_{\text{src}} = P + N_{\text{mid}} + A_{\text{ports}}$，其中感官口 $P = 16$、默认中层 $N_{\text{mid}} = 768$（支持任意 $N_{\text{mid}} \ge 32$ 零样本扩缩，实测 $N_{\text{mid}} \in \{384, 768, 1152\}$）、运动口 $A_{\text{ports}} = 4$（`ro4_direct` / `ro4_wta`）或 $2$（`ro2_sign`），组织更新节点数 $N_{\text{tis}} = N_{\text{mid}} + A_{\text{ports}}$。

1. **感官左壁（$x=0$）与运动右壁（$x=1$）坐标**：
   - 感官口 $p \in \{0, \dots, 15\}$ 按 $4 \times 4$ 网格排布于左壁：$\mathbf{p}_p = \bigl(0,\; ((p \bmod 4) + 0.5)/4,\; (\lfloor p/4 \rfloor + 0.5)/4\bigr)$。
     - **`typed`（固定感官器官区）**：物理槽位 `0..9`（左下 10 口）固定归属观测器官（`CUE1 / DIST / CUE2` 共用，各世界在 `0..9` 内部独立随机置换，保证 `DIST` 不可靠固定槽位物理绕过且 `no_plast == 25%`）；物理槽位 `10..15`（右上 6 口）固定归属上下文器官（`CTX` 脉冲输入，各世界在 `10..15` 内部独立随机置换）。
     - **`full_perm`（全洗牌对照）**：全部 16 个物理槽位 `0..15` 整体随机置换（与阶段 05 V9/V10-A 保持同口径）。
   - 运动口排布于右壁 $x=1$：`a_ports = 4` 时位于 $(1, 0.25/0.75, 0.25/0.75)$ 的 $2 \times 2$ 网格；`a_ports = 2` 时位于 $(1, 0.50, 0.25)$ 与 $(1, 0.50, 0.75)$。

2. **中层节点坐标（自适应立方背景点阵 + 4 个反射高斯核团）**：
   给定任意 $N_{\text{mid}}$，按 $n_{\text{ax}} = \operatorname{round}((0.28\,N_{\text{mid}})^{1/3})$ 构造 $N_{\text{bg}} = n_{\text{ax}}^3$ 个确定性背景立方格点（$N_{\text{mid}} = 768 \Rightarrow 6^3 = 216$），其余 $N_{\text{fg}} = N_{\text{mid}} - N_{\text{bg}}$ 个前景神经元按 $\operatorname{softmax}(g_{\text{mix}})$ 最大余数法分配至 4 个 3D 高斯核团并经反射边界映射入 $(0, 1)^3$。解码前执行 `canonicalize_nuclei_by_x`，按 $\mu_{k,x} = \sigma(g_{\text{nuc},k,0})$ 升序同步重排 4 个核团与 $W^{(1)}_{\text{cell}}$ 的第 `1..4` 列（`0.0` 物理漂移）。

3. **空间归属、细胞分化微网 $g_{\text{cell}}$ 与 5 类离散分化**：
   对全图每个节点 $n \in \{0, \dots, N_{\text{src}}-1\}$，计算 5 维归一化 RBF 归属向量 $\boldsymbol{\pi}_n = (\pi_{n,0}, \pi_{n,1}, \dots, \pi_{n,4})^\top$（背景权重 $w_{\text{bg}} = 1$）：

$$
w_{n,k} = \exp(g_{\text{mix},k}) \exp\!\left(-\frac{\|\mathbf{p}_n - \boldsymbol{\mu}_k\|_2^2}{2\max(\sigma_k^2,\, 10^{-24})}\right), \qquad \pi_{n,0} = \frac{1}{1 + \sum_{k=0}^{3} w_{n,k}}, \qquad \pi_{n,k+1} = \frac{w_{n,k}}{1 + \sum_{k'=0}^{3} w_{n,k'}}
$$

   拼接每节点独立对称破缺噪声 $\xi_n \sim \mathcal{N}(0, 1)$ 形成 $\mathbf{c}_n = [\boldsymbol{\pi}_n;\; \xi_n] \in \mathbb{R}^6$，经浅层微网 `6 -> 6 (tanh) -> 3 (tanh)` 生成 3 维细胞身份 $\mathbf{z}_n \in (-1, 1)^3$，并解码 6 项节点原始物理参数与中层 5 类离散细胞类型 $c_n \in \{0, 1, 2, 3, 4\}$（感官口与运动口固定 $c_n = 0$ `Drive`）：

$$
\mathbf{z}_n = \tanh\!\Bigl(W^{(2)}_{\text{cell}}\tanh\!\bigl(W^{(1)}_{\text{cell}}\mathbf{c}_n + \mathbf{b}^{(1)}_{\text{cell}}\bigr) + \mathbf{b}^{(2)}_{\text{cell}}\Bigr) \in (-1, 1)^3
$$

$$
\text{raw6}_n = \text{bg6} + \sum_{k=0}^{3} \pi_{n,k+1}\,(\text{nuc6}_k - \text{bg6}) + W_{\text{node}}\,\mathbf{z}_n \in \mathbb{R}^6
$$

$$
\boldsymbol{\ell}_n = W_{\text{type}}\,\mathbf{z}_n + \mathbf{b}_{\text{type}} \in \mathbb{R}^5, \qquad c_n = \arg\max_{t \in \mathcal{T}_{\text{allow}}} \ell_{n,t}
$$

   其中 6 项物理参数分别为 $\sigma_{w0,n}=\exp(\operatorname{clip}(\text{raw6}_{n,0},-12,12))$、$a_{\text{act},n}=\exp(\operatorname{clip}(\text{raw6}_{n,1},-12,12))$、$\operatorname{logit}\lambda_{u,n}=\operatorname{clip}(\text{raw6}_{n,2},-15,15)$、$\eta_{w,n}=\exp(\operatorname{clip}(\text{raw6}_{n,3},-12,12))$、$\lambda_{e,\text{tick},n}=\sigma(\text{raw6}_{n,4})$、$\lambda_{w,n}=\sigma(\text{raw6}_{n,5})$。

4. **接收端中心 `32 选 12` 拓扑择优（$K_{\text{in}} = 12$）与 `Mod` 运动传出副本接线**：
   对每个组织接收节点 $j \in \{P, \dots, N_{\text{src}}-1\}$，在剔除自环与所有 `S -> M` 直连捷径后取欧氏距离最近的 $K_{\text{cand}} = 32$ 个候选源节点，拼装 10 维边特征 $\mathbf{e}_{i \to j} = [\mathbf{z}_i;\; \mathbf{z}_j;\; \mathbf{u}_{i \to j};\; \tilde{d}_{ij}] \in \mathbb{R}^{10}$（$\tilde{d}_{ij} = d_{ij} / (\bar{d}_j + 10^{-8})$ 尺度不变），由 4 条并行 `10 -> 5 (tanh) -> 2` 小网相加输出 $(\Delta a_{i \to j}, \Delta \mu_{i \to j})$：

$$
(\Delta a_{i \to j},\; \Delta \mu_{i \to j}) = \sum_{m=0}^{3} f_{\text{wire}}^{(m)}(\mathbf{e}_{i \to j}), \qquad s_{i \to j} = -\gamma_d\,\tilde{d}_{ij} + \Delta a_{i \to j}
$$

   按 $s_{i \to j}$ 选取 Top-$K_{\text{in}}=12$ 条入边，打包为 `nb_pk = (src_type << 12) | src_idx`；初权经 $\mu$P 缩尺并强制 `Inhib` 边非负（若感官口出度为 0 则执行确定性 $\le 64$ 次重抽确保 `s_out_min >= 1`）：

$$
W^{(0)}_{j, r} = \frac{\Delta\mu_{i_r \to j} + \sigma_{w0,j}\,\varepsilon_{j,r}}{\sqrt{12}}, \qquad W^{(0)}_{j,r} \leftarrow \bigl|W^{(0)}_{j,r}\bigr| \quad (\text{若 } c_{i_r} = \text{Inhib})
$$

   同时，每个中层 `Mod` 细胞复用同一套 4 路 `f_wire` 计算来自 $A_{\text{ports}}$ 个运动口的固定反馈权重 $W^{\text{mod}}_{j, m} = (\Delta\mu_{m \to j} + \sigma_{w0,j}\,\varepsilon^{\text{mod}}_{j,m}) / \sqrt{A_{\text{ports}}}$（非 `Mod` 节点严格置 0，成年期冻结不改写）。

---

### 3.2 四行极简前向动力学与外拍解耦资格迹

每个环境外拍 $k$ 内部展开 $D_b = \operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ 个微步（`pulse` 模式下仅 $\tau = 0$ 注入左壁输入 $\mathbf{x}_k$，其余 $\tau \ge 1$ 感官壁清零）。对每个组织节点 $j \in \{0, \dots, N_{\text{tis}}-1\}$，按发送源细胞类型 $c_{i_r}$ 分流汇总（`Mod` 边不进入前向动力学）：

$$
z^{\text{drv}}_j = \sum_{c_{i_r} = \text{Drive}} W_{j,r} h_{i_r}, \qquad z^{\text{mul}}_j = \sum_{c_{i_r} = \text{Mul}} W_{j,r} h_{i_r}, \qquad z^{\text{gate}}_j = \sum_{c_{i_r} = \text{Gate}} W_{j,r} h_{i_r}, \qquad z^{\text{inh}}_j = \sum_{c_{i_r} = \text{Inhib}} \max(0, W_{j,r})\, h_{i_r}^2
$$

$$
z^{\text{eff}}_j = \frac{\bigl(1 + \tanh(z^{\text{mul}}_j)\bigr)\, z^{\text{drv}}_j}{1 + z^{\text{inh}}_j}, \qquad \alpha_j = \sigma\!\bigl(\operatorname{logit}\lambda_{u,j} + z^{\text{gate}}_j\bigr)
$$

$$
u_j^{+} = (1 - \alpha_j)\, u_j + \alpha_j\, z^{\text{eff}}_j, \qquad h_j^{+} = \tanh\!\bigl(a_{\text{act},j}\, u_j^{+}\bigr)
$$

外拍解耦资格迹（仅非 `Mod` 边更新）：每拍首微步 $\tau = 0$ 先衰减 $(1 - \lambda_{e,\text{tick},j})$，再在全部 $D_b$ 微步累加 $h_j^{+} h_{i_r} / D_b$：

$$
e_{j,r}^{(\tau)} = \begin{cases} (1 - \lambda_{e,\text{tick},j})\, e_{j,r}^{\text{prev}} + \dfrac{1}{D_b} h_j^{+} h_{i_r}, & \tau = 0 \\[6pt] e_{j,r}^{(\tau-1)} + \dfrac{1}{D_b} h_j^{+} h_{i_r}, & \tau \ge 1 \end{cases}
$$

---

### 3.3 三套动作读出与 `Mod` 局部信用可塑性

微步结束后读取右壁运动节点电位 $\mathbf{u}_M \in \mathbb{R}^{A_{\text{ports}}}$；若 $\max_m |u_{M,m}| = 0$ 或存在非有限值则判为死输出（`act = -1`，零暗自激硬门禁）：
- **`ro4_direct`（模式 0，$A_{\text{ports}} = 4$）**：直接取 $a = \arg\max_m u_{M,m}$，运动对比信号 $d_{M,m} = \mathbb{I}[m=a] - 0.25$；
- **`ro2_sign`（模式 1，$A_{\text{ports}} = 2$）**：双口双符号象限解码 $a = 2\,\mathbb{I}[u_{M,0} > 0] + \mathbb{I}[u_{M,1} > 0]$，$d_{M,m} = \operatorname{sign}(u_{M,m}) \in \{-1, +1\}$；
- **`ro4_wta`（模式 2，$A_{\text{ports}} = 4$）**：排序求和中心化后经代数 Soft-WTA 归一化与确定性 23 位 `pcg_u01` Gumbel-Max 采样：

$$
\bar{u}_M = \frac{1}{4}\operatorname{sorted\_sum}_4(\mathbf{u}_M), \qquad s_m = \frac{u_{M,m} - \bar{u}_M}{\max(T_{\text{wta}},\, 10^{-6})}, \qquad \phi_m = \left(1 + \frac{s_m}{\sqrt{1 + s_m^2}}\right)^2, \qquad p_m = \frac{\phi_m}{\operatorname{sorted\_sum}_4(\boldsymbol{\phi})}
$$

$$
a = \arg\max_m \bigl(\log\max(p_m, 10^{-20}) + G_m\bigr), \qquad d_{M,m} = \mathbb{I}[m=a] - p_m
$$

仅在提交结算拍（`ready & valid_act`）且允许可塑性时刷新奖励基线 $\bar{r}$（出生初始化为 `r_off` 以保 `tax_neg005` 精确平移不变）与突触权重：

$$
\delta = \tanh\!\bigl(\kappa_\delta (r - \bar{r})\bigr), \qquad \bar{r}^{+} = (1 - \lambda_r)\,\bar{r} + \lambda_r\, r
$$

$$
h^{\text{mod}}_j = \tanh\!\left(a_{\text{act},j}\sum_{m} W^{\text{mod}}_{j,m}\, d_{M,m}\right), \qquad z^{\text{mod}}_j = \sum_{c_{i_r} = \text{Mod}} W_{j,r}\, h^{\text{mod}}_{i_r}
$$

$$
L_j = \begin{cases} \delta\,\bigl(\beta_{\text{glob}} + \tanh(z^{\text{mod}}_j)\bigr), & j < N_{\text{mid}} \text{（中层）} \\ \delta, & j \ge N_{\text{mid}} \text{ 且 } \text{ro2\_sign} \\ \delta\, d_{M, j - N_{\text{mid}}}, & j \ge N_{\text{mid}} \text{ 且 } \text{ro4\_direct / ro4\_wta} \end{cases}
$$

$$
W_{j,r}^{+} = \bigl(1 - \lambda_{w,j}\, h_j^2\bigr)\, W_{j,r} + \eta_{w,j}\, \tanh\!\bigl(L_j\, e_{j,r}\bigr) \quad (\text{非 Mod 边更新；Inhib 边截断 } \ge 0\text{；Mod 边成年冻结})
$$

---

## 4. `425D` 全维七块拼图基因组解码表

基因组总维 `V10B_DIM = 425`，划分为 `7` 个功能块；在零退火零先验四岛 GA（`meta4i_v3`）中，`Block 2..6` 全部列入 `V10B_WHOLE_BLOCKS` 实施整块保护杂交与 `ga_de_step_v3` 保护（绝不拆碎 MLP 隐藏单元）：

| 块编号 | 基因下标 | 维数 | 名称与符号 | 解码映射 | 广域 LHS 初始散播区间（gen 0 后无硬限） |
|---|---|---|---|---|---|
| **Block 0** | `0` | `1` | 微步深 $D_b$ (`d_ticks`) | $\operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ | $[\ln 2,\; \ln 48] \to [2, 48]$ |
| **Block 0** | `1..6` | `6` | 背景 6 参 `bg6`：$\sigma_{w0}, a_{\text{act}}, \operatorname{logit}\lambda_u, \eta_w, \lambda_{e,\text{tick}}, \lambda_w$ | `exp, exp, id, exp, sigmoid, sigmoid` | `[-2,2], [-2.5,2.5], [-3,3], [-5.5,1.5], [-4,4], [-7,1]` |
| **Block 0** | `7..11` | `5` | 奖赏与全局标量：$\lambda_r, \kappa_\delta, \beta_{\text{glob}}, \gamma_d, T_{\text{wta}}$ | `sigmoid, exp, id, exp, exp` | `[-4.5,1], [-2,2.5], [-2,3], [-1,1.5], [-3.5,1.5]` |
| **Block 1** | `12..55` | `44` | `4 × 11D` 3D 高斯核团（`canonicalize_nuclei_by_x` 排序）：每核团含 $\mu_{x,y,z}$(`3D`)、$\log\sigma_k$(`1D`)、$g_{\text{mix},k}$(`1D`)、$\text{nuc6}_k$(`6D`) | $\sigma(\mu), \exp(\log\sigma), \exp(g_{\text{mix}})$ + 核团差分 6 参 | $\mu:[-2.5,2.5]$、$\log\sigma:[-2.8,-0.5]$、$g_{\text{mix}}:[-2.5,2.0]$、$\text{nuc6}$ 同 `bg6` |
| **Block 2** | `56..118` | `63` | 细胞分化微网 $g_{\text{cell}}$：`W1(6×6)=36`、`b1(6)`、`W2(3×6)=18`、`b2(3)` | 恒等权重，`6 -> 6 (tanh) -> 3 (tanh)` | `W1/W2: [-1.5, 1.5]`、`b1/b2: [-0.75, 0.75]` |
| **Block 2** | `119..136` | `18` | 节点 6 参线性调制矩阵 $W_{\text{node}} \in \mathbb{R}^{6 \times 3}$ | 恒等，叠加至 `raw6_n` | `[-0.6, 0.6]` |
| **Block 2** | `137..156` | `20` | 5 类分化投影头 $W_{\text{type}}(5\times 3)=15$ + 偏置 $b_{\text{type}}(5)$ | 恒等，经掩码 `argmax` 选 5 类 | `W_type: [-1.5,1.5]`、`b_type[0]: [-0.2,1.8]`、`b_type[1..4]: [-1,1]` |
| **Blocks 3..6** | `157..424` | `4 × 67 = 268` | 4 路并行接线小网 $f_{\text{wire}}^{(0..3)}$：每路 `W1(5×10)=50`、`b1(5)`、`W2_a(5)`、`W2_mu(5)`、`b2(2)` | 恒等，4 路输出直接相加得 $(\Delta a, \Delta\mu)$ | `W1:[-1.2,1.2]`、`b1/W2_a:[-0.6,0.6]`、`W2_mu:[-0.3,0.3]`、`b2:[-0.15,0.15]` |

---

## 5. 实验协议、12 臂矩阵与双卡 Stage 0 硬件门禁

### 5.1 统一实验与评估协议
- **主任务**：`ep3_a4`（三情节 Klein-4 互斥 4 动作世界，`input_mode = pulse`，前 60% 短块练习不计分，后 40% 逐试次随机混合考场；随机基线 `0.2500`）。
- **进化设置**：零退火零先验四岛 GA **`meta4i_v3`**（`n_pop = 192` + `off = 192`，`4` 岛，`n_dev = 4` 动态重抽 dev，`era_len = 2400 (T = 7200)`，`evo_gens = 360`，`seed = 0`，`N_mid = 768`，纯 FP32）；演完后于静态 `VAL_DEV_SEEDS`（`20` 世界）选出最终冠军，再上完全隔离的 `EVAL_WORLD_SEEDS = 5201..5220`（`20` 世界 × `4` 出生 = `80` 生命周期）评估 `MIX-1200`、`MIX-2400`、`ep_switch_acc` 及 **12 项配对因果消融**（均严格与同一 `[:abl_reps]` 基准逐世界配对计算精确全枚举置换检验 $p_{\text{exact}}$）。
- **12 臂分组**：
  - **Group A（6 臂，`typed` 固定器官区，3 读出 × {纯 `Drive`, 5 类}）**：`a1_drive_ro4`、`a2_5type_ro4`、`a3_drive_ro2`、`a4_5type_ro2`、`a5_drive_wta`、`a6_5type_wta`。
  - **Group B（4 臂，`typed` + `ro4_direct`，单类细胞因果加法）**：`b1_inhib_ro4`（`Drive+Inhib`）、`b2_gate_ro4`（`Drive+Gate`）、`b3_mul_ro4`（`Drive+Mul`）、`b4_mod_ro4`（`Drive+Mod`）。
  - **Group C（2 臂，`full_perm` 全 16 口随机洗牌对照）**：`c1_5type_ro4_perm`、`c2_5type_wta_perm`。
- **Top-3 扩展加试**：自动取 `MIX-2400` 前三名（`c1_5type_ro4_perm`、`b4_mod_ro4`、`b3_mul_ro4`），零微调直接评测 `mirror_a4`（单情节切换）、`mirror_b4`（13/16 噪海延迟绑定 + 内部 `SNR` / `W_SNR` / `dW_SNR`）与 $N_{\text{mid}} \in \{384, 768, 1152\}$ 零样本跨脑规模缩放。

### 5.2 双卡 Stage 0 硬门禁实测结果（100% 通过）

| GPU 平台 | 18 核零溢出检查 (`N∈{384,768,1152} × 3 RO × pl0/1`) | PyTorch vs CUDA 43 案对齐 | 暗室 / `dual_perm` / `tax_neg005`（3 读出） | 预检耗时 |
|---|---|---|---|---|
| **Colab `gpu-g4` (`RTX PRO 6000 Blackwell sm_120`, 188 SMs, 95 GB)** | **18/18 核 `spill = 0 B`**（`n384: 63–70 regs, 2 blk/SM`；`n768: 63–66 regs, 6.4 KB SMEM`；`n1152: 70–80 regs`） | `max_hit_diff = 0`，`max_diff = 4.768e-7` | `dark = 0.0`、`dp_hit = 0 / dp_h = 0.0 / dp_w = 0.0`、`tax_w = 5.96e-8` | `8.9 s` |
| **本机 `RTX 4060 Ti` (`sm_89`, 34 SMs, 8 GB)** | **18/18 核 `spill = 0 B`**（`n384: 45–66 regs, 2–3 blk/SM`；`n768: 45–66 regs, 6.4 KB SMEM`；`n1152: 33–56 regs`） | `max_hit_diff = 0`，`max_diff = 4.768e-7` | `dark = 0.0`、`dp_hit = 0 / dp_h = 0.0 / dp_w = 0.0`、`tax_w = 5.96e-8` | `29.6 s` |

---

## 6. 全量 12 臂正式盲测结果与配对消融（Colab `gpu-g4`，总墙钟 `25,840.6 s` ≈ `7.18 h`）

原始 57 个 G4 产物文件已通过 100% SHA-256 校验（打包 tar `fba2823630fe9627dcaa3fc306341879937852316864ba8e76aa258b4f35869c`）完整归档至本机 `data/celltype-graph/v0_g4_runs/`。

### 6.1 12 臂主榜与分情节表现（按 `MIX-2400` 降序）

| 排名 | 实验臂 | 细胞模式 | 读出 | 端口区 | `MIX-1200` | **`MIX-2400`** | `Switch24` | `ep0 / ep1 / ep2` | `minEp` | 死输出 | 演化耗时 |
|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **#1** | **`c1_5type_ro4_perm`** | `5type` | `ro4_direct` | `full_perm` | `0.2910` | **`0.3109`** | `0.3126` | `0.287 / 0.319 / 0.322` | `0.0594` | `0.00` | `26.7 min` |
| **#2** | **`b4_mod_ro4`** | `drive+mod` | `ro4_direct` | `typed` | `0.2819` | **`0.3078`** | `0.3043` | `0.296 / 0.314 / 0.309` | `0.0822` | `0.00` | `26.7 min` |
| **#3** | **`b3_mul_ro4`** | `drive+mul` | `ro4_direct` | `typed` | `0.2956` | **`0.3069`** | `0.3025` | `0.293 / 0.293 / 0.329` | `0.0814` | `0.00` | `29.2 min` |
| **#4** | **`b1_inhib_ro4`** | `drive+inhib` | `ro4_direct` | `typed` | `0.2891` | **`0.3050`** | `0.3045` | `0.295 / 0.294 / 0.321` | `0.0909` | `0.00` | `34.3 min` |
| **#5** | **`a2_5type_ro4`** | `5type` | `ro4_direct` | `typed` | **`0.2979`** | **`0.3033`** | `0.3043` | `0.295 / 0.283 / 0.324` | `0.0529` | `0.00` | `24.6 min` |
| **#6** | **`a1_drive_ro4`** | `drive_only` | `ro4_direct` | `typed` | `0.2877` | `0.2955` | `0.2963` | `0.281 / 0.294 / 0.309` | `0.1148` | `0.00` | `30.8 min` |
| #7 | `a3_drive_ro2` | `drive_only` | `ro2_sign` | `typed` | `0.2947` | `0.2942` | `0.2951` | `0.286 / 0.282 / 0.309` | `0.0944` | `0.00` | `27.0 min` |
| #8 | `a6_5type_wta` | `5type` | `ro4_wta` | `typed` | `0.2835` | `0.2915` | `0.2912` | `0.282 / 0.296 / 0.292` | `0.1203` | `0.00` | `30.9 min` |
| #9 | `a5_drive_wta` | `drive_only` | `ro4_wta` | `typed` | `0.2716` | `0.2842` | `0.2820` | `0.270 / 0.285 / 0.295` | `0.1285` | `0.00` | `52.0 min` |
| #10 | `b2_gate_ro4` | `drive+gate` | `ro4_direct` | `typed` | `0.2578` | `0.2841` | `0.2880` | `0.267 / 0.287 / 0.298` | `0.1145` | `0.00` | `55.3 min` |
| #11 | `a4_5type_ro2` | `5type` | `ro2_sign` | `typed` | `0.2912` | `0.2790` | `0.2772` | `0.269 / 0.248 / 0.313` | `0.1206` | `0.00` | `43.7 min` |
| #12 | `c2_5type_wta_perm` | `5type` | `ro4_wta` | `full_perm` | `0.2615` | `0.2715` | `0.2710` | `0.252 / 0.278 / 0.283` | `0.1456` | `0.00` | `48.1 min` |

> **跨代对照**：前序带 `16³` MAC NS 3D 流体与拼图发育的 [V10-A `meta4i_v3`](../05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) 在同一 `ep3_a4` 360 代口径下得分为 `v10a_ga = 0.2986`、`v10a_wb = 0.2917`（且单臂耗时 ~1–2 小时）。本专题彻底去掉 3D 流体后，前 5 臂（`0.3033–0.3109`）全部超越 `V10-A`，且单臂耗时压缩至 `24.6–34.3 min`。

---

### 6.2 全 12 臂因果与细胞类型消融差值表（`MIX-2400` 配对 $\Delta$ 及显著性）

| 实验臂 | `no_plast` | `shuf_rew` | `omit_sens` | `euclid_topo` | **`freeze_mid_plast`** | `omit_ctx` | `omit_cue1` | 非 Drive 细胞单敲 (`mul/gate/inh/mod`) | `tax_neg005` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `c1_5type_ro4_perm` | `-0.0584` (`4e-6`) | `-0.0747` (`8e-6`) | `-0.3097` (`0.0000`) | `-0.0558` (`2e-6`) | **`-0.0603` (`6e-6`)** | `-0.0019` (`p=0.82`) | `-0.0081` (`p=0.13`) | `mul: -0.0097 (p=0.27)`，余 `0.0` | `-0.0089` (`p=0.21`) |
| `b4_mod_ro4` | `-0.0603` (`2e-6`) | `-0.0548` (`1.1e-5`) | `-0.3097` (`0.0000`) | `-0.0580` (`2e-6`) | **`-0.0462` (`2e-6`)** | `+0.0072` (`p=0.23`) | `-0.0120` (`p=0.20`) | 全部 `0.0000` | `-0.0025` (`p=0.77`) |
| `b3_mul_ro4` | `-0.0606` (`2e-6`) | `-0.0494` (`4.0e-4`) | `-0.3087` (`0.0000`) | `-0.0571` (`6e-6`) | **`-0.0446` (`8e-6`)** | `+0.0096` (`p=0.23`) | `-0.0097` (`p=0.22`) | `mul: -0.0059 (p=0.37)`，余 `0.0` | `-0.0040` (`p=0.59`) |
| `b1_inhib_ro4` | `-0.0536` (`2e-6`) | `-0.0569` (`4e-6`) | `-0.3078` (`0.0000`) | `-0.0519` (`4e-6`) | **`-0.0514` (`4e-6`)** | `-0.0054` (`p=0.42`) | `-0.0063` (`p=0.47`) | 全部 `0.0000` | `+0.0023` (`p=0.75`) |
| `a2_5type_ro4` | `-0.0624` (`1.1e-5`) | `-0.0609` (`9.0e-5`) | `-0.3085` (`0.0000`) | `-0.0583` (`1.7e-4`) | **`-0.0484` (`1.8e-4`)** | `-0.0029` (`p=0.68`) | `-0.0109` (`p=0.26`) | 全部 `0.0000`（见 6.3 死角隔离） | `-0.0068` (`p=0.56`) |
| `a1_drive_ro4` | `-0.0543` (`2e-6`) | `-0.0498` (`4e-6`) | `-0.2958` (`0.0000`) | `-0.0487` (`4e-6`) | **`-0.0423` (`3.1e-5`)** | `+0.0073` (`p=0.15`) | `+0.0017` (`p=0.78`) | 全部 `0.0000` | `+0.0040` (`p=0.51`) |
| `a3_drive_ro2` | `-0.0558` (`1.6e-4`) | `-0.0578` (`1.3e-3`) | `-0.3045` (`0.0000`) | `-0.0219` (`0.016`) | **`-0.0978` (`4e-6`)** | `-0.0057` (`p=0.44`) | `-0.0015` (`p=0.79`) | 全部 `0.0000` | `-0.0028` (`p=0.74`) |
| `a6_5type_wta` | `-0.0381` (`6e-6`) | `-0.0391` (`5.6e-4`) | `-0.2918` (`0.0000`) | `-0.0374` (`6.1e-5`) | **`-0.0298` (`2.3e-4`)** | `+0.0034` (`p=0.59`) | `+0.0029` (`p=0.64`) | `mod: -0.0003`，余 `0.0000` | `-0.0097` (`p=0.27`) |
| `a5_drive_wta` | `-0.0295` (`1.1e-3`) | `-0.0411` (`5.7e-5`) | `-0.2809` (`0.0000`) | `-0.0247` (`1.0e-3`) | **`-0.0294` (`1.8e-3`)** | `-0.0059` (`p=0.34`) | `-0.0002` (`p=0.97`) | 全部 `0.0000` | `-0.0014` (`p=0.83`) |
| `b2_gate_ro4` | `-0.0321` (`0.011`) | `-0.0245` (`4.6e-3`) | `-0.2867` (`0.0000`) | `-0.0008` (`0.941`) | **`-0.0321` (`0.011`)** | `+0.0025` (`p=0.62`) | `-0.0205` (`p=0.025`) | 全部 `0.0000` | `+0.0000` (`p=1.00`) |
| `a4_5type_ro2` | `-0.0342` (`0.024`) | `-0.0238` (`0.053`) | `-0.2754` (`0.0000`) | `-0.0130` (`0.161`) | **`-0.0342` (`0.024`)** | `+0.0046` (`p=0.57`) | `+0.0029` (`p=0.79`) | 全部 `0.0000` | `-0.0029` (`p=0.31`) |
| `c2_5type_wta_perm` | `-0.0250` (`5.8e-4`) | `-0.0282` (`5.0e-5`) | `-0.2742` (`0.0000`) | `-0.0241` (`7.2e-4`) | **`-0.0247` (`1.2e-4`)** | `-0.0043` (`p=0.53`) | `+0.0009` (`p=0.90`) | `gate: -0.0053 (p=0.33)`，余 `0.0` | `+0.0000` (`p=1.00`) |

---

### 6.3 细胞分化比例、核心解码参数与 `S -> M` 有效通路取证审计

下表逐一列出 9 个允许非 `Drive` 细胞实验臂（及纯 `Drive` 基线 `a1`）的最终演化参数、`node_frac` 与通过图可达性分析（`birth_seed = 12345`、要求接收端沿 `Drive` 边从左壁可达且可达右壁运动口）核实的**真实在岗非 `Drive` 节点与活跃边数**：

| 实验臂 | $D_b$ / $\lambda_u$ / $\eta_w$ / $\beta_{\text{glob}}$ | 表面 `node_frac` `[Drv, Mul, Gat, Inh, Mod]` | 有效 `S -> M` 活跃中层节点 | 真实在岗非 `Drive` 节点（及活跃 `S -> M` 边） | 真实结构判读 |
|---|---|---|---:|---|---|
| `a1_drive_ro4` | `10 / 1.00 / 0.045 / +0.95` | `[1.000, 0, 0, 0, 0]` | — | 纯 `Drive` 基线 | 基准对照组 |
| **`a2_5type_ro4`** | `3 / 0.95 / 0.448 / +0.63` | `[0.308, 0.692, 0, 0, 0]` | `174 / 768` | **`0` 颗（`0` 条活跃 `Mul` 边！）** | **空间死角隔离**：530 颗 `Mul` 全被挤到 $x \in [0.000, 0.061]$ 死角，`drvReachS = 0`，实为 `174` 颗纯 `Drive` 在干活 |
| **`a6_5type_wta`** | `3 / 0.98 / 0.492 / +0.24` | `[0.508, 0.428, 0, 0, 0.065]` | `182 / 768` | **`0` 颗（`0` 条活跃 `Mul/Mod` 边！）** | **空间死角隔离**：332 颗 `Mul` + 48 颗 `Mod` 全被挤在 $x \in [0.053, 0.074]$ 死角，`drvReachS = 0` |
| `a4_5type_ro2` | `4 / 1.00 / 1.1e-5 / -1.22` | `[1.000, 0, 0, 0, 0]` | — | `0` 颗 | **直接灭绝**：退回 100% 纯 `Drive` |
| `b1_inhib_ro4` | `5 / 0.99 / 6.1e-6 / +0.43` | `[1.000, 0, 0, 0, 0]` | — | `0` 颗 | **直接灭绝**：`Inhib` 归零，退回 100% 纯 `Drive` |
| `b2_gate_ro4` | `4 / 1.00 / 0.442 / -6.38` | `[1.000, 0, 0, 0, 0]` | — | `0` 颗 | **直接灭绝**：`Gate` 归零，退回 100% 纯 `Drive` |
| **`b3_mul_ro4`** | `3 / 1.00 / 0.314 / +0.89` | `[0.268, 0.732, 0, 0, 0]` | `167 / 768` | **`9` 颗 `Mul`（`179` 条活跃 `Mul` 边）** | 559 颗 `Mul` 中 549 颗死角隔离，仅 9 颗在岗（单敲 `-0.0059, p=0.37` 不显著） |
| `b4_mod_ro4` | `3 / 0.99 / 0.120 / +0.20` | `[1.000, 0, 0, 0, 0]` | — | `0` 颗 | **直接灭绝**：`Mod` 归零，退回 100% 纯 `Drive` |
| **`c1_5type_ro4_perm`** | `5 / 0.21 / 1.85 / +1.53` | `[0.993, 0.007, 0, 0, 0]` | **`729 / 768`** | **`6` 颗 `Mul`（`105` 条活跃 `Mul` 边）** | **唯一未塌缩全脑活跃（95% 节点在岗）**，6 颗 `Mul` 全在岗（单敲 `-0.0097, p=0.27` 未达显著） |
| **`c2_5type_wta_perm`** | `3 / 1.00 / 5.5e-3 / +9.80` | `[0.891, 0, 0.109, 0, 0]` | `180 / 768` | **`14` 颗 `Gate`（`30` 条活跃 `Gate` 边）** | 仅 14 颗 `Gate` 在岗（单敲 `-0.0053, p=0.33` 未达显著） |

---

### 6.4 Top-3 扩展加试（`mirror_a4` / `mirror_b4` 内部 SNR / 跨规模缩放）

| 实验臂 | `mirror_a4` 零样本迁移 (`era0 / era1 / post / no_plast`) | `mirror_b4` 准确率 (`no_plast`) | `mirror_b4` 内部信号诊断 (`internal_SNR` / `u_SNR` / `W_SNR` / `dW_SNR`) | 跨脑规模缩放 `N = 384 / 768 / 1152`（死输出均 `0.00`） |
|---|---|---|---|---|
| **`c1_5type_ro4_perm`** | **`0.3973`** (`0.442 / 0.452 / 0.384` / `no_pl=0.2480`, `omit=0.0`) | `0.2500` (`0.2507`) | `3.083× (+4.89 dB)` / `2.524×` / `0.782×` / `0.811×` | **`0.3045 / 0.3109 / 0.3055`**（降幅 $\le 0.64\text{ pp}$） |
| **`b4_mod_ro4`** | `0.3005` (`0.407 / 0.377 / 0.298` / `no_pl=0.2535`, `omit=0.0`) | `0.2514` (`0.2501`) | `8.157× (+9.12 dB)` / `4.306×` / `0.831×` / `0.966×` | `0.2895 / 0.3078 / 0.2968` |
| **`b3_mul_ro4`** | `0.3268` (`0.411 / 0.363 / 0.308` / `no_pl=0.2426`, `omit=0.0`) | `0.2531` (`0.2505`) | **`10.668× (+10.28 dB)`** / **`19.406× (+12.88 dB)`** / **`3.619×`** / `1.162×` | `0.2993 / 0.3069 / 0.2949` |

---

## 7. 诚实科学诊断与下一步方向（V1 启示）

1. **正面确立——无流体稀疏有向图完胜 3D 流体且真靠中间层可塑性干活**：  
   去掉 3D MAC NS 流场后，纯有向图 Top-5 全部跑出 `0.3033–0.3109`（超 V10-A `0.2986`）且训练快 `2–4×`；全部高分臂的 `freeze_mid_plast` 实打实跌掉 `-4.23 pp .. -9.78 pp (p <= 1.8e-4)`、`euclid_topo` 跌掉 `-4.87 pp .. -5.83 pp (p <= 1.7e-4)`、`c1_5type_ro4_perm` 在未训练过的 `mirror_a4` 零样本打到 **`39.73%`** 且跨 `N ∈ {384, 768, 1152}` 几乎无掉分（`0.3045–0.3109`），**证实 425D 拼图发育 + 中间层局部学习已完全脱离“表层读出拐杖”与流体依赖**。
2. **读出格局落锤——直接读出 `ro4_direct` 明显优于 `ro2_sign` 与 `ro4_wta`**：  
   榜单前 6 名清一色为 `ro4_direct`（`0.2955–0.3109`），且收敛最快；`ro4_wta`（`0.2715–0.2915`）因 Gumbel 采样噪声稀释早期梯度信号、收敛慢且掉分 `1–4 pp`。
3. **5 类神经元的残酷真相——“槽位零和竞争 + 冻结 Mod 传出”逼迫进化灭绝或隔离非 `Drive` 细胞**：  
   表面上 `a2`（69.2% `Mul`）、`a6`（42.8% `Mul` + 6.5% `Mod`）保留了非 `Drive` 类型，但图可达性取证揭示：**这些节点全部被进化塞进了 $x < 0.075$ 毫无 `Drive` 驱动的死角（`0` 条活跃 `S -> M` 边）**；而 `b1/b2/b4/a4` 则干脆把 `Inhib / Gate / Mod` 彻底灭绝成 100% `Drive`。仅有 `c1`（6 颗 `Mul`）、`b3`（9 颗活跃 `Mul`）与 `c2`（14 颗 `Gate`）有少量非 `Drive` 细胞在岗，且单敲均未达统计显著（$p \ge 0.27$）。两大物理根因清晰可见：
   - **固定入度 $K_{\text{in}} = 12$ 下的前向驱动挤占**：非 `Drive` 细胞本身不产出 $z^{\text{drv}}$，一旦与 `Drive` 同池抢夺 12 条入边，极易打断下游驱动链形成自我锁死的“零驱动死区”（令 `a2/a6/b3/c2` 全脑有效规模从 768 骤缩至仅 `167–182` 颗，唯独没掉进死角的 `c1` 保持 `729/768` 活跃并拿全场第一）；
   - **`Mod` 固定随机反馈无法追踪逐世界置换的 `perm_out`**：`Mod` 的 $W^{\text{mod}}$ 与出边在成年期均被冻结，当动作语义随世界/时代翻面时，固定 `Mod` 投影极易给出反号信用信号，进化只好直接灭绝 `Mod`、仅靠全局 $\beta_{\text{glob}}$。
4. **固定器官区（`typed`）为何未显著胜过全洗牌（`full_perm`）**：  
   全部 12 臂的 **`omit_ctx` 均无统计显著跌幅（`-0.59 pp .. +0.96 pp, p = 0.15..0.82`）**——既然 12 臂压根都没学会利用 `CTX` 脉冲区分三个情节，把 `CTX` 独立划为固定空间器官区自然无法产生区分收益。
5. **真正的最终瓶颈已彻底剥离干净（非线性跨时序信用分配）**：  
   `mirror_b4` 加试给出了一锤定音的诊断：虽然 3 支冠军的内部信号已清晰穿透到中层（`internal_SNR = +4.89 .. +10.28 dB`，`b3_mul_ro4` 的 `u_SNR` 甚至达 `+12.88 dB`、`W_SNR = 3.62×`），但 `mirror_b4` 行为准确率仍是纯随机 **`25.0%–25.3%`**，且 `ep3_a4` 的 `omit_ctx ≈ 0`、`omit_cue1 ≈ -0.008`、`minEp = 5%–14%`。这证明瓶颈**已不再是信号衰减、流场、读出或 GA**，而是单纯的两体相关资格迹 $e \mathrel{+}= h_j h_i / D$ 叠加全局标量奖惩 $\delta$，无法解开跨多拍条件绑定（`CTX × CUE1 × CUE2`）与延迟异或的符号冲突。下一代 **`06-celltype-graph` V1** 的破局方向明确指向：（a）解除非 `Drive` 细胞与 `Drive` 的前向槽位死锁（例如双通道同体调制或保证基础驱动连通）；（b）允许 `Mod` 或局部信用通路在成年期自适应在线学习而非冻结随机投影；（c）将两体相关迹升级为可区分条件上下文的门控/三体可塑性。

---

## 8. 精确复现命令

```powershell
# 1. 运行本专题 12 项纯 CPU 离线回归单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v0.py

# 2. 本地 RTX 4060 Ti (sm_89) 执行 Stage 0 全量 18 核 0B spill 与 43 案对齐预检
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v0

# 3. 打包 Colab gpu-g4 最小自包含代码包
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v0

# 4. 在 Colab gpu-g4 (sm_120) 上运行完整 12 臂 360 代队列 + Top-3 扩展加试（历史归档位于 data/celltype-graph/v0_g4_runs/）
python3 -uB -m experiments.evo run --preset v0 --runs-dir data/celltype-graph/v0_g4_runs

# 5. 从已有运行目录离线重算汇总榜单（亦可使用正交参数 --brain celltype_v0 --world ep3_a4 --op meta4i_v3）
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v0 --runs-dir data/celltype-graph/v0_g4_runs
```
