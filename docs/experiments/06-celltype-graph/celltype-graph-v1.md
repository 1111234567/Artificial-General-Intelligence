# 实验 `celltype-graph-v1`：严格 Dale 正负权真分家、独立类型基础参数与三路激活平台对照（`BiTanh` / `PosTanh` / `LIF`）

> **实验代号**：`celltype-graph-v1`（专题 `06-celltype-graph` V1；10 臂受控矩阵 `G1 / G2 / G3`，`world = ep3_a4`，`input_mode = pulse`，统一直接读出 `ro4_direct`）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v1`，即 `--brain celltype_v1 --world ep3_a4 --op meta4i_v3`）。  
> **当前状态**：**已完成 `455D` 零拐杖纯 FP32 模型、零溢出融合发育核 `v1_develop_wire_fused` 与双缓冲滚动核提速、12 项离线 CPU 单测、双卡（Colab `gpu-g4` `RTX PRO 6000 Blackwell sm_120` 与本机 `RTX 4060 Ti sm_89`）Stage 0 全量零溢出与对齐预检，以及 Colab `gpu-g4` 上 `360` 代 × `10` 臂 + Top-3 扩展加试（`mirror_a4`、`mirror_b4` 内部 SNR、`N ∈ {384, 768, 1152}` 零样本扩脑）全量盲测与本机 SHA-256 归档（`2026-12-14`）**。

---

## 1. 研究动机与零拐杖物理原则

在 [V0 12 臂盲测与图/活体动力学取证](celltype-graph-v0.md) 收官后，两项决定性实测证据直接锁定了 V0 卡在 `30%–31%` 的物理病灶：
1. **删掉“0 左侧平线”导致无静止平台、全脑混沌与负负得正假关联**：双向 `tanh` 在 $u = 0$ 处斜率最大（`a_act` 演化至 `2.6–81.9`），实测 V0 冠军活跃节点 `96%–98%` 每拍全亮（`b4` 达 `91%` 拍死在 `±1`），抹除 `CTX` 后 `READY` 拍隐状态相对变化达 `1.09–1.82`（接近随机向量间距 $\sqrt{2}$），工作记忆的“局部激活流”被混沌彻底搅碎；同时 `(-)*(-)` 假关联占到活跃边对的 `22%–30%`，150 拍内全脑 `95%` 边被覆写。
2. **V0 的 5 类神经元结构上并未真正分开**：
   - `Drive` 自身同时允许正负权重，独自包办了兴奋与抑制，导致 `Inhib`（除性缩放）冗余且与 `Mul` 功能撞车而被进化灭绝；
   - 全部 5 类细胞共享同一组 `bg6` 基础参数，无法天生分化出不同的时间常数、增益与学习率；
   - `Mod` 被人为踢出前向循环且成年期全冻结（还带有一条全局 `W_mod_in` 远距捷径），成为无法追踪跨世界动作置换的残缺细胞。

本版 **V1** 严守**零拐杖、双记忆解耦**原则（绝不加长程捷径、绝不硬划槽位配额、绝不加 `u_bar` / `h_bar` / RMS 稳态补丁或权重镜像）：
- **工作记忆 = 严格局部三维空间中的激活流动**（坚持接收端 `32 选 12` 纯近邻局部拓扑、零自环、零 `S -> M` 直连、零 `W_mod_in` 全局捷径）；
- **长期记忆 = 留在突触参数 $W$ 里的结构**，靠“静止零平台”天然隔离静默子网、保护未激活记忆免被覆写；
- **细胞类型物理真分家**：按严格 Dale 原则将兴奋主干 `Exc`（纯非负权 $W \ge 0$）与抑制刹车 `Inhib`（纯非负权减性抑制 $-W h$）彻底拆开，让物理规律本身逼出 E/I 稳定共存；为 5 类细胞及运动端各配独立 6D 基础参数；撤除对 `Mod` 的人为阉割与冻结，使其成为完整可塑的局部神经元；
- **三路激活平台头对头对照**：在同一套真分家底盘上仅改变激活与脉冲 2 行方程，正面比较 **`BiTanh`**（V0 双向对照）、**`PosTanh`**（单边 `max(0, tanh)` 0 左侧平线）与 **`LIF`**（`{0, 1}` 阈值脉冲 + 硬复位 + STDP 突触前迹），并单因子对照**状态积迹 vs 差分赫布迹（`Δh_j * h_i`）**及 **`typed` 固定器官区 vs `full_perm` 全洗牌**。

---

## 2. 代码模块与文件映射

本专题全部源码与单测已全量迁入三层正交平台 [experiments/evo/](../../../experiments/evo/README.md)（世界流复用 [pulse_worlds.py](../../../experiments/evo/worlds/pulse_worlds.py)，外环复用 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py)）：

| 模块定位 | 路径 | 职责说明 |
|---|---|---|
| **V1 核心模型、455D 发育器、世界流与 `meta4i_v3` 驱动** | [celltype_v1.py](../../../experiments/evo/brains/celltype_v1.py) | 实现 `455D` 七块拼图基因组（`5×6D` 类型独立基础参数 + `6D` 运动基础参数 + `canonicalize_nuclei_by_x`）、严格 Dale E/I 发育、`BiTanh / PosTanh / LIF` 与 `state / diff` 迹纯 FP32 参考滚动、12 项配对因果消融与活体动力学/可达性取证 |
| **V1 纯 FP32 零依赖 NVRTC CUDA 内核** | [celltype_v1_kernel.py](../../../experiments/evo/brains/celltype_v1_kernel.py) | 零外部依赖（`ctypes` 直调 `nvrtc` + `nvcuda`）、严格 IEEE-754 FP32（`allow_tf32=False`、`--fmad=false`）、原子 SHA-256 `.cubin` 缓存；包含融合拓扑发育核 `v1_develop_wire_fused`（warp-per-node `32-NN + 4 路 f_wire + Top-12`）与双缓冲 `v1_rollout_chunk`（支持 `NO_ABL / TWO_TYPE` 特化、无分支 5 类累加及 `BiTanh / PosTanh / LIF × state/diff × N_mid∈{192,384,768,1152}`），强制 `local_spill_bytes == 0` 门禁 |
| **V1 统一 CLI 打包、预检与 10 臂队列编排器** | [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py) | 通过 `python -m experiments.evo <subcmd> --preset v1` 实现 `pack`、`preflight`（Stage 0 全激活模式零溢出/对齐/不变量硬门禁）、`run`（10 臂断点续跑队列 + Top-3 扩展加试 `mirror_a4 / mirror_b4 SNR / N={384,768,1152}` + 统一榜单）与 `summary` |
| **V1 CPU 离线回归单测** | [test_brain_v1.py](../../../experiments/evo/tests/test_brain_v1.py) | 覆盖 `455D` 维数/零退化/规范排序、严格 Dale 正负权约束、完整可塑局部 `Mod`、`BiTanh / PosTanh / LIF` 暗室归零与 `dual_perm == 0.0`、`tax_neg005`、差分赫布迹、动态扩脑、`meta4i_v3` 仿射不变性与 10 臂编排辅助 |

---

## 3. 完整数学公式体系（100% 对齐 `celltype_v1.py` 与 `celltype_v1_kernel.py`）

### 3.1 严格局部 3D 几何、5 类独立参数与 Dale 发育

总节点 $N_{\text{src}} = P + N_{\text{mid}} + A$，其中感官左壁 $P = 16$（`typed`：`0..9` 观测器官区内洗牌、`10..15` 上下文器官区内洗牌；`full_perm`：全 16 口随机洗牌）、默认中层 $N_{\text{mid}} = 768$（动态支持任意 $N_{\text{mid}} \ge 32$）、右壁运动口固定 $A = 4$（`ro4_direct`），组织节点 $N_{\text{tis}} = N_{\text{mid}} + 4$。

1. **中层 5 类离散分化与全类型独立基础参数**：
   经 4 个按 $\mu_{k,x}$ 规范排序（`canonicalize_nuclei_by_x`）的 3D 高斯核团计算 5 维 RBF 归属 $\boldsymbol{\pi}_n$，拼接节点破缺噪声 $\xi_n \sim \mathcal{N}(0,1)$ 经 $g_{\text{cell}}$（`6 -> 6 (tanh) -> 3 (tanh)`）生成 3 维细胞身份 $\mathbf{z}_n \in (-1, 1)^3$，确定中层节点类型 $c_n \in \{0:\text{Exc},\; 1:\text{Inhib},\; 2:\text{Mul},\; 3:\text{Gate},\; 4:\text{Mod}\}$：

$$
\mathbf{z}_n = \tanh\!\Bigl(W^{(2)}_{\text{cell}}\tanh\!\bigl(W^{(1)}_{\text{cell}}[\boldsymbol{\pi}_n;\; \xi_n] + \mathbf{b}^{(1)}_{\text{cell}}\bigr) + \mathbf{b}^{(2)}_{\text{cell}}\Bigr), \qquad c_n = \arg\max_{t \in \mathcal{T}_{\text{allow}}} \bigl(W_{\text{type}}\mathbf{z}_n + \mathbf{b}_{\text{type}}\bigr)_t
$$

   每类细胞自带各自独立的 6D 基础参数 $\text{type6}_t \in \mathbb{R}^6$（$t \in \{0..4\}$），右壁运动端自带独立的 $\text{mot6} \in \mathbb{R}^6$；核团空间调制 $\Delta\text{nuc6}_k$ 与细胞身份调制 $W_{\text{node}}\mathbf{z}_n$ 叠加在对应类型基底之上：

$$
\text{raw6}_j = \text{base6}_j + \sum_{k=0}^{3} \pi_{j,k+1}\,\Delta\text{nuc6}_k + W_{\text{node}}\,\mathbf{z}_j, \qquad \text{base6}_j = \begin{cases} \text{type6}_{c_j}, & j < N_{\text{mid}} \\ \text{mot6}, & j \ge N_{\text{mid}} \end{cases}
$$

   其中 6 项逐节点物理量解码为 $\sigma_{w0,j}=\exp(\operatorname{clip}(\text{raw6}_{j,0},-12,12))$、$a_{\text{act},j}=\exp(\operatorname{clip}(\text{raw6}_{j,1},-12,12))$、$\operatorname{logit}\lambda_{u,j}=\operatorname{clip}(\text{raw6}_{j,2},-15,15)$、$\eta_{w,j}=\exp(\operatorname{clip}(\text{raw6}_{j,3},-12,12))$、$\lambda_{e,\text{tick},j}=\sigma(\text{raw6}_{j,4})$、$\lambda_{w,j}=\sigma(\text{raw6}_{j,5})$。

2. **严格局部 `32 选 12` 接线与 Dale 符号约束（零长程捷径、零 `W_mod_in`）**：
   每个组织节点 $j \in \{P, \dots, N_{\text{src}}-1\}$ 仅从欧氏最近的 $K_{\text{cand}} = 32$ 个非自环、非 `S -> M` 直连源节点中，由 4 路并行 `10 -> 5 (tanh) -> 2` 接线小网 $f_{\text{wire}}^{(0..3)}(\mathbf{e}_{i \to j})$ 选出 Top-$K_{\text{in}} = 12$ 条局部入边，并打包 `nb_pk = (edge_kind << 12) | src_idx`（其中感官口 $i < P$ 与运动回流口 $i \ge P + N_{\text{mid}}$ 记为 `edge_kind = 5` 有符号驱动；中层源节点记为 `edge_kind = c_i ∈ {0..4}`）：

$$
W^{(0)}_{j,r} = \frac{\Delta\mu_{i_r \to j} + \sigma_{w0,j}\,\varepsilon_{j,r}}{\sqrt{12}}, \qquad W^{(0)}_{j,r} \leftarrow \bigl|W^{(0)}_{j,r}\bigr| \quad \text{若 } \text{edge\_kind}_{j,r} \in \{\text{Exc}(0),\; \text{Inhib}(1)\}
$$

   - **严格 Dale 分离**：中层 `Exc` 边权恒 $\ge 0$、中层 `Inhib` 边权恒 $\ge 0$ 且以负号汇入驱动；感官口 `S`（外部 $\pm 1$ 刺激，需 ON/OFF 对称接收）及运动传出回流 `M -> I`、以及 `Mul / Gate / Mod` 边允许有符号实权。

---

### 3.2 四路互不重叠前向整合与三路激活平台（`BiTanh` / `PosTanh` / `LIF`）

每个外拍 $k$ 展开 $D_b = \operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ 个微步（`pulse` 模式下仅 $\tau = 0$ 注入 $\mathbf{x}_k$）。对所有组织节点 $j \in \{0, \dots, N_{\text{tis}}-1\}$（含完整参与前向的 `Mod` 细胞；仅 `Mod` 的出边不进入前向电位）：

$$
z^{\text{drv}}_j = \sum_{\text{kind} = \text{Sens/Mot}} W_{j,r} h_{i_r} + \sum_{\text{kind} = \text{Exc}} W_{j,r} h_{i_r} - \sum_{\text{kind} = \text{Inhib}} W_{j,r} h_{i_r}
$$

$$
z^{\text{mul}}_j = \sum_{\text{kind} = \text{Mul}} W_{j,r} h_{i_r}, \qquad z^{\text{gate}}_j = \sum_{\text{kind} = \text{Gate}} W_{j,r} h_{i_r}
$$

$$
z^{\text{eff}}_j = \bigl(1 + \tanh(z^{\text{mul}}_j)\bigr)\, z^{\text{drv}}_j, \qquad \alpha_j = \sigma\!\bigl(\operatorname{logit}\lambda_{u,j} + z^{\text{gate}}_j\bigr)
$$

$$
u^{\text{pre}}_j = (1 - \alpha_j)\, u_j + \alpha_j\, z^{\text{eff}}_j
$$

三路激活对照（仅以下 2 行不同）：
- **模式 0：`BiTanh`（双向对照）**：
  $$u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \tanh\!\bigl(a_{\text{act},j}\, u_j^{+}\bigr), \qquad p_j^{+} = h_j^{+}$$
- **模式 1：`PosTanh`（单边 `0` 左侧平线）**：
  $$u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \max\!\bigl(0,\; \tanh(a_{\text{act},j}\, u_j^{+})\bigr), \qquad p_j^{+} = h_j^{+}$$
- **模式 2：`LIF`（`{0, 1}` 阈值脉冲 + 硬复位 + 1 行 STDP 前迹）**：
  - 中层节点（$j < N_{\text{mid}}$，归一化阈值 $\equiv 1.0$ 零新增参数）：
    $$h_j^{+} = \mathbb{I}\!\left[a_{\text{act},j}\, u^{\text{pre}}_j > 1.0\right] \in \{0, 1\}, \qquad u_j^{+} = (1 - h_j^{+})\, u^{\text{pre}}_j, \qquad p_j^{+} = (1 - \lambda_{\text{pre}})\, p_j + h_j^{+}$$
  - 右壁运动口（$j \ge N_{\text{mid}}$，非脉冲泄漏积分防平票）：
    $$u_j^{+} = u^{\text{pre}}_j, \qquad h_j^{+} = \max\!\bigl(0,\; \tanh(a_{\text{act},j}\, u_j^{+})\bigr), \qquad p_j^{+} = h_j^{+}$$
  - 感官左壁前迹（`LIF` 模式下对输入脉冲做同率指数拖尾，保留 $\pm 1$ 极性）：$p_{s}^{+} = (1 - \lambda_{\text{pre}})\, p_s + s_{\text{cur}}$（`BiTanh` / `PosTanh` 模式下直接 $p_s = s_{\text{cur}}$）。

---

### 3.3 资格迹对照（状态积 vs 差分赫布）、统一直接读出与完整可塑 `Mod`

1. **外拍解耦资格迹（全图含 `Mod` 全部边统一记账）**：
   每拍 $\tau = 0$ 先衰减 $(1 - \lambda_{e,\text{tick},j})$，每微步按 $1/D_b$ 累加：
   - 中层节点（$j < N_{\text{mid}}$）：
     $$\psi_j = \begin{cases} h_j^{+}, & \text{trace\_mode} = \text{state} \\ h_j^{+} - h_j, & \text{trace\_mode} = \text{diff（零新增参差分赫布）} \end{cases}, \qquad e_{j,r} \mathrel{+}= \frac{1}{D_b}\, \psi_j\, p_{i_r}^{\text{prev}}$$
   - 运动节点（$j \ge N_{\text{mid}}$，因结算信用 $L_m = \delta d_{M,m}$ 已自带零和符号对比，且保证 `PosTanh / LIF` 在 $u_m \le 0$ 时不失明）：
     $$e_{j,r} \mathrel{+}= \frac{1}{D_b}\, p_{i_r}^{\text{prev}}$$

2. **统一 `ro4_direct` 读出、完整局部可塑 `Mod` 与 Dale 权更新**：
   微步结束后读取右壁 $\mathbf{u}_M \in \mathbb{R}^4$，若 $\max_m |u_{M,m}| = 0$、存在非有限值、或最大值出现平票（`tie_cnt != 1`，保证无条件严格 $M_4$ 置换等变）则判哑火 `act = -1`（严格零暗自激）；否则取唯一最大值 $a = \arg\max_m u_{M,m}$、$d_{M,m} = \mathbb{I}[m=a] - 0.25$。仅在提交结算拍更新：

$$
\delta = \tanh\!\bigl(\kappa_\delta (r - \bar{r})\bigr), \qquad \bar{r}^{+} = (1 - \lambda_r)\,\bar{r} + \lambda_r\, r
$$

$$
z^{\text{mod}}_j = \sum_{\text{kind}=\text{Mod}} W_{j,r}\, p_{i_r}, \qquad L_j = \begin{cases} \delta\,\bigl(\beta_{\text{glob}} + \tanh(z^{\text{mod}}_j)\bigr), & j < N_{\text{mid}} \\ \delta\, d_{M, j - N_{\text{mid}}}, & j \ge N_{\text{mid}} \end{cases}
$$

$$
W_{j,r}^{+} = \bigl(1 - \lambda_{w,j}\, \rho_j^2\bigr)\, W_{j,r} + \eta_{w,j}\,\tanh\!\bigl(L_j\, e_{j,r}\bigr), \qquad \rho_j = \begin{cases} h_j^{+}, & j < N_{\text{mid}} \\ \tanh(a_{\text{act},j} u_j^{+}), & j \ge N_{\text{mid}} \end{cases}
$$

   更新后仅对中层 `Exc` 与 `Inhib` 边执行 Dale 非负投影 $W_{j,r}^{+} \leftarrow \max(0, W_{j,r}^{+})$；`Mod` 自身入边与出边全部参与在线学习，无任何成年期冻结或全局捷径。

---

## 4. `455D` 全维七块拼图基因组解码表

总维 `V1_DIM = 455`，划分 `7` 个功能块；`meta4i_v3` 对 `Block 2..6` 实行整块保护杂交与 `ga_de_step_v3` 保护，全维零人工盒式截断（通过将 `meta4i_v3` 杂交外推系数由发散区 `BLX-0.50` 修正至临界值 $\alpha_c = \frac{\sqrt{3}-1}{2} \approx 0.366$ 以下的 **`BLX-0.30`**，从数学根源彻底切断 `BLX × FP-Diversity` 在空核团/饱和中性维度上的指数爆冲）：

| 块编号 | 基因下标 | 维数 | 名称与符号 | 解码映射 | 广域 LHS 初始散播区间（gen 0 后无硬限） |
|---|---|---|---|---|---|
| **Block 0** | `0` | `1` | 微步深 $D_b$ (`d_ticks`) | $\operatorname{clip}(\operatorname{round}(\exp(g_0)), 1, 48)$ | $[\ln 2,\; \ln 48] \to [2, 48]$ |
| **Block 0** | `1..5` | `5` | 全局标量：$\lambda_r, \kappa_\delta, \beta_{\text{glob}}, \gamma_d, \lambda_{\text{pre}}$ | `sigmoid, exp, id, exp, sigmoid` | `[-4.5,1], [-2,2.5], [-2,3], [-1,1.5], [-2.5,2.5]` |
| **Block 0** | `6..35` | `5 × 6 = 30` | **5 类细胞各自独立 6D 基础参数** `type6[0..4]`（顺序：`Exc, Inhib, Mul, Gate, Mod`；每类含 $\sigma_{w0}, a_{\text{act}}, \operatorname{logit}\lambda_u, \eta_w, \lambda_{e,\text{tick}}, \lambda_w$） | `exp, exp, id, exp, sigmoid, sigmoid` | `[-1.5,2.0], [-1.5,2.5], [-3,3], [-5.5,1.5], [-4,4], [-7,1]` |
| **Block 0** | `36..41` | `6` | **运动端独立 6D 基础参数** `mot6`（同上 6 项） | `exp, exp, id, exp, sigmoid, sigmoid` | 同 `type6` |
| **Block 1** | `42..85` | `4 × 11 = 44` | 4 个 3D 高斯核团（`canonicalize_nuclei_by_x` 排序）：$\mu_{x,y,z}$(`3D`)、$\log\sigma_k$(`1D`)、$g_{\text{mix},k}$(`1D`)、空间差分 $\Delta\text{nuc6}_k$(`6D`) | $\sigma(\mu), \exp(\log\sigma), \exp(g_{\text{mix}})$, 差分叠加至 `base6` | $\mu:[-2.5,2.5]$、$\log\sigma:[-2.8,-0.5]$、$g_{\text{mix}}:[-2.5,2.0]$、$\Delta\text{nuc6}:[-1.0,1.0]$ |
| **Block 2** | `86..148` | `63` | 细胞分化微网 $g_{\text{cell}}$：`6 -> 6 (tanh) -> 3 (tanh)` | 恒等权重 | `W: [-1.5,1.5]`、`b: [-0.75,0.75]` |
| **Block 2** | `149..166` | `18` | 节点 6 参线性调制矩阵 $W_{\text{node}} \in \mathbb{R}^{6 \times 3}$ | 恒等，叠加至 `raw6` | `[-0.6, 0.6]` |
| **Block 2** | `167..186` | `20` | 5 类分化头 $W_{\text{type}}(5\times 3)=15$ + $b_{\text{type}}(5)$ | 恒等，掩码 `argmax` | `W_type:[-1.5,1.5]`、`b_type[0,1]:[-0.5,1.5]`、`b_type[2..4]:[-1,1]` |
| **Blocks 3..6** | `187..454` | `4 × 67 = 268` | 4 路并行接线小网 $f_{\text{wire}}^{(0..3)}$：`10 -> 5 (tanh) -> 2` | 4 路相加得 $(\Delta a, \Delta\mu)$ | `W1:[-1.2,1.2]`、`b1/W2_a:[-0.6,0.6]`、`W2_mu:[-0.3,0.3]`、`b2:[-0.15,0.15]` |

---

## 5. 10 臂受控实验矩阵与内置取证指标

所有 10 臂统一使用 `ep3_a4` 脉冲、`ro4_direct` 直接读出、`N_mid = 768`、`K_in = 12` 严格局部连接、`meta4i_v3`（`pop = 192, n_dev = 4, era = 2400, evo_gens = 360, seed = 0`），并在 10 臂收官后自动对 `MIX-2400` Top-3 执行 `mirror_a4`、`mirror_b4` 内部 SNR 与 $N_{\text{mid}} \in \{384, 768, 1152\}$ 零样本跨脑缩放加试：

| 分组 | 臂名 | 激活模式 | 允许细胞类型 | 资格迹 | 端口模式 | 核心受控问题 |
|---|---|---|---|---|---|---|
| **G1（2 类 Dale E/I 三路对打）** | `v1_bitanh_ei` | `bitanh` | `Exc + Inhib` | `state` | `typed` | 严格 Dale E/I + 独立类型参数下的双向 `tanh` 基线 |
| | `v1_postanh_ei` | **`postanh`** | `Exc + Inhib` | `state` | `typed` | 单因子测 **0 左侧平线 (`max(0, tanh)`)** 净增益 |
| | `v1_lif_ei` | **`lif`** | `Exc + Inhib` | `state` | `typed` | 单因子测 **LIF `{0,1}` 阈值脉冲 + 硬复位** 净增益 |
| **G2（完整 5 类真分家三路对打）** | `v1_bitanh_5type` | `bitanh` | 全部 5 类 | `state` | `typed` | 5 类真分家 + 双向 `tanh` |
| | `v1_postanh_5type` | **`postanh`** | 全部 5 类 | `state` | `typed` | 主推候选甲：5 类真分家 + `PosTanh` 0 平台 |
| | `v1_lif_5type` | **`lif`** | 全部 5 类 | `state` | `typed` | 主推候选乙：5 类真分家 + `LIF {0,1}` |
| **G3（差分赫布迹与器官区对照）** | `v1_postanh_ei_diff` | `postanh` | `Exc + Inhib` | **`diff`** | `typed` | 单因子测差分赫布迹 `Δh_j * h_i` 净增益 |
| | `v1_postanh_5type_diff` | `postanh` | 全部 5 类 | **`diff`** | `typed` | 5 类真分家 + `PosTanh` + 差分赫布迹 |
| | `v1_postanh_5type_perm` | `postanh` | 全部 5 类 | `state` | `full_perm` | 测 `PosTanh` 下固定器官区 `typed` vs `full_perm` |
| | `v1_lif_5type_perm` | `lif` | 全部 5 类 | `state` | `full_perm` | 测 `LIF` 下固定器官区 `typed` vs `full_perm` |

每臂评测自动内置 12 项配对因果消融（`no_plast / shuf_rew / omit_sens / omit_ctx / omit_cue1 / euclid_topo / freeze_mid_plast / ablate_inhib / ablate_mul / ablate_gate / ablate_mod / tax_neg005`，逐世界匹配同 `[:abl_reps]` 基准算 $2^{20}$ 精确置换检验 $p_{\text{exact}}$）与**活体动力学/连通性取证**（`active_s2m_node_counts` 真实在岗各类型节点数、`alive_frac`、`firing_density`、`sat_frac`、`neg_neg_frac`、`dw_active_frac` 与 `ctx_ready_rel_diff`）。

### 5.2 双卡 Stage 0 零溢出硬门禁与零漂移内核提速实测

在正式 10 臂开跑前，本版完成了四项零数值漂移提速并经双卡全门禁验证：
- **零漂移融合发育核 `v1_develop_wire_fused`**：warp-per-node 片上位调排序 + 快速有序插入，将 `32-NN + 4 路 f_wire + Top-12` 融合进单核，并配合 `_compute_s_out_counts_fast`（消除 7M 次桶 0 原子冲突）、GPU 种子缓存与向量化重抽；在本机空载 RTX 4060 Ti 严格 A/B 下，发育耗时提速 **`21.00×`**（`154.3 -> 7.35 ms @ B=64`）；
- **双缓冲滚动核与类型特化**：`s_h[2][N_SRC]`（`LIF` 同步双缓冲 `s_p`）将每微步 `__syncthreads()` 由 `2` 减至 `1`，叠加无分支 5 类内循环与 `NO_ABL / TWO_TYPE` 编译期特化；本机空载 A/B 实测 5 类提速 **`1.28×–1.35×`**、2 类提速 **`1.96×–2.09×`**（同时实测否决了 `384` 线程 `2 blk/SM` 方案——5 类溢出 `72–88 B`、2 类慢 `34%–72%`）；
- **向量化 GA `dedup`**：[mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)（经 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py) 封装接入）以 `torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")` 替代 Python 双重循环，4 岛去重提速 **`5.35×`** 且严保顺序等价。

| GPU 平台 | 零溢出检查 (`20` 滚动核 + `dev_wire_fused`) | PyTorch vs CUDA 对齐 (`max_hit / max_diff`) | 6 组合不变量（暗室 / `dual_perm` / `tax_neg005`） | 预检耗时 |
|---|---|---|---|---|
| **Colab `gpu-g4` (`RTX PRO 6000 Blackwell sm_120`, 188 SMs, 95.0 GB)** | **全部 `spill = 0 B`**（`dev_wire_fused: 72 regs, 3 blk/SM`；`n384: 67–72 regs, 2 blk/SM`；`n768: 68–72 regs, 6.45/12.82 KB SMEM`；`n1152: 37–80 regs`） | `max_hit_diff = 0`，`max_diff = 9.537e-7` | `dark = 0.0`、`dp_hit = 0 / dp_h = 0.0 / dp_w = 0.0`、`max_tax_w = 9.239e-7` | `24.83 s` |
| **本机 `RTX 4060 Ti` (`sm_89`, 34 SMs, 8 GB)** | **全部 `spill = 0 B`**（`dev_wire_fused: 62 regs, 4 blk/SM`） | `max_hit_diff = 0`，`max_diff = 9.537e-7` | `dark = 0.0`、`dp_hit = 0 / dp_h = 0.0 / dp_w = 0.0` | `39.3 s` |

---

## 6. 全量 10 臂正式盲测结果、配对消融与健康度审计（Colab `gpu-g4`，总墙钟 `5,066.25 s` ≈ `1.41 h`）

全部 10 臂 × 360 代 + 12 项配对消融 + Top-3 扩展加试已于 Colab `gpu-g4` 一次收官（47 个核心运行产物 + `logs/stage0_preflight.log` + 归档包 `celltype_v1_g4_results.tar.gz` `2,809,526 B`，SHA-256 `c4f6dfe7c809dc3bbefd0ebab57b4fbce794e9e65d8e693cb34d2016d8ae35a5`，已完整校验归档至本机 `data/celltype-graph/v1_g4_runs/` 并即刻停机清零算力）。

### 6.1 10 臂主榜与分情节表现（按 `MIX-2400` 降序）

| 排名 | 实验臂 | 激活 | 允许类型 | 迹 | 端口区 | `MIX-1200` | **`MIX-2400`** | `Switch24` | `ep0 / ep1 / ep2` | `minEp` | 死输出 | 演化耗时 (`s/gen`) |
|---:|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **#1** | **`v1_bitanh_ei`** | `bitanh` | `Exc+Inhib` | `state` | `typed` | `0.3036` | **`0.3281`** | `0.3271` | `0.329 / 0.307 / 0.345` | **`0.2010`** | `0.00` | `5.6 min (0.92)` |
| **#2** | **`v1_bitanh_5type`** | `bitanh` | `5type` | `state` | `typed` | **`0.3135`** | **`0.3257`** | `0.3240` | `0.295 / 0.321 / 0.356` | `0.0388` | `0.00` | `7.8 min (1.29)` |
| **#3** | **`v1_postanh_5type_diff`** | `postanh` | `5type` | `diff` | `typed` | `0.2962` | **`0.3063`** | `0.3073` | `0.309 / 0.307 / 0.295` | `0.0922` | `0.00` | `8.3 min (1.38)` |
| **#4** | **`v1_postanh_ei_diff`** | `postanh` | `Exc+Inhib` | `diff` | `typed` | `0.2952` | **`0.3035`** | `0.3044` | `0.282 / 0.350 / 0.274` | `0.0652` | `0.00` | `6.0 min (0.99)` |
| #5 | `v1_postanh_5type` | `postanh` | `5type` | `state` | `typed` | `0.2825` | `0.2968` | `0.2986` | `0.282 / 0.343 / 0.260` | `0.0877` | `0.00` | `8.4 min (1.38)` |
| #6 | `v1_postanh_5type_perm` | `postanh` | `5type` | `state` | `full_perm` | `0.2847` | `0.2964` | `0.2951` | `0.278 / 0.316 / 0.293` | `0.0676` | `0.00` | `8.5 min (1.41)` |
| #7 | `v1_postanh_ei` | `postanh` | `Exc+Inhib` | `state` | `typed` | `0.2831` | `0.2946` | `0.2947` | `0.262 / 0.318 / 0.302` | `0.0938` | `0.00` | `6.2 min (1.01)` |
| #8 | `v1_lif_5type` | `lif` | `5type` | `state` | `typed` | `0.2468` | `0.2553` | `0.2571` | `0.257 / 0.251 / 0.257` | `0.2277` | `0.00` | `10.7 min (1.77)` |
| #9 | `v1_lif_ei` | `lif` | `Exc+Inhib` | `state` | `typed` | `0.2437` | `0.2497` | `0.2538` | `0.251 / 0.247 / 0.251` | `0.2231` | `0.00` | `6.3 min (1.03)` |
| #10 | `v1_lif_5type_perm` | `lif` | `5type` | `state` | `full_perm` | `0.2465` | `0.2467` | `0.2465` | `0.245 / 0.250 / 0.245` | `0.2207` | `0.00` | `14.9 min (2.46)` |

> **跨代对照**：相较前序无流体 [V0 冠军 `c1_5type_ro4_perm = 0.3109`](celltype-graph-v0.md) 与带 3D 流场 [V10-A `meta4i_v3 = 0.2986`](../05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md)，本版严格 Dale E/I 分家的 **`v1_bitanh_ei`** 将 `MIX-2400` 推至 **`0.3281`**（`+1.72 pp vs V0`、`+2.95 pp vs V10-A`），最弱情节下界 `minEp` 由 V0 的 `0.0594` 大幅拉升至 **`0.2010`**，且在 NVRTC 融合发育与双缓冲核提速后，单臂训练仅 `5.6–8.5 min`（较 V0 `24.6–55.3 min` 提速 `3.5×–6×`）。

---

### 6.2 全 10 臂 12 项配对因果消融差值表（`MIX-2400` 配对 $\Delta$ 及精确置换 $p_{\text{exact}}$）

| 实验臂 | `no_plast` | `shuf_rew` | `omit_sens` | `euclid_topo` | **`freeze_mid_plast`** | **`ablate_inhib`** | **`omit_ctx`** | `omit_cue1` | `mul / gate / mod` | `tax_neg005` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`v1_bitanh_ei`** | `-0.0721` (`2.0e-6`) | `-0.0769` (`2.0e-6`) | `-0.3203` (`2.0e-6`) | `-0.0464` (`2.4e-4`) | **`-0.0682` (`2.0e-6`)** | **`-0.0520` (`4.0e-6`)** | **`-0.0170` (`0.0271`)** | `-0.0042` (`0.39`) | 均为 `0.0` | `+0.0016` (`1.00`) |
| **`v1_bitanh_5type`** | `-0.0668` (`3.1e-5`) | `-0.0894` (`2.0e-6`) | `-0.3241` (`2.0e-6`) | `-0.0621` (`6.9e-4`) | **`-0.0617` (`1.3e-5`)** | `0.0000` (`1.00`) | `+0.0010` (`0.84`) | `+0.0037` (`0.16`) | 均为 `0.0` | `0.0000` (`1.00`) |
| **`v1_postanh_5type_diff`** | `-0.0509` (`1.8e-4`) | `-0.0511` (`8.0e-6`) | `-0.3027` (`2.0e-6`) | `-0.0275` (`1.1e-3`) | **`-0.0438` (`1.4e-3`)** | `0.0000` (`1.00`) | `+0.0057` (`0.29`) | `+0.0050` (`0.20`) | `gate:-0.0004 (0.64)`，余 `0.0` | `0.0000` (`1.00`) |
| **`v1_postanh_ei_diff`** | `-0.0524` (`3.3e-4`) | `-0.0376` (`2.5e-3`) | `-0.3040` (`2.0e-6`) | `-0.0456` (`1.1e-3`) | **`-0.0582` (`4.8e-4`)** | `0.0000` (`1.00`) | `-0.0002` (`0.91`) | `-0.0021` (`0.77`) | 均为 `0.0` | `0.0000` (`1.00`) |
| `v1_postanh_5type` | `-0.0477` (`2.9e-4`) | `-0.0275` (`2.9e-4`) | `-0.3013` (`2.0e-6`) | `-0.0375` (`4.8e-4`) | **`-0.0472` (`4.5e-4`)** | `0.0000` (`1.00`) | `-0.0066` (`0.0174`) | `-0.0049` (`0.22`) | 均为 `0.0` | `+0.0004` (`0.50`) |
| `v1_postanh_5type_perm` | `-0.0383` (`0.012`) | `-0.0510` (`5.7e-4`) | `-0.2972` (`2.0e-6`) | `+0.0075` (`0.18`) | **`-0.0520` (`1.8e-3`)** | `0.0000` (`1.00`) | `-0.0015` (`0.66`) | `+0.0027` (`0.47`) | 均为 `0.0` | `0.0000` (`1.00`) |
| `v1_postanh_ei` | `-0.0422` (`1.3e-4`) | `-0.0437` (`2.9e-5`) | `-0.2928` (`2.0e-6`) | `-0.0278` (`0.015`) | **`-0.0396` (`5.8e-4`)** | `0.0000` (`1.00`) | `-0.0019` (`0.49`) | `-0.0035` (`0.58`) | 均为 `0.0` | `0.0000` (`1.00`) |
| `v1_lif_5type` | `-0.0092` (`0.016`) | `-0.0087` (`0.043`) | `-0.2585` (`2.0e-6`) | `-0.0070` (`0.057`) | `+0.0003` (`0.92`) | `-0.0006` (`0.66`) | `-0.0022` (`0.25`) | `0.0000` (`1.00`) | `mul:-0.0012, gate:-0.0023` | `-0.0007` (`0.80`) |
| `v1_lif_ei` | `-0.0030` (`0.50`) | `-0.0009` (`0.85`) | `-0.2499` (`2.0e-6`) | `-0.0034` (`0.31`) | `-0.0010` (`0.63`) | `0.0000` (`1.00`) | `+0.0009` (`0.58`) | `0.0000` (`1.00`) | 均为 `0.0` | `+0.0002` (`0.63`) |
| `v1_lif_5type_perm` | `+0.0036` (`0.28`) | `+0.0041` (`0.45`) | `-0.2463` (`2.0e-6`) | `+0.0030` (`0.50`) | `-0.0001` (`0.75`) | `0.0000` (`1.00`) | `0.0000` (`1.00`) | `0.0000` (`1.00`) | 均为 `0.0` | `0.0000` (`1.00`) |

---

### 6.3 细胞真实在岗分布、活体动力学、基因趋势 (`BLX-0.30`) 与成体权重 $W(t)$ 健康度审计

遵循“演化复盘须同步核查基因变化趋势与成体权重 $W(t)$”规范，下表逐臂汇报最终解码标量、表面 `node_frac` 与 `S -> M` 真实在岗各类型节点数、活体动力学、第 360 代基因规模 `pmax / std`（验证 `BLX-0.30` 零截断彻底消除爆冲）及世界 `5201` 期末成体权重幅值（`|W0|max -> |Wa|max / med`）：

| 实验臂 | $D_b$ / $\beta_{\text{glob}}$ / `Exc(a, lu, eta)` | 真实在岗 `s2m [E,I,M,G,Mod]` (占 768) | `alive / fire / sat / negneg / ctxDiff` | `g360` 基因健康 (`pmax / std / g240→360`) | 成体权 `|W0|max → |Wa|max (med)` |
|---|---|---|---|---|---|
| **`v1_bitanh_ei`** | `5 / +2.94 / (1.99, 0.25, 0.051)` | **`[99, 93, 0, 0, 0]` (`192`)** | `0.285 / 0.285 / 0.066 / 0.370 / 0.995` | `pmax=26.9 / std=0.85`（`popM +0.035` 仍升） | **`1.90 → 1.69 (0.197)`** |
| **`v1_bitanh_5type`** | `4 / +4.50 / (0.18, 1.00, 0.490)` | `[217, 0, 0, 0, 0]` (`217`) | `0.285 / 0.273 / 0.000 / 0.445 / 0.263` | `pmax=27.4 / std=1.14`（`elite +0.043` 仍升） | **`0.98 → 0.94 (0.671)`** |
| **`v1_postanh_5type_diff`** | `7 / +1.99 / (9.75, 0.53, 0.144)` | `[219, 0, 0, 8, 2]` (`229`) | `0.300 / 0.300 / 0.278 / 0.000 / 0.000` | `pmax=33.7 / std=1.33` | **`2.79 → 1.96 (0.259)`** |
| **`v1_postanh_ei_diff`** | `4 / +6.06 / (6.29, 0.99, 1e-5)` | `[234, 0, 0, 0, 0]` (`234`) | `0.323 / 0.323 / 0.323 / 0.000 / 0.000` | `pmax=27.7 / std=1.23` | **`5.54 → 1.09 (0.274)`** |
| `v1_postanh_5type` | `7 / +0.73 / (2.44, 0.88, 0.007)` | `[725, 0, 0, 0, 0]` (`725`) | `1.000 / 1.000 / 1.000 / 0.000 / 0.000` | `pmax=23.0 / std=1.21` | `1.52 → 0.01 (0.002)` |
| `v1_postanh_5type_perm` | `5 / +6.69 / (5.85, 0.69, 0.001)` | `[215, 0, 0, 0, 0]` (`215`) | `0.280 / 0.079 / 0.026 / 0.000 / 0.053` | `pmax=25.4 / std=1.57` | `487.30 → 487.30 (0.520)` |
| `v1_postanh_ei` | `9 / +0.21 / (2.25, 0.52, 0.002)` | `[193, 0, 0, 0, 0]` (`193`) | `0.284 / 0.283 / 0.068 / 0.000 / 0.007` | `pmax=25.1 / std=1.23` | **`2.23 → 1.82 (0.143)`** |
| `v1_lif_5type` | `6 / -0.59 / (360, 0.71, 0.092)` | `[337, 12, 103, 94, 0]` (`546`) | `0.541 / 0.425 / 0.425 / 0.000 / 0.299` | `pmax=33.7 / std=1.77`（全程贴 `-0.50` 乱飘） | **失控 `39.6k → 37.3k (141.6)`** |
| `v1_lif_ei` | `5 / -1.13 / (17219, 1.00, 0.110)` | `[622, 0, 0, 0, 0]` (`622`) | `0.811 / 0.808 / 0.808 / 0.000 / 0.003` | `pmax=32.3 / std=1.68`（全程贴 `-0.50` 乱飘） | **失控 `1,278 → 868 (256.7)`** |
| `v1_lif_5type_perm` | `8 / -9.31 / (50.3, 0.71, 262.1)` | `[92, 60, 0, 0, 0]` (`152`) | `0.145 / 0.132 / 0.132 / 0.000 / 0.002` | `pmax=32.3 / std=1.67`（全程贴 `-0.50` 乱飘） | **失控 `56.7k → 212.3k (7,423)`** |

---

### 6.4 Top-3 扩展加试（`mirror_a4` / `mirror_b4` 内部 SNR / 跨脑规模零样本缩放）

| 实验臂 | `mirror_a4` 零样本迁移 (`era0 / era1 / post / no_plast`) | `mirror_b4` 准确率 (`no_plast`) | `mirror_b4` 内部信号诊断 (`internal_SNR` / `u_SNR` / `W_SNR` / `dW_SNR`) | 跨脑规模缩放 `N = 384 / 768 / 1152`（死输出均 `0.00`） |
|---|---|---|---|---|
| **`v1_bitanh_ei`** | **`0.4129`** (`0.482 / 0.474 / 0.394` / `no_pl=0.2487`, `omit=0.0`) | `0.2548` (`0.2513`) | `3.262× (+5.13 dB)` / `2.474× (+3.93 dB)` / `0.570×` / `0.855×` | **`0.3277 / 0.3281 / 0.3108`**（`s2m = 106 / 192 / 311`） |
| **`v1_bitanh_5type`** | **`0.4482`** (`0.483 / 0.509 / 0.435` / `no_pl=0.2280`, `omit=0.0`) | `0.2599` (`0.2495`) | `2.256× (+3.53 dB)` / `2.256× (+3.53 dB)` / `2.736×` / `1.515×` | `0.2840 / 0.3257 / 0.3237`（`s2m = 130 / 217 / 507`） |
| **`v1_postanh_5type_diff`** | `0.3073` (`0.338 / 0.343 / 0.291` / `no_pl=0.2511`, `omit=0.0`) | `0.2440` (`0.2507`) | **`35.479× (+15.50 dB)`** / **`23.869× (+13.78 dB)`** / **`34.836×`** / `1.266×` | `0.2912 / 0.3063 / 0.2957`（`s2m = 132 / 229 / 359`） |

---

## 7. 诚实科学诊断与下一步方向（V2 启示）

1. **里程碑突破——严格 Dale E/I 分家首次实锤抑制神经元真因果分工 + 真 `CTX` 上下文响应**：
   `v1_bitanh_ei`（`Exc + Inhib` + 独立类型 6D 基础参数）在零拐杖、零长程捷径下跑出无流体专题新高 **`MIX-2400 = 0.3281`**（`minEp = 0.2010` 远超 V0 的 `0.05–0.14`），并给出全项目首例硬因果细胞分工实证：中层自发稳定分化为 `99 Exc + 93 Inhib`（约 `50/50`，其中 `Exc` 慢积分 `lu = 0.248` 且高可塑 `eta = 0.051`，`Inhib` 快响应 `lu = 0.998` 且稳态 `eta = 0.0003`），单敲抑制类 **`ablate_inhib` 暴跌 `-5.20 pp (p = 4.0e-6)`**、冻结中层学习 **`freeze_mid_plast` 跌 `-6.82 pp (p = 2.0e-6)`**、退回欧氏连线 **`euclid_topo` 跌 `-4.64 pp (p = 2.4e-4)`**，且 **`omit_ctx` 首次在无流体主线跌出统计显著 `-1.70 pp (p = 0.0271)`**（`ctxDiff = 0.995`）。零样本迁移 `mirror_a4` 达 **`0.4129`**，跨 $N \in \{384, 768, 1152\}$ 保持 `0.3277 / 0.3281 / 0.3108`，且 360 代收敛曲线在后 120 代仍持续攀升未封顶（`popM +0.035`, `std = 0.85`）。
2. **`BLX-0.30` 零截断彻底治住基因爆冲，成体权重保持健康**：
   把 `meta4i_v3` 杂交外推系数压回临界值 $\alpha_c \approx 0.366$ 以下（`BLX-0.30`）后，全 10 臂 360 代 `pmax` 全程平稳在 **`10–38`**（彻底终结 V9/V10-A/V0 的 `pmax = 653–2,515` 指数爆冲）；所有正常学习臂成体权重稳在 `|Wa|max <= 1.96`（仅 `v1_postanh_5type_perm` 残留一颗不活跃区的初权 `487.3`，中位数仍为健康 `0.520`）。
3. **`PosTanh`（0 左侧平线）与差分赫布迹 `diff` 的双面实证**：
   - **正面**：`PosTanh` 彻底清零了负负得正假关联（全 5 臂 `neg_neg_frac = 0.000`），配合 `diff` 迹的 `v1_postanh_5type_diff` 在高噪 `mirror_b4` 上打出全项目罕见的 **`internal_SNR = 35.48× (+15.50 dB)` / `W_SNR = 34.84×`**；且**零新增参数的差分赫布迹 `diff` 在两对严格单因子对照中稳定带来 `+0.9 pp` 净收益**（`5type: 0.3063 vs 0.2968`、`E/I: 0.3035 vs 0.2946`）。
   - **短板**：在单边非负输出 $\max(0, \tanh)$ 下，减性抑制 `-W h` 一旦把膜电位拉到 `0` 以下就直接截断归零、无法传递负向信息，导致全部 5 支 `PosTanh` 臂将 `Inhib` 灭绝至 `s2m[1] = 0`，`MIX-2400` 停在 `0.2946–0.3063`（较 `BiTanh` 低 `~2.2 pp`）且 `ctxDiff ≈ 0`。
4. **`5type` 开放 5 类反而挤垮 E/I 分工（早熟抢跑竞争）**：
   `v1_bitanh_5type` 虽拿 #2（`0.3257`，零样本 `mirror_a4 = 0.4482`），但 160 代后把 `Inhib / Mul / Gate / Mod` 全数灭绝成 100% `Exc`（`s2m = [217, 0, 0, 0, 0]`、`minEp = 0.0388`、`omit_ctx = +0.10 pp`），说明在更大类型搜索空间里，早期单靠纯 `Exc` 抢跑更快，把尚未配平参数的 E/I 与三类辅助细胞提前淘汰；仅 `v1_postanh_5type_diff` 留下 `8 Gate + 2 Mod` 在岗且单敲不显著。
5. **`LIF {0,1}` 三臂全军阴性——硬阶跃无代理梯度在纯 GA 下陷入全死/风暴悬崖**：
   `v1_lif_5type`（`0.2553`）、`v1_lif_ei`（`0.2497`）与 `v1_lif_5type_perm`（`0.2467`）从第 10 代到 360 代全程贴在随机线 `-0.50` 不动，`std` 飘至 `1.67–1.77`、`D` 在 `1..48` 随机跳；为强行跨过硬阈值 `a_act * u > 1.0`，GA 把 `Exc sw0` 推至 `21–1,124`、`a_act` 推至 `50–17,219`，造成成体权重爆至 `|Wa|max = 868–212,253`。这明确证伪了“纯硬阶跃 `{0,1}` + 硬复位”在无反传纯 GA 冷启动下的可演化性。
6. **下一步 V2 聚焦方向**：
   - 将在 `PosTanh` 上已实证 `+0.9 pp` 的**差分赫布迹 `diff`** 移植到本轮大胜的 **`BiTanh + Dale E/I`** 底盘，并延长演化代数（当前 `v1_bitanh_ei` 到 360 代远未封顶）；
   - 破解 `mirror_b4` 高内部 SNR（`+5.13 .. +15.50 dB`）与行为准确率仍停 `25%` 之间的最后隔阂——在严格零拐杖前提下解决全局标量 $\delta$ 对跨时序多情节条件绑定的信用瓶颈，以及防止 `5type` 早期单类抢跑压死辅助细胞分化。

---

## 8. 精确复现命令

```powershell
# 1. 运行本专题 V1 离线 CPU 回归单测（12 项）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v1.py

# 2. 本地 RTX 4060 Ti (sm_89) 执行 Stage 0 全模式零溢出与对齐预检（含 dev_wire_fused）
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v1

# 3. 打包 Colab gpu-g4 最小自包含代码包
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v1

# 4. 在 Colab gpu-g4 (sm_120) 上运行完整 10 臂 360 代队列 + Top-3 扩展加试（历史归档位于 data/celltype-graph/v1_g4_runs/）
python3 -uB -m experiments.evo run --preset v1 --runs-dir data/celltype-graph/v1_g4_runs

# 5. 从已有运行目录离线重算汇总榜单（亦可使用正交参数 --brain celltype_v1 --world ep3_a4 --op meta4i_v3）
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v1 --runs-dir data/celltype-graph/v1_g4_runs
```
