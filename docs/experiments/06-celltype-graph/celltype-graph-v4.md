# 实验 `celltype-graph-v4`：减法收口、零手工特征原味 2D GRU 突触（`183D` 统一基因维）与 `12 臂 × 2,560 代` `PondWorld` 完整实测

> **实验代号**：`celltype-graph-v4`（专题 `06-celltype-graph` V4；12 臂全对称受控矩阵 `2 机身 (jelly / fish) × 3 激活 (BiTanh / PosTanh / LIF) × 2 迹 (diff / state) × 原味 2D GRU`，统一 `183D` 基因维数、纯 2 类 `Exc / Inhib`、`port_mode = typed`、`P = 16`、`A = 4` 无特权肌肉直读、$D_b \equiv 1$ 纯真拍同步闭环、连续 2D 池塘 `PondWorld` $T = 7,200$ 真拍）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v4`，即 `--brain celltype_v4 --world pond_v3 --op meta4i_v3`）。  
> **当前状态**：**AutoDL `10` 卡（`8×RTX 4090 + 2×RTX 4090D`，9 容器总耗 `¥25.43` / `11.14 GPU-h` 纯训）全量完成 `12 臂 × 2,560 代`、`@1280` 里程碑、10 项配对因果消融、Top-4 扩展加试与三重机理审计并全部释放清零，已归档至 [`docs/evidence/celltype-graph-v4/`](../../evidence/celltype-graph-v4/README.md)**。源码与测试模块：[celltype_v4.py](../../../experiments/evo/brains/celltype_v4.py)、[celltype_v4_kernel.py](../../../experiments/evo/brains/celltype_v4_kernel.py)、[runner.py](../../../experiments/evo/runner.py)、[presets.py](../../../experiments/evo/presets.py)、[interface.py](../../../experiments/evo/dashboard/interface.py)、[builder.py](../../../experiments/evo/dashboard/builder.py)（含模块化页 [pages_brain.py](../../../experiments/evo/dashboard/pages_brain.py) · [pages_ops.py](../../../experiments/evo/dashboard/pages_ops.py) · [pages_world.py](../../../experiments/evo/dashboard/pages_world.py)）与 [test_brain_v4.py](../../../experiments/evo/tests/test_brain_v4.py)；池塘环境与演化外环分别复用 [pond_v3.py](../../../experiments/evo/worlds/pond_v3.py)（及共用 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）与 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py)（底层封装 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)）。

> [!IMPORTANT]
> **V4 六项核心架构裁决（主做减法 + 把局部可塑性规则做到极致，已全部锁版）**：
> 1. **彻底砍掉 `hand` 手写律，专攻 `12` 臂统一学习律矩阵**：`2 机身 (jelly / fish) × 3 激活 (BiTanh / PosTanh / LIF) × 2 迹 (diff / state) × 原味 2D GRU`，集中算力检验端到端演化局部突触规则的上限；
> 2. **全网共享 1 套原味 2D GRU 突触规则（`34D`，零额外寄存器、零人工补丁）**：废除 V3 `base + d_exc + d_inhib` 三块（`60D`），同时淘汰外包 `tanh(y_pl)` 限幅与 `eta_w / lam_w / lam_e` 标量法则；标准 2D GRU 直接联合演化二维突触状态 $\mathbf{s}_{j,r}(t) = [\,e_{j,r}(t),\; W_{j,r}(t)\,]^\top$，零新增每边状态寄存器，更新门偏置按逐节点 $\mathbf{b}^{\text{node}}_{z,j} = [b^{\text{node}}_{ze,j},\; b^{\text{node}}_{zW,j}]^\top$ 独立配置，并保留经 V3 实证必需的**逐节点权重目标幅值 `s_W`**（对齐 `n_p4 = [lam_u, s_W, b_ze, b_zW]` 16B `float4`）；
> 3. **彻底喂纯裸本地 3D 输入，不加符号门控小块**：$\mathbf{x}_{j,r}(t) = [\,\text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r},\; \psi_{t,j},\; r_{\text{plast}}(t)\,]^\top \in \mathbb{R}^3$，完全拿掉手工三因子乘积 $\delta e$、$|e|W$、$\rho^2 W$ 及外置线性资格迹衰减，亦不在重置/候选门额外加符号门控包装；
> 4. **彻底砍掉 $\lambda_r$ 与奖励滑动基线 $\bar{r}(t)$**：废除 $\bar{r}(t)$ 与 $\delta(t) = r_{\text{plast}}(t) - \bar{r}(t)$，直接将裸瞬时奖赏 $r_{\text{plast}}(t)$ 喂进突触 2D GRU（常态 $r_{\text{plast}}(t) = r(t)$）；同时删去 V3 已成死代码的 $\lambda_w$ 5 维；
> 5. **`BiTanh / PosTanh / LIF` 三路激活强制保持完全一致的 `183D` 基因维数 + 档 1 全维细粒度杂交**：全三激活统一保留 `logit_lam_pre` 1 维占位便于横评对照；**废除 `whole_block_indices` 封锁（`V4_WHOLE_BLOCKS = ()`）**，解锁全 `183D` 真 `DE` 差分进化并启用三路混合细粒度杂交（`40%` 单基因均匀交叉 / `40%` `BLX-0.30` / `20%` 整块互换），让原味 2D GRU 与发育网在种群中自主演化统一“公共语言”；
> 6. **演化预算翻倍至 `2,560` 代并固化四档里程碑检查点**：记录 **`gen = 640 / 1280 / 1920 / 2560`** 四档检查点，其中 `gen = 1280` 与 V3 同代数严格对齐横评，`1280 → 2560` 检验更长程演化能否突破 `omit_ctx` 季 2 上下文门控与跨四象限信用分配。

---

## 1. 研究动机：承接 V3 `24` 臂实测教训，做真减法而非堆补丁

在 [V3 24 臂全量实测](celltype-graph-v3.md)（AutoDL `2×RTX 4090` 全量完训 + 10 项配对消融 + 收敛与动趋向性审计，[离线看板](../../evidence/celltype-graph-v1/celltype_dashboard.html)）中，全对称矩阵已经给出了极其清晰的阶段裁决，直接锁定了 V4 动刀的四个靶点：

1. **自由局部学习律已完胜手写 `hand` 律，但算力被 `hand` 占去一半**：
   - V3 实测 `mlp` 全 `12` 臂盲测均分 **`+0.0555`**（中位 `+0.0457`，冠军 `#1 v3_jelly_bitanh_diff_mlp` 达 **`+0.1204 ± 0.0076`**），几乎是 `hand` 全 `12` 臂（均分 `+0.0288`，中位 `+0.0169`，最高 `+0.0798`）的两倍，且 `mlp` 家族 **12/12 全员严格通过 `no_plast` 与 `shuf_rew` 因果检验**（其中 `PosTanh × mlp` 达 `hand` 的 `3.43×`、`LIF × mlp` 达 `hand` 的 `4.40×`）；
   - V3 的 `12` 支 `mlp` 臂在 `2×RTX 4090` 跑满 `1,280` 代合计仅消耗 **`4.64 GPU-hr`**（单臂 `17.2–29.7` 分钟，均 `23.2` 分钟）。砍掉 `hand` 12 臂后，省出的预算恰好支持全 `12` 臂直拉 **`2,560` 代**，并在 `1,280` 代时看到 `#2 v3_jelly_postanh_state_mlp`（$\rho = +0.77$）、`#15 v3_jelly_lif_diff_mlp`（$\rho = +0.91$）仍处于明显爬坡通道。
2. **外包 `tanh(y_pl)` + 裸喂 `W` 逼出两条歪路（`13` 臂权爆开关 vs `6` 臂早衰冻结）**：
   - V3 `mlp` 在最外层包了 `W_new = W + eta_w * tanh(y_pl)`，同时把未压缩权重 `W` 乘以 $|e|$ 和 $\rho^2$ 喂入隐层 `tanh`。一旦 $|W| > 10$，隐层与外层 `tanh` 同时饱和，Oja 稳态刹车彻底退化为“每拍固定增减步长”。进化为绕过步长锁死，只能把 `eta_w` 推到 `exp(12) = 162,754.8`——如 V3 第 12 名 `v3_jelly_lif_state_mlp` 就分裂成 `Inhib` 在 `0 ↔ 11.2 万` 之间做二进制硬开关、`Exc` 靠正反馈一路线性爬坡对抗，第 7 名 `v3_fish_lif_state_mlp` 更是飙出 `1.12 × 10^9` 权爆；另一端 `#9, #10, #14, #23` 则在 `t ≈ 600` 拍后陷死在 `early_freeze`；
   - **换成原味 2D GRU 直接同时接管状态 $e$ 与权重 $W$**（凸组合 $(1-z_W)W + z_W s_{W,j}\tilde{W}$）：数学上保证权重**严格留在 $[-s_{W,j}, +s_{W,j}]$ 凸包内永不指数爆炸**，不用任何外挂限幅或 `tanh(|e|+\rho^2)` 平滑补丁，同时 `U_z s + b_{z,node}` 天然允许长出“强权重抗遗忘、大奖励开门快覆写”与偏置静息锚点。
3. **三处结构冗余实锤该减**：
   - **`lam_r` 多余**：V3 `12` 支 `mlp` 里有 `10` 支自发把 $\lambda_r$ 演化归零（`0.0000`，最高仅 `0.0027`），因为 `PondWorld` 奖惩本身以食毒正负零为中心。V4 砍掉 $\lambda_r$ 与 $\bar{r}(t)$（`-1D` 基因 + `-1` 状态标量）；
   - **`lam_w` 纯死代码**：去掉 `hand` 后，全网不再有任何公式用到 $\lambda_w$，删去 `type5` 中对应 `2D` 与 $W_{\text{node}}$ 中对应 `3D`（共 `-5D`），节点标量改由 2D GRU 的更新门偏置 $b^{\text{node}}_{ze}, b^{\text{node}}_{zW}$ 与目标幅值 $s_W$ 直接承接；
   - **`base + d_exc + d_inhib (60D)` 规则体可收口为单套共享 `34D` 2D GRU**：V3 `12` 支 `mlp` 的 `Exc / Inhib` 规则差异比全挤在 `0.125–0.198`，真正的 `Exc / Inhib` 与空间快慢分工全靠节点参数（差数个数量级）与 Dale 极性承担。改为全网共用 1 套无多余残差的原味 2D GRU，规则小网直降至 `34D`。
4. **去掉“人工拼接特征”，测试纯裸输入能否自立门户**：
   - V3 `mlp` 仍人工预乘好了 $\delta e,\; |e|W,\; \rho^2 W$ 三个二阶/三阶交叉项，相当于帮突触做了大半乘法；V4 剥掉所有人工乘积与外置指数滑动资格迹，只给突触 2D GRU 喂最原始的局部三元组 `[\text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r},\; \psi_{t,j},\; r_{\text{plast}}(t)]`，直面“极简局部循环网络能否在不预设三因子乘积的前提下自主学会强化与保记忆”这一更硬的问题。

---

## 2. 模块复用边界与文件映射（含已有依赖与计划新增）

- **100% 原样复用的现有模块（绝不修改，保证 V3 vs V4 跨代同考场公平可比）**：
  - [pond_v3.py](../../../experiments/evo/worlds/pond_v3.py)（及共用底座 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）：全套 `PondWorld` 动力学、$C^1$ 紧支四次摄食核、A/B 斑块能量守恒与 SplitMix32 再生、无标签 3 宏观季节与乱序 Season 2、120 拍周期浓雾、双机身 `jelly / fish`、16 口 `typed` 感官、`dual_perm == 0.0` 规范逻辑序，以及开发/验证/留出盲测世界种子完全复用。
  - [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)（经 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py) 统一黑盒适配）：零退火四岛演化引擎 `run_meta4i_v3(..., d_idx=None, build_stream_fn=...)` 原样复用主干；向后兼容追加三路混合交叉可选参数（`gene_uniform_prob`, `whole_swap_prob`，默认仍保持 `0.0 / 0.5` 完全等价 V0–V3）与里程碑检查点回调（`milestone_gens`, `milestone_cb`）。
  - [interface.py](../../../experiments/evo/dashboard/interface.py) 与 [builder.py](../../../experiments/evo/dashboard/builder.py)（含模块化页面 [pages_brain.py](../../../experiments/evo/dashboard/pages_brain.py) · [pages_ops.py](../../../experiments/evo/dashboard/pages_ops.py) · [pages_world.py](../../../experiments/evo/dashboard/pages_world.py)）：已向 `CELLTYPE_REGISTRY` 正式注册 `"v4"`（12 臂 × 183D、`gru2d_audit` 与 V4 曲线指标；尚无 `*_results.json` 时自动跳过避免空页签，V4 落盘后即可一键纳入全系列看板）。
- **核心基准与术语表引用**：[design.md](../../design.md)、[graph-parameter-terms.md](../../graph-parameter-terms.md)、[V3 实测报告](celltype-graph-v3.md)、[V2 实测报告](celltype-graph-v2.md)、[experiments/evo/](../../../experiments/evo/README.md)。
- **已全量迁入 `experiments/evo/` 的 V4 模块**：
  - [celltype_v4.py](../../../experiments/evo/brains/celltype_v4.py)：183D 基因组解码、统一 3D 发育（含 `n_p4 = [lam_u, s_W, b_ze, b_zW]`）、纯 FP32 PyTorch 原味 2D GRU 参考 rollout、12 臂配置、`gen = 640 / 1280 / 1920 / 2560` 原子里程碑存盘、2D GRU 门控与成体 `(e, W)` 分型审计；
  - [celltype_v4_kernel.py](../../../experiments/evo/brains/celltype_v4_kernel.py)：基于 [celltype_v3_kernel.py](../../../experiments/evo/brains/celltype_v3_kernel.py) `v2_warp_pipe` 骨架改写的纯 FP32（`--fmad=false`）2D GRU 片上融合内核（`34 floats = 136 B` SMEM 共享规则、`+0` 每边状态寄存器、零 `0 B` spill 硬校验、识别 `4090` 配置档）；
  - [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py)：统一 CLI（`python -m experiments.evo <subcmd> --preset v4`）提供原生多卡 `AutoDL 2×RTX 4090` 断点续跑调度与打包（`preflight / pack / run / summary`，支持 `--gpus auto`、`--arms jelly / fish / all`、四档里程碑与 `@1280` 同代盲测横评）；
  - [test_brain_v4.py](../../../experiments/evo/tests/test_brain_v4.py)：纯 CPU 离线回归单测（183D 统一维数、档 1 三路混合交叉与全维 DE、`milestone_cb` 回调、拓扑零退化、暗室零自激 `omit_sens == 0.0`、双机身 `dual_perm == 0.0`、原味 2D GRU 凸包有界与无补丁核验、10 项消融与打包归档校验）。

---

## 3. 完整数学公式体系（纯减法、原味 2D GRU、零隐藏补丁）

### 3.1 无核团 3D 均匀组织、直接坐标分化与 5 参节点调制（零运动特权）

全脑节点总数为 $N_{\text{src}} = P + N_{\text{mid}} + A$（$P = 16,\; A = 4,\; N_{\text{mid}} = 768 \implies N_{\text{tis}} = 772$），死守严格局部 `32 选 12` 稀疏有向图、零自环、零 `S -> M` 直连捷径与左壁固定 `typed` 四器官区；右壁 4 个运动神经元 $j = N_{\text{mid}} + k$（$k = 0..3$）100% 保留普通组织神经元身份（无 `mot5`、无独立激活或独立规则）。

1. **坐标嵌入 `g_cell (4 -> 6 -> 3)`、2 类 Dale 分化头与单条 `f_wire (10 -> 5 -> 2)`**：
   与 [V3 §3.1](celltype-graph-v3.md#31-无核团-3d-均匀组织直接坐标分化与单条-f_wire-dale-发育) 逐项等价——由 $\mathbf{c}_n = [2x_n - 1,\; 2y_n - 1,\; 2z_n - 1,\; \xi_n] \in \mathbb{R}^4$ 经双层 $\tanh$ 得 3D 细胞隐向量 $\mathbf{z}_n \in (-1, 1)^3$，全 $N_{\text{tis}}$ 节点按 $\mathbf{w}_{\text{type}}\cdot \mathbf{z}_j + b_{\text{type}} > 0$ 分化为 $c_j \in \{0:\text{Exc},\; 1:\text{Inhib}\}$；`f_wire` 基于 `32` 个欧氏最近候选输出选边分 $-\gamma_d \tilde{d}_{i \to j} + \Delta a_{i \to j}$ 与初权均值偏移 $\Delta \mu_{i \to j}$，取 Top-12 入边，对 `edge_kind ∈ {Exc (0), Inhib (1)}` 施加 Dale 非负初始投影 $W^{(0)}_{j,r} \ge 0$，`Sens (2)` 保持有符号实值。

2. **全组织统一逐节点 5 参线性调制（`W_node ∈ R^{5×3}`，删 `lam_w` 改接 2D GRU 门控偏置与权幅值）**：
   全部 $N_{\text{tis}}$ 个组织节点（含右壁 4 运动神经元）执行：

$$
\text{raw5}_j = \text{type5}_{c_j} + W_{\text{node}}\,\mathbf{z}_j \in \mathbb{R}^5, \qquad \forall j \in \{0, \dots, N_{\text{tis}} - 1\}
$$

   依次解码为 1 项出生初权尺度与 4 项运行期逐节点物理/门控参数（**删除旧 `lam_w`，保留全 `5D` 以维持节点在快慢与幅值上的自由异质性**）：

$$
\sigma_{w0,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,0}, -12, 12)\bigr), \qquad \lambda_{u,j} = \sigma\!\bigl(\operatorname{clip}(\text{raw5}_{j,1}, -15, 15)\bigr), \qquad s_{W,j} = \exp\!\bigl(\operatorname{clip}(\text{raw5}_{j,2}, -12, 12)\bigr)
$$

$$
b^{\text{node}}_{ze,j} = \operatorname{clip}(\text{raw5}_{j,3}, -15, 15), \qquad b^{\text{node}}_{zW,j} = \operatorname{clip}(\text{raw5}_{j,4}, -15, 15)
$$

   后四项打包为 16 字节对齐 `float4` 张量 **`n_p4[b, j] = [lam_u, s_W, b_ze, b_zW]`**，其中：
   - **$s_{W,j} > 0$（锁版保留逐节点 `s_W` 的 V3 实证依据）**：在 V3 全 `12` 支 `mlp` 臂成体实测解剖中，超过半数臂（`#1, #2, #8, #10, #11, #23`）主动把出生随机尺度 `sigma_w0` 压低至 `0.00–0.04` 以关掉初始化噪声、依赖 `f_wire` 确定性初权起步，故 `s_W` 绝不能复用 `sigma_w0`；与此同时，健康冠军在同一脑内分化出 **`65×–165×` 的跨类与跨区成体电导差**——例如 `#1 v3_jelly_bitanh_diff_mlp` 的感官入边 `96.8% > 1`（中位 `11.89`、最高 `57.1`）以放大微弱嗅觉梯度，而同体 `Inhib-post` 与右壁 `Motor` 边则控制在 `0.19–0.88`（`0% > 1`）；`#2 v3_jelly_postanh_state_mlp` 的 `Inhib-post` 权重 `92.4% > 1`（中位 `6.16`、最高 `120.2`），而 `Exc-post` 稳在 `0.11–0.73`。逐节点 $s_{W,j}$ 恰好补齐这组跨区电导尺度并严守 16B `float4` 满载对齐，同时保住右壁 `Motor` 精控不被大权重抖动破坏；
   - **$b^{\text{node}}_{ze,j},\; b^{\text{node}}_{zW,j} \in [-15, 15]$ 各自独立置于逐节点**：分别为 2D GRU 状态通道 $e$ 与权重通道 $W$ 的更新门偏置（直接在节点级按 `Exc / Inhib` 与空间区各自独立控制记忆快慢时间常数，替代旧 `logit_lam_e`、`log_eta_w` 与 `logit_lam_w`；将其并入 `type5 + W_node` 也彻底消除了与全局 $\mathbf{b}_z$ 的 2D 冗余自由度）。

---

### 3.2 纯真拍（$D_b \equiv 1$）4 步同步因果闭环与三激活统一前向

出生时刻 $t = 0$ 前，全脑状态严格清零：$u_{-1, j} = 0$、$h_{-1, j} = 0$、$p_{-1, i} = 0$、$e_{j,r}(0) = 0$，仅权重 $W_{j,r}(0) = W^{(0)}_{j,r}$ 由发育给出。在每一真拍 $t \in \{0, 1, \dots, 7199\}$，**废除 V3 Step ④ 的 $\bar{r}(t)$ 基线更新与 RPE 差分**，同步执行极简 **4 步单真拍因果闭环**：

> **V4 单真拍因果执行序**：`① 池塘感官读出 x_t → ② 全脑 N_tis 神经元无差别 RC 前向推 1 步得 u_t, h_t, p_t 与 ψ_{t,j} → ③ 直接读取右壁普通神经元活动 m_k(t) = h_{t, N_mid+k} 驱动 PondWorld 推进 1 步得裸瞬时奖赏 r(t) → ④ 全脑 N_tis 神经元以共享原味 2D GRU 同步更新 (e_{j,r}(t+1), W_{j,r}(t+1)) 并施加 Dale 非负投影`。

Step ① 与 Step ② 的前向动力学与 V3 完全一致（零改动）：
- **源向量与突触驱动**：对感官源 $s < 16$，令 $h^{\text{in}}_{t,s} = x_{t,s}$；`BiTanh / PosTanh` 下 $p^{\text{in}}_{t,s} = x_{t,s}$，`LIF` 下更新 $p_{t,s} = (1 - \lambda_{\text{pre}})\, p_{t-1,s} + \lambda_{\text{pre}}\, x_{t,s}$ 并取 $p^{\text{in}}_{t,s} = p_{t,s}$。对组织源 $i = P + q$，取上拍输出 $h^{\text{in}}_{t,i} = h_{t-1,q},\; p^{\text{in}}_{t,i} = p_{t-1,q}$。全部 $N_{\text{tis}}$ 节点（零 `j >= N_mid` 分支）按严格顺序累加突触驱动并漏积分：

$$
z^{\text{drv}}_{t,j} = \sum_{\text{kind} \in \{0,\, 2\}} W_{j,r}(t)\, h^{\text{in}}_{t, i_r} - \sum_{\text{kind} = 1} W_{j,r}(t)\, h^{\text{in}}_{t, i_r}, \qquad u^{\text{pre}}_{t,j} = (1 - \lambda_{u,j})\, u_{t-1,j} + z^{\text{drv}}_{t,j}
$$

- **三路激活与运动肌力直读 $m_k(t) = h_{t, N_{\text{mid}}+k}$**：

$$
\text{BiTanh}:\quad u_{t,j} = u^{\text{pre}}_{t,j},\;\; h_{t,j} = \tanh(u_{t,j}) \in (-1, 1),\;\; p_{t,j} = h_{t,j}
$$

$$
\text{PosTanh}:\quad u_{t,j} = u^{\text{pre}}_{t,j},\;\; h_{t,j} = \max\!\bigl(0,\; \tanh(u_{t,j})\bigr) \in [0, 1),\;\; p_{t,j} = h_{t,j}
$$

$$
\text{LIF}:\quad h_{t,j} = \mathbb{I}\!\left[u^{\text{pre}}_{t,j} > 1.0\right] \in \{0, 1\},\;\; u_{t,j} = (1 - h_{t,j})\, u^{\text{pre}}_{t,j},\;\; p_{t,j} = (1 - \lambda_{\text{pre}})\, p_{t-1,j} + \lambda_{\text{pre}}\, h_{t,j}
$$

- **突触后局部活动信号 $\psi_{t,j}$（`state` vs `diff` 受控变量）**：

$$
\psi_{t,j} = \begin{cases} h_{t,j}, & \text{trace\_mode} = \text{state}\;(0) \\ h_{t,j} - h_{t-1,j}, & \text{trace\_mode} = \text{diff}\;(1) \end{cases}
$$

---

### 3.3 全脑共享原味 2D GRU 突触更新方程（喂裸 3D 输入，零外挂补丁）

当 `plastic == True` 且（`not freeze_mid_plast` 或 $j \ge N_{\text{mid}}$）且当前节点未被损伤时，全部 $N_{\text{tis}}$ 个组织节点的每条入边 $(j, r)$ 均**无差别**执行同一套 **原味 2D GRU**（`x_dim = 3, h_dim = 2`，共 `34` 个全局共享规则参数 + 节点更新门偏置 $\mathbf{b}^{\text{node}}_{z,j}$ + 节点权重尺标 $s_{W,j}$）。

1. **状态与纯裸局部输入（零手工乘积、零 `r_bar` 基线、零暗中跳过限制）**：
   设当前突触二维状态向量与突触前物理极性为：

$$
\mathbf{s}_{j,r}(t) = \begin{bmatrix} e_{j,r}(t) \\ W_{j,r}(t) \end{bmatrix} \in \mathbb{R}^2, \qquad \text{sgn}_{j,r} = \begin{cases} -1.0, & \text{edge\_kind}_{j,r} = \text{Inhib}\;(1) \\ +1.0, & \text{edge\_kind}_{j,r} \in \{\text{Exc}\;(0),\; \text{Sens}\;(2)\} \end{cases}
$$

   构造 **纯裸 3D 局部输入向量** $\mathbf{x}_{j,r}(t) \in \mathbb{R}^3$（其中 `r_plast(t) = r(t)`，仅在 `shuf_rew` / `tax_neg005` 消融中按协议替换或平移）：

$$
\mathbf{x}_{j,r}(t) = \begin{bmatrix} \text{sgn}_{j,r}\, p^{\text{in}}_{t, i_r} \\ \psi_{t,j} \\ r_{\text{plast}}(t) \end{bmatrix} \in \mathbb{R}^3
$$

2. **原味 2D GRU 门控与状态更新（标准 Cho 2014 形式，零外层 `tanh` 包裹、零人工 `tanh(|e|+\rho^2)`、零 `w_hat` 压缩、零符号门控小块）**：
   令共享权重矩阵 $W_z, W_r, W_h \in \mathbb{R}^{2 \times 3}$、循环矩阵 $U_z, U_r, U_h \in \mathbb{R}^{2 \times 2}$、共享偏置 $\mathbf{b}_r, \mathbf{b}_h \in \mathbb{R}^2$，逐突触执行：

$$
\mathbf{z}_{j,r}(t) = \sigma\!\Bigl(W_z\,\mathbf{x}_{j,r}(t) + U_z\,\mathbf{s}_{j,r}(t) + \mathbf{b}^{\text{node}}_{z,j}\Bigr) \in (0, 1)^2
$$

$$
\mathbf{r}_{j,r}(t) = \sigma\!\Bigl(W_r\,\mathbf{x}_{j,r}(t) + U_r\,\mathbf{s}_{j,r}(t) + \mathbf{b}_r\Bigr) \in (0, 1)^2
$$

$$
\tilde{\mathbf{s}}_{j,r}(t) = \tanh\!\Bigl(W_h\,\mathbf{x}_{j,r}(t) + U_h\,\bigl(\mathbf{r}_{j,r}(t) \odot \mathbf{s}_{j,r}(t)\bigr) + \mathbf{b}_h\Bigr) \in (-1, 1)^2
$$

$$
e_{j,r}(t+1) = \bigl(1 - z_{j,r,0}(t)\bigr)\, e_{j,r}(t) + z_{j,r,0}(t)\, \tilde{s}_{j,r,0}(t)
$$

$$
W_{j,r}(t+1) = \bigl(1 - z_{j,r,1}(t)\bigr)\, W_{j,r}(t) + z_{j,r,1}(t)\, \bigl(s_{W,j}\, \tilde{s}_{j,r,1}(t)\bigr)
$$

   紧接着施加与 V1/V2/V3 完全一致的严格 Dale 非负投影（含全部组织边 `M -> I / M -> M`，仅感官边 `Sens` 保留有符号实值）：

$$
W_{j,r}(t+1) \leftarrow \max\!\bigl(0.0,\; W_{j,r}(t+1)\bigr) \quad \text{若 } \text{edge\_kind}_{j,r} \in \{\text{Exc}\;(0),\; \text{Inhib}\;(1)\}
$$

   > **关于 $s_{W,j}$ 放进 $W_{j,r}(t+1)$ 更新目标的严格说明**：2D 状态下 $e \in (-1, 1)$ 天然处于无量纲归一化尺度，而真实神经元膜电位阈值为 `1.0`（12 条入边在稀疏发放下常常需要单边权达 `2..20` 甚至更宽幅度，而某些抑制稳压边只需 `0.1..0.5`）。将 `exp(raw5_{j,2})` 仅乘在权重候选值 $s_{W,j}\,\tilde{s}_{j,r,1}(t)$ 上（不进候选态 `tanh`，不额外套 `tanh`），既保证权重**绝对落入有界凸包 $[-s_{W,j}, +s_{W,j}]$**，又让不同细胞类型与空间区域能在不撑爆 $e$ 的前提下自由决定自身突触电导量级，且严格保持全网 1 套 2D GRU 规则的参数共享。

   > **纯 FP32（`--fmad=false`）固定括号加法序**：为保障 PyTorch 参考实现与 `NVRTC` 内核 `<= 1e-5` 逐拍等价，所有 3 次二维仿射线性（$k \in \{z, r, h\}$、维度 $m \in \{0, 1\}$）统一锁定左结合加括号次序（记状态喂入项 $v_0, v_1$ 为 $s_0, s_1$ 或 $r_0 s_0, r_1 s_1$）：
   >
   > $$
   > \text{pre}_{k,m} = \Bigl(\bigl((W_{k,m,0}\,x_0 + W_{k,m,1}\,x_1) + W_{k,m,2}\,x_2\bigr) + \bigl(U_{k,m,0}\,v_0 + U_{k,m,1}\,v_1\bigr)\Bigr) + b_{k,m}
   > $$

3. **无静默零漂移约束下的三大核心数学不变量校验**：
   - **定理 1（严格有界、无指数发散）**：对所有 $t \ge 0$ 与全部 $(j, r)$，由 $z_{j,r,0}, z_{j,r,1} \in (0, 1)$ 与 $|\tilde{s}_{j,r,m}| < 1$ 经凸组合数学归纳立即得：
     $$|e_{j,r}(t)| < 1.0, \qquad |W_{j,r}(t)| \le \max\!\bigl(|W^{(0)}_{j,r}|,\; s_{W,j}\bigr)$$
     （绝不可能重演 V3 `1.12 × 10^9` 指数/饱和爆冲）。
   - **定理 2（`omit_sens == 0.0` 暗室零自激依然逐比特成立）**：即便由于自由偏置 $\mathbf{b}^{\text{node}}_{z,j}, \mathbf{b}_r, \mathbf{b}_h \ne \mathbf{0}$ 导致空闲权重 $W_{j,r}(t)$ 在暗室内向某静息点漂移，只要 $x_{t, s} \equiv 0.0$，初态 $u_{-1}=h_{-1}=p_{-1}=0$ 由归纳法得每拍 $h^{\text{in}}_{t, i_r} \equiv 0.0$；只要 $W_{j,r}(t)$ 保持有限实数（由定理 1 保证不 `NaN/Inf`），总有 $W_{j,r}(t) \cdot 0.0 \equiv 0.0 \implies z^{\text{drv}}_{t,j} \equiv 0.0 \implies u_{t,j} \equiv 0.0 \implies h_{t,j} \equiv 0.0 \implies m_k(t) \equiv 0.0$，暗室耗能与位移严格比特零。
   - **定理 3（`no_plast` 零自由午餐定理与 `dual_perm == 0.0` 原样成立）**：2D GRU 突触更新完全按 $(j, r)$ 槽位独立并行计算，不依赖入边槽序号顺序，亦完全独立于 $s_0$，故 `dual_perm == 0.0` 与反演对称 `no_plast <= 0` 全部逐项保留；**唯一变化在 `tax_neg005`**——因砍掉 $\bar{r}(t)$ 基线，V4 中直接喂入 $r_{\text{plast}}(t) = r(t) - 0.05$ 不再存在解析抵消，改为检验演化出的 2D GRU 对恒定环境负税的实测鲁棒性。

---

## 4. `183D` 统一基因组完整解码表、减法账单与零退化核验

### 4.1 V3 (`210D`) → V4 (`183D`) 减法账单与块划分

- **全三激活统一维数**：`V4_DIM = 183`（`BiTanh`、`PosTanh`、`LIF` 一律 `183D`，总计从 V3 `210D` 净减 **`-27D`**，对标 `772 × 12 = 9,264` 条突触的基因组压缩比达 **`50.6×`**，若计入 18,528 个动态 `(e, W)` 突触状态达 **`101.2×`**）。
- **准确减法明细（`-27D` 账目严格配平）**：
  - `Block 0`: 删 `logit_lam_r` (`-1D`)；保留 `logit_lam_pre` (`1D`) 统一占位；保留 `type5[Exc, Inhib]` (`10D`，内部第 5 维 `lam_w` 改为 `b_zW`，第 3/4 维 `eta_w / lam_e` 改接 `s_W / b_ze`)；`13D -> 12D` (**`-1D`**)。
  - `Block 1`: 形状精确不变（`W_node` 维持 `5×3=15D`，第 `2, 3, 4` 行分别调制 `log s_W, b_ze, b_zW`），保持 `70D` (**`±0D`**)。
  - `Block 2`: 单条 `f_wire (10 -> 5 -> 2)` 原样保留，保持 `67D` (**`±0D`**)。
  - `Block 3`: 删 `f_plast_base + d_exc + d_inhib` 三块 (`-60D`)，替换为全脑共用 1 套原味 2D GRU（`+34D`）；`60D -> 34D` (**`-26D`**)。
  - 加总：`12 + 70 + 67 + 34 = 183D = 210 - 1 - 26`。
- **细粒度杂交与全维差分进化策略（已锁版“档 1”：全 183 维解封 + 三路混合杂交 + `d_idx = None`）**：
  - `V4_BLOCKS = (slice(0, 12), slice(12, 82), slice(82, 149), slice(149, 183))`（四块仅作统计/整块护栏与 Cauchy 块扰动切片，不再封锁 DE）
  - `V4_CORE_BLOCKS = (0, 1, 2, 3)`、**`V4_WHOLE_BLOCKS = ()`（全面解封！）**
  - **为何彻底取消 `whole_block_indices` 封锁**：核查 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)（`ga_de_step_v3` 与 `ga_crossover_blocks`）可见，一旦 `Block 1/2/3`（占 `171 / 183 = 93.4%` 维度）列入 `whole_block_indices`，差分进化 `current-to-pbest/1` 的连续定向跳跃会被直接擦除（仅剩 35% 抄最优 / 35% 不动 / 30% 无方向盲加噪），且杂交只能整块二选一；更关键的是，V4 `Block 3` 原味 2D GRU **不存在任何匿名隐神经元置换对称性**（状态 0 恒为 $e$、状态 1 恒为 $W$，输入 0/1/2 语义恒定，四岛天生讲同一门语言），而 `Block 1/2` 在 `2,560` 代尺度下亦可通过杂交淘汰机制在种群内自发统一隐空间坐标系与“公共语言”。
  - **三路混合细粒度杂交（将在实现阶段为 `run_meta4i_v3` 向后兼容扩展单基因混合参数，零修改 V0–V3 默认行为）**：每次重组按 **`40%` 逐基因均匀二选一交叉** + **`40%` 逐维方差安全 `BLX-0.30`**（严格 `< 0.366` 阈值、不放大中性维方差）+ **`20%` 功能整块互换**（专责保护跨岛移民刚入岛时的异构 `g_cell / f_wire` 免被瞬间打碎），叠加**全 183 维真 DE 连续跳跃**，外环强制 **`d_idx=None`** 且 **`gen > 0` 全 `183` 维严格零硬截断**。

### 4.2 `183D` 逐维完整解码与 `gen = 0` LHS 初始区间表

| 块编号 | 杂交策略（档 1 全维开放） | 基因下标 | 维数 | 名称与符号 | 解码映射 | `gen = 0` 广域 LHS 初始散播区间（`gen > 0` 零硬截断） |
|---|---|---|---:|---|---|---|
| **Block 0** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `0` | `1` | 接线距离惩罚 $\gamma_d$ (`log_gamma_d`) | $\exp(\operatorname{clip}(g_0, -12, 12))$ | `[-1.0, 1.5]` |
| **Block 0** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `1` | `1` | LIF EMA 前迹衰减率 $\lambda_{\text{pre}}$ (`logit_lam_pre`) | $\sigma(g_1)$（`Bi/Pos` 不读此维，占位保同维） | `[-2.5, 2.5]` |
| **Block 0** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `2..6` | `5` | **`Exc` 基础 5D** `type5[0]`（$\sigma_{w0}, \lambda_u, s_W, b_{ze}, b_{zW}$，含 `Exc` 右壁神经元） | `exp, sig, exp, clip±15, clip±15` | `Bi/Pos`: `log_sw0:[-2.0,1.5], lam_u:[-3,3], log_sW:[-1.5,2.0], b_ze:[-5,2], b_zW:[-7,0]`；<br>`LIF`: `log_sw0:[-0.5,2.2], lam_u:[-2.5,1.5], log_sW:[-0.5,2.5], b_ze:[-5,2], b_zW:[-7,0]` |
| **Block 0** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `7..11` | `5` | **`Inhib` 基础 5D** `type5[1]`（同上 5 项，含 `Inhib` 右壁神经元） | `exp, sig, exp, clip±15, clip±15` | 与 `type5[0]` 100% 同一套区间（零偏置先验） |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `12..35` | `24` | 细胞分化第一层权 $W^{(1)}_{\text{cell}} \in \mathbb{R}^{6 \times 4}$ | 恒等权重 | `[-1.5, 1.5]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `36..41` | `6` | 细胞分化第一层偏置 $\mathbf{b}^{(1)}_{\text{cell}} \in \mathbb{R}^6$ | 恒等偏置 | `[-0.75, 0.75]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `42..59` | `18` | 细胞分化第二层权 $W^{(2)}_{\text{cell}} \in \mathbb{R}^{3 \times 6}$ | 恒等权重（拓扑零退化点） | `[-1.5, 1.5]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `60..62` | `3` | 细胞分化第二层偏置 $\mathbf{b}^{(2)}_{\text{cell}} \in \mathbb{R}^3$ | 恒等偏置（拓扑零退化点） | `[-0.75, 0.75]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `63..77` | `15` | 节点 5 参线性调制矩阵 $W_{\text{node}} \in \mathbb{R}^{5 \times 3}$ | 恒等叠加至 `raw5`（含 $x=1$ 自主分化） | `[-0.6, 0.6]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `78..80` | `3` | 2 类 Dale 分化头权 $\mathbf{w}_{\text{type}} \in \mathbb{R}^3$ | $\mathbf{w}_{\text{type}} \cdot \mathbf{z}_j + b_{\text{type}} > 0$ 判 `Inhib` | `[-1.5, 1.5]` |
| **Block 1** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `81` | `1` | 2 类 Dale 分化头偏置 $b_{\text{type}} \in \mathbb{R}$ | 判 `Inhib` 标量门槛 | `[-1.5, 0.5]` |
| **Block 2** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `82..131` | `50` | 单条接线小网第一层权 $W^{(1)}_{\text{wire}} \in \mathbb{R}^{5 \times 10}$ | 恒等权重 | `[-1.2, 1.2]` |
| **Block 2** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `132..136` | `5` | 单条接线小网第一层偏置 $\mathbf{b}^{(1)}_{\text{wire}} \in \mathbb{R}^5$ | 恒等偏置 | `[-0.6, 0.6]` |
| **Block 2** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `137..141` | `5` | 接线打分输出权 $\mathbf{w}^{(2)}_a \in \mathbb{R}^5$ | 叠加至 $-\gamma_d \tilde{d} + \Delta a$（零退化点） | `[-0.6, 0.6]` |
| **Block 2** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `142..146` | `5` | 初权均值输出权 $\mathbf{w}^{(2)}_\mu \in \mathbb{R}^5$ | 叠加至 $(\Delta\mu + \sigma_{w0}\varepsilon)/\sqrt{12}$（零退化点） | `[-0.3, 0.3]` |
| **Block 2** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `147..148` | `2` | 接线输出偏置 $\mathbf{b}^{(2)}_{\text{wire}} = (b^{(2)}_a, b^{(2)}_\mu)$ | 恒等偏置（零退化点） | `[-0.15, 0.15]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `149..154` | `6` | 2D GRU 更新门输入权 $W_z \in \mathbb{R}^{2 \times 3}$ | 行主序映射裸 $\mathbf{x}_{j,r}(t) \in \mathbb{R}^3$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `155..158` | `4` | 2D GRU 更新门循环权 $U_z \in \mathbb{R}^{2 \times 2}$ | 行主序映射状态 $\mathbf{s}_{j,r}(t) = [e, W]^\top$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `159..164` | `6` | 2D GRU 重置门输入权 $W_r \in \mathbb{R}^{2 \times 3}$ | 行主序映射裸 $\mathbf{x}_{j,r}(t)$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `165..168` | `4` | 2D GRU 重置门循环权 $U_r \in \mathbb{R}^{2 \times 2}$ | 行主序映射状态 $\mathbf{s}_{j,r}(t)$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `169..170` | `2` | 2D GRU 重置门共享偏置 $\mathbf{b}_r \in \mathbb{R}^2$ | 恒等偏置 | `[-1.0, 1.0]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `171..176` | `6` | 2D GRU 候选态输入权 $W_h \in \mathbb{R}^{2 \times 3}$ | 行主序映射裸 $\mathbf{x}_{j,r}(t)$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `177..180` | `4` | 2D GRU 候选态循环权 $U_h \in \mathbb{R}^{2 \times 2}$ | 行主序映射门控状态 $\mathbf{r} \odot \mathbf{s}$ | `[-1.5, 1.5]` |
| **Block 3** | `三路混合 (40%单基因均匀 / 40%BLX-0.30 / 20%整块) + 全维DE` | `181..182` | `2` | 2D GRU 候选态共享偏置 $\mathbf{b}_h \in \mathbb{R}^2$ | 恒等偏置 | `[-1.0, 1.0]` |

> **LHS `b_zW ∈ [-7, 0]` 与 `log_s_W` 标定逻辑说明**：
> - 为避免初始个体第一拍就把出生初权 $W^{(0)}$ 瞬间洗平（即 $z_W \to 1$）或彻底冻死（$z_W < 10^{-5}$），将 `gen = 0` 的 `b_zW` 设在 `[-7.0, 0.0]`（对应零输入参考更新率 $z_W \in [0.0009, 0.50]$），同时允许进化向任意负/正方向突破（仅受 `raw5` 防数值溢出的 `±15` 软保护）；
> - **`make_zero_degen_v4_genome` 精确行为诚实说明**：拓扑部分与 V3 相同，全置 `0` 精确退化为欧氏 12-NN 同质 `Exc`；可塑性侧由于 `b_ze, b_zW` 在正常解码中夹在 `[-15, 15]`，置 `b_ze = b_zW = -15.0` 与 `W_z = U_z = W_h = U_h = b_h = 0` 时更新门退化至 $\sigma(-15) \approx 3.06 \times 10^{-7}$（近似静默，与绝对 `no_plast` 之严格 `plastic=False` 在连续 7,200 拍上有约 $1 - (1 - 3.06\times 10^{-7})^{7200} \approx 0.22\%$ 衰减，并非比特零）；正式 `no_plast` 消融直接通过核开关 `plastic=False` 关闭 Step ④ 实现比特精确零更新。

---

## 5. `12` 臂全对称对照矩阵、`2,560` 代多档落盘与内核算力规划

### 5.1 全对称 `12` 臂受控实验矩阵

全部 `12` 臂统一 `183D`、纯 2 类 Dale `allowed_types = (0, 1)`、`port_mode = typed`、$N_{\text{mid}} = 768$、严格局部 `32 选 12`、$D_b \equiv 1$、`PondWorld` $T = 7,200$ 真拍（`3 × 2,400` 宏观季 + 惯性 + 浓雾）、四岛 `meta4i_v3`（**`n_pop = 192, n_dev = 4 (2+2), n_islands = 4, migrate_every = 10, evo_gens = 2560, seed = 0, d_idx = None`**），种子集（`dynamic_dev -> 20000+`、`val_dev = 10000..10019`、`eval = 5201..5220`）与 V3 一模一样，确保分数可跨代直接对比：

| 序号 | 臂名 (`ALL_V4_ARMS`) | 机身 (`body`) | 激活 (`act`) | 迹 (`trace`) | 基因维 | 核心对照问题 |
|---:|---|---|---|---|---:|---|
| 1 | `v4_jelly_bitanh_diff_gru2d` | `jelly` | `bitanh` | `diff` | `183D` | 全向底盘 + 连续双向激活 + 差分输出 `h_t - h_{t-1}` + 裸输入原味 2D GRU 主力对标 V3 `#1 (+0.1204)` |
| 2 | `v4_jelly_bitanh_state_gru2d` | `jelly` | `bitanh` | `state` | `183D` | 对标 `diff`：2D GRU 自带记忆门后，裸状态 `h_t` 是否不再劣于差分，能否摆脱 V3 `#3` 权爆 |
| 3 | `v4_jelly_postanh_diff_gru2d` | `jelly` | `postanh` | `diff` | `183D` | 检验偏置门控与 `2,560` 代能否救活 V3 `#23 (+0.0042)` 的单边差分早衰锁定 |
| 4 | `v4_jelly_postanh_state_gru2d` | `jelly` | `postanh` | `state` | `183D` | 对标 V3 `#2 (+0.1030, 仍在爬坡)`：验证 `PosTanh + state` 经原味 2D GRU + `2,560` 代后的天花板 |
| 5 | `v4_jelly_lif_diff_gru2d` | `jelly` | `lif` | `diff` | `183D` | 检验脉冲跳变 `Δh ∈ {-1, 0, +1}` + 2D GRU 能否守住 V3 `#15` 的双记忆（`omit_ctx + zero_h_fog`）并把分拉高 |
| 6 | `v4_jelly_lif_state_gru2d` | `jelly` | `lif` | `state` | `183D` | **直接验算 V3 `#12` 症结**：2D GRU 凸包锁权后，是否还重演 `16 万` 硬开关与线性权爬 |
| 7 | `v4_fish_bitanh_diff_gru2d` | `fish` | `bitanh` | `diff` | `183D` | 差速游鱼 + 第一视角 + 差分 `2D GRU`，检验能否突破 V3 游鱼天花板（`+0.0672`） |
| 8 | `v4_fish_bitanh_state_gru2d` | `fish` | `bitanh` | `state` | `183D` | 差速游鱼 + `BiTanh + state` 原味 `2D GRU` |
| 9 | `v4_fish_postanh_diff_gru2d` | `fish` | `postanh` | `diff` | `183D` | 差速游鱼 + 单向拮抗肌 `PosTanh + diff` 对标 V3 `#10 (+0.0457)` |
| 10 | `v4_fish_postanh_state_gru2d` | `fish` | `postanh` | `state` | `183D` | 差速游鱼 + 单向拮抗肌 `PosTanh + state` 对标 V3 `#9 (+0.0458)` |
| 11 | `v4_fish_lif_diff_gru2d` | `fish` | `lif` | `diff` | `183D` | 差速游鱼 + 纯脉冲肌肉 `LIF + diff` |
| 12 | `v4_fish_lif_state_gru2d` | `fish` | `lif` | `state` | `183D` | 差速游鱼 + 纯脉冲肌肉 `LIF + state` 对标 V3 `#7 (+0.0613)`（告别 `1.12e9` 权爆） |

### 5.2 四档检查点落盘、10 项配对消融与 2D GRU 专项审计

1. **四档检查点与同口径对比协议**：
   - 在演化进程 **`gen ∈ {640, 1280, 1920, 2560}`** 四处自动落盘精英基因组与验证分快照（其中 `gen = 1280` 若有充裕算力可顺跑简化 20 世盲测摘要，`gen = 2560` 执行完整 10 项消融 + 轨迹 + Top-4 扩脑/跨机身/延寿/损伤加试）；从而清楚区分“架构改动本身在 `1,280` 代内的效果”与“`1280 → 2560` 代延训额外带来的收益”。
2. **沿用 V3 全部 10 项配对因果消融 + 生态/收敛指标**：
   - `no_plast`、`shuf_rew`、`omit_sens`、`omit_ctx`、`no_fog`、`zero_h_fog`、`freeze_mid_plast`、`euclid_topo`、`ablate_inhib`、`tax_neg005`（注：`tax_neg005` 用于观测无 $\bar{r}$ 原味 2D GRU 对 `-0.05` 恒定负奖赏偏置的实测抗压曲线）；
   - 保留 Top-4 扩展加试（$N_{\text{mid}} \in \{384, 768, 1152\}$、跨机身 `jelly ↔ fish`、$T = 14,400$ 延寿、25% 中层损伤）与运动学审计（食物刹车/毒物加速 `orthokinesis_ratio`、趋化 `cos_to_food`）。
3. **V4 2D GRU 专项审计（接入未来看板展示）**：
   - **四门活跃分位数**：在留出 rollout 中统计全网与 `Exc / Inhib` 分开的更新门 $z_e, z_W$、重置门 $r_e, r_W$ 的 `[p10, med, p90, mean]`，核实是否真用上了稀疏开关/强权保记忆，而非退化成常数门或饱和死门；
   - **裸输入偏导雅可比与交叉敏感性审计**：因裸输入不含手工 $\delta e$ 乘积，额外在典型工作点 $(e, W) \in \{(-0.5, 1), (0, 0), (+0.5, 1), (+0.5, 5)\}$ 与四象限 $(p^{\text{in}}, \psi, r) \in \{±1\}^2 \times \{±0.2\}$ 采样评估 $\Delta W$ 真值表，量化进化出的 2D GRU 是否真实学出了四象限三因子符号逻辑与“长时程锁迹/遇奖清迹”；
   - **双状态 12 段成体生命周期**：同步记录 `e_mid / e_mot` 与 `W_mid / W_mot` 在 `0..7200` 的 12 段曲线与稳态分型。

### 5.3 NVRTC 纯 FP32 内核设计预算与耗时估算

沿用 [celltype_v3_kernel.py](../../../experiments/evo/brains/celltype_v3_kernel.py) 验证通过的 `v2_warp_pipe`（32-lane warp 并行感官核 + 两阶段物理流水线 + `--fmad=false` 纯 IEEE-754 FP32）：
- **SMEM 从 `160 B` 降至 `136 B`**：只需广播 1 套 34 个 float 共享 2D GRU 权重（`s_gru[34]`，不再需要双份 `2×20 = 40` 个 float，也不再按 `node_type` 做两套可塑性切换分支，只用直接读取的 `n_p4` 中的 `s_W, b_ze, b_zW`）；
- **寄存器零新增（`+0` 每边状态变量）与本地 Stage 0 实测验证**：突触三维状态 `W_s[12]`、`e_s[12]`、`nb_pk[12]` 原地保留，2D GRU 仅多出局部临时标量 `ze, zW, re, rW, he, hW`；在本地 `RTX 4060 Ti (sm_89)` 实测探测全部 `196` 个内核（`192` rollout 对应 `144` `.cubin` + `4` `dev_wire_fused`），**`196/196` 严格 `0 B` local spill**，核心规模 $N_{\text{mid}} = 768$ 仅用 **`70–72 regs`**（优于 `<= 76 regs` 设计目标），全尺度最高 `119 regs`、最高共享内存 `19,372 B`；
- **双 `RTX 4090` 算力预算（按每代全种群 `B_per_gen = 1,536` 实测折算）**：本地 `RTX 4060 Ti (34 SMs)` 微基准实测 `B_bench = 768, N = 768, T = 240` 单波耗时 **`46.70 ms`**，按每代真实种群评价量 `B_per_gen = 2 × 192 × 4 = 1,536`（`2.0` 波）与 `T = 7,200` 真拍推算为 **`~3.14 s/gen`**；按 SM 数比例线性折算至 `RTX 4090 (128 SMs)` 为 **`~0.83 s/gen`**，即 `12 臂 × 2,560 代` 核心演化约 **`7.11 GPU-hr`**（计入 `@1280` 同代盲测与 Top-4 扩展加试约 `7.1–8.0 GPU-hr`，**`2×RTX 4090` 并行墙钟仅约 `3.6–4.2` 小时**）。

---

## 6. Stage 0 预检实测与 AutoDL `RTX 4090` 实跑算力账单

1. **双平台 Stage 0 五项硬门禁全过**：
   - **本地主机 `RTX 4060 Ti (sm_89)` 预检（`80.6 s`）**：全部 **`196/196`** 编译内核（`4` 尺度 `dev_wire_fused` + `192` 滚动变体 `N_mid ∈ {192, 384, 768, 1152} × 2 bodies × 3 act × 2 trace × plastic(0/1) × no_abl(0/1)`）实测 **`local_spill_bytes == 0`**、`70–72 regs` (`n768`) / `max_regs = 119`、`max_smem = 19,372 B`；PyTorch vs CUDA 全 `12/12` 臂逐拍等价 **`max_pos_diff = 1.13e-6, max_rew_diff = 3.37e-6, max_W_diff = 1.19e-6, max_e_diff = 9.83e-7, respawn_diff = 0.0, chunk_diff = 0.0`**；`omit_sens == 0.0`、`dual_perm == 0.0`、`no_plast <= 0`、`s_to_m_shortcuts == 0`、`s_out_min >= 1`、严格 Dale $W \ge 0$、动态扩脑 `{384, 768, 1152}` 与 `gen = 0` LIF 存活实测 **`mid_alive = 0.8333 / mid_gold = 0.5260 / mot_alive = 0.5104 / gold_mob = 0.1563`**。
   - **云端主机 `RTX 4090 (sm_89, 128 SMs, 23.55 GB VRAM)` 实机预检（`493.53 s`，含首批源码编译 cache）**：全部五项门禁 `PASS`，实测单波微基准 `B = 768, N = 768, T = 240` 耗时 **`13.043 ms`**（`7,200` 拍 `0.783 s`），推算 `B_per_gen = 1,536` 为 `0.877 s/gen`。
2. **AutoDL 10 卡全量运行耗时、费用明细与收尾修复**：
   - 实际调度 `8×RTX 4090 + 2×RTX 4090D`（共 9 个独立按量计费容器）并行跑完 `12 臂 × 2,560 代`、`@1280` 检查点盲测、10 项配对因果消融、12 段成体 `(e, W)` 审计、代表世界轨迹与 Top-4 扩展加试；单臂纯演化墙钟 `43.9–64.1 分钟`（均 `1.02–1.47 s/gen`，合计 **`40,088.7 s ≈ 11.14 GPU-h`**；两台 `4090D` 分别承担 `#5` 与 `#11`）。
   - AutoDL 账单总消耗从 `¥34.26` 至 `¥8.83` 共 **`¥25.43`**（含 `11.34 GPU-h` 计算及初始化/预检/热修复重跑/销毁费用），全部 `114` 份本地归档文件（`12 × 9` 核心运行文件 + `stage0_preflight.json` + `4` 份 `*_s0_extra_exams.json` + `celltype_v4_g4_summary.json`）均通过 SHA-256 与合法 JSON 校验并存盘于 `data/celltype-graph/v4_g4_runs/`，9 个云端实例已全部关机释放清零。
   - **归档期内排查并修复的两个工程问题**：
     1. *`tlog.hof_ver` 张量序列化异常*：`train_v4_arm` 在 `milestones.*.hof_ver` 中缓存了 `torch.Tensor` 基因组，导致旧 `_atomic_write_json` 在 `eval` 写盘时报错；已在 [io_utils.py](../../../experiments/evo/io_utils.py) / [runner.py](../../../experiments/evo/runner.py) 与 [celltype_v4.py](../../../experiments/evo/brains/celltype_v4.py) 配备递归 `_json_sanitize` 并补充单元测试，热更新 9 容器后全部干净落盘；
     2. *`compute_v4_gru2d_audit` 主导型偏置*：原函数解析真值表与 `reset_at_reward` 默认仅评估 `V4_TYPE_EXC` 节点参数（即便 `#1/#2` 已分化出 `95%–100% Inhib`）；现已扩展为同时输出 `Exc / Inhib` 双类解析结果（`per_type_analytical`）并自动对齐主导细胞型（`dominant_type`），同步在 [interface.py](../../../experiments/evo/dashboard/interface.py) 中对称剔除灭绝 `Exc` 臂的中性参数漂移（如 `#2`）。

---

## 7. `12 臂 × 2,560 代` 全量盲测总榜与因子主效应

> 本节全部数据由 [`interface.py`](../../../experiments/evo/dashboard/interface.py) 与 `data/celltype-graph/v4_g4_runs/` 真实产物直接汇总，交互式曲线、成体 `(e, W)` 轨迹及 `70` 臂跨代看板见 [**`docs/evidence/celltype-graph-v4/celltype_dashboard.html`**](../../evidence/celltype-graph-v4/celltype_dashboard.html)。

### 7.1 `12` 臂 `@1280` vs `@2560` vs `V3-MLP@1280` 完整排行榜（`EVAL 5201..5220`）

| 排名 | 实验臂 (`arm`) | 因子 (`机身/激活/迹`) | **`J_life@2560 ± std`** (`失败率`) | `@1280` (`Δ1280→2560`) | 对标 `V3-MLP` | `S0 / S1 / S2` | **`Rev240`** | `Fog / Clr` | `E% / I%` | `mot_types` | `Fire / Alw1 / MDead` | `Ortho / cosF` | 演化趋势 / 成体体制 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| **1** | **`v4_jelly_bitanh_state_gru2d`** | `jel / bi / state` | **`+0.1566±0.0096`** (`0%`) | `+0.1473` (`+0.0092`) | `+0.0918` | `+.179/+.176/+.114` | **`+.0769`** | `+.164/+.153` | `5.1 / 94.9` | `[1,1,1,1]` | `98.2% / 0.0% / 0%` | `4.44× / +.462` | 伪平台 (`gru_norm`) / 权爆 (`wM=566, wMot=0.64`) |
| **2** | **`v4_jelly_bitanh_diff_gru2d`** | `jel / bi / diff` | **`+0.1135±0.0086`** (`0%`) | `+0.1099` (`+0.0036`) | **`+0.1204`** | `+.129/+.123/+.088` | `+.0600` | `+.114/+.113` | `0.0 / 100.0` | `[1,1,1,1]` | `92.7% / 0.0% / 0%` | `4.57× / +.334` | **收敛/慢尾** / **健康稳态 (`wM=6.4, wMot=0.64`)** |
| **3** | **`v4_jelly_postanh_diff_gru2d`** | `jel / pos / diff` | **`+0.1092±0.0135`** (`0%`) | `+0.0970` (`+0.0123`) | `+0.0042` | `+.135/+.118/+.075` | `+.0625` | `+.113/+.107` | `100.0 / 0.0` | `[0,0,0,0]` | `75.5% / 0.0% / 0%` | `2.88× / +.285` | 伪平台 (`gamma_d, gru`) / **健康稳态 (`wM=101, wMot=10.8`)** |
| **4** | **`v4_jelly_postanh_state_gru2d`** | `jel / pos / state` | **`+0.1057±0.0145`** (`0%`) | `+0.0893` (`+0.0164`) | `+0.1030` | `+.127/+.121/+.069` | `+.0498` | `+.109/+.104` | `100.0 / 0.0` | `[0,0,0,0]` | `34.8% / 0.0% / 0%` | `3.88× / +.266` | **仍在爬坡 (`ρ=+.72`)** / **健康稳态 (`wM=28.7`)** |
| **5** | **`v4_jelly_lif_state_gru2d`** | `jel / lif / state` | **`+0.1010±0.0157`** (`0%`) | `+0.0968` (`+0.0043`) | `+0.0424` | `+.126/+.113/+.065` | `+.0352` | `+.103/+.099` | `84.0 / 16.0` | `[0,0,0,0]` | `51.9% /` **`31.5%`** `/ 0%` | `2.85× / +.274` | 伪平台 (`exc_s_W`) / **健康稳态 (`wM=9.7`)** |
| **6** | **`v4_fish_postanh_diff_gru2d`** | `fish / pos / diff` | **`+0.0625±0.0660`** (`40%`) | `+0.0519` (`+0.0107`) | `+0.0457` | `+.071/+.073/+.043` | `+.0262` | `+.061/+.063` | `82.6 / 17.4` | `[0,0,0,1]` | `44.6% / 0.5% /` `25.0%` | **`6.68× / +.455`** | 伪平台 (`inh_b_zW, gru`) / 权爆 (`wM=660, wMot=461`) |
| 7 | `v4_fish_bitanh_state_gru2d` | `fish / bi / state` | `+0.0545±0.0606` (`25%`) | `+0.0486` (`+0.0058`) | `+0.0509` | `+.060/+.066/+.037` | `+.0267` | `+.052/+.056` | `100.0 / 0.0` | `[0,0,0,0]` | `72.0% / 0.0% / 0%` | `7.56× / +.375` | **收敛/慢尾** / 权爆 (`wM=1956, wMot=0.26`) |
| 8 | `v4_fish_bitanh_diff_gru2d` | `fish / bi / diff` | `+0.0511±0.0171` (`0%`) | `+0.0458` (`+0.0054`) | `+0.0437` | `+.064/+.057/+.032` | `+.0253` | `+.052/+.050` | `27.9 / 72.1` | `[0,1,1,1]` | `66.2% / 0.0% / 25.0%` | `3.79× / +.201` | 伪平台 (`exc_b_zW, gru`) / **健康稳态 (`wM=3.8`)** |
| 9 | `v4_fish_lif_state_gru2d` | `fish / lif / state` | `+0.0401±0.0660` (`40%`) | `+0.0268` (`+0.0134`) | **`+0.0613`** | `+.045/+.046/+.029` | `+.0201` | `+.040/+.040` | `33.9 / 66.1` | `[1,1,0,0]` | `11.7% / 0.0% / 49.4%` | `1.78× / -.042` | 伪平台 (`exc_lam_u, gru`) / **健康稳态 (`wM=243`)** |
| 10 | `v4_jelly_lif_diff_gru2d` | `jel / lif / diff` | `+0.0398±0.0090` (`0%`) | `+0.0386` (`+0.0012`) | `+0.0280` | `+.054/+.045/+.020` | `+.0166` | `+.041/+.039` | `100.0 / 0.0` | `[0,0,0,0]` | `34.4% / 0.0% / 0%` | `5.06× / +.137` | 伪平台 (`gamma_d, exc_b_zW`) / **健康稳态 (`wM=148`)** |
| 11 | `v4_fish_postanh_state_gru2d` | `fish / pos / state` | `+0.0387±0.0493` (`40%`) | `+0.0335` (`+0.0052`) | `+0.0458` | `+.045/+.050/+.021` | `+.0065` | `+.038/+.039` | `81.0 / 19.0` | `[0,1,0,0]` | `67.3% / 0.0% / 25.0%` | `1.36× / +.036` | 伪平台 (`inh_b_zW, gru`) / **健康稳态 (`wM=2.2`)** |
| 12 | `v4_fish_lif_diff_gru2d` | `fish / lif / diff` | `+0.0290±0.0521` (`60%`) | `+0.0201` (`+0.0089`) | `+0.0283` | `+.033/+.033/+.021` | `+.0260` | `+.028/+.029` | `49.5 / 50.5` | `[1,1,0,1]` | `26.9% / 0.0% / 39.1%` | `2.77× / -.034` | 伪平台 (`gru_norm`) / 权爆 (`wM=1.6e5, wMot=2.1e4`) |

### 7.2 跨代总均值（vs `V3-MLP`）与三因子主效应裁决

| 聚合维度 / 因子水平 | `V3-MLP@1280` 均值 | `V4@1280` 均值 | `V4@2560` 均值 (`中位数 / 最高`) | 核心对比结论 |
|---|---:|---:|---:|---|
| **全 `12` 臂总均值** | `+0.0555` | `+0.0671` (`+21.0%`) | **`+0.0752`** (`+0.0585 / +0.1566`, **`+35.5%`**) | **12/12 臂在 `1280 → 2560` 全数正增长**（`+0.0012` 至 `+0.0164`），证实零手工裸 2D GRU + 全维细粒度杂交不仅自立门户且大幅拉开上限 |
| **`body`: `jelly` (`6` 臂) vs `fish` (`6` 臂)** | `+0.0650` vs `+0.0460` | `+0.0965` (`+48.5%`) vs `+0.0378` (`-17.8%`) | **`+0.1043`** (`+0.1075 / +0.1566`, **`+60.5%`**) vs `+0.0460` (`+0.0456 / +0.0625`, `0.0%`) | `jelly` 全面爆发并创系列新高；`fish` 受限差速非完整约束与随机运动置换（仅到 `@2560` 追平 V3 均值） |
| **`act`: `BiTanh / PosTanh / LIF`** | `+0.0767 / +0.0497 / +0.0400` | `+0.0879 / +0.0679 / +0.0456` | **`+0.0939`** / `+0.0790` / `+0.0525` | 三路较 `V3-MLP` 全面上涨（**`PosTanh` `+59.1%`** 并把 V3 `#23` 死臂 `+0.0042` 救活至 **`+0.1092`**；`Jelly LIF state` 达 **`+0.1010`**, 翻 V3 的 `2.38×`） |
| **`trace`: `state` vs `diff`** | `+0.0659` vs `+0.0451` | `+0.0737` vs `+0.0605` | **`+0.0828`** (`+0.0778 / +0.1566`) vs `+0.0676` (`+0.0568 / +0.1135`) | V4 如期反转 V3 趋势：**2D GRU 自带循环门控与双状态后，裸 `state` 全面反超手工差分 `diff`** |

---

## 8. `10` 项配对因果消融与 Top-4 扩展加试

### 8.1 全 `12` 臂 `10` 项配对因果消融表（`Δ vs 基准`, `* / ** / ***` 表 $p_{\text{exact}} < 0.05 / 0.01 / 0.001$）

| 排名 | 实验臂 (`arm`) | 基准 `J` | `NoPl` (`no_plast`) | `ShufR` (`shuf_rew`) | `OmitS` (`omit_sens`) | `OmitCtx` (`omit_ctx`) | `NoFog` (`no_fog`) | **`ZeroH`** (`zero_h_fog`) | `FrzM` (`freeze_mid_plast`) | `Euc` (`euclid_topo`) | `AblI` (`ablate_inhib`) | `Tax05` (`tax_neg005`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `v4_jelly_bitanh_state_gru2d` | `+0.1566` | **`-.194***`** (`-.038`) | **`-.177***`** (`-.021`) | `-.156***` (`0.000`) | `-.004` | `-.003` | `-.010*` | **`-.111***`** (`+.045`) | **`-.186***`** (`-.030`) | `-.156***` (`0.000`) | `-.017***` (`+.139`) |
| **2** | `v4_jelly_bitanh_diff_gru2d` | `+0.1135` | **`-.160***`** (`-.040`) | **`-.135***`** (`-.014`) | `-.120***` (`0.000`) | **`-.008**`** | `-.003` | `-.010*` | **`-.155***`** (`-.035`) | `-.004` | `-.120***` (`0.000`) | `-.016***` (`+.104`) |
| **3** | `v4_jelly_postanh_diff_gru2d` | `+0.1092` | **`-.150***`** (`-.040`) | **`-.112***`** (`-.002`) | `-.110***` (`0.000`) | `+.004` | `-.002` | **`-.016**`** | **`-.110***`** (`+.000`) | **`-.123***`** (`-.014`) | `+.000` | `-.009` (`+.100`) |
| **4** | `v4_jelly_postanh_state_gru2d` | `+0.1057` | **`-.148***`** (`-.039`) | **`-.110***`** (`-.002`) | `-.109***` (`0.000`) | `-.001` | `+.000` | **`-.104***`** (`+.005`) | **`-.109***`** (`-.000`) | `-.002` | `+.000` | `-.010*` (`+.099`) |
| **5** | `v4_jelly_lif_state_gru2d` | `+0.1010` | **`-.101***`** (`0.000`) | **`-.107***`** (`-.007`) | `-.101***` (`0.000`) | `+.003` | `+.002` | **`-.021**`** | **`-.101***`** (`0.000`) | `-.005` | `+.004` | `-.006` (`+.095`) |
| **6** | `v4_fish_postanh_diff_gru2d` | `+0.0625` | **`-.081***`** (`-.019`) | **`-.074***`** (`-.011`) | `-.062***` (`0.000`) | `-.000` | `-.004` | **`-.061***`** (`+.001`) | **`-.057**`** (`+.005`) | `-.004` | `-.001` | `-.005` (`+.057`) |
| 7 | `v4_fish_bitanh_state_gru2d` | `+0.0545` | **`-.096***`** (`-.039`) | **`-.061***`** (`-.004`) | `-.057***` (`0.000`) | `+.002` | `+.000` | `-.002` | **`-.053***`** (`+.005`) | **`-.037***`** (`+.021`) | `+.000` | `-.006*` (`+.051`) |
| 8 | `v4_fish_bitanh_diff_gru2d` | `+0.0511` | **`-.090***`** (`-.038`) | **`-.060***`** (`-.008`) | `-.052***` (`0.000`) | `+.001` | `+.003` | `-.005` | **`-.033***`** (`+.019`) | **`-.057***`** (`-.005`) | `-.052***` (`0.000`) | `-.008` (`+.044`) |
| 9 | `v4_fish_lif_state_gru2d` | `+0.0401` | **`-.044**`** (`-.005`) | **`-.044***`** (`-.005`) | `-.040*` (`0.000`) | **`-.040*`** | `-.000` | `-.001` | `-.034*` (`+.005`) | `-.004` | `+.000` | `-.003` (`+.037`) |
| 10 | `v4_jelly_lif_diff_gru2d` | `+0.0398` | **`-.082***`** (`-.040`) | **`-.041***`** (`+.002`) | `-.043***` (`0.000`) | `-.004` | `-.003` | `-.003` | **`-.043***`** (`0.000`) | **`-.033***`** (`+.010`) | `+.000` | `-.007` (`+.036`) |
| 11 | `v4_fish_postanh_state_gru2d` | `+0.0387` | **`-.066***`** (`-.030`) | **`-.050***`** (`-.013`) | `-.036**` (`0.000`) | `+.004` | `+.006*` | `+.004` | **`-.053***`** (`-.017`) | `+.001` | `+.003` | `-.002` (`+.035`) |
| 12 | `v4_fish_lif_diff_gru2d` | `+0.0290` | **`-.035*`** (`-.001`) | **`-.040***`** (`-.006`) | `-.034*` (`0.000`) | **`-.007*`** | `-.004*` | `-.003` | `-.034*` (`0.000`) | `-.007` | `-.016` | `-.006` (`+.028`) |

> **因果核心读数**：全部 `12/12` 臂 `omit_sens == +0.0000`（暗室严格零自激），**`12/12` 全员通过 `no_plast`、`shuf_rew` 与 `freeze_mid_plast`**（其中 `#5 LIF` `no_plast = +0.0000`, $\Delta = -0.1005, p=2\times 10^{-6}$）；**`5/12` 臂显著依赖循环激活流 `zero_h_fog`**（尤其 `#4 postanh_state` 入雾清 `h` 直接跌回 `+0.0045` / $\Delta = -0.1040, p=2\times 10^{-6}$，`#6 fish_postanh_diff` 跌回 `+0.0011` / $\Delta = -0.0610$）；**无 `r_bar` 下的 `tax_neg005`** 在 Top-4 Jelly 上稳健扛住了 `-0.05` 恒定负税（保留 `89%–94%` 基准分，`#1` 从 `+0.1566` 仅降至 `+0.1390`）。

### 8.2 Top-4 冠军扩展加试（`jelly` Top-2 + `fish` Top-2）

| 排名 | 冠军臂 (`arm`) | **`N = 384 / 768 / 1152`** 零样本扩脑 | **跨机身迁移 (`source → target`)** | **2× 延寿 (`T = 14,400`, 前半→后半)** | **25% 中层损伤 (`J_life / 保持率`)** |
|---:|---|---:|---|---:|---:|
| **1** | **`v4_jelly_bitanh_state_gru2d`** | `+0.1529 / +0.1566 / +0.1532` | `jelly → fish`: **`+0.0475`**（零样本反超 3/6 亲训 Fish 臂） | **`+0.1542`** (`+0.1560 → +0.1523`) | **`+0.1492`** (**`95.3%`**) |
| **2** | **`v4_jelly_bitanh_diff_gru2d`** | `+0.1114 / +0.1135 /` **`+0.1175`** | `jelly → fish`: **`+0.0391`** | **`+0.1173`** (`+0.1202 → +0.1144`) | **`+0.1143`** (**`100.7%`**) |
| **6** | **`v4_fish_postanh_diff_gru2d`** | `+0.0578 / +0.0625 / +0.0615` | `fish → jelly`: `-0.0147` | **`+0.0632`** (`+0.0621 → +0.0642`) | **`+0.0601`** (**`96.1%`**) |
| **7** | **`v4_fish_bitanh_state_gru2d`** | `+0.0521 / +0.0545 / +0.0546` | `fish → jelly`: `-0.0058` | **`+0.0541`** (`+0.0574 → +0.0508`) | `+0.0436` (`80.1%`) |

---

## 9. 2D GRU 涌现机理、双状态成体生命期、收敛与诚实边界

1. **原味 2D GRU 在零手工乘法下演化出三种截然不同的突触物理机理**：
   - **模式 A（抑制态双通道分工：`#1 jelly_bitanh_state`, `94.9% Inhib` & `#2`, `100% Inhib`）**：将权重更新门压至近常数常开 **`z_W = [1.00, 1.00, 1.00]`**（`b_zW = +14.74`），同时把 **`z_e` 保留在稀疏动态区间 `[0.01, 0.22, 0.84]`**（`b_ze = -3.43`）且 **`r_e` `[0.00, 0.48, 1.00]`、r_W `[0.00, 0.53, 0.92]`**。从而将无约束符号状态 $e \in (-1, 1)$ 用作**长期符号记忆寄存器**，把 $W = \max(0, s_W \tilde{s}_{W})$ 活用作受 $(e, \mathbf{x})$ 即时门控的非负抑制阀门——正奖赏下瞬间脱抑制（$e = +0.5$ 时 $r = +0.2 \implies \overline{W}_{\text{new}} = 0.145$），负奖赏下立即加抑制（$r = -0.2 \implies \overline{W}_{\text{new}} = 0.420$，其中 $(+1, +1, -0.2)$ 达 `0.5737` vs `0.1319`）。
   - **模式 B（纯兴奋三因子符号翻转：`#4 jelly_postanh_state`, `100% Exc`）**：保留低静态漏率 **`z_e = [0.01, 0.02, 0.06]`、`z_W = [0.01, 0.11, 0.73]`、`r_e = [0.78, 0.83, 1.00]`**，自主长出依赖内部符号 $e$ 翻转的奖励覆写机制：当 $e = +0.5$ 时正奖赏 $r = +0.2$ 拉升权重（$\overline{W}_{\text{new}} = 4.970$，vs $r = -0.2$ 的 $1.762$），当 $e = -0.5$ 时在共活端口 $(+1, +1)$ 将权重直接压回 Dale `0.000`。
   - **模式 C（无状态 Bang-Bang 赢留输换：`#6 fish_postanh_diff`, `82.6% Exc`）**：直接将 `b_ze = -15.0` 压死使 **`z_e = [0.00, 0.00, 0.00]`** 并拉满 **`z_W = [1.00, 1.00, 1.00]`**（`s_W = 15.62`），退化为每拍根据瞬时 $(p^{\text{in}}, \psi, r)$ 硬切换 $W \in \{0, +15.62\}$ 的无 Trace 瞬时开关。
2. **成体 12 段 $(e, W)$ 生命周期（彻底治好 `early_freeze` 与 $10^9$ 失控）**：
   - 全场 **`8 healthy / 4 explosion / 0 early_freeze`**——彻底消除 V3 `6` 臂早衰冻结与 $1.12 \times 10^9$ 权爆；`#2 v4_jelly_bitanh_diff_gru2d` 7,200 拍全寿命保持 `|W_mid|max = 6.37, |W_mot|max = 0.64, dw_ratio = 0.38`、`#1` 运动端稳在 `|W_mot|max = 0.64`（中层存在个别高电导脉冲节点至 `566.1` 归入 `explosion`，`末段均值 = 1.360`）。全 `12` 臂无一发生 $e$ 信道爆炸（严格满足定理 1：$|e| \le 1.000$）。唯一飙到 `162,754.8` 的 `#12 fish_lif_diff` 恰好验证了设计风险第 3 条：进化主动把无硬小限的 `type5[Inhib].s_W` 推至 `778.6`（配 `W_node` 行放大触及 `exp(12)` 软顶）。
3. **去中性化参数收敛、种群真爬坡 vs 退化发散，与高 `pmax` 假象排查**：
   - 经 `interface.py` 对 `Exc/Inhib` 双侧对称剔除灭绝细胞中性维后，12 臂末代趋势呈 **`1 climbing (#4, ρ=+.72) / 2 converged (#2, #7) / 9 fake_plateau`**：活跃演化集中在大参数与 `gru_norm` 缓慢打磨（如 `#1 gru_norm: 12.23 → 16.25, ρ=+.87`）。
   - `#5 (pmax=348k / g_elite[96]=48.8)`、`#2 (pmax=131k / g_elite[91]=28,344)` 与 `#1 (pmax=2.2k / g_elite[101]=-1,726)` 暴露高 `pmax` 几乎全来自单一 **`f_wire.W1` 中性漂移维度**（`g[91], g[101]` 乘在非负 `d_tilde ∈ [0,1]` 上，致 `tanh` 隐节点 100% 饱和到 `±1`、方向导数恒零）。
   - **Jelly 真爬坡/慢熟 vs Fish 种群退化发散（实测 `gen_log` 轨迹对照 `data/celltype-graph/v4_g4_runs/*_s0_results.json`）**：
     - **Jelly 阵营全群稳步爬坡且核心规则收敛**：`#1 v4_jelly_bitanh_state_gru2d` 的 `mean_score` 从 `gen 640 (+0.1322) → gen 1280 (+0.1415) → gen 2560 (+0.1454)` 稳步走高；`#2` 从 `+0.0953 → +0.0995 → +0.1046`；`#3 v4_jelly_postanh_diff_gru2d` 从 `+0.0779 → +0.0932 → +0.0983 (gen 1920) → +0.1068` 持续慢熟；`#4 v4_jelly_postanh_state_gru2d` 从 `+0.0750 → +0.0785 → +0.0900 (gen 1920) → +0.0893`（峰值 `+0.0957 @ gen 2485`）；`#5 v4_jelly_lif_state_gru2d` 从 `+0.0836 → +0.0938 → +0.0974`。全 `6` 支 Jelly 臂（含 `#10` `0.437`）末代承担核心计算的 **Block 3（`34D` 2D GRU）种群标准差 `B3_std` 均稳定收紧在 `0.249–0.553`**（`#4 0.249`、`#5 0.425`、`#2 0.428`、`#10 0.437`、`#3 0.505`、`#1 0.553`）；
     - **Fish 阵营后半程种群退化发散、全靠 HOF 托底**：与 Jelly 相反，Fish 组虽靠 `meta4i_v3` HOF 精英留存维持 `@1280 → @2560` 留出盲测增分，但其种群均值在后半程震荡下挫且 `Block 3` 持续发散（`final B3_std = 0.674–2.531`）：**`#6 v4_fish_postanh_diff_gru2d`** `mean_score` 由 `gen 1275` 的 `+0.0163`（`gen 640` 为 `+0.0647`）退化跌穿零线至 `gen 2560` 的 **`-0.0021`**，同时 `B3_std` 从 **`1.880`** 发散至 **`2.531`**（仅靠 HOF 撑住 `best_cur = +0.0848` 与 `@2560 +0.0625`）；**`#7 v4_fish_bitanh_state_gru2d`** `mean_score` 由 `gen 1275` 的 **`+0.0326`**（`gen 640` 为 `+0.0614`）滑落至 `gen 2560` 的 **`+0.0123`**（`B3_std 0.869 → 1.016`）；**`#12 v4_fish_lif_diff_gru2d`** `mean_score` 由 `gen 1275` 的 **`+0.0230`** 降至 `gen 2560` 的 **`+0.0120`**，同时 `B3_std` 从 **`2.051`** 发散至 **`2.265`**（`#9` `gen 1280 +0.0470 → gen 2560 +0.0224`、`#8`/`#11` `B3_std` 分别涨至 `0.940 / 1.758`）。
4. **四项诚实科学局限（直接指向 [V5 `412D` 方案甲规格](celltype-graph-v5.md)）**：
   - **Fish 非完整差速动力学 + 逐世界随机 `inv_mot_perm` ($S_4$) 盲配彩票（实测 `world_means.j_life` 双峰分裂）**：核对 `EVAL 5201..5220` 逐世界 `world_means.j_life` 分布证实，6 支 Fish 臂中 `5` 支锁入右壁部分运动口失活或偏科打转（`mot_dead = 25%–49.4%`、`fail = 25%–60%`、`mean_speed = 0.0105–0.0192` vs Jelly `0.0149–0.0329`），把成年表现变成一场按每世随机 `inv_mot_perm` ($S_4$) 洗牌的赌博彩票——**`#6 v4_fish_postanh_diff_gru2d`**（`mot_dead = 25.0%`）有 **`11/20`** 个世界高居 **`> +0.08`**（全落在 `+0.1006 ~ +0.1335`），而 **`8/20`** 个世界崩跌至 **`<= +0.005`**（实测 `-0.0215 ~ -0.0044`，仅 1 世 `+0.0401`）；**`#9 v4_fish_lif_state_gru2d`**（`mot_dead = 49.4%`）有 **`6/20`** 个世界冲上 **`> +0.08`**（`+0.1236 ~ +0.1533`），而 **`12/20`** 个世界跌至 **`<= +0.005`**（`-0.0110 ~ +0.0027`，含 `+0.0060 / +0.0063` 共 `14/20` 世卡死）；**`#7 v4_fish_bitanh_state_gru2d`** 有 **`6/20`** 世 `> +0.08`（`+0.1216 ~ +0.1580`，单世峰值超水母 `#1` 均分）vs `5/20` 世 `<= +0.005`（`-0.0091 ~ -0.0005`）；`#11` `5/20 > +0.08` vs `9/20 <= +0.005`；`#12` `5/20 > +0.08` vs `12/20 <= +0.005`。反观 **`Jelly #1–#5`** 在全部 20 世无一落榜（`#1/#2/#3` `20/20`、`#4` `19/20`、`#5` `18/20 > +0.08`，全员 `0/20 <= +0.005`）：水母 4 向同构物理逼出通用重接地规则从而零样本跨体反超半数亲训鱼（而鱼自身还有“原地转向对准前身体中心不移动、无摄食一阶梯度却持续扣转向耗能”的物理陡坎）；
   - **Top-4 Jelly 与 `PosTanh` `Inhib` 灭绝的双漏洞根因**：`#1 (94.9% Inhib)`、`#2 (100% Inhib)`、`#3/#4 (100% Exc, node_frac=[1.0, 0.0])` 揭露全脑呈单型极化而非真 E/I 协同，其中 `PosTanh` 灭绝 `Inhib` 的直接根因有二：**（i）左壁 `Sens` 边豁免 Dale 非负约束**（保留有符号实值），令单边非负的 `PosTanh` 仅凭首层 `Exc` 携带正负感官权重即可直接完成“食正毒负”减法而绕过 `Inhib` 神经元；**（ii）`Exc` 与 `Inhib` 被迫共享同一套 `34D` 原味 2D GRU**，双方物理更新方向相反却抢夺同套门控参数，促使进化直接淘汰弱势细胞型；
   - **`LIF` 残留常亮癫痫与 `diff` 劣势**：`#5 jelly_lif_state` 虽然冲上 `+0.1010`，但活体仍伴随 `always_1_frac = 31.5%`；而 `LIF diff` 两位（`#10 +0.0398`, `#12 +0.0290`）表现垫底；
   - **无标签 `S2` 上下文门控与 `revisit_240` 依然偏低，且外部 `r(t)` 仍是最后一项特权输入**：仅 `3/12` 臂显著通过 `omit_ctx`（`#2 -0.0079`, `#9 -0.0396`, `#12 -0.0074`），高分臂均偏好较快覆盖重学而非守住 `S0` 慢记忆底座（`Rev240` 最高仅 `+0.0769` vs `S0 +0.1794`），且净奖赏 `r(t)` 仍由环境直接算好硬灌全脑突触。上述四项实证病灶直接导出已立项锁版的下一代方案 [**`celltype-graph-v5` (`412D` 方案甲，已完成源码、11 项离线单测与 Stage 0 五门禁预检，尚未开训)**](celltype-graph-v5.md)：固定 `20/4` 解剖端口并前移鱼嘴（$r_{\text{mouth}} = 0.14$）、拔除外部 `r(t)` 改由左壁 `Zone 4` 输入 `[G_food, G_food, G_poison, G_poison]` 原味双通道内感受、中层纯组织统计 4 核团 $\pi$-加权半局部均值 $\bar{p}^{\text{nuc}}_k$ 配右壁固定 `2×4` 普通输出端口（`4` 肌肉 + `4` 全局广播神经元均值构 $g_0, g_1$）、纯非负 $w \in [0, 1]$ 胞体单乘 `s_W`、合并相平面 `(h_t, Δh_t)` 与 **`Exc / Inhib` 双型独立 `105D 4-GLU` 解耦 `(f,i)` 门 + 节点 `FiLM` + 直出 `u_rew` 环形换边头**。

---

## 10. 完整复现与看板重建命令

```powershell
# 1. 运行 V4 与统一接口/看板全部离线 CPU 单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v4.py experiments/evo/tests/test_evo_dashboard.py

# 2. 本地 Stage 0 五门禁预检与 AutoDL 自包含包构建
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v4
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v4

# 3. AutoDL RTX 4090 全量运行（云端 Bash）与本地重建汇总榜单
# python3 -uB -m experiments.evo run --preset v4 --gpus auto --runs-dir data/celltype-graph/v4_g4_runs
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v4 --runs-dir data/celltype-graph/v4_g4_runs

# 4. 统一 CLI 查看 V4 兼容规格与看板趋势状态，并重建 V0-V4 (70 臂) 通用离线交互看板
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v4
.\.venv\Scripts\python.exe -B -m experiments.evo.dashboard.interface inspect --version v4
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4 --out docs/evidence/celltype-graph-v4/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v4/celltype_v0_v4_unified_summary.json
```

