# 实验 `celltype-graph-v4`：减法收口、零手工特征原味 2D GRU 突触（`183D` 统一基因维）与 `12 臂 × 2,560 代` `PondWorld` 对照方案

> **实验代号**：`celltype-graph-v4`（专题 `06-celltype-graph` V4；12 臂全对称受控矩阵 `2 机身 (jelly / fish) × 3 激活 (BiTanh / PosTanh / LIF) × 2 迹 (diff / state) × 原味 2D GRU`，统一 `183D` 基因维数、纯 2 类 `Exc / Inhib`、`port_mode = typed`、`P = 16`、`A = 4` 无特权肌肉直读、$D_b \equiv 1$ 纯真拍同步闭环、连续 2D 池塘 `PondWorld` $T = 7,200$ 真拍）  
> **当前状态**：**已按用户拍板最终锁版并完成代码落地、统一接口注册、离线单测与本地 `RTX 4060 Ti (sm_89)` `Stage 0` 五项硬门禁预检全过（AutoDL `2×RTX 4090` 待开训）**。已落地源码与测试模块：[celltype_v4_model.py](../../../experiments/celltype_graph/celltype_v4_model.py)、[celltype_v4_kernel.py](../../../experiments/celltype_graph/celltype_v4_kernel.py)、[celltype_v4_g4.py](../../../experiments/celltype_graph/celltype_v4_g4.py) 与 [tests/test_celltype_v4.py](../../../experiments/celltype_graph/tests/test_celltype_v4.py)；池塘环境与演化外环分别复用 [celltype_v3_pond.py](../../../experiments/celltype_graph/celltype_v3_pond.py) 与（向后兼容扩展后的）[mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)。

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
  - [celltype_v3_pond.py](../../../experiments/celltype_graph/celltype_v3_pond.py)：全套 `PondWorld` 动力学、$C^1$ 紧支四次摄食核、A/B 斑块能量守恒与 SplitMix32 再生、无标签 3 宏观季节与乱序 Season 2、120 拍周期浓雾、双机身 `jelly / fish`、16 口 `typed` 感官、`dual_perm == 0.0` 规范逻辑序，以及开发/验证/留出盲测世界种子完全复用。
  - [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)：零退火四岛演化引擎 `run_meta4i_v3(..., d_idx=None, build_stream_fn=...)` 原样复用主干；已向后兼容追加三路混合交叉可选参数（`gene_uniform_prob`, `whole_swap_prob`，默认仍保持 `0.0 / 0.5` 完全等价 V0–V3）与里程碑检查点回调（`milestone_gens`, `milestone_cb`）。
  - [celltype_interface.py](../../../experiments/celltype_graph/celltype_interface.py) 与 [celltype_dashboard.py](../../../experiments/celltype_graph/celltype_dashboard.py)：已向 `CELLTYPE_REGISTRY` 正式注册 `"v4"`（12 臂 × 183D、`gru2d_audit` 与 V4 曲线指标；尚无 `*_results.json` 时自动跳过避免空页签，V4 落盘后即可一键纳入全系列看板）。
- **核心基准与术语表引用**：[design.md](../../design.md)、[graph-parameter-terms.md](../../graph-parameter-terms.md)、[V3 实测报告](celltype-graph-v3.md)、[V2 实测报告](celltype-graph-v2.md)、[experiments/celltype_graph/](../../../experiments/celltype_graph/README.md)。
- **已落地的 V4 模块**：
  - [celltype_v4_model.py](../../../experiments/celltype_graph/celltype_v4_model.py)：183D 基因组解码、统一 3D 发育（含 `n_p4 = [lam_u, s_W, b_ze, b_zW]`）、纯 FP32 PyTorch 原味 2D GRU 参考 rollout、12 臂配置、`gen = 640 / 1280 / 1920 / 2560` 原子里程碑存盘、2D GRU 门控与成体 `(e, W)` 分型审计；
  - [celltype_v4_kernel.py](../../../experiments/celltype_graph/celltype_v4_kernel.py)：基于 [celltype_v3_kernel.py](../../../experiments/celltype_graph/celltype_v3_kernel.py) `v2_warp_pipe` 骨架改写的纯 FP32（`--fmad=false`）2D GRU 片上融合内核（`34 floats = 136 B` SMEM 共享规则、`+0` 每边状态寄存器、零 `0 B` spill 硬校验、识别 `4090` 配置档）；
  - [celltype_v4_g4.py](../../../experiments/celltype_graph/celltype_v4_g4.py)：原生多卡 `AutoDL 2×RTX 4090` 断点续跑调度与打包 CLI（`--mode preflight / pack / run / summary`，支持 `--gpus auto`、`V4_G4_ARMS="jelly" / "fish" / "all"`、四档里程碑与 `@1280` 同代盲测横评）；
  - [tests/test_celltype_v4.py](../../../experiments/celltype_graph/tests/test_celltype_v4.py)：纯 CPU 离线回归单测（183D 统一维数、档 1 三路混合交叉与全维 DE、`milestone_cb` 回调、拓扑零退化、暗室零自激 `omit_sens == 0.0`、双机身 `dual_perm == 0.0`、原味 2D GRU 凸包有界与无补丁核验、10 项消融与打包归档校验）。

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

沿用 [celltype_v3_kernel.py](../../../experiments/celltype_graph/celltype_v3_kernel.py) 验证通过的 `v2_warp_pipe`（32-lane warp 并行感官核 + 两阶段物理流水线 + `--fmad=false` 纯 IEEE-754 FP32）：
- **SMEM 从 `160 B` 降至 `136 B`**：只需广播 1 套 34 个 float 共享 2D GRU 权重（`s_gru[34]`，不再需要双份 `2×20 = 40` 个 float，也不再按 `node_type` 做两套可塑性切换分支，只用直接读取的 `n_p4` 中的 `s_W, b_ze, b_zW`）；
- **寄存器零新增（`+0` 每边状态变量）与本地 Stage 0 实测验证**：突触三维状态 `W_s[12]`、`e_s[12]`、`nb_pk[12]` 原地保留，2D GRU 仅多出局部临时标量 `ze, zW, re, rW, he, hW`；在本地 `RTX 4060 Ti (sm_89)` 实测探测全部 `196` 个内核（`192` rollout 对应 `144` `.cubin` + `4` `dev_wire_fused`），**`196/196` 严格 `0 B` local spill**，核心规模 $N_{\text{mid}} = 768$ 仅用 **`70–72 regs`**（优于 `<= 76 regs` 设计目标），全尺度最高 `119 regs`、最高共享内存 `19,372 B`；
- **双 `RTX 4090` 算力预算（按每代全种群 `B_per_gen = 1,536` 实测折算）**：本地 `RTX 4060 Ti (34 SMs)` 微基准实测 `B_bench = 768, N = 768, T = 240` 单波耗时 **`46.70 ms`**，按每代真实种群评价量 `B_per_gen = 2 × 192 × 4 = 1,536`（`2.0` 波）与 `T = 7,200` 真拍推算为 **`~3.14 s/gen`**；按 SM 数比例线性折算至 `RTX 4090 (128 SMs)` 为 **`~0.83 s/gen`**，即 `12 臂 × 2,560 代` 核心演化约 **`7.11 GPU-hr`**（计入 `@1280` 同代盲测与 Top-4 扩展加试约 `7.1–8.0 GPU-hr`，**`2×RTX 4090` 并行墙钟仅约 `3.6–4.2` 小时**）。

---

## 6. 诚实风险披露与编码前待确认清单

> [!WARNING]
> **三项诚实科学风险（不在设计阶段假装它们不存在）**：
> 1. **纯裸 3D 输入在无反传 GA 下的四象限冷启动门槛**：标准 GRU 的门 $z, r \in (0, 1)$ 恒正、无符号反转能力，仅靠候选态内线性叠加 $\tanh(W_h \mathbf{x} + U_h(\mathbf{r}\odot \mathbf{s}) + \mathbf{b}_h)$ 与两步状态递归 $e \to W$ 去合成 $p^{\text{in}} \cdot \psi \cdot r$ 的符号交互，早期随机突变命中“正向三因子信用分配”的概率可能低于 V3（因为 V3 直接喂了现成的 $\delta e$ 乘积）。这是 V4 最值得实证检验的核心假说之一——看看在 `34D` 小块 + `192` 种群 + `2,560` 代预算下，进化能否突破这条冷启动门槛；
> 2. **自由非零偏置 $\mathbf{b}^{\text{node}}_{z}, \mathbf{b}_r, \mathbf{b}_h$ 的双刃剑效应**：虽然定理 2 证明它**绝不破坏暗室 `omit_sens == 0.0` 红线**，但在真实世界中，空闲突触可能会向演化出的静息权重缓慢漂移——这既可能变成稳态记忆回弹（有益），也可能在中途雾期/季切换时冲刷掉季 0 记忆（有风险），需要靠 12 段成体审计与 `revisit_240` 如实观测；
> 3. **未对 `s_W` 设额外小硬上限**：`s_W = exp(clip(..., -12, 12))` 只防浮点爆炸，不人为限制 `1..100`（严守不插拐杖原则）。如果 `LIF` 依然想借助高 `s_W` 做大电导开关，权重最高仍可到达较大量级，但凸包组合机制彻底封死了 V3 的无限累乘飙飞。

**本地 `RTX 4060 Ti (sm_89)` `Stage 0` 硬门禁预检（`--mode preflight`）实测五项全过（80.6s）**：
1. 全部 **`196/196`** 编译内核（`4` 尺度 `dev_wire_fused` + `192` rollout 变体 `N_mid ∈ {192, 384, 768, 1152} × 2 bodies × 3 act × 2 trace × plastic(0/1) × no_abl(0/1)`）实测 **`local_spill_bytes == 0`**、`70..72 regs` (`n768`) / `max_regs = 119`、`max_smem = 19,372 B`；
2. PyTorch vs On-Chip CUDA 全 **`12/12`** 臂逐拍等价全部 **PASS**：`max_pos_diff = 1.13e-6`、`max_rew_diff = 3.37e-6`、`max_W_diff = 1.19e-6`、`max_e_diff = 9.83e-7`、`respawn_diff = 0.0`、`live_diff = 1.19e-7`、`chunk_diff = 0.0`；
3. 全不变量、3 类执行器 `PondWorld` 基线与 `gen = 0` LIF 存活全部 **PASS**：`omit_sens == 0.0`、`dual_perm == 0.0`、`no_plast <= 0`、`s_to_m_shortcuts == 0`、`s_out_min >= 1`、严格 Dale $W \ge 0$、动态扩脑 `{384, 768, 1152}` 与 `gen = 0` LIF 存活实测 **`mid_alive = 0.8333 / mid_gold = 0.5260 / mot_alive = 0.5104 / gold_mob = 0.1563`**；AutoDL 自包含压缩包已生成至 `data/celltype-graph/v4_g4_pack/celltype_v4_g4_pack.tar.gz`（`60` 个 `.py` + `AUTODL_4090_LAUNCH_COMMANDS.md` + `manifest.json`，零测试与零凭据）。
