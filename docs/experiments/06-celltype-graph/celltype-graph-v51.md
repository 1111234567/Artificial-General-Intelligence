# 实验 `celltype-graph-v51`：无雾双营养稳态池塘（`PondWorld-V5.1`）与自然空间遗传外环（`ga_natural`）在冻结 `412D` 大脑上的 `2` 臂游鱼实验设计

> **实验代号**：`celltype-graph-v51`（专题 `06-celltype-graph` V5.1；**100% 冻结 V5 `412D` 方案甲发育大脑**，仅改造世界生态 `PondWorld-V5.1` 与进化外环 `ga_natural`；缩窄至纯游鱼 `fish` × 双单边非负/脉冲激活 `{PosTanh, LIF}` × 纯 `rewire` 连接体制共 **`2` 臂** × `seed = 0` × `evo_gens = 5,120` 代 × `32` 个 NVRTC 滚动内核变体）  
> **架构迁入注记**：**代码已全量迁入三层正交平台 [`experiments/evo/`](../../../experiments/evo/README.md)**（`brains/` × `worlds/` × `ops/`；本专题对应预设 `--preset v51` 或正交参数 `--brain celltype_v5 --world pond_homeostat --op ga_natural`）。  
> **当前状态**：**已完成源码实现（[pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py) · [ga_natural.py](../../../experiments/evo/ops/ga_natural.py) · [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) · [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) · [runner.py](../../../experiments/evo/runner.py) / [presets.py](../../../experiments/evo/presets.py)）、RTX 4060 Ti Stage 0 五门禁预检、`50` 文件 AutoDL 打包与 AutoDL `2 × RTX 4090 × 5,120` 代全量完训归档（`data/celltype-graph/v51_g4_runs/`），并已并入 [V0–V5.2 86 臂统一看板](../../evidence/celltype-graph-v52/README.md)**。实测 `v51_fish_lif_rewire J_life = +0.003052`、`v51_fish_postanh_rewire J_life = +0.000802`；后续四路只读审计定位于迁移出生种子回归与世界/外环底层结构冲突，已由 [V5.2 第一性原理重写](celltype-graph-v52.md) 彻底接棒（详见下文 §5.4 实测与审计收口）。  
> **冻结 V5 基准与后续引用**：[celltype-graph-v5 实测报告](celltype-graph-v5.md) · [**celltype-graph-v52（V5.2 完训剖析）**](celltype-graph-v52.md) · [**V0–V5.2 86 臂证据包**](../../evidence/celltype-graph-v52/README.md) · [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) · [pond_v5.py](../../../experiments/evo/worlds/pond_v5.py) · [design.md](../../design.md) · [graph-parameter-terms.md](../../graph-parameter-terms.md)

> [!IMPORTANT]
> **V5.1 核心设计裁决（“零改脑、双轮破局”）**：
> 1. **大脑架构 100% 冻结于 V5 `412D` 方案甲**：直接复用 [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py) 中的 `V5_DIM = 412`、`V5_BLOCKS`、`init_v5_genome`、`canonicalize_v5_genome`、`decode_v5_genomes`、`develop_v5_batch`、`N_mid = 768`（`N_tis = 776, N_src = 796`）、`G = 4` 个 3D 反射高斯核团 + `W_film (4×3)` + `W_node (4×3)`、固定 `20` 口左壁感官与右壁 `2×4` 普通输出神经元（`4` 肌肉 + 构 `g_0, g_1` 的 `4` 全局广播口）、纯非负 $w \in [0, 1]$ 配胞体单乘 `s_W`、以及 `Exc / Inhib` 双套独立 `105D 4-GLU + u_rew` 环形游标 `(e=0, w=0)` 静默试探换边。**V5.1 不修改任何神经动力学、突触可塑性或基因解码方程**；
> 2. **`2` 臂游鱼精简矩阵（`rewire` 严格超集收口 × `5,120` 代）**：基于 [V5 实测报告](celltype-graph-v5.md#71-12-臂-1280-vs-2560-完整盲测排行榜eval-52015220-零外部-r_env)，剔除正负双向符号翻转违背 Dale 定律的 `BiTanh` 及 V5 全灭（`0/6` 破局）的 `Jelly`，并进一步砍掉独立的 `static` 训练臂（因 `rewire` 是 `static` 的严格超集且 `b_rew` 初值保守、可由演化按需主动关停，同时在测试与检查点中仍保留 `no_rewire` 配对因果消融），严格收口为 **`ALL_V51_ARMS = ("v51_fish_postanh_rewire", "v51_fish_lif_rewire")`** 共 **`2` 臂**（单种子 `seed = 0`、`V51_DEFAULT_EVO_GENS = 5,120`、检查点 `V51_MILESTONE_GENS = (640, 1280, 2560, 3840, 5120)`、默认评估里程碑 `(2560, 5120)`、`412D`）；CUDA 滚动内核相应减半为 **`32` 个变体**（由 [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py) 动态拼接 `worlds/pond_homeostat.py` Warp-25 CUDA 片段，复用 `4` 个统一 `v5_develop_wire_fused` 融合发育核）；
> 3. **世界升级 `PondWorld-V5.1`**：彻底撤除 120 拍周期浓雾（恒设 $v_{\text{fog}} \equiv 1.0$），将“非此即彼的食物/毒物 + 外部季节线索”升级为**双营养稳态与胀满毒性（Two-Nutrient Homeostasis & Bloat Toxicity）**配单次中寿气味-营养反转（$T = 7,200$ 围绕 $t = 3,600$ 单次翻转）：`Zone 3 (12..15)` 传入内生饥渴驱力 $[d_1(t), d_1(t), d_2(t), d_2(t)]$、`Zone 4 (16..19)` 传入上一拍原味生理缓解/痛苦 $[g_{\text{relief}}(t-1), g_{\text{relief}}(t-1), g_{\text{distress}}(t-1), g_{\text{distress}}(t-1)]$，同时将游鱼行动耗能调低为 `V51_C_EFFORT = 0.0020`（外部净适应度 `r_env` 与能耗 `e_eff` **绝不入脑**）；
> 4. **外环升级 `ga_natural`**：彻底舍弃人工分岛迁移、外推插值与启发式表型配额，采用**100% 黑盒、零脑索引先验、100% 相位不变（`gen = 1 == gen = 5,120`）**的自然空间遗传外环——`8 × 24` 二维周期环面种群（`n_pop = 192`）、`5` 维可遗传对数分布元基因（`l_geo, l_gen, p_mut, sigma_mut, nu_tail` 配三角波光滑边界反射）、抗极端中性漂移的有界稳健遗传距离 $d_{\text{gen}} \in [0, 1)$、双光滑生殖隔离择偶核 $K_{\text{geo}} \cdot K_{\text{gen}} \cdot W_{\text{fit}}$（禁自交、仿射不变排名）、严格零外推同源片段交叉（逐位等位基因精确拷贝）、局域空间加权 Student-$t$ 重尾变异、同季父代-子代直接竞争与 Weibull 衰老死亡（$\tau_{\text{life}} = 25.0$）+ 邻域繁衍定殖，以及严格只读的被动观测器。

---

## 1. 研究动机：V5 实测病灶复盘与 V5.1“零改脑、双轮破局”立项依据

### 1.1 V5 `12` 臂全量实测证伪的四大结构性病灶

在 [V5 实测报告](celltype-graph-v5.md)（AutoDL `5 × RTX 4090`, `12 臂 × 2,560 代`, `EVAL 5201..5220`）中，冻结后的 `412D` 方案甲大脑已于冠军臂 **`#1 v5_fish_lif_rewire`**（`J_life = +0.0545 ± 0.0090`, 20/20 世全正 `fail = 0%`, `@1280 = +0.0487`, `Rev240 = +0.0229`, `Patches = 27.45`, `MeanSpeed = 0.0117`, `Fire = 3.29%`, `Always1 = 0.0%`, `MDead = 0%`）上首次同时跑通三项关键机制闭环：
- **零外部 `r_env` 注入下的生理内感受闭环与自产全局广播**：`omit_intero Δ = -0.06070`（$p_{\text{holm}} = 2.5\times 10^{-5}$）、`shuf_intero Δ = -0.06509`、`zero_glob Δ = -0.05789`，右壁广播 `(g_0, g_1)` 自发演化为带时滞的负价毒物警报器（`g0_vs_r_env` 峰值 `-0.4017 @ lag=-5`）；
- **不可伪造的持久突触与中期换边脚手架**：`no_plast Δ = -0.09698`、`freeze_mid_plast Δ = -0.06710`、`euclid_topo Δ = -0.02126`，而入雾清激活 `zero_h_fog` 无显著失分（`Δ = -0.00277`, $p_{\text{holm}} = 1.0$），证明记忆真实存入 `(e, w)`；且在 `m1280` 检查点动态换边达 `122,985` 次（转正率 `77.7%`, `no_rewire Δ = -0.00314`）；
- **扩展稳健性**：`2×` 长寿（`T = 14,400`）保持 `+0.0510`，`25%` 中层损伤保持率达 `104.3%`（`+0.0569`, $p = 0.276$）。

然而，V5 实测同时暴露了 **`11/12` 臂滞留零线** 以及 **`#1` 自身残留的四项深层局限**：

1. **高维冷启动悬崖与 V5 `Fish PosTanh` 失灵（`gen0 = -0.0375 < still = 0.0`）**：
   - 撤除外部 `r_env` 与感官负权后，`gen = 0` 宽域 LHS 随机采样个体普遍盲目游动误食毒物并支付高额行动耗能（V5 `c_effort = 0.010`），**`gen0` 中心均值低至 `-0.0375`**, 而四肌全闭的静止策略恰好稳拿 **`0.0000`**；
   - 在未筛选初始种群的 `412D` 搜索空间中，演化优先把 `4-GLU` 改写成“开局快速清零权重/锁死肌肉”以逃避 `-0.0375` 罚分——致使 **`v5_fish_postanh_static = -0.0003`**（`active_pos = 0.4%`, 后期完全冻结 `dw = 0.000`）、**`v5_fish_postanh_rewire = -0.0004`**（全局广播彻底塌零 `g_std = (0, 0)`, 退化为 `3.75M` 次空转重连）以及 **`v5_fish_lif_static = -0.0003`** 全部困死在零线附近；
   - 水母 `Jelly` 更是 `0/6` 全军未破局（`v5_jelly_postanh_{static,rewire}` 停滞在 `-0.0001 / +0.0001`, `speed = 0.0001..0.0002`），因其缺乏游鱼 `r_mouth = 0.14` 的转向即拉近一阶物理梯度，且 `BiTanh`（正负双极活动本身违反严格非负单极 Dale 传递语义，在 V5 中全员高耗能盲游或单型极化失败）在 V5 亦无任何胜算。
2. **`Inhib` 抑制细胞毫无生存需求（`node_frac = [1.0, 0.0]`，`ablate_inhib Δ = 0.0000`）**：
   - 在 V5 的二元“全好/全毒”固定嗅觉世界里，一旦早期某个纯 `Exc` 谱系率先靠“遇毒减速/反向推进”跨过零线，整群 `Inhib` 基因即因 `b_type` 漂移而退出表达；
   - 未表达的 `Inhib 105D`（`Block 5 [307:412]`）随即在进化中遭遇无约束中性漂移（`||4-GLU_Inhib||` 漂爆至 `101.2`、`B5_std = 2.060`，而表达中的 `Exc` 收敛于 `7.63`、`B4_std = 0.124`），且全局外推杂交（`BLX-0.30` / DE）会按欧氏距离放大失控方差并破坏未表达片段，形成阻止 `Inhib` 重新唤醒的基因屏障。
3. **`G = 4` 高斯核团配额塌缩至单核（`nuc 2 = 551/552`, `film_inter_nuc_std = 0.00083`）**：
   - 在单种群全局排序淘汰机制下，`softmax(nuc_w_mix_raw)` 赢者通吃导致几乎全部前景神经元塌缩入单一核团，`zero_semi` 在 `gen = 2560` 归零（尽管 `m1280` 曾真实承重 `Δ = -0.00508`）。
4. **`120` 拍周期浓雾起搏器过拟合（`no_fog Δ = -0.04443`）与 `omit_ctx` 零依赖（`Δ = -0.00020`）**：
   - `#1` 将 120 拍周期浓雾熄灭/复燃瞬变 $\Delta h_t$ 当作神经唤醒起搏器：一旦关闭浓雾（`no_fog`），`actPos` 由 `21.5%` 腰斩至 `10.5%`、发放率跌 `6.3×`（`3.29% → 0.52%`）、`S0/S1` 几近停游；同时演化完全忽略了 `Zone 3` 外部季节通道。

### 1.2 为什么 V5.1 仅凭 `PondWorld-V5.1` + `ga_natural`（零改脑）+ `2` 臂 `rewire` 游鱼即可精准靶向破解？

- **不改脑、不泄露脑先验，确保对照科学纯净**：`412D` 方案甲大脑本身已在 `#1` 证明了其结构完备性（无任何特权、严格 Dale、`4-GLU` 门控、双尺度自产调质与静默换边）；若同时改动大脑架构或在进化器中硬编码脑基因索引，将无法归因改进来源。V5.1 将 412D 大脑逻辑**100% 冻结**于统一模块 `experiments/evo/brains/celltype_v5.py`（按 `world_id = "pond_homeostat"` 与 `op_id = "ga_natural"` 正交参数化绑定），且外环 `ga_natural` 作为纯粹黑盒优化器，对 `412D` 内部块结构与表型指标一无所知（仅回调 `canonicalize_fn = canonicalize_v5_genome` 保持核团 $\mu_x$ 排序对齐）。
- **收口至 `2` 臂纯 `rewire` 游鱼 + `5,120` 代深度演化**：删除在 Dale 非负约束下语义扭曲的 `BiTanh` 与 `0/6` 破局的 `Jelly`；同时鉴于 `rewire` 严格包含 `static` 空间（`b_rew` 初值保守于 `[-5, -1]` 且 V5 `#1` 在 `m1920/m2560` 主动下调 `b_rew` 关停换边），砍掉单独的 `static` 训练臂（保留 `no_rewire` 因果消融用于检查点验证），集中算力对 `v51_fish_postanh_rewire` 与 `v51_fish_lif_rewire` 两臂单种子（`seed = 0`）运行 **`5,120` 代**深度演化（默认评估 `@2560 / @5120`）。
- **双轮靶向设计**：
  1. **`PondWorld-V5.1`（世界侧）**：彻底取消 120 拍浓雾（$v_{\text{fog}} \equiv 1.0$，根除节律起搏器作弊），调降鱼游动代谢成本（`V51_C_EFFORT = 0.0020`，缓和盲游冷启动悬崖），并将任务升级为**动态双营养稳态（$S_1, S_2$）+ 胀满毒害 + 单次中寿反转**：同一种化学嗅羽（A 或 B）既可能是“救命良药”（当对应营养 $S_k < 0.65$ 时），也可能是“胀满毒药”（当对应营养 $S_k^{\text{pre}} > 0.65$ 时）——从而从生态物理机制上强制要求大脑读取 `Zone 3` 内生饥渴驱力 `[d_1, d_1, d_2, d_2]` 与 `Zone 4` 缓解/痛苦 `[g_relief, g_distress]`，并把“按内生需要动态抑制/趋避某类气味”转化为对 `Inhib` 细胞群与 `Exc/Inhib` 分工的真实生存刚需；
  2. **`ga_natural`（自然空间进化外环）**：不借助任何人工表型筛选漏斗或硬编码遗传操作，完全依靠四项纯数学与自然生态原语破解冷启动与分化僵局：（a）**`8 × 24` 环面空间局部化 + 双光滑生殖隔离（$K_{\text{geo}} \cdot K_{\text{gen}} \cdot W_{\text{fit}}$）**自然孕育多局域亚群，使多核/异型探索谱系不被单核/早熟全局精英立刻挤灭；（b）**$\tanh(|\Delta x| / s_m)$ 有界稳健遗传距 $d_{\text{gen}}$ + 严格零外推同源片段交叉**彻底屏蔽百量级未表达基因中性漂移对物种距离和插值方差的破坏；（c）**可遗传对数空间 5 维分布元基因 + 局域 Student-$t$ 重尾变异**在无硬截断自然域自适应跳出死水区；（d）**Weibull 衰老死亡（$\tau_{\text{life}} = 25.0$）+ 邻域繁衍定殖**自然淘汰长期霸占环面格点的“零分躺平”幸运个体，把空位持续让渡给相邻更优子代。

---

## 2. 冻结 `412D` 方案甲大脑规格与模块边界（100% 复用 V5）

### 2.1 冻结大脑核心规格与精确符号表（引自 `experiments/evo/brains/celltype_v5.py`）

V5.1 **100% 冻结并复用**统一 412D 大脑模块 [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)（数学细节见 [celltype-graph-v5.md §3.2–§4](celltype-graph-v5.md#32-轻量-g--4-个-3d-高斯核团右壁固定-2--4-普通输出端口n_textout--8与规范发育)）：

- **规模与全组织端口配置**：
  - 中层纯组织神经元数 `DEFAULT_N_MID = 768`（扩展加试支持 `N_mid in {384, 768, 1152}`），其中立方背景格点 $N_{\text{bg}} = 6^3 = 216$（按 $\operatorname{round}((0.28 N_{\text{mid}})^{1/3})^3$），前景核团神经元 $N_{\text{fg}} = N_{\text{mid}} - N_{\text{bg}} = 552$；
  - 固定左壁感官口 `V5_P_SENS = 20`（$x = 0$，`5 × 4` 网格）；右壁固定普通输出神经元 `V5_N_OUT = 8`（$x = 1$，`2 × 4` 网格）：第 1 排 $z = 0.25$ 为 `V5_A_PORTS = 4` 肌肉 `[fwd, back, left, right]`（$j = N_{\text{mid}}..N_{\text{mid}}+3$），第 2 排 $z = 0.75$ 为 `V5_G_GLOB = 4` 全局广播神经元（$j = N_{\text{mid}}+4..N_{\text{mid}}+7$，构成 2 路全局调质 $g_0, g_1$）；
  - 全图组织节点总数 $N_{\text{tis}} = N_{\text{mid}} + 8 = 776$，全图总源节点数 $N_{\text{src}} = 20 + N_{\text{tis}} = 796$；静态近邻候选池 `V5_K_CAND = 32`、入度 `V5_K_IN = 12`；全部 $j \ge N_{\text{mid}}$（含 `4` 肌肉与 `4` 全局口）永久剔除 $i < 20$ 感官口，保证 **`s_to_m_shortcuts == 0`** 与 **`dual_perm_max_diff == 0.0`**。
- **发育与前向/可塑性引擎（纯非负 $w \in [0, 1]$ + 胞体 `s_W` + 双型 `4-GLU + u_rew`）**：
  - 核心接口函数：`init_v5_genome`、`canonicalize_v5_genome`、`decode_v5_genomes`、`develop_v5_batch`、`make_wide_v5_bounds`、`make_v5_zero_degenerate_genome`、`permute_v5_dev_bufs`、`rollout_v5_pytorch`、`run_v5_rollout`、`eval_v5_candidates`、`eval_v5_on_pond`、`evaluate_v5_full`、`run_v5_extra_exams`、`compute_v5_glu4_audit`、`compute_v5_broadcast_audit`、`compute_v5_adult_convergence_profile`、`measure_v5_live_diagnostics`；
  - `G = 4` 个 3D 反射高斯核团（`V5_N_NUCLEI = 4, V5_NUC_DIM = 5`，解码与杂交前经 `canonicalize_v5_genome` 按 $\mu_{k,x}$ 升序排序并同步置换 `W1_cell[:, 3:7]`），通过 `8D g_cell (8 -> 6 -> 3)` 分化出 $\mathbf{z}_j \in (-1, 1)^3$，经 Dale 分化头 `node_type`（`0: Exc, 1: Inhib`）、节点 4 参调制 `W_node (4×3)` 与规则 FiLM 偏置 `W_film (4×3)` 发育出 `n_dyn4 = [lam_u, s_W, b_fe, b_fW]` 与 `n_film4`；
  - 全脑统一纯非负电导 $w \in [0, 1]$（含左壁感官入边 `edge_kind = 0`）与胞体单乘 `s_W`：

$$
z^{\text{drv}}_{t,j} = s_{W,j}\!\left(\sum_{\text{kind}=0} w_{j,r}(t)\, h^{\text{in}}_{t,i_r} - \sum_{\text{kind}=1} w_{j,r}(t)\, h^{\text{in}}_{t,i_r}\right), \qquad u^{\text{pre}}_{t,j} = (1 - \lambda_{u,j})\, u_{t-1,j} + z^{\text{drv}}_{t,j}
$$

    仅启用 `V5_ACT_POSTANH (1)` 与 `V5_ACT_LIF (2)` 两套激活；
  - 双型（`Exc` / `Inhib`）独立 `105D H=4` 双线性 GLU 解耦 `(f, i)` 双门配直出标量换边头 $u_{\text{rew}}$（`V5_GLU_DIM = 105`），输入 8D 局部向量 `[sgn * p_in, h_t, dh_t, m_semi, g_0, g_1, e, w]`（`g_0, g_1` 为右壁第 2 排两两均值、`m_semi` 为中层 `j < N_mid` 按 `pi_nuc4` 确定的两级 warp-32 树归约均值）；当 `rewire_mode` 且 $u_{\text{rew}} > 0$ 时，于 `cand32_pk` 环形游标换入首个未占邻居并重置 `(e = 0, w = 0)` 静默试探。

### 2.2 冻结 `V5_DIM = 412` 基因块结构与黑盒无先验边界

`V5_BLOCKS = (slice(0, 12), slice(12, 32), slice(32, 135), slice(135, 202), slice(202, 307), slice(307, 412))`、偏移常量全部**100% 锁定于冻结的 [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)** 内部。与早期启发式外环截然不同，**`ga_natural`（`experiments/evo/ops/ga_natural.py`）对下述任何块边界与 `OFF_BTYPE` 一无所知**——它仅接收通用的 `[init_low, init_high]` 尺度向量与 `canonicalize_fn = canonicalize_v5_genome`（用于按 `Block 1` 核团 $\mu_x$ 规范重排），对全部 `412` 维均一执行有界稳健遗传距、同源片段交叉与局域 Student-$t$ 变异：

| 块编号 | 基因下标 (`412D`) | 维数 | 冻结 V5 大脑语义（仅解码器使用） | `ga_natural` 视角（黑盒均一处理） |
|---|---:|---:|---|---|
| **Block 0** | `0..11` | `12` | `log_gamma_d [0]`, `logit_lam_pre [1]`, `type5[Exc] [2..6]`, `type5[Inhib] [7..11]` | 黑盒连续维；由 `init_low/high` 确定局部缩放基底 $b_m$ |
| **Block 1** | `12..31` | `20` | `4` 个 3D 高斯核团（`4 × 5D`, `OFF_NUC = 12`） | 由 `canonicalize_v5_genome` 按 $\mu_x$ 规范对齐后均一交叉/变异 |
| **Block 2** | `32..134` | `103` | `g_cell(75) + W_node(12) + W_film(12) + w_type(3) + b_type(1, OFF_BTYPE=134)` | `W1_cell[:, 3:7]` 随核团同步置换；`b_type` 无任何特殊轻推先验 |
| **Block 3** | `135..201` | `67` | `f_wire (10 -> 5 -> 2)`（`OFF_WIRE = 135`） | 同源片段交叉直接逐位拷贝等位基因，零外推混合 |
| **Block 4** | `202..306` | `105` | `Exc` 专属 `105D 4-GLU + u_rew`（`OFF_GLU_EXC = 202`） | 若未表达并自由漂移，单维 $\tanh(|\Delta x|/s_m) < 1$ 自动锁死距偏 |
| **Block 5** | `307..411` | `105` | `Inhib` 专属 `105D 4-GLU + u_rew`（`OFF_GLU_INHIB = 307`） | 无需人工阻尼/复制；零 BLX 片段拷贝避免污染未表达区 |

### 2.3 冻结源码边界与 V5.1 已落地模块映射

- **严格冻结、绝不修改（保证 V0–V5 全部归档与复现完全无损）**：
  - [pond_v3.py](../../../experiments/evo/worlds/pond_v3.py)、[celltype_v3.py](../../../experiments/evo/brains/celltype_v3.py)、[pond_v5.py](../../../experiments/evo/worlds/pond_v5.py)、[celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)（V5 `412D` 冻结大脑配置）、[celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)、[runner.py](../../../experiments/evo/runner.py) / [presets.py](../../../experiments/evo/presets.py) 与 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)（经 [meta4i_v3.py](../../../experiments/evo/ops/meta4i_v3.py) 接入，及 V0–V5 全部文档与证据目录）。
- **V5.1 迁入 `experiments/evo/` 的源码与测试模块（V0–V5 语义零改动）**：
  - [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py)：实现 `PondWorld-V5.1`（`PondWorldV51`、`PondV51Batch`、无雾双营养稳态、单次中寿反转、`summary()` 稳态/行为统计、`verify_v51_pond_baselines()` 及 Warp-25 CUDA 片段，共用底座 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）；
  - [ga_natural.py](../../../experiments/evo/ops/ga_natural.py)：实现纯粹黑盒自然空间进化外环 **`ga_natural`**（`resolve_torus_grid`、`compute_torus_geo_dist`、`compute_meta_bounds`、`reflect_log_bounds`、`inherit_meta_genes`、`compute_robust_gen_dist`、`compute_mating_probs`、`homologous_segment_crossover`、`mutate_student_t`、`senescence_mortality_prob`、`run_ga_natural` 与 `json_sanitize_v51`）；
  - [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)：统一纯 FP32 `--fmad=false` 双屏障 2D 神经核 `4-GLU + u_rew` 引擎，动态拼接 [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py)（或 [pond_v5.py](../../../experiments/evo/worlds/pond_v5.py)）Warp-25 CUDA 片段；针对 V5.1 在编译时剪除 `BODY_JELLY`、`ACT_BITANH` 与 `REWIRE_MODE == 0` 分支，精简为 **`32` 个 NVRTC 滚动变体**（`fish × {postanh, lif} × rewire=1 × {pl0, pl1} × {na0, na1} × {192, 384, 768, 1152}`），复用 `4` 个融合发育核 `v5_develop_wire_fused`（`run_v5_develop_wire_cuda`）；在 Warp 25 片上池塘物理内按 `PondWorld-V5.1` 方程更新（撤除浓雾 LUT 衰减、实现双营养稳态 $(S_1, S_2)$、`Zone 3` 饥渴驱力、`Zone 4` 缓解/痛苦、单次中寿反转与 `zero_h_mid` 每 600 拍清零），实测全 `32` 变体 `local_spill_bytes == 0`；
  - [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)：统一 412D 大脑同时衔接 V5 412D 冻结发育/审计原语与 `pond_homeostat` / `ga_natural`，提供 `2` 臂配置（`ALL_V51_ARMS`）、`eval_v51_candidates`（纯适应度标量张量 `[B]`）、`train_v51_arm`（含私有只读 `_compute_nuc_ent` 仅向 `tlog` 记账）、`13` 项配对因果消融（含 $2^{20}$ 精确配对置换 + Holm-Bonferroni `p_exact / p_holm`、`no_rewire`、`omit_body` 与 `zero_h_mid`）、Stage 0 预检与完整评测；
  - [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py)：统一 CLI（支持 `--preset v51` 或正交参数 `--brain celltype_v5 --world pond_homeostat --op ga_natural`），提供 Stage 0 五门禁、`pack / preflight / run / train / eval / extra / summary` 子命令（汇总同时支持读取 `train_logs/*.json` 输出 `## Training Summary (\`ga_natural\`)`）与 `2` 臂 × `5,120` 代调度；
  - [test_brain_v5.py](../../../experiments/evo/tests/test_brain_v5.py) · [test_evo_core.py](../../../experiments/evo/tests/test_evo_core.py) · [test_evo_dashboard.py](../../../experiments/evo/tests/test_evo_dashboard.py)：原 `25` 项 V5.1 纯 CPU 离线回归单测已按三层结构重整并入上述三份测试套件，覆盖 `PondWorld-V5.1` 方程/8 控制器基线排序、`ga_natural` 全套几何/距离/择偶/零外推交叉/Student-$t$ 变异/Weibull 衰老定殖/被动观测器非干涉/断点续跑、`412D` 脑冻结与零先验隔离、`zero_h_mid@600`、`omit_body`、`13` 项消融与 `pack / summary / dashboard` 离线回放。

---

## 3. `PondWorld-V5.1` 完整数学模型：无雾、双营养稳态、单次中寿反转与 20 口生理感知

### 3.1 继承自 `PondWorldV5` 的池塘与鱼身物理（除撤除周期浓雾外 100% 一致）

`PondWorld-V5.1` 仅面向游鱼 `body_mode = 1`（保留对双端等变接口 `sens_perm_l` / `inv_mot_perm` 的支持用于 Stage 0 `dual_perm_max_diff == 0.0` 门禁，常态演化与盲测固定解剖端口），其二维连续池塘物理与 [PondWorldV5](../../../experiments/evo/worlds/pond_v5.py) 完全一致，**唯一物理环境剪枝为彻底移除 120 拍周期浓雾**：

1. **场地与边界物理**：连续二维池塘 $[-1, 1]^2$；软弹性缓冲壁阈值 `wall_margin = 0.85`、壁面刚度 `k_wall = 0.25`；越界硬反射 `|p| > 1.0 -> sign(p)` 且对应轴向速度乘以 `hard_bounce = -0.5`；
2. **游鱼差速动力学与前移鱼嘴**：质量 $M = 1.0$、最大推进力 `F_max = 0.0080`、最大偏航力矩 `tau_max = 0.055`、纵向阻力 `gamma_par = 0.12`、侧向龙骨阻力 `gamma_perp = 0.48`（$= 4\gamma_\parallel$）、角阻尼 `gamma_om = 0.25`。真实摄食接触点仍前移至鱼嘴前端（`r_mouth = 0.14`）：

$$
\mathbf{p}_{\text{eat}}(t+1) = \mathbf{p}_{t+1} + 0.14\,\bigl(\cos\theta_{t+1},\; \sin\theta_{t+1}\bigr)^\top
$$

3. **6 斑块（`3A + 3B`）与 SplitMix32 远端再生**：
   - 斑块摄食核 $\tilde{\phi}_{\text{eat}, m}(\mathbf{p}_{\text{eat}}) = \bigl[\max(0,\; 1 - \|\mathbf{p}_{\text{eat}} - \mathbf{c}_m\|^2 / R_{\text{eat}}^2)\bigr]^2$（`R_eat = 0.48`, `R_eat^2 = 0.2304`），单拍摄取量 $R_m = E_m\,\tilde{\phi}_{\text{eat}, m}$，守恒消耗 `kappa_eat = 0.030`（$E_m \leftarrow E_m - 0.030 R_m$），耗竭阈值 `E_min = 0.15`，再生长步长 `grow_step = 0.05`；
   - 反演对称出生初始半径 `init_r in [0.64, 0.74]`（保持 $\|\mathbf{p}_{\text{eat}}(0) - \mathbf{c}_m(0)\|_2 \ge 0.64 - 0.14 = 0.50 > 0.48 = R_{\text{eat}}$，零初始摄食与 `omit_sens == 0.0` 硬证明不变），以及确定性 `SplitMix32` 16 候选远端再生（`>= 0.75` 避开鱼嘴、`>= 0.36` 避开他斑块）；
4. **彻底移除周期浓雾**：恒令 $v_{\text{fog}}(t) \equiv 1.0$（取消 120 拍遮蔽，彻底杜绝演化将周期闪烁瞬变 $\Delta h_t$ 当作外部节律起搏器）。

### 3.2 `20` 口左壁生理/环境感官通道（含 `Zone 3` 饥渴驱力与 `Zone 4` 缓解/痛苦）

感官左壁 $x = 0$ 保持 `5 × 4` 网格共 `20` 口（由 `sens_perm_l` 做通道置换以验证 `dual_perm_max_diff == 0.0`；常态运行恒等）：

- **Zone 0（口 `0..3`，A 类嗅羽）**：沿 4 根体轴正交触角 $\mathbf{q}_q(t) = \mathbf{p}_t + 0.18\,\hat{\mathbf{s}}_q(t)$（`r_ant = 0.18`）读取无雾化学场 A：

$$
o_{A,q}(t) = \sum_{m=0}^{2} E_m(t)\,\exp\!\left(-\frac{\|\mathbf{q}_q(t) - \mathbf{c}_m(t)\|_2^2}{0.605}\right), \qquad x^{\text{raw}}_q(t) = \tanh\bigl(0.60\, o_{A,q}(t)\bigr) \quad (q = 0..3)
$$

  其中 `2 * sigma_odor^2 = 0.605`（$\sigma_{\text{odor}} = 0.55$）。
- **Zone 1（口 `4..7`，B 类嗅羽）**：沿相同 4 根触角读取无雾化学场 B（斑块 $m = 3..5$）：

$$
o_{B,q}(t) = \sum_{m=3}^{5} E_m(t)\,\exp\!\left(-\frac{\|\mathbf{q}_q(t) - \mathbf{c}_m(t)\|_2^2}{0.605}\right), \qquad x^{\text{raw}}_{4+q}(t) = \tanh\bigl(0.60\, o_{B,q}(t)\bigr) \quad (q = 0..3)
$$

- **Zone 2（口 `8..11`，近墙触须）**：沿 4 根正交射线距离墙面最近的非负距离 $d_{\text{wall}, q}(\mathbf{p}_t)$ 读取：

$$
x^{\text{raw}}_{8+q}(t) = \exp\!\left(-\frac{d_{\text{wall}, q}(\mathbf{p}_t)^2}{0.125}\right) \quad (q = 0..3)
$$

- **Zone 3（口 `12..15`，内部生理饥渴驱力）**：彻底取代 V5 的外部季节线索，直接输入两种内部稳态营养库 $S_1(t), S_2(t) \in [0, 1]$ 的实时缺口驱力 $d_k(t) = 1 - S_k(t) \in [0, 1]$：

$$
x^{\text{raw}}_{12..15}(t) = \bigl[\,d_1(t),\; d_1(t),\; d_2(t),\; d_2(t)\,\bigr], \qquad d_k(t) = 1.0 - S_k(t) \in [0.0,\; 1.0]
$$

  当开启消融 **`omit_ctx`** 或 **`omit_body`** 时，强行置 `Zone 3` 为 `0.0`；
- **Zone 4（口 `16..19`，上一拍生理缓解 / 痛苦内感受）**：$t = 0$ 时全置 `0.0`；$t \ge 1$ 输入上一物理步 $t - 1$ 经双营养稳态结算产生的无量纲生理缓解 $g_{\text{relief}}(t-1)$ 与胀满痛苦 $g_{\text{distress}}(t-1)$：

$$
x^{\text{raw}}_{16..19}(t) = \begin{cases} [0.0,\; 0.0,\; 0.0,\; 0.0], & t = 0 \\ \bigl[\,g_{\text{relief}}(t-1),\; g_{\text{relief}}(t-1),\; g_{\text{distress}}(t-1),\; g_{\text{distress}}(t-1)\,\bigr], & t \ge 1 \end{cases}
$$

  当开启 **`omit_intero`** 或 **`omit_body`** 时，强行置 `Zone 4` 为 `0.0`；当开启 **`shuf_intero`** 时，按确定性时间置换序列重排喂入。**外部评估标量 $r_{\text{env}}(t)$ 与肌肉能耗 $e_{\text{eff}}(t)$ 绝不进入任何神经元或突触可塑性。**

### 3.3 气味-营养绑定与单次中寿反转（$T = 7,200,\; t_{\text{mod}} = t \operatorname{mod} 7200$）

V5.1 将全生命周期 $T = 7,200$ 拍设置为**围绕中寿 $t = 3,600$ 的单次平滑气味-营养绑定反转**（对于 `T = 14,400` 延寿测试通过 $t_{\text{mod}} = t \operatorname{mod} 7200$ 周期延续）：

$$
u_s(t) = \begin{cases} +1.0, & t_{\text{mod}} < 3585 \\ \cos\!\left(\dfrac{\pi\,(t_{\text{mod}} - 3585)}{30.0}\right), & 3585 \le t_{\text{mod}} < 3615 \\ -1.0, & t_{\text{mod}} \ge 3615 \end{cases}
$$

结合每个世界的对称初始极性 $s_0 \in \{+1.0, -1.0\}$，定义瞬时绑定极性与营养摄取通量：

$$
s_{\text{val}}(t) = s_0 \cdot u_s(t), \qquad p_+ = \max\bigl(0.0,\; s_{\text{val}}(t)\bigr), \qquad p_- = \max\bigl(0.0,\; -s_{\text{val}}(t)\bigr)
$$

$$
r_A(t) = \bigl(R_0(t) + R_1(t)\bigr) + R_2(t), \qquad r_B(t) = \bigl(R_3(t) + R_4(t)\bigr) + R_5(t)
$$

$$
g_1(t) = p_+ r_A(t) + p_- r_B(t), \qquad g_2(t) = p_- r_A(t) + p_+ r_B(t)
$$

由此，斑块 A 与 B 本身不再被写死为“纯食物”或“纯毒物”，而是分别携带两种必需生理营养（$g_1, g_2$），且在生命中段发生一次连续 30 拍的绑定互换。

### 3.4 双营养稳态动力学、胀满毒害与外环适应度（`c_effort = 0.0020`）

锁定 `PondWorld-V5.1` 全部生理稳态常量与初始条件：
- **`V51_DELTA_BMR = 0.0055`**（每拍基础代谢消耗）
- **`V51_ALPHA_ASS = 0.045`**（营养同化输入系数）
- **`V51_S_SAT = 0.65`**（稳态饱腹/胀满阈值）
- **`V51_C_VIT = 0.16`**（生命活力奖励系数）
- **`V51_C_OVF = 2.50`**（胀满溢出毒性惩罚系数）
- **`V51_C_EFFORT = 0.0020`**（游鱼肌肉活动耗能系数）
- **对称初态**：对任意极性 $s_0 \in \{+1, -1\}$，统一初始化 $S_1(0) = 0.35,\; S_2(0) = 0.75$（即出生时刻营养 1 处于明显饥饿缺口 $d_1(0) = 0.65$，而营养 2 已高于胀满阈值 $S_{\text{sat}} = 0.65$，若误食过饱和营养 2 将立刻触发胀满惩罚）。

在每真拍 $t \in \{0, \dots, T-1\}$，对两个稳态通道 $k \in \{1, 2\}$ 严格按如下顺序推进：

$$
S_k^{\text{pre}} = \max\bigl(0.0,\; S_k(t) - 0.0055\bigr), \qquad \text{in}_k = 0.045 \cdot g_k(t), \qquad u_k = \min\bigl(1.0 - S_k^{\text{pre}},\; \text{in}_k\bigr)
$$

$$
\text{sat}_k = \operatorname{clip}\!\left(\frac{S_k^{\text{pre}} - 0.65}{0.35},\; 0.0,\; 1.0\right), \qquad b_k = \text{in}_k \cdot \text{sat}_k + \max\bigl(0.0,\; \text{in}_k - u_k\bigr)
$$

$$
S_k(t+1) = S_k^{\text{pre}} + u_k \in [0.0,\; 1.0]
$$

生成下拍入脑（`Zone 4`）的归一化缓解与痛苦内感受信号，以及仅用于外环评估的净环境回报 $r_{\text{env}}(t)$（与 `PondWorldV5` 维持相同括号求和序）：

$$
g_{\text{relief}}(t) = \frac{u_1 + u_2}{0.045}, \qquad g_{\text{distress}}(t) = \frac{b_1 + b_2}{0.045}
$$

$$
e_{\text{eff}}(t) = 0.0020 \cdot \Bigl(\bigl(m_0(t)^2 + m_1(t)^2\bigr) + \bigl(m_2(t)^2 + m_3(t)^2\bigr)\Bigr)
$$

$$
v_{\min} = \min\bigl(S_1(t+1),\; S_2(t+1)\bigr), \qquad v_{\text{mean}} = 0.5\bigl(S_1(t+1) + S_2(t+1)\bigr)
$$

$$
r_{\text{env}}(t) = \Bigl(0.16 \cdot \bigl(0.85\, v_{\min} + 0.15\, v_{\text{mean}}\bigr) - 2.50 \cdot (b_1 + b_2)\Bigr) - e_{\text{eff}}(t)
$$

全生命周期外环适应度定义为 $J_{\text{life}} = \frac{1}{T}\sum_{t=0}^{T-1} r_{\text{env}}(t)$。
- **机制含义**：只有当智能体根据内部饥渴 `[d_1, d_2]` 与实时缓解/痛苦 `[g_relief, g_distress]` 动态识别当前哪类嗅羽对应紧缺营养（$d_k$ 更大且未过 $S_{\text{sat}} = 0.65$），同时在饱腹侧保持抑制避让，才能把 $v_{\min}$ 推高并把胀满溢出项 $2.50(b_1 + b_2)$ 压近零。注意 `ga_natural` 在 `PondWorld-V5.1` 上全程使用 `c_effort = 0.0020`。

### 3.5 校准参考基线梯度、评价指标与 `verify_v51_pond_baselines()` 门禁

在 `20` 个严格隔离留出世界 `EVAL_WORLD_SEEDS = 5201..5220`（正负极性 $s_0 = \pm 1$ 严格均衡各 `10` 个）上，`PondWorld-V5.1` 的 `summary()` 导出完整生理与行为标量统计指标（涵盖核心生态与阶段指标 `J_life` / `s0_score` / `s1_score` / `rev240_score` / `min_season_score`、稳态与毒性指标 `mean_min_reserve` / `mean_reserve_balance` / `bloat_total` / `need_switches`、**按需匹配选择度 `need_match_selectivity`** [度量存在紧缺需求时摄取缺口营养 vs 过饱和溢出营养的因果选择性]、以及耗竭/运动/净值指标 `patches_depleted` / `mean_speed` / `wall_frac` / `effort_mean` / `food_sum` / `pois_sum` / `r_sum` / `max_abs_p`）。

**`verify_v51_pond_baselines()` 硬断言排序门禁**（覆盖 **`8` 支参考控制器** × `("postanh", "lif")`，已于 [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py) 实现并在 Stage 0 `preflight.json` 与 CPU 单测实跑通过）：
1. `oracle_homeostat > oracle_slow120 > chase_any > still > blind_sat`（完整生理需求动态追踪天际线 $\succ$ 120 拍慢跟踪 $\succ$ 盲目乱吃任意斑块 $\succ$ 静止不动 $\succ$ 盲目满载运动）；
2. `oracle_homeostat > 2.0 * chase_any`（实测 `postanh_fish` 达 `3.844×`、`lif_fish` 达 `13.130×`，确保不能靠乱吃混高分）；
3. `oracle_homeostat > chase_need_fixed`（必须超越不随生命中段绑定翻转而调整的固定需要追逐策略）；
4. `chase_any > chase_odor_a`（盲追任意斑块优于死磕单侧 A 斑块）；
5. `dual_perm_max_diff == 0.0`（纯 FP32 下同时随机置换 20 口左壁感官与 4 口右壁肌肉后，实测两套体制差值严格等于 `0.0`）。

| 参考控制器 (`PondWorld-V5.1`, `EVAL 5201..5220`) | 策略机制说明 | `postanh_fish` `J_life` | `lif_fish` `J_life` |
|---|---|---:|---:|
| `oracle_homeostat` | 实时读当前绑定与最紧缺营养并避开饱腹斑块（生理稳态上限；`s0/s1 = +0.089394/+0.089209` (`postanh`)、`+0.089080/+0.088619` (`lif`)；`need_match_selectivity = +0.027503 / +0.027954`） | **`+0.089301`** | **`+0.088849`** |
| `oracle_slow120` | 仅每 120 拍采样更新一次绑定/稳态目标（慢追踪对照） | `+0.052722` | `+0.052156` |
| `chase_any` | 见斑块就吃、完全无视需要与胀满 | `+0.023232` | `+0.006767` |
| `chase_need_fixed` | 仅按出生初始营养需求固定追逐，不适配 `t=3600` 绑定反转 | `+0.020308` | `+0.019948` |
| `chase_odor_a` | 始终只追 Odor A 斑块 | `+0.015062` | `+0.002283` |
| `still` | 全零肌肉输出（$m_k \equiv 0$） | `+0.000310` | `+0.000310` |
| `blind_rand` | 无感官随机肌力探索基线 | `+0.000221` | `+0.000520` |
| `blind_sat` | 全肌肉满额常亮输出（$m_k \equiv 1$） | `-0.007690` | `-0.007690` |

> 附 `oracle_homeostat` `preflight.json` 细项指标：`postanh_fish` / `lif_fish` 分别为 `rev240 = +0.088978 / +0.088402`、`min_season_score = +0.087831 / +0.087794`、`mean_min_reserve = 0.583942 / 0.583588`、`mean_reserve_balance = 0.871758 / 0.870926`、`bloat_total = 10.528849 / 10.207102`、`need_switches = 185.7 / 183.45`、`patches_depleted = 57.65 / 57.65`、`effort_mean = 0.002012 / 0.002529`、`mean_speed = 0.026116 / 0.026672`、`wall_frac = 0.061757 / 0.062097`、`max_abs_p = 0.963022 / 0.962049`，且 **`dual_perm_max_diff = 0.0`**（`passed = True`）。

---

## 4. `ga_natural` 自然空间进化外环完整数学规范（`experiments/evo/ops/ga_natural.py`）

### 4.1 零先验、100% 相位不变原则与 `8 × 24` 二维环面空间拓扑

`ga_natural`（`V51_GA_VERSION = "ga_natural"`）实现于 [ga_natural.py](../../../experiments/evo/ops/ga_natural.py)（仅只读复用 [ops/base.py](../../../experiments/evo/ops/base.py) 中的通用工具 `_robust_score_scale`、`make_bounds_scale`、`sample_wide_lhs`，原源自 [mac_ns_v9_ga.py](../../../experiments/genomic_agent/mac_ns_v9_ga.py)），严格遵守三大纯净原则：
- **零脑内先验、零表型干预**：外环彻底不感知任何脑基因偏移（`Block 0..5`、`OFF_BTYPE` 等全由 `celltype_v5.py` 封装），也不读取速度、抑制比或核团熵；训练时仅在需要对齐 `Block 1` 核团排列顺序处回调 `canonicalize_fn = canonicalize_v5_genome`。
- **100% 相位不变（`gen = 1 == gen = 5,120`）**：彻底移除分岛与环迁周期、Gen-0 筛选漏斗与模拟退火，从第 `1` 代到第 `5,120` 代执行完全相同的自然空间繁殖-竞争-衰老循环；`gen = 0` 直接通过 `sample_wide_lhs(192, init_low, init_high)` 采样并在全生命尺度 $T = 7,200, n_{\text{dev}} = 4$ 下评估初始化 `age_i = 0, ema_i = last_i = sc_0[i]`。
- **二维周期环面网格（`resolve_torus_grid`, `compute_torus_geo_dist`）**：默认种群 `V51_DEFAULT_N_POP = 192` 排布为 `V51_DEFAULT_GRID_SHAPE = (8, 24)` 的二维周期环面（`H = 8, W = 24`，对于一般 `n_pop` 由 `resolve_torus_grid(n_pop)` 自动选取长宽比最接近 `1:3` 的整因子网格）。格点 $i \in \{0, \dots, N-1\}$ 坐标 $(r_i, c_i) = (\lfloor i / W \rfloor,\; i \bmod W)$，环面周期欧氏距离矩阵 $d_{\text{geo}} \in \mathbb{R}_{\ge 0}^{N \times N}$ 定义为：

$$
\Delta r_{ij} = \min\bigl(|r_i - r_j|,\; H - |r_i - r_j|\bigr), \qquad \Delta c_{ij} = \min\bigl(|c_i - c_j|,\; W - |c_i - c_j|\bigr)
$$

$$
d_{\text{geo}}(i, j) = \sqrt{\Delta r_{ij}^2 + \Delta c_{ij}^2}
$$

  在半径 $r_{\text{repl}} = 1.5$（`V51_DEFAULT_NEIGHBOR_REPL_R = 1.5`）下，环面上任意格点均拥有精确对称的 `9` 元 Moore 局部定殖邻域（自身 + `4` 个距 `1` 轴邻 + `4` 个距 $\sqrt{2}$ 对角邻）。

### 4.2 `5` 维可遗传对数分布元基因与光滑三角波反射边界

除 `D = 412` 维脑基因组 $\mathbf{x}_i \in \mathbb{R}^D$ 外，每个体 $i$ 独立携带一套 `5` 维对数空间分布元基因 $\mathbf{z}_i \in \mathbb{R}^5$，通过指数映射 $\boldsymbol{\theta}_i = \exp(\mathbf{z}_i) = (\ell_{\text{geo}, i},\; \ell_{\text{gen}, i},\; p_{\text{mut}, i},\; \sigma_{\text{mut}, i},\; \nu_{\text{tail}, i})$ 自适应控制自身交配视野、基因隔离度与变异重尾分布：

| 元基因 (`V51_META_NAMES`) | 物理角色 | 硬边界 `[lo, hi]`（`D = 412, 8×24`） | 初值区间 `[init_lo, init_hi]` |
|---|---|---|---|
| `l_geo` ($\ell_{\text{geo}}$) | 环面交配核与局域变异核空间带宽 | `[0.80, 3.50]`（通式 `[0.8, min(3.5, 0.5*max(H,W))]`） | `[1.00, 2.50]` |
| `l_gen` ($\ell_{\text{gen}}$) | 双边生殖隔离遗传距离特征尺度 | `[0.04, 0.80]` | `[0.08, 0.45]` |
| `p_mut` ($p_{\text{mut}}$) | 逐位点 Bernoulli 变异概率 | `[0.00243, 0.09709]`（通式 `[1/D, min(0.25, 40/D)]`） | `[0.00485, 0.02913]`（通式 `[2/D, 12/D]`） |
| `sigma_mut` ($\sigma_{\text{mut}}$) | Student-$t$ 变异局域标准差乘子 | `[0.02, 2.00]` | `[0.08, 0.60]` |
| `nu_tail` ($\nu_{\text{tail}}$) | Student-$t$ 自由度（小 $\nu$ 重尾跃迁 vs 大 $\nu$ 近高斯） | `[1.50, 30.0]` | `[2.00, 12.0]` |

元基因于交配时由双亲中点叠加标准差 `V51_DEFAULT_META_TAU = 0.15` 的高斯扰动继承，并经无吸收堆积的光滑三角波折回对数硬界 $[\mathbf{z}_{\text{lo}}, \mathbf{z}_{\text{hi}}]$（`inherit_meta_genes`、`reflect_log_bounds`）：

$$
\mathbf{z}^{\text{raw}}_{\text{chd}, i} = \frac{1}{2}\bigl(\mathbf{z}_i + \mathbf{z}_{m(i)}\bigr) + \tau_{\text{meta}}\,\boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_5), \qquad \tau_{\text{meta}} = 0.15
$$

$$
\mathbf{z}_{\text{chd}, i} = \mathbf{z}_{\text{lo}} + (\mathbf{z}_{\text{hi}} - \mathbf{z}_{\text{lo}}) \odot \operatorname{clip}\!\left(1.0 - \left|\left(\frac{\mathbf{z}^{\text{raw}}_{\text{chd}, i} - \mathbf{z}_{\text{lo}}}{\mathbf{z}_{\text{hi}} - \mathbf{z}_{\text{lo}}} \bmod 2.0\right) - 1.0\right|,\; 0.0,\; 1.0\right)
$$

### 4.3 抗极端中性漂移的有界稳健遗传距 $d_{\text{gen}}$ 与双光滑生殖隔离择偶

1. **有界稳健逐位点尺度与遗传距离（`compute_robust_gen_dist`）**：
   设 $\mathbf{b} = \text{make\_bounds\_scale}(\text{init\_low}, \text{init\_high}) \in \mathbb{R}_{>0}^D$ 为初始边界跨度，逐位点尺度 $s_m$ 取四分位距、半标准差与尺度下界的极大值，随后通过逐位点 $\tanh$ 压界求和：

$$
s_m = \max\Bigl(10^{-4},\; \operatorname{IQR}_j(x_{j,m}),\; 0.5\,\operatorname{std}_j(x_{j,m}),\; 0.05\, b_m\Bigr)
$$

$$
d_{\text{gen}}(i, j) = \frac{1}{D}\sum_{m=0}^{D-1}\tanh\!\left(\frac{|x_{i,m} - x_{j,m}|}{s_m}\right) \in [0.0,\; 1.0), \qquad d_{\text{gen}}(i, i) = 0.0
$$

   **机制免疫性**：即使某条未表达片段或少数中性维度飘散至 $\pm 10^6$，其单维贡献仍被 $\tanh(\cdot) < 1$ 严格截住（单维极值漂移至多改变 $d_{\text{gen}}$ 不超过 $1/D$），从而无需任何人工块掩码即可保持有效表达差异的分辨率。
2. **仿射不变适应度权与双边平滑生殖隔离（`compute_mating_probs`, `beta_fit = 2.5`）**：
   先筛选有效父代 $\mathcal{V} = \{j : \text{isfinite}(s_j) \land s_j > -10^5\}$（取 `pop_ema` 若 `pop_last` 有效，否则 `pop_last`），仅在 $\mathcal{V}$ 内按降序稳定排序（并列取中位秩）归一化为 $r_j \in [0, 1]$，计算严格仿射不变适应度权 $W_{\text{fit}}(j)$（若 $|\mathcal{V}| = 1$ 则该唯一有效个体权为 `1.0`，无效个体权为 `0.0`）：

$$
W_{\text{fit}}(j) = \begin{cases} \exp\bigl(-\beta_{\text{fit}}\, r_j\bigr), & j \in \mathcal{V} \text{ 且 } |\mathcal{V}| > 1 \quad (\beta_{\text{fit}} = 2.5) \\ 1.0, & j \in \mathcal{V} \text{ 且 } |\mathcal{V}| = 1 \\ 0.0, & j \notin \mathcal{V} \end{cases}
$$

   联合空间近邻核 $K_{\text{geo}}$、**双边对称**遗传隔离核 $K_{\text{gen}}$ 与严格**禁自交**掩码 $\mathbb{I}[j \neq i]$ 给出择偶转移概率 $P_{\text{mate}}(i \to j)$：

$$
K_{\text{geo}}(i, j) = \exp\!\left(-\frac{d_{\text{geo}}(i, j)^2}{2\,\ell_{\text{geo}, i}^2}\right), \qquad K_{\text{gen}}(i, j) = \exp\!\left(-\frac{d_{\text{gen}}(i, j)^2}{\ell_{\text{gen}, i}\,\ell_{\text{gen}, j}}\right)
$$

$$
\tilde{P}_{\text{mate}}(i, j) = \mathbb{I}[j \neq i]\, K_{\text{geo}}(i, j)\, K_{\text{gen}}(i, j)\, W_{\text{fit}}(j), \qquad P_{\text{mate}}(i \to j) = \frac{\tilde{P}_{\text{mate}}(i, j)}{\sum_{k=0}^{N-1} \tilde{P}_{\text{mate}}(i, k)}
$$

   若某格点因 $\ell_{\text{gen}}$ 极小导致主行和 $\le 10^{-12}$，自动逐级退避至纯空间隔离 $\mathbb{I}[j \neq i] K_{\text{geo}}(i, j) W_{\text{fit}}(j)$；若仍全零则退避至均匀非自交分布 $\frac{\mathbb{I}[j \neq i]}{N - 1}$，随后采样配偶 $m(i) \sim \operatorname{Categorical}(P_{\text{mate}}(i, \cdot))$。

### 4.4 严格零外推同源片段交叉与空间局域 Student-$t$ 重尾变异

1. **同源片段交叉（`homologous_segment_crossover`, `cross_mean = 3.0`, ZERO-BLX）**：
   彻底废除任何 `BLX-α` 线性插值或外推，沿基因组下标 $m = 0 \dots D-1$ 以几何链切换概率 $p_{\text{cx}} = \min(0.5,\; \text{cross\_mean} / D)$（`3.0 / 412 ≈ 0.00728`）在父本 $i$ 与配偶 $m(i)$ 间连续成段切换复制：

$$
s_0 \sim \operatorname{Bernoulli}(0.5), \qquad \delta_m \stackrel{\text{i.i.d.}}{\sim} \operatorname{Bernoulli}(p_{\text{cx}}) \quad (m \ge 1), \qquad s_m = \left(s_0 + \sum_{k=1}^{m}\delta_k\right) \bmod 2
$$

$$
\tilde{x}_{i, m} = \begin{cases} x_{i, m}, & s_m = 0 \\ x_{m(i), m}, & s_m = 1 \end{cases}
$$

   子代在变异前每一位点严格等于 $x_{i, m}$ 或 $x_{m(i), m}$ 的精确等位基因拷贝，绝不人为制造区间外数值或混合污染休止片段。
2. **空间加权局域方差与重尾 Student-$t$ 变异（`_compute_local_scale`, `mutate_student_t`）**：
   先基于本代空间核 $\tilde{K}_{\text{geo}}(i, j) = K_{\text{geo}}(i, j) / \sum_{k} K_{\text{geo}}(i, k)$ 在环面邻域内估计每个位点 $m$ 的局域标准差 $\sigma_{\text{loc}, i, m}$，再按子代自身继承的 $(p_{\text{mut}, i}^{\text{chd}}, \sigma_{\text{mut}, i}^{\text{chd}}, \nu_{\text{tail}, i}^{\text{chd}})$ 施加截幅 `[-20, 20]` 的 Student-$t$ 扰动（**零硬截断 `clamp`**，仅在随后执行 `canonicalize_v5_genome`）：

$$
\bar{\mu}_{i, m} = \sum_{j=0}^{N-1} \tilde{K}_{\text{geo}}(i, j)\, x_{j, m}, \qquad \sigma_{\text{loc}, i, m} = \sqrt{\sum_{j=0}^{N-1} \tilde{K}_{\text{geo}}(i, j)\,\bigl(x_{j, m} - \bar{\mu}_{i, m}\bigr)^2 + (0.02\, b_m)^2}
$$

$$
u_{i, m} \sim \operatorname{Bernoulli}\bigl(p_{\text{mut}, i}^{\text{chd}}\bigr), \qquad \xi_{i, m} \sim t\bigl(\nu_{\text{tail}, i}^{\text{chd}}\bigr), \qquad x^{\text{chd}}_{i, m} = \tilde{x}_{i, m} + u_{i, m}\cdot \sigma_{\text{mut}, i}^{\text{chd}}\, \sigma_{\text{loc}, i, m}\cdot \operatorname{clip}\!\bigl(\xi_{i, m},\; -20.0,\; 20.0\bigr)
$$

### 4.5 同季父子竞争、Weibull 衰老定殖与严格被动只读观测器

每代 `gen_idx in 1..evo_gens` 将全部 `pop_x` 与 `chd_x` 共 `2N = 384` 个个体拼批置于同一组 `n_dev = 4` 动态随机种子（$T = 7,200$）下同场评估得 `fit_par, fit_chd`，随后逐格点 $i \in \{0, \dots, N-1\}$ 推进自然更替：
1. **同季胜出直替**：若子代 `chd_x[i]` 有效且 `fit_chd[i] >= fit_par[i]`（或原父代无效），子代立即接管格点 $i$（`age = 0, ema = last = fit_chd[i]`）。
2. **父代续存与 Weibull 平滑衰老死亡（`senescence_mortality_prob`, $\tau_{\text{life}} = 25.0$）**：若父代守擂成功，则年龄递增 `age_next = age + 1`，按 $\alpha_a = \max(0.25,\; 1 / (\text{age}_{\text{next}} + 1))$ 更新 `ema`，并面临随年龄平方加速的 Weibull 衰老死亡概率：

$$
P_{\text{die}}(\text{age}_{\text{next}}) = 1.0 - \exp\!\left(-\left(\frac{\text{age}_{\text{next}}}{\tau_{\text{life}}}\right)^2\right), \qquad \tau_{\text{life}} = 25.0
$$

   （`age=1` 时死亡率仅 `0.16%`，`age=25` 升至 `63.2%`，`age=50` 达 `98.2%`——既保护真实优质老将跨代复验，又彻底防止早期静止/运气个体永生占位。）
3. **局部邻域繁衍定殖（`neighbor_repl_r = 1.5`）**：若父代按 $P_{\text{die}}$ 触发死亡，则在其 `9` 格环面邻域 $d_{\text{geo}}(i, j) \le 1.5$ 内的全部有效新生子代中选取当季最高分者 `col_j` 定殖填充空位 $i$（若邻域内无有效子代，回退至全局最优有效子代），重置 `age = 0, ema = last = fit_chd[col_j]`。
4. **严格被动只读观测器（`observer_hof`, `_decode_summary`）与无偏终局选冠**：
   - `observer_hof` 仅旁路记录满足 `age >= 3` 且归一化距离 `> 0.10` 的最多 `8` 名高 `ema` 多样个体，而 `celltype_v5.py` 中的 `_decode_summary`（含私有 `_compute_nuc_ent`、表型 `node_frac`、`glu4_norm` 等）**仅在日志/里程碑快照时刻运行并写入 `tlog`**；两者**绝不修改** `pop_x`、择偶概率、交叉变异或存活决策。
   - 训练末期仅将终代前 `8` 名与 `observer_hof` 去重合并（$\le 16$ 名候选）送入隔离 `V51_VAL_DEV_SEEDS` 的 `8` 个出生种子上无偏复评择出冠军。
   - **断点续跑与 JSON 安全**：每逢 `log_every` / 里程碑通过 `json_sanitize_v51`（递归净化 `NaN/Inf -> None` 与张量/`Path`）并将完整 `pop_x, z_meta, pop_age, pop_ema, pop_last, observer_hof` 连同 **`torch_rng_state` + `np_rng_state`** 原子写入 `state_out`，保证断点续跑与直跑逐比特等价。

---

## 5. `2` 臂受控矩阵、`13` 项配对因果消融、计划检验门禁与占位记录

### 5.1 `2` 臂受控实验矩阵（`seed = 0`, `evo_gens = 5,120`, `412D`, `T = 7,200`）

全部 `2` 臂严格共享冻结的 V5 `412D` 发育大脑、固定 `20/8` 端口（`4` 肌肉 + `4` 全局口）、`N_mid = 768`、`PondWorld-V5.1`（$v_{\text{fog}} \equiv 1.0,\; c_{\text{effort}} = 0.0020$）与 `ga_natural`（`8 × 24 = 192` 环面种群、`n_dev = 4`、`tau_life = 25.0`、`cross_mean = 3.0`、`meta_tau = 0.15`、`beta_fit = 2.5`、检查点 `640 / 1280 / 2560 / 3840 / 5120`, 默认于 `@2560` 与 `@5120` 跑留出盲测 `EVAL 5201..5220`）：

| 序号 | 臂名 (`ALL_V51_ARMS`) | 机身 | 激活 | 连接体制 | 基因维 / 种子 / 代数 | 核心科学对照问题 | 盲测 `J_life@2560 / final` |
|---:|---|---|---|---|---|---|---:|
| 1 | `v51_fish_postanh_rewire` | `fish` | `postanh` | `rewire` | `412D / s0 / 5120` | 单边 0 平台 `PosTanh` + `u_rew > 0` 换边能否突破 V5 零线僵局、涌现 `E/I` 分工与按需觅食（重连贡献由 `no_rewire` 消融直接度量） | `+0.000807 /` **`+0.000802`** |
| 2 | `v51_fish_lif_rewire` | `fish` | `lif` | `rewire` | `412D / s0 / 5120` | 撤除 120 拍浓雾起搏器后，真脉冲 `LIF` + `u_rew > 0` 换边 + `ga_natural` 能否打通生理 `Zone 3/4`、多核与真实 `Inhib` 协同 | `+0.003647 /` **`+0.003052`** |

### 5.2 `13` 项配对因果消融与扩展加试

在 `EVAL 5201..5220`（`eval_reps = 4`, `abl_reps = 2`, $2^{20}$ 精确配对符号置换检验 + Holm-Bonferroni 校正）上执行以下 **`13` 项配对因果消融**（相比 V5 移除已失效的 `no_fog`、将 `zero_h_fog` 改为周期每 600 拍触发的 **`zero_h_mid`**、并新增全生理盲化对照 **`omit_body`**）：

1. **`no_plast`**：关闭全程突触可塑性与重连（`W(t) ≡ W(0)`），度量在线学习相对于先天反射的净增益；
2. **`freeze_mid_plast`**：冻结中层 `j < N_mid` 与右壁第 2 排全局广播口 `j >= N_mid + 4` 的可塑性，仅留 `4` 肌肉口可塑；
3. **`shuf_intero`**：时间随机置换 `Zone 4 (16..19)` 缓解/痛苦内感受输入，检验实时生理闭环因果；
4. **`omit_intero`**：置零 `Zone 4 (16..19)` `[g_relief(t-1), g_distress(t-1)]`；
5. **`omit_ctx`**：置零 `Zone 3 (12..15)` 内部饥渴驱力 `[d_1(t), d_1(t), d_2(t), d_2(t)]`；
6. **`omit_body`**：**V5.1 新增**——同时置零 `Zone 3`（`12..15`）与 `Zone 4`（`16..19`），彻底切断全部内部生理信号，仅留外感受（A/B 气味与墙体触须），检验得分是否严格依赖体内稳态生理状态；
7. **`zero_glob`**：强制置零右壁第 2 排构成的双路全局广播 $g_0, g_1$；
8. **`zero_semi`**：强制置零中层 4 核团半局部广播 $m_{\text{semi}, j}$；
9. **`no_rewire`**：保留发育结构与基因，仅关闭运行时 `u_rew > 0` 换边分支；
10. **`ablate_inhib`**：前向屏蔽全部 `edge_kind == 1` (`Inhib`) 突触，验证真实 `E/I` 分工因果贡献；
11. **`omit_sens`**：暗室对照（全 20 口置 `0.0`，验证严格零自激 `0.0000`）；
12. **`euclid_topo`**：退回欧氏 12 近邻与零均值初权，验证非欧发育拓扑增益；
13. **`zero_h_mid`**：每 `600` 拍周期边界（**`t > 0 && t % 600 == 0`**）清零中层与右壁全局口隐状态 `u, h, p`（**`j < N_mid || j >= N_mid + 4`**，仅豁免右壁第 1 排 `4` 肌肉口），验证长时记忆真实写入持久突触 `(e, w)` 而非借助激活状态或全局口防空洞偷渡工作记忆。

**扩展加试（`2` 臂全覆盖）**：`N_mid in {384, 768, 1152}` 零样本扩脑、`T = 14,400` (`2×`) 延寿稳态检验、以及 `25%` 中层随机细胞损伤鲁棒性测试。

### 5.3 Stage 0 硬件内核预检实测（已通过）与训练晋级门禁

- **Stage 0 五项硬门禁实测（`preflight.json` · RTX 4060 Ti `sm_89` 全票 PASS，总耗时 `201.40 s`）**：
  - **Gate 1（NVRTC `32` 滚动核 + `4` 复用发育核零溢出 & 吞吐基准）**：**`PASS`** — **`32/32`** 滚动核变体（`fish × {postanh, lif} × rewire=1 × {pl0, pl1} × {na0, na1} × {192, 384, 768, 1152}`）+ **`4/4`** 复用 V5 融合发育核全部通过 `--fmad=false` 编译检查，**`local_spill_bytes == 0 B`**（全核 `max_regs = 122`；主尺度 `n768` 为 `reg_mode = 1, block_threads = 832, num_regs = 72, active_blks_per_sm = 1, shared_bytes = 8,056 B (postanh) / 14,432 B (lif)`，`n1152` 为 `reg_mode = 0, block_threads = 768`）。`B = 768, N_mid = 768, T = 240, plastic = True` 微基准：`preflight.json` 在本机 RTX 4060 Ti 实测 **`0.1654 s` (`postanh` -> `11.115 s/gen` 4060 Ti / 预计 4090 `2.952 s/gen`、`8.40 GPU-h`)** 与 **`0.16681 s` (`lif` -> `11.209 s/gen` 4060 Ti / 预计 4090 `2.977 s/gen`、`8.47 GPU-h`)**；另于空载独享 RTX 4060 Ti 核验证实测 `0.1031–0.1122 s`（约合 4090 **`1.84–2.00 s/gen`**、`5.24–5.64 GPU-h`）。
  - **Gate 2（`2` 臂 × `13` 消融开关 + `lesion_mask` + `[3585,3615)` 反转 + `@600` 清激活 + 断点续接 CUDA vs PyTorch 纯 FP32 等价）**：**`PASS`** — 全 `30` 组测试案例（每臂 `15` 组）最大绝对误差 **`max_pos_diff = 2.09e-07`、`max_rew_diff = 3.02e-07`、`max_j_diff = 1.49e-08`、`max_W_diff = 2.38e-07`、`max_e_diff = 1.19e-07`、`max_nb_diff = 0`**，且 **`chunk_state_diff = 0.0`、`dual_perm_max_diff = 0.0`、`zero600_diff = 0.0`、`flip_diff = 0.0`**。
  - **Gate 3（412D 冻结大脑不变量 + 对称性与动态扩脑检查）**：**`PASS`** — 暗室 `omit_sens = 0.0`、`omit_body` 正反双生子世界严格对称差 `0.0`、双臂 `dual_perm_max_diff = 0.0` 与 `chunk_diff = 0.0`；动态扩脑 `scale_smoke` 在 `N_mid = 384 / 768 / 1152` 下分别录得 `s_out_min = 2 / 2 / 1` 且严格保持 **`s_to_m = 0`**。
  - **Gate 4（`verify_v51_pond_baselines(device="cpu")` 8 控制器排序 + 打包干检）**：**`PASS`** — 双激活 20 世均值全量通过硬排序门禁且 `dual_perm_max_diff = 0.0`（见 §3.5 实测表）；`pack_dry_check` 全量校验 `50` 份闭包文件并通过密钥扫描（`secret_scan.passed = True`）。
  - **Gate 5（`gen = 0` 统一 LIF 存活与 `4-GLU` / 广播 / 核团审计）**：**`PASS`** — `n_pop = 192` 初始化 LIF 实测 **`mid_alive = 0.8646`、`mid_gold = 0.6927`、`mot_alive = 0.4010`、`gold_mob = 0.0990`、`mean_firing_density = 0.19572`**，且 `4-GLU` 与右壁广播/核团审计全部无非有限值正常通过。
- **V5.1 科学晋级门禁（待 `2 臂 × 5,120` 代训练完成后依据 `EVAL 5201..5220` 实测判定）**：
  1. **冷启动破局**：`PosTanh` 与 `LIF` 均突破 V5 零线僵局，`J_life` 显著高于 `still (0.000310)` 与 `chase_any` 基线，20 世失败率受控；
  2. **稳态按需觅食与生理闭环**：`need_match_selectivity > 0`，且 `omit_ctx`、`omit_intero`、`omit_body`、`shuf_intero` 呈现统计显著下降（Holm-Bonferroni $p_{\text{holm}} < 0.05$）；
  3. **多细胞型与多核真分化**：`inhib_frac` 稳定落入 `[0.10, 0.65]` 且 `ablate_inhib` 呈现显著因果跌分；`nuc_ent >= 0.50`（不再塌缩为单核）且 `zero_semi` 产生非平凡贡献；
  4. **持久记忆与自产广播闭合**：`no_plast`、`freeze_mid_plast`、`zero_glob` 呈强显著崩塌，同时 `zero_h_mid`（每 600 拍清隐状态）保持不崩塌；通过 `no_rewire` 消融及各里程碑检查点明确 `u_rew` 换边的独立因果净贡献。

### 5.4 V5.1 AutoDL 完训实测与四路审计定性（已完训归档 `data/celltype-graph/v51_g4_runs/`）

AutoDL 两台 `RTX 4090` 完成全部 `2` 臂 × `5,120` 代演化、留出盲测、`13` 项配对消融与 `3` 项加试后，两臂均滞留在接近 `still (+0.000310)` 的零线浅层：
- **`#1 v51_fish_lif_rewire`**（`11,283.30 s`, `2.19 s/gen`, `final_val_dev_score = +0.00744`）：盲测 `J_life = +0.003052 ± 0.007473`（`@2560 = +0.003647`），`s0/s1 = +0.00432 / +0.00178`、`rev240 = +0.00103`、`mean_min_reserve = 0.02368`、`bloat_total = 2.34295`、`need_match_selectivity = -0.44763`、`alive_frac = 0.79146`、`firing_density = 0.18701`、`rewire_cnt = 0.0`；消融中 `no_plast Δ = +0.00673`（抑制盲动）、`omit_sens = +0.00318`、`freeze_mid_plast = +0.00304`，而 `omit_ctx (-0.00014) / omit_intero (-0.00027) / shuf_intero (-0.00052) / zero_glob (-0.00033) / ablate_inhib (-0.00012)` 全部未见正依赖。
- **`#2 v51_fish_postanh_rewire`**（`11,619.31 s`, `2.24 s/gen`, `final_val_dev_score = +0.00548`）：盲测 `J_life = +0.000802 ± 0.004376`（`@2560 = +0.000807`），`s0/s1 = +0.00266 / -0.00105`、`mean_min_reserve = 0.01582`、`bloat_total = 1.41967`、`wall_frac = 0.45642`（高频贴墙低消耗苟活）、`firing_density = 0.92800`、`always_1_frac = 0.17923`、`rewire_cnt = 0.379`。
- **四路只读审计与后继决策**：审计确认迁移层把训练期出生种子硬编码为单一 `[42]`（已在 `experiments/evo` 中修复为动态出生种子）是首因，但即使修复后，`pond_homeostat`（极值落在过饱侧 `S > 0.65`、`Zone 4` 假阳性达 `99%`、零垫脚石悬崖）与 `ga_natural`（平局换代致年龄塌缩于 `1.0` 令衰老失效、`loc_scale` / `K_gen` 被底噪接管、无重评名人堂）仍存在底层结构冲突——因此立项 [V5.2 第一性原理重写（`pond_satiety` + `ga_spatial`）](celltype-graph-v52.md) 并成功在双臂全部破冰转正。

---

## 6. 已实现模块、离线单测与复现命令

- **已迁入 `experiments/evo/` 的源码与离线单测（均已接入并核验通过）**：
  - [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py)：`PondWorldV51`、`PondV51Batch`、无雾双营养稳态、单次中寿反转、`Zone 3/4`、`summary()`、`verify_v51_pond_baselines()`（8 控制器 × `{postanh, lif}`）与 Warp-25 CUDA 片段（共用底座 [pond_base.py](../../../experiments/evo/worlds/pond_base.py)）；
  - [ga_natural.py](../../../experiments/evo/ops/ga_natural.py)：`ga_natural`（`resolve_torus_grid`、`compute_torus_geo_dist`、`compute_meta_bounds`、`reflect_log_bounds`、`inherit_meta_genes`、`compute_robust_gen_dist`、`compute_mating_probs`、`homologous_segment_crossover`、`mutate_student_t`、`senescence_mortality_prob`、`run_ga_natural`、`json_sanitize_v51`）；
  - [celltype_v5_kernel.py](../../../experiments/evo/brains/celltype_v5_kernel.py)：统一 `--fmad=false` 双屏障 4-GLU 内核，动态拼接 [pond_homeostat.py](../../../experiments/evo/worlds/pond_homeostat.py)（或 [pond_v5.py](../../../experiments/evo/worlds/pond_v5.py)）Warp-25 CUDA 片段与 `v5_develop_wire_fused`（`run_v5_develop_wire_cuda`，4 发育核），编译 `32` 个 `fish + rewire` 滚动核变体，片上 Warp 25 执行 `PondWorld-V5.1` 与每 600 拍 `zero_h_mid`；
  - [celltype_v5.py](../../../experiments/evo/brains/celltype_v5.py)：统一 412D 大脑（冻结 V5 412D 模型映射 + `ALL_V51_ARMS` `2` 臂规格 + `V51_DEFAULT_EVO_GENS = 5120` + 纯适应度 `eval_v51_candidates [B]` + `train_v51_arm` 含私有只读 `_compute_nuc_ent` 记录 + `13` 项配对消融含 `p_exact / p_holm` + 评测与审计接口）；
  - [runner.py](../../../experiments/evo/runner.py) · [presets.py](../../../experiments/evo/presets.py)：统一 CLI（`--preset v51` 或正交参数 `--brain celltype_v5 --world pond_homeostat --op ga_natural`），支持 Stage 0 预检、`pack`、`2` 臂 × `5,120` 代调度（默认评估 `@2560, @5120`）与 `summary`（含 `train_logs` 汇总）；
  - [test_brain_v5.py](../../../experiments/evo/tests/test_brain_v5.py) · [test_evo_core.py](../../../experiments/evo/tests/test_evo_core.py) · [test_evo_dashboard.py](../../../experiments/evo/tests/test_evo_dashboard.py)：纯 CPU 离线回归单测（共 `11 + 11 + 7` 项，覆盖 V5/V5.1 统一 412D 脑与拼接内核、`ga_natural` 环面算子与续跑、`pond_homeostat` 8 控制器基线及统一看板，全量通过 `0` 失败、`0` 跳过）。

```powershell
# 1. 运行 V5.1 相关全部离线 CPU 单元测试（统一 412D 脑 + ga_natural/pond_homeostat 核心 + 看板）
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo/tests/test_brain_v5.py experiments/evo/tests/test_evo_core.py experiments/evo/tests/test_evo_dashboard.py

# 2. 本地 RTX 4060 Ti Stage 0 五门禁预检与 AutoDL 最小闭环安全打包（支持 --preset v51 或正交三元组）
.\.venv\Scripts\python.exe -uB -m experiments.evo preflight --preset v51
.\.venv\Scripts\python.exe -uB -m experiments.evo pack --preset v51
# 等价正交调用：
# .\.venv\Scripts\python.exe -uB -m experiments.evo preflight --brain celltype_v5 --world pond_homeostat --op ga_natural

# 3. AutoDL / 多卡训练与离线汇总（2 臂 × 5,120 代，已完训归档）
.\.venv\Scripts\python.exe -uB -m experiments.evo run --preset v51 --gpus auto
.\.venv\Scripts\python.exe -uB -m experiments.evo summary --preset v51
```
