<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们做过手写局部规则与高维生物拟真基因组（`self-evolving-v1~v6`、`genomic-agent-v1/v2`），在 `2026-12-02` 全面清理 `8` 项隐性拐杖（同时将 `v3` 阶段 1.5 标为历史作废归档）后，主线截至 `2026-12-18` 已将全部 **`34` 个独立实验的完整数学公式、全维基因解码表、实测与复现命令** 按 `6` 阶段整理至 [`docs/experiments/`](docs/experiments/06-celltype-graph/celltype-graph-v52.md)，对应的 **18 套冻结 JSON / HTML 证据档案** 保存在 [docs/evidence/](docs/evidence/README.md)（含 **V0–V5.2 `86` 臂通用离线交互曲线看板**，其中 V5.2 已续训至 `10,240` 代上限，全部缩写/符号/变量完整定义见 [术语与符号字典](docs/graph-parameter-terms.md)）：

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一纯净设计** | 五词极简范式、七条死规矩、拐杖清零台账与**无读出统一空间组织 + 高分辨率无界/层流/交错网格 MAC NS + 阶段 06 无流体多细胞类型稀疏有向图（V0–V5.2 `86` 臂全量完训归档）**数学定义（不含实验跑分表） | [**docs/design.md**](docs/design.md) · [**术语符号总表**](docs/graph-parameter-terms.md) |
| **最新前沿：`06-celltype-graph` V0–V5.2 `86` 臂全量完训收官（已迁入 `experiments/evo`）** | 彻底去掉 3D 流体，严守局部 `32 选 12` 拓扑、零 `S->M` 直连与纯 FP32 `dual_perm == 0.0`：<br>-3）**V5.2 `5,120 → 10,240` 代无损续训上限（AutoDL `2×RTX 4090D` 本轮 `¥18.00`、累计 `¥36.09`，`31` 文件归档于 `data/celltype-graph/v52_10k_runs/`，见 [**`celltype-graph-v52-10k` 证据包**](docs/evidence/celltype-graph-v52-10k/README.md)）**：两臂均继续抬升未见封顶——**`#1 v52_fish_lif_rewire = +0.03980 ± 0.01019`**（`20/20` 世全正、`MinEpoch` 首次转正 `+0.0052`、`InBand=87.82%`、`MeanS=0.4998`、`25%` 损伤保留 `94.3%`、`zero_glob` 承重升至 `+0.1409`）、**`#2 v52_fish_postanh_rewire = +0.02705 ± 0.01789`**（较 `5,120` 代翻倍、`19/20` 为正，仍 `100% Exc` 且扩脑 `N=384` 与损伤脆弱），但仅达 `oracle_satiety` 约 `43% / 29%`；`lif` 成体出现运行时换边（`rewire_cnt=36,890`）且 `Inhib` 升至 `12.10%`，`no_rewire / ablate_inhib` 却仍精确为 `0.0`。<br>-2）**V5.2 第一性原理重写（`5,120` 代完训归档：100% 冻结 `412D` 大脑 × `pond_satiety` 双变量饱腹-健康世界 × `ga_spatial` 拉伸环面外环，AutoDL `2×RTX 4090D × 5,120` 代，实耗 `¥18.09`，`34` 文件入库，见 [`celltype-graph-v52.md`](docs/experiments/06-celltype-graph/celltype-graph-v52.md)）**：取消周期浓雾与过饱极值错位，`Zone 3=[s,s,1-s,1-s]`、`Zone 4` 瞬时好/坏与外环奖惩同号、每 `1800` 拍连续余弦翻转；外环去元基因/遗传距/名人堂，改为 `4×48` 局部择偶 + 重尾片段交叉 + 固定双分布变异 + `0.25·IQR` 噪声边际替换与 Weibull 衰老（$\tau_{\text{life}}=15$）。**实测结果**：**`2/2` 全员破冰转正且双双处于 `climbing`（斜率 `+0.0034..+0.0036 / 1k`、`mean_age = 2.10 / 2.33`）**——**`#1 v52_fish_lif_rewire = +0.03030 ± 0.00985`（`20/20` 世全正 `fail=0%`、`InBand=83.97%`、`MeanS=0.4616`、跨 `3` 翻转稳保 `Flip240=+0.0159`、扩脑 `384/768/1152` & `2×` 寿命 `+0.0260` & `25%` 损伤 `48.5%` 全正，`g1` 追饥饿 `+0.4538`、`zero_glob +0.0353`）**；**`#2 v52_fish_postanh_rewire = +0.01342 ± 0.01099`（`18/20` 为正，V5 系列 `PosTanh` 首破零线且首次在 `5,120` 代终局实锤半局部核团广播 `zero_semi = +0.1137, p_holm=2.5e-5`）**；双臂均过 `zero_h_mid`，同时源码级揭露 `lif ablate_inhib = 0` 源于演化把低增益 `Inhib`（`s_W=0.0948`）当作静音开关关闭 `mot[0]` 与 `g0`、及两臂锁死换边 `no_rewire = 0`。<br>-1）**V5.1 靶向迭代（`PondWorld-V5.1 × ga_natural × 5,120` 代完训审计，见 [`celltype-graph-v51.md`](docs/experiments/06-celltype-graph/celltype-graph-v51.md)）**：留出盲测 `v51_fish_lif_rewire = +0.003052`、`v51_fish_postanh_rewire = +0.000802`；四路只读审计定位迁移出生种子硬编码叠加世界/外环结构冲突并直接催生 V5.2。<br>0）**V5 `412D` 方案甲（`12` 臂 × `2,560` 代，AutoDL `5×RTX 4090` `¥51.65`）**：**`#1 v5_fish_lif_rewire = +0.0545 ± 0.0090`（`20/20` 全正）**，首现自产毒物警报广播 `g0~r=-0.40@-5` 且通过 8 项因果检验，但其余 `11/12` 臂滞留零线且 `#1` 依赖浓雾 `120` 步起搏（`no_fog -0.0444`），全系列 **`86` 臂**汇入 [**V0–V5.2 86 臂通用看板**](docs/evidence/celltype-graph-v52/celltype_dashboard.html)。<br>1）**V4 减法收口 × 原味 2D GRU（`183D` × `12` 臂 × `2,560` 代，`¥25.43`）**：全 12 臂均值 `+0.0752`，**#1 `v4_jelly_bitanh_state_gru2d = +0.1566 ± 0.0096`**，彻底根除 `early_freeze`。<br>2）**V3（24 臂 `#1 +0.1204`） / V2（`v2_bitanh_diff_mlp = 0.3696`） / V1（`0.3281`, `ablate_inhib -5.20 pp`） / V0（Top-5 `0.3033–0.3109`）**：均完整归档。 | [**V5.2 饱腹-健康实测（含 `10,240` 代上限）**](docs/experiments/06-celltype-graph/celltype-graph-v52.md) · [**V5.1 完训审计**](docs/experiments/06-celltype-graph/celltype-graph-v51.md) · [**V0–V5.2 86 臂看板（`10,240` 代上限）**](docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html) · [V0–V5.2 86 臂看板（`5,120` 代快照）](docs/evidence/celltype-graph-v52/celltype_dashboard.html) · [V5 实测](docs/experiments/06-celltype-graph/celltype-graph-v5.md) · [V4 实测](docs/experiments/06-celltype-graph/celltype-graph-v4.md) · [V3](docs/experiments/06-celltype-graph/celltype-graph-v3.md) · [V2](docs/experiments/06-celltype-graph/celltype-graph-v2.md) · [V1](docs/experiments/06-celltype-graph/celltype-graph-v1.md) · [V0](docs/experiments/06-celltype-graph/celltype-graph-v0.md) · [evo 三层正交代码](experiments/evo/README.md) |
| **前序前沿：`mac-ns-fluid-v1` (V0–V10-A)** | 完成两轮统一 **`ep3_a4` 脉冲（`360` 代 / `pop=192` / `era=2400`）** 的 **V8 / V9 / V10-A 七臂头对头 `gpu-g4` 正式盲测**（首轮 `meta4i_v2`、次轮零模拟退火零分数先验 **`meta4i_v3`**，格局高度复现）：**V8** 在两轮均居首位（`v2`: `A 0.3113 / B 0.3488 / C 0.3521`；`v3`: **`A 0.3226 (+1.13%, omit_ctx -3.42% p=8.2e-5)`** / `B 0.3218` / **`C 0.3375`**，全员 `omit_ctx / omit_cue1` 显著但依赖 Softmax/对比且 `frozen_fluid` 不显著）；**V9（`51D` 出端 + 2 口双符号直读）** 两轮均卡死 25% 随机线（`v2: 0.2415 / 0.2586`；`v3: 0.2526 / 0.2576`），彻底排除优化器归因；**V10-A（`416D` 七块拼图发育 + 全图瓶颈回写）** 在 100% 沿用 V9_A 物理核（`0%` 微步开销、`0B spill`）下两轮稳定拉升至 **`v10a_ga = 0.3017 / 0.2986`** 与 **`v10a_wb = 0.2921 / 0.2917`**（`minEp = 0.1660 / 0.1772`，`v3` `wb` 演化出 `omit_cue1 -4.00% p=4e-6`），`mixability` 达 `0.78–0.94 (100%)`，退回欧氏连线 **`euclid_topo`** 两轮全数暴跌 `-3.84%..-5.38% (p <= 6e-6)` 形成双向因果闭环；同时诚实实锤 `zero_birth_mu`、`v10a omit_ctx` 与全 7 臂 `frozen_fluid` 均未达正向显著 | [V10-A 拼图发育实测](docs/experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) · [V9 出端/GA/ep3 文档](docs/experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md) · [V8 局部信用文档](docs/experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md) · [V7-Leaky / 多核团](docs/experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md) · [V0–V6 文档](docs/README.md) |
| **减法层流基准：`laminar-fluid-18d-v1`** | 在 `highres-fluid-v1` 基础上彻底砍除 `rho / fl_nb / c_p / 0.05` 截断，重构 `TPN=4` 寄存器常驻 NVRTC 内核（双卡 `0B spill`, `dual_perm=0.0`, `s_to_m=0`）+ 正交 **18D 三块基因组**（无界带符号正/抑双驱动、`beta_neg`、解耦 `mu_visc / lam_c / lam_e / lam_th`、动态 `D_b`）+ **Speciated SHADE** + 动态 `dev` + `era_len=2400`，双卡 LPT（`1475.66 s, balance=0.8799`）彻底消除 `mirror_b4` 种子分化：`mirror_b4` 盲测 **`0.31211`（`-0.37578`，对齐 `3×1200` `0.28585 > 0.26166`）**、`mirror_s_long` 达 **`0.42378`（`-0.15244`，`s0` E2 峰 `0.5187`；对齐 `3×1200` `0.37680 > 0.32733`）**，主口径均超越稠密直连 `true-step-act-wb-v1` 且五项因果控制全过；同时三维度诊断精确锁定沿深度 $x > 0.6$（含 `motor` 层）因半波衰减与 `O(h⁴)` 马太效应导致流速和学习归零的**深度断流坍缩** | [laminar-fluid-18d-v1 证据报告](docs/evidence/laminar-fluid-18d-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **前序流场对照：`highres-fluid-v1`** | NVRTC v2 八核 `0B spill`、$N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$、`s_to_m_shortcuts=0`、**全自然域映射（零上下界）且时间步深 $D_b \ge 1$ 交由基因演化**，经双卡并行盲测（`EVAL n=20`）：`3D_Fluid_Matched`（`20D`，$D=[18..54]$）在 `mirror_s_long`（`-0.34534 / 0.32733`）压倒 `2D_Fluid_HighRes`（`-0.39745`, `p_holm=1.2e-5`）与 `2D_NoFluid_HighRes`（`-0.40700`），且**成为 `mirror_b4` 前序唯一破随机线臂**（`-0.47668 / 0.26166`, `p_holm=2e-5`）并通过控制；同时证实 `2D_Fluid_EvolvedNoise` 纯有害（`-0.49900`）与 `56D MultiNuclei` 常量输出过拟合 | [highres-fluid-v1 证据报告](docs/evidence/highres-fluid-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **反传与稠密对照：`minimal-flow-toy-v1` & `true-step-act-wb-v1`** | ① `minimal-flow-toy-v1`（`222.68 s`）证实无先验下仅靠三方程质量守恒流场潮汐 5 臂停在随机线（`0.240–0.252`），`BPTTBoot`（`0.315–0.343`）则暴露源于 `r0` 初权记忆（`no_plasticity` 仍达 `0.494`）；② `true-step-act-wb-v1`（`1295.29 s`）测出稠密全连无自环 `act(W h + b)` 在 `mirror_s_long`（`0.40834`）与 `mirror_b4`（`0.30004`）上界，但 `freeze_middle` 对照无损甚至反超（`p=0.0103`），证明 `S->M` 直连会让学习缩回表层读出 | [**minimal-flow-toy-v1**](docs/evidence/minimal-flow-toy-v1/README.md) · [**true-step-act-wb-v1**](docs/evidence/true-step-act-wb-v1/README.md) |
| **前序阶段四：`spatial-readout-free-v1`** | 先用 Route-B 空间高斯蓝图 + `mirror_s` 揭露“特权独立读出层 `W_MI` 截胡内部塑形”及“`mirror_a/b` `2/4` 动作盲排除漏洞”；随后**彻底砍掉 `W_MI`** 构建 $N_{\text{tot}}=60 I + 4 M$ 无读出统一空间组织 + 正半波稀疏侧抑制 `u_rms_pos` + 逐边 `Edge-RMS`：`RF_Blueprint_NP` 在严密 4 动作 `mirror_s` (`0.6605`) 与 `mirror_s_long` (`0.8430`, `N=128` 扩至 `0.8853`) 超越 `RF_MotorOnly` 与 `V2_Full_18`（`mirror_s`），而**纯局域 `RF_Blueprint_Hebb`** 在 13/16 高噪 `mirror_b4` 上以 `0.3778` 击败 `RF_MotorOnly`（`p_holm=0.00002`）并将内部 `SNR` 拉到 `2.30×`（反超对称回传 `V2_Full_18` 的 `2.14×`） | [**spatial-readout-free-v1 证据报告**](docs/evidence/spatial-readout-free-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **照妖镜与减法基线：`minimal-graph-v1 / v2`** | `v1` 三轮受控减法确立 `5` 根承重墙并由 `NoRec_8_diag` 暴露旧任务与旧律极限；`v2` 建立照妖镜 `mirror_a / mirror_b` 并证 `V2_Full_18`（1 跳对称回传 `Q-TD`）在 `mirror_b` 达 `0.8167` 碾压无循环 `0.4338`，同时确立为有回传参照天际线；早先 `v3` 阶段 1.5 已标作废归档 | [v2 证据报告](docs/evidence/minimal-graph-v2/README.md) · [v1 证据报告](docs/evidence/minimal-graph-v1/README.md) · [v3 历史归档](docs/evidence/genomic-agent-v3/README.md) · [v2 生物等参](docs/evidence/genomic-agent-v2/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

## 当前开放问题

结合截至 `2026-12-18` 的无读出统一空间组织、层流/MAC Navier-Stokes（`mac-ns-fluid-v1`）及 **最新全量收官的 [`06-celltype-graph` V0–V5.2（86 臂）](docs/experiments/06-celltype-graph/celltype-graph-v52.md)**，当前核心开放科学瓶颈已由 V5 阶段的“高维冷启动悬崖与浓雾依赖”推进至更深三项（详尽剖析见 [V5.2 实测文档](docs/experiments/06-celltype-graph/celltype-graph-v52.md) 与 [docs/design.md](docs/design.md)）：

1. **有分化标签无真协同：`Inhib` 被劫持作低增益开关、`100% Exc` 极化尚未破局**：  
   在干净世界 `pond_satiety` + `ga_spatial` 下，V5.2 虽已 `2/2` 全员破冰（`LIF +0.0303`, `PosTanh +0.0134`），但 `PosTanh` 仍演化出 `100% Exc / 0% Inhib`；`LIF` 虽保留 `9.34% Inhib` 节点（`73` 颗），却将其胞体增益压低 `48×` 至 `s_W = 0.0948` 使其永不达阈开火（同步关停 `mot[0]` 与 `g0`），令 `ablate_inhib === 0.0`。说明在“饥饿追食、饱腹停食”机制下尚无非活跃脉冲抑制不可的抗冲突决策压力。
2. **结构重连在终代再次主动锁负（`no_rewire === 0.0`）**：  
   与 V5 `#1` 类似，V5.2 两臂成体均未保留运行时换边（`LIF Exc` 换边头代数上界 `u_rew <= -0.7895 < 0`），说明在固定结构发育 `f_wire` 吸收完毕后，缺乏持续诱发结构重连的新环境变化压力；同时需明确在 `2,560` 代附近前演化是否也像 V5 曾依赖换边作为过渡脚手架。
3. **双路径泛化脆弱性与 `10,240` 代仍未封顶的上界**：  
   `PosTanh` 虽首次破冰并在终局实锤半局部核团广播承重（`zero_semi = +0.1137`），却呈现单核塌缩（`nuc 3=482/552`）、翻转后滑落（`Flip240=-0.0351`）与扩脑/损伤脆性（`lesion25=-0.0942`）；而稀疏脉冲 `LIF` 跨翻转/三尺度扩脑/25% 损伤全正且 `5,120` 代仍以 `+0.0036..+0.0056 / 1k` 斜率持续爬坡，距 `oracle_satiety (+0.092)` 仍有探索空间；`5,120 → 10,240` 代续训后 `LIF` 升至 `+0.03980`（`MinEpoch` 首次转正）、`PosTanh` 翻倍至 `+0.02705`，但仍仅达天际线约 `43% / 29%`，且 `PosTanh` 扩脑 `N=384`（`-0.0771`）与 `25%` 损伤（`-0.0935`）脆性未改（参见 [V0–V5.2 86 臂看板（`10,240` 代上限）](docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html) 与 [`5,120` 代快照看板](docs/evidence/celltype-graph-v52/celltype_dashboard.html)）。

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与分阶段实验文档** | [核心活文档 `docs/design.md`](docs/design.md) · [**34 份分阶段实验公式文档总目录**](docs/README.md) · [实验总索引 `experiments.md`](docs/experiments.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [**正交进化平台 `evo`（`brains × worlds × ops` 三层架构 · 统一 CLI · 模块化 4 页看板）**](experiments/evo/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **入门小实验（纯 CPU）** | [labs 入门实验索引](labs/README.md)（[lab01_reservoir](labs/lab01_reservoir/README.md) · [lab02_recurrent](labs/lab02_recurrent/README.md)） |
| **冻结 JSON/HTML 证据档案库** | [冻结证据清单目录 `docs/evidence/`](docs/evidence/README.md) · [**V0–V5.2 86 臂曲线看板（`10,240` 代上限）**](docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html) · [V0–V5.2 86 臂看板（`5,120` 代快照）](docs/evidence/celltype-graph-v52/celltype_dashboard.html) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（`19` 套共 `179` 项离线/快速校验：`evo` `9` 套 `104` 项 + `genomic_agent` `8` 套 `63` 项 + `continual_benchmark` `1` 套 `6` 项 + `scripts/tests` `1` 套 `6` 项），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments scripts labs
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
