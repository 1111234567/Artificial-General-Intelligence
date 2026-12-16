<a id="agi"></a>

# agi · 持续学习研究

我们想搞清楚一个核心问题：**一个从简单结构出发的智能体，能不能在连续时间里不断电活着，边行动边猜下一步会发生什么，靠自己长出的神经分工记住老本事、同时越学越快？**

> **找任何核心设计、死规矩、代码“人工拐杖”和下一步怎么推进，直接看项目唯一核心活文档：[docs/design.md](docs/design.md)。**  
> 2026-12-01 之前的十月–十一月全部淘汰旧框架（`src/`、`test/`、`pulse_game` 及早期历史实验/旧单轮报告）均已完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`，`main` 分支仅保留清晰清爽的现行活跃主线。

<a id="目前测到了什么"></a>

## 我们在追什么，现在走到哪一步

早期我们做过手写局部规则与高维生物拟真基因组（`self-evolving-v1~v6`、`genomic-agent-v1/v2`），在 `2026-12-02` 全面清理 `8` 项隐性拐杖（同时将 `v3` 阶段 1.5 标为历史作废归档）后，主线截至 `2026-12-16` 已将全部 **`32` 个独立实验的完整数学公式、全维基因解码表、实测与复现命令** 按 `6` 阶段整理至 [`docs/experiments/`](docs/experiments/06-celltype-graph/celltype-graph-v5.md)，对应的 **16 套冻结 JSON / HTML 证据档案** 保存在 [docs/evidence/](docs/evidence/README.md)（含 **V0–V5 `82` 臂通用离线交互曲线看板**，全部缩写/符号/变量完整定义见 [术语与符号字典](docs/graph-parameter-terms.md)）：

| 阶段与定位 | 做了什么与实测边界 | 入口 |
|---|---|---|
| **当前唯一纯净设计** | 五词极简范式、七条死规矩、拐杖清零台账与**无读出统一空间组织 + 高分辨率无界/层流/交错网格 MAC NS + 阶段 06 无流体多细胞类型稀疏有向图（V0–V5 `82` 臂已完训归档）**数学定义（不含实验跑分表） | [**docs/design.md**](docs/design.md) · [**术语符号总表**](docs/graph-parameter-terms.md) |
| **最新前沿：`06-celltype-graph` V0–V5 `82` 臂全量完训收官** | 彻底去掉 3D 流体，严守局部 `32 选 12` 拓扑、零 `S->M` 直连与纯 FP32 `dual_perm == 0.0`：<br>0）**V5 `412D` 方案甲（最新已完训归档，AutoDL 5×RTX 4090 `10+2` 波次 `22.65 GPU-h` / `¥51.65` 收官，`119` 份文件入库，见 [`celltype-graph-v5.md`](docs/experiments/06-celltype-graph/celltype-graph-v5.md)）**：彻底固定 `20/4` 解剖端口并引入鱼嘴前移摄食（$r_{\text{mouth}}=0.14$）；把奖励检测 100% 还给模型（外部 `r_env` 彻底退出大脑与突触，左壁 `Zone 4` 输入 4 口原味双通道内感受 `[G_food, G_food, G_poison, G_poison]`）；中层 `N_mid = 768` 纯组织恢复轻量 `G = 4` 核团（配 `W_film 4×3` 与 $\pi$-加权半局部均值 $\bar{p}^{\text{nuc}}_k$）+ 右壁固定 `2×4`（`4` 肌肉 + 构 $g_0, g_1$ 的 `4` 全局口），双型独立 `105D 4-GLU` + 直出 `u_rew` 环形重连配纯非负 $w \in [0, 1]$ 与胞体 `s_W`。**实测结果**：**`#1 v5_fish_lif_rewire = +0.0545 ± 0.0090`（`20/20` 世全正 `fail=0%`，`@1280=+0.0487`，仍在爬坡 `dEl=+0.0162, ρ=+.68`）**——彻底治愈游鱼随机电机赌博分化与 V4 LIF `31.5%` 常亮癫痫（`alw1=0.0%`、`ortho=2.47×`、`w_mid <= 1.000`、`2×_life=+0.0510`、`lesion25=104.3%`），**全专题首次实锤脑内自产全局广播 $(g_0, g_1)$ 演化为滞后 `2–5` 拍的负价毒物警报通道（`g0~r=-0.40@-5`, `g0~pois=+0.41@-5`）且严格因果承重（`zero_glob Δ=-0.0579, omit_intero Δ=-0.0607, no_plast Δ=-0.0970, p_holm=2.5e-5`）**，并在 `m1280` 验证中期 `no_rewire (-0.0031)` 与 `zero_semi (-0.0051)` 脚手架作用；同时如实揭露 `11/12` 臂（含 `Jelly 0/6`）滞留 `412D` 冷启动零线悬崖、`#1` 再度 `100% Exc` 单型极化与单核塌缩（`nuc 2=551/552`）、`omit_ctx` 零依赖并检出 `no_fog` 节律起搏依赖（`-0.0444`），全系列 `82` 臂统一汇入 [**V0–V5 82 臂通用看板**](docs/evidence/celltype-graph-v5/celltype_dashboard.html)。<br>1）**V4 减法收口 × 原味 2D GRU（`183D` × `12` 臂 × `2,560` 代 `PondWorld`，AutoDL `10` 卡 `¥25.43` 收官）**：全 12 臂均值 `J_life = +0.0752`（较 `V3-MLP +0.0555` 涨 **`+35.5%`**），`Jelly` 均分 **`+0.1043`**，**#1 `v4_jelly_bitanh_state_gru2d = +0.1566 ± 0.0096`**（`Rev240 +0.0769`、`cross→fish +0.0475`、`2×_life +0.1542`、`lesion25 95.3%`），彻底根除 `early_freeze`（`8 healthy / 4 explosion / 0 early_freeze`）。<br>2）**V3（24 臂 `#1 +0.1204`） / V2（`v2_bitanh_diff_mlp = 0.3696`） / V1（`0.3281`, `ablate_inhib -5.20 pp`） / V0（Top-5 `0.3033–0.3109`）**：均完整归档。 | [**V5 412D 方案甲实测**](docs/experiments/06-celltype-graph/celltype-graph-v5.md) · [**V0–V5 82 臂通用看板**](docs/evidence/celltype-graph-v5/celltype_dashboard.html) · [V4 实测](docs/experiments/06-celltype-graph/celltype-graph-v4.md) · [V3](docs/experiments/06-celltype-graph/celltype-graph-v3.md) · [V2](docs/experiments/06-celltype-graph/celltype-graph-v2.md) · [V1](docs/experiments/06-celltype-graph/celltype-graph-v1.md) · [V0](docs/experiments/06-celltype-graph/celltype-graph-v0.md) · [celltype_graph 代码](experiments/celltype_graph/README.md) |
| **前序前沿：`mac-ns-fluid-v1` (V0–V10-A)** | 完成两轮统一 **`ep3_a4` 脉冲（`360` 代 / `pop=192` / `era=2400`）** 的 **V8 / V9 / V10-A 七臂头对头 `gpu-g4` 正式盲测**（首轮 `meta4i_v2`、次轮零模拟退火零分数先验 **`meta4i_v3`**，格局高度复现）：**V8** 在两轮均居首位（`v2`: `A 0.3113 / B 0.3488 / C 0.3521`；`v3`: **`A 0.3226 (+1.13%, omit_ctx -3.42% p=8.2e-5)`** / `B 0.3218` / **`C 0.3375`**，全员 `omit_ctx / omit_cue1` 显著但依赖 Softmax/对比且 `frozen_fluid` 不显著）；**V9（`51D` 出端 + 2 口双符号直读）** 两轮均卡死 25% 随机线（`v2: 0.2415 / 0.2586`；`v3: 0.2526 / 0.2576`），彻底排除优化器归因；**V10-A（`416D` 七块拼图发育 + 全图瓶颈回写）** 在 100% 沿用 V9_A 物理核（`0%` 微步开销、`0B spill`）下两轮稳定拉升至 **`v10a_ga = 0.3017 / 0.2986`** 与 **`v10a_wb = 0.2921 / 0.2917`**（`minEp = 0.1660 / 0.1772`，`v3` `wb` 演化出 `omit_cue1 -4.00% p=4e-6`），`mixability` 达 `0.78–0.94 (100%)`，退回欧氏连线 **`euclid_topo`** 两轮全数暴跌 `-3.84%..-5.38% (p <= 6e-6)` 形成双向因果闭环；同时诚实实锤 `zero_birth_mu`、`v10a omit_ctx` 与全 7 臂 `frozen_fluid` 均未达正向显著 | [V10-A 拼图发育实测](docs/experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) · [V9 出端/GA/ep3 文档](docs/experiments/05-mac-navier-stokes/mac-ns-v9-outgoing.md) · [V8 局部信用文档](docs/experiments/05-mac-navier-stokes/mac-ns-v8-local-credit.md) · [V7-Leaky / 多核团](docs/experiments/05-mac-navier-stokes/mac-ns-v7-leaky-multinuclei.md) · [V0–V6 文档](docs/README.md) |
| **减法层流基准：`laminar-fluid-18d-v1`** | 在 `highres-fluid-v1` 基础上彻底砍除 `rho / fl_nb / c_p / 0.05` 截断，重构 `TPN=4` 寄存器常驻 NVRTC 内核（双卡 `0B spill`, `dual_perm=0.0`, `s_to_m=0`）+ 正交 **18D 三块基因组**（无界带符号正/抑双驱动、`beta_neg`、解耦 `mu_visc / lam_c / lam_e / lam_th`、动态 `D_b`）+ **Speciated SHADE** + 动态 `dev` + `era_len=2400`，双卡 LPT（`1475.66 s, balance=0.8799`）彻底消除 `mirror_b4` 种子分化：`mirror_b4` 盲测 **`0.31211`（`-0.37578`，对齐 `3×1200` `0.28585 > 0.26166`）**、`mirror_s_long` 达 **`0.42378`（`-0.15244`，`s0` E2 峰 `0.5187`；对齐 `3×1200` `0.37680 > 0.32733`）**，主口径均超越稠密直连 `true-step-act-wb-v1` 且五项因果控制全过；同时三维度诊断精确锁定沿深度 $x > 0.6$（含 `motor` 层）因半波衰减与 `O(h⁴)` 马太效应导致流速和学习归零的**深度断流坍缩** | [laminar-fluid-18d-v1 证据报告](docs/evidence/laminar-fluid-18d-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **前序流场对照：`highres-fluid-v1`** | NVRTC v2 八核 `0B spill`、$N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$、`s_to_m_shortcuts=0`、**全自然域映射（零上下界）且时间步深 $D_b \ge 1$ 交由基因演化**，经双卡并行盲测（`EVAL n=20`）：`3D_Fluid_Matched`（`20D`，$D=[18..54]$）在 `mirror_s_long`（`-0.34534 / 0.32733`）压倒 `2D_Fluid_HighRes`（`-0.39745`, `p_holm=1.2e-5`）与 `2D_NoFluid_HighRes`（`-0.40700`），且**成为 `mirror_b4` 前序唯一破随机线臂**（`-0.47668 / 0.26166`, `p_holm=2e-5`）并通过控制；同时证实 `2D_Fluid_EvolvedNoise` 纯有害（`-0.49900`）与 `56D MultiNuclei` 常量输出过拟合 | [highres-fluid-v1 证据报告](docs/evidence/highres-fluid-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **反传与稠密对照：`minimal-flow-toy-v1` & `true-step-act-wb-v1`** | ① `minimal-flow-toy-v1`（`222.68 s`）证实无先验下仅靠三方程质量守恒流场潮汐 5 臂停在随机线（`0.240–0.252`），`BPTTBoot`（`0.315–0.343`）则暴露源于 `r0` 初权记忆（`no_plasticity` 仍达 `0.494`）；② `true-step-act-wb-v1`（`1295.29 s`）测出稠密全连无自环 `act(W h + b)` 在 `mirror_s_long`（`0.40834`）与 `mirror_b4`（`0.30004`）上界，但 `freeze_middle` 对照无损甚至反超（`p=0.0103`），证明 `S->M` 直连会让学习缩回表层读出 | [**minimal-flow-toy-v1**](docs/evidence/minimal-flow-toy-v1/README.md) · [**true-step-act-wb-v1**](docs/evidence/true-step-act-wb-v1/README.md) |
| **前序阶段四：`spatial-readout-free-v1`** | 先用 Route-B 空间高斯蓝图 + `mirror_s` 揭露“特权独立读出层 `W_MI` 截胡内部塑形”及“`mirror_a/b` `2/4` 动作盲排除漏洞”；随后**彻底砍掉 `W_MI`** 构建 $N_{\text{tot}}=60 I + 4 M$ 无读出统一空间组织 + 正半波稀疏侧抑制 `u_rms_pos` + 逐边 `Edge-RMS`：`RF_Blueprint_NP` 在严密 4 动作 `mirror_s` (`0.6605`) 与 `mirror_s_long` (`0.8430`, `N=128` 扩至 `0.8853`) 超越 `RF_MotorOnly` 与 `V2_Full_18`（`mirror_s`），而**纯局域 `RF_Blueprint_Hebb`** 在 13/16 高噪 `mirror_b4` 上以 `0.3778` 击败 `RF_MotorOnly`（`p_holm=0.00002`）并将内部 `SNR` 拉到 `2.30×`（反超对称回传 `V2_Full_18` 的 `2.14×`） | [**spatial-readout-free-v1 证据报告**](docs/evidence/spatial-readout-free-v1/README.md) · [实验总索引](docs/experiments.md) · [主线代码](experiments/genomic_agent/README.md) |
| **照妖镜与减法基线：`minimal-graph-v1 / v2`** | `v1` 三轮受控减法确立 `5` 根承重墙并由 `NoRec_8_diag` 暴露旧任务与旧律极限；`v2` 建立照妖镜 `mirror_a / mirror_b` 并证 `V2_Full_18`（1 跳对称回传 `Q-TD`）在 `mirror_b` 达 `0.8167` 碾压无循环 `0.4338`，同时确立为有回传参照天际线；早先 `v3` 阶段 1.5 已标作废归档 | [v2 证据报告](docs/evidence/minimal-graph-v2/README.md) · [v1 证据报告](docs/evidence/minimal-graph-v1/README.md) · [v3 历史归档](docs/evidence/genomic-agent-v3/README.md) · [v2 生物等参](docs/evidence/genomic-agent-v2/README.md) |
| **当前外标基准**：`continual-standard-v1` & `v6` | 三条外部公开序列（Fashion/PMNIST 延迟与 RotMNIST 旋转）`n=20` 隔离评测：`v6` 消除了 `A=8` 掌握期负迁移、并在高干扰 `seq_pmnist_delay` 跑赢同骨架 BPTT；但零延迟旋转仍落后全反传天际线 | [外标基准代码](experiments/continual_benchmark/README.md) · [评测标准 v1](docs/benchmark-standard-v1.md) · [v6 证据报告](docs/evidence/self-evolving-v6/README.md) · [8 臂基线报告](docs/evidence/continual-standard-v1/README.md) |
| **历史档案**：10 月–11 月全套旧实验 | 早期 LIF/GRU/RTRL、`two-site-v1`、`self-evolving-v1~v5` 及旧单轮报告 | Git Tag `archive/pre-v3-2026-12-01`（历史脉络摘要见 [实验总索引](docs/experiments.md)） |

## 当前开放问题

结合截至 `2026-12-16` 的无读出统一空间组织（`spatial-readout-free-v1`）、稠密基线（`true-step-act-wb-v1`）、高分辨率/18D 层流（`highres-fluid-v1`、`laminar-fluid-18d-v1`）、MAC Navier-Stokes V0–V10-A（`mac-ns-fluid-v1`）及 **最新全量收官的 [`06-celltype-graph` V0–V5（82 臂）](docs/experiments/06-celltype-graph/celltype-graph-v5.md)**，当前核心开放科学瓶颈为（详尽公式与剖析见 [docs/design.md](docs/design.md)）：

1. **V5 拔除外部 `r_env` 与感官负权后的 `412D` 高维冷启动悬崖与“躺平免罚”陷阱（`1/12` 破局）**：  
   在 [`celltype-graph-v5`](docs/experiments/06-celltype-graph/celltype-graph-v5.md) `12 臂 × 2,560` 代实测中，**`#1 v5_fish_lif_rewire = +0.0545 ± 0.0090`** 借鱼嘴前移 $r_{\text{mouth}}=0.14$、LIF 低耗脉冲、中期换边脚手架（`m1280 122,985` 次）及右壁负价毒物警报广播（`zero_glob Δ=-0.0579`）取得 **`20/20` 世全正（`fail=0%`, `alw1=0.0%`）**；但其余 **`11/12` 臂（含全部 6 支 Jelly）滞留 `0` 线附近**——`6` 臂早衰停游吃 `0.000` 躺平免罚（`gen=0` 盲动均值为 `-0.0375`）、`5` 臂乱游且全局广播失活（`g_std ≈ 0`）。如何打破无外部奖励提示下的高维冷启动屏障而不引入人工辅助损失？
2. **如何破解 `100% Exc` 单型极化与 `G = 4` 高斯核团单核配额塌缩？**  
   虽在 V5 将左壁 `Sens` 边纳入 Dale 非负并拆分 `Exc / Inhib` 独立 `105D 4-GLU`，但 `#1` 在 `gen <= 320` 仍塌向 **`100% Exc / 0% Inhib`**（`Inhib 105D` 沦为 `101.2` 死基因漂移）且单核吞并 **`551/552`** 前景名额（`film_inter_nuc_std = 0.00083`, `gen=2560 zero_semi = 0.0`），尚未实现真正 E/I 协同与跨脑区独立学习律分工（参见 [V0–V5 82 臂通用看板](docs/evidence/celltype-graph-v5/celltype_dashboard.html)）。
3. **跨季上下文 `omit_ctx` 零依赖、`Rev240` 旧规守恒与浓雾节律过拟合**：  
   V5 `#1` 的 `g0 / g1` 与季节信号相关性恒为 `0.000`、`omit_ctx = -0.0002`（`Rev240 = +0.0229` 低于 V4 `+0.0769`），且实测 `no_fog` 下分数暴跌至 `+0.0126`（`fire 3.26% → 0.52%`, `actPos 21.5% → 10.5%`），暴露当前模型依赖周期 `120` 拍浓雾熄灭/复燃 `Δh_t` 作为感官唤醒起搏器，仍需突破长程跨季稳态记忆而不依赖周期节律提示。

<a id="文档与目录"></a>

## 精简后仓库怎么找东西

| 你想看什么 | 入口 |
|---|---|
| **核心设计与分阶段实验文档** | [核心活文档 `docs/design.md`](docs/design.md) · [**32 份分阶段实验公式文档总目录**](docs/README.md) · [实验总索引 `experiments.md`](docs/experiments.md) |
| **活跃实验代码包** | [实验代码目录](experiments/README.md) · [**多细胞稀疏图 `celltype_graph`（含 V0–V5 82 臂统一接口看板与完整实测）**](experiments/celltype_graph/README.md) · [基因发育 `genomic_agent`](experiments/genomic_agent/README.md) · [外部持续学习基准 `continual_benchmark`](experiments/continual_benchmark/README.md) |
| **入门小实验（纯 CPU）** | [labs 入门实验索引](labs/README.md)（[lab01_reservoir](labs/lab01_reservoir/README.md) · [lab02_recurrent](labs/lab02_recurrent/README.md)） |
| **冻结 JSON/HTML 证据档案库** | [冻结证据清单目录 `docs/evidence/`](docs/evidence/README.md) · [**V0–V5 82 臂通用曲线看板**](docs/evidence/celltype-graph-v5/celltype_dashboard.html) · [参考文献核验](docs/reference.md) · [图模型参数术语](docs/graph-parameter-terms.md) · [变更记录](CHANGELOG.md) |
| **维护脚本与本机数据** | [工具与调度器说明](scripts/README.md) · [本机数据索引](data/README.md) |

<a id="最少命令"></a>

## 本机查看与校验

在仓库根目录运行以下命令，分别校验全仓文档链接、运行全套活跃单元测试（17 套共 149 项离线/快速校验），或通过调度器查看工作模式：

```powershell
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments scripts labs
.\.venv\Scripts\python.exe -B scripts/dual_gpu.py pytest --mode local
# 如需检出 2026-12-01 精简前的全套历史目录：
git checkout archive/pre-v3-2026-12-01
```
