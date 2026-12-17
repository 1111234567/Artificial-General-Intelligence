# 无流体多细胞类型稀疏有向图 V0–V5.2 统一汇总与通用曲线看板证据（`celltype-graph-v52`）

> **正式实验公式与完整审计文档**：本目录仅作为专题 `06-celltype-graph`（V0–V5.2 共 **`86`** 个受控实验臂）的**冻结统一汇总 JSON 与离线交互式通用曲线看板归档**（JSON 受 `.gitattributes` `-text` 原始字节保护；前序 V0–V5 `82` 臂档案保留在 [`celltype-graph-v5/`](../celltype-graph-v5/README.md)，V0–V4 `70` 臂档案保留在 [`celltype-graph-v4/`](../celltype-graph-v4/README.md)，V0–V3 `58` 臂基线保留在 [`celltype-graph-v1/`](../celltype-graph-v1/README.md) 原始只读档案）。各代独立完整数学公式、全维基因解码表、源码核验、正/负结果剖析与复现命令详见：
> - [**V5.2（`2` 臂 `pond_satiety` 双变量饱腹-健康池塘 × `ga_spatial` 极简拉伸环面外环 × `5,120` 代，2/2 全员转正破冰）**](../../experiments/06-celltype-graph/celltype-graph-v52.md)
> - [**V5.1（`2` 臂 `pond_homeostat` × `ga_natural` × `5,120` 代，完训审计直接催生 V5.2）**](../../experiments/06-celltype-graph/celltype-graph-v51.md)
> - [**V5（`12` 臂 `412D` 方案甲 · 固定解剖 + 原味双通道内感受 + 双型 `4-GLU` + `u_rew` 换边 + 右壁 `2×4` 全局广播）**](../../experiments/06-celltype-graph/celltype-graph-v5.md)
> - [**V4（`12` 臂 `183D` 原味 2D GRU × `2,560` 代 `PondWorld` + 双状态 `(e, W)` 与主导型门控审计）**](../../experiments/06-celltype-graph/celltype-graph-v4.md)
> - [**V3（`24` 臂 `PondWorld` × `1,280` 代 + 成体权重与动趋向性审计）**](../../experiments/06-celltype-graph/celltype-graph-v3.md)
> - [**V2（`12` 臂全员减法 + `3` 类独立 `f_plast`）**](../../experiments/06-celltype-graph/celltype-graph-v2.md)
> - [**V1（`10` 臂 Dale E/I 真分家 + 三路激活 + `BLX-0.30`）**](../../experiments/06-celltype-graph/celltype-graph-v1.md)
> - [**V0（`12` 臂 `5` 类细胞 + 固定器官区 + 三读出）**](../../experiments/06-celltype-graph/celltype-graph-v0.md)

> **核心归档产物**：
> - **统一接口与三层正交平台源码**：[`experiments/evo/README.md`](../../../experiments/evo/README.md)、[`dashboard/interface.py`](../../../experiments/evo/dashboard/interface.py)（全版本 `v0/v1/v2/v3/v4/v5/v51/v52` 共 `86` 臂注册表、V5–V5.2 灭绝细胞型 `glu4_inhib_norm/glu4_exc_norm/glu4_norm` 对称去中性化 Spearman $\rho$ 审计、`shuf_rew / shuf_intero` 自适应因果统计与 `4-GLU`/广播审计提取）、[`dashboard/builder.py`](../../../experiments/evo/dashboard/builder.py)（零外部 CDN 单文件交互看板生成器，配套 [`pages_brain.py`](../../../experiments/evo/dashboard/pages_brain.py) · [`pages_ops.py`](../../../experiments/evo/dashboard/pages_ops.py) · [`pages_world.py`](../../../experiments/evo/dashboard/pages_world.py)）、[`pond_satiety.py`](../../../experiments/evo/worlds/pond_satiety.py) · [`ga_spatial.py`](../../../experiments/evo/ops/ga_spatial.py)、[`celltype_v5.py`](../../../experiments/evo/brains/celltype_v5.py) · [`celltype_v5_kernel.py`](../../../experiments/evo/brains/celltype_v5_kernel.py)、[`presets.py`](../../../experiments/evo/presets.py) · [`runner.py`](../../../experiments/evo/runner.py) 与 [`test_evo_dashboard.py`](../../../experiments/evo/tests/test_evo_dashboard.py)；
> - **V0–V5.2 通用离线交互式曲线看板**：[**`celltype_dashboard.html`**](celltype_dashboard.html)（`19,218,577` 字节，SHA-256 `f34d7259ba00c8c2c165bc67707217f8dd958e2601e995fd9c9d53aea31df838`，覆盖 V0 `12` + V1 `10` + V2 `12` + V3 `24` + V4 `12` + V5 `12` + V5.1 `2` + V5.2 `2` 共 **`86` 臂**，内嵌完整无 NaN 归一化序列、多代切换、`Brain × World × Op` 正交筛选、演化适应度/基因参数与外环生态曲线、对称去中性化后半程收敛审计、全版本活体解剖 & `12` 段成体生命周期、`13` 项配对因果消融、`4-GLU` 与核团广播解码表、扩展加试以及 2D 池塘轨迹回放）；
> - **冻结统一汇总 JSON**：[**`celltype_v0_v52_unified_summary.json`**](celltype_v0_v52_unified_summary.json)（`1,499,063` 字节，SHA-256 `8436cacdb489a4ffd642ddb16ad9d8474ff892a9af45032ebd35dc26a02a4875`）。

---

## 一、V0–V5.2 跨代主线快照汇总（均来自本机实跑归档重建）

| 版本 | 实验臂数 | 基因组维数 | 基准环境 / 外环与寿命 | 冠军臂 | 冠军盲测分 | 全臂均值 / 中位 | 本机运行归档目录 |
|---|---:|---|---|---|---:|---:|---|
| **V0** | `12` | `425D` | `ep3_a4`（`pulse`, `meta4i_v3`, `360` 代） | `c1_5type_ro4_perm` | `MIX-2400 = 31.09%` | `29.45% / 29.48%` | `data/celltype-graph/v0_g4_runs/` |
| **V1** | `10` | `455D` | `ep3_a4`（`pulse`, `meta4i_v3`, `360` 代） | `v1_bitanh_ei` | `MIX-2400 = 32.81%` | `29.03% / 29.66%` | `data/celltype-graph/v1_g4_runs/` |
| **V2** | `12` | `156D / 216D` | `ep3_a4`（`pulse`, `meta4i_v3`, `420` 代） | `v2_bitanh_diff_mlp` | `MIX-2400 = 36.96%` | `28.81% / 25.44%` | `data/celltype-graph/v2_g4_runs/` |
| **V3** | `24` | `150D / 210D` | `PondWorld`（$D_b\equiv 1$, `meta4i_v3`, `1,280` 代） | `v3_jelly_bitanh_diff_mlp` | `J_life = +0.1204` | `+0.0421 / +0.0411` | `data/celltype-graph/v3_g4_runs/` |
| **V4** | `12` | `183D`（全 2D GRU） | `PondWorld`（$D_b\equiv 1$, `meta4i_v3`, `2,560` 代） | `v4_jelly_bitanh_state_gru2d` | `J_life = +0.1566` | `+0.0751 / +0.0585` | `data/celltype-graph/v4_g4_runs/` |
| **V5** | `12` | `412D`（双型 4-GLU） | `PondWorld-V5`（零 `r_env`, `Zone 4`, `2,560` 代） | `v5_fish_lif_rewire` | `J_life = +0.0545` | `+0.0040 / -0.0003` | `data/celltype-graph/v5_g4_runs/` |
| **V5.1** | `2` | `412D`（冻结 V5 脑） | `pond_homeostat × ga_natural`（`5,120` 代） | `v51_fish_lif_rewire` | `J_life = +0.0031` | `+0.0019 / +0.0019` | `data/celltype-graph/v51_g4_runs/` |
| **V5.2** | `2` | `412D`（冻结 V5 脑） | `pond_satiety × ga_spatial`（`5,120` 代） | **`v52_fish_lif_rewire`** | **`J_life = +0.0303`** | **`+0.0219 / +0.0219`** | `data/celltype-graph/v52_g4_runs/` |

> **V5.2 关键实证摘要**：在 **100% 冻结 `412D` 大脑**、彻底去掉周期浓雾起搏器并让外环回归无元基因纯局部空间遗传（`ga_spatial`）的条件下，**V5.2 `2/2` 全员突破冷启动悬崖并正着爬坡至第 `5,120` 代**（AutoDL `2×RTX 4090D`，实耗 `¥18.09`）：
> 1. **`#1 v52_fish_lif_rewire = +0.03030 ± 0.00985`（`20/20` 世全正 `fail=0%`，`InBand=83.97%`，`MeanS=0.4616`）**：跨 `3` 次绑定翻转稳定保分（`s0..s3 = +0.0328/+0.0287/+0.0307/+0.0290`, `Flip240 = +0.0159`），右壁 `g1` 自发追踪饥饿驱力 `1 - s`（`best_corr = +0.4538`），`zero_glob / shuf_intero / omit_satiety / no_plast / euclid_topo` 全量因果显著且 `zero_h_mid` 无损、`brain_scaling (384/768/1152)`、`2×` 寿命（`+0.0260`）与 `25%` 损伤（`48.5%`）均保持为正；
> 2. **`#2 v52_fish_postanh_rewire = +0.01342 ± 0.01099`（`18/20` 世为正，V5 系列 `PosTanh` 首破零线并追平 `oracle_cap85 = +0.01334`）**：首季反超 LIF（`s0 = +0.0393`），依赖 `Zone 4`（`omit_intero/shuf_intero Δ=+0.163/+0.156`）与右壁 `g0/g1` 并**首次在 `5,120` 代终局实锤半局部核团广播 `zero_semi` 强因果承重（`Δ = +0.1137, p_holm = 2.5e-5`）**；
> 3. **两项源码级“零消融”与诚实未解瓶颈**：查明 `v52_fish_lif_rewire` 中 `ablate_inhib === 0.0` 源于演化将 `Inhib` 胞体增益压至 `s_W = 0.0948` 作为硬件静默开关（既让 73 颗中层 `Inhib` 永不达阈，又关停 `mot[0]` 改为倒车转向并关闭 `g0`）；两臂 `no_rewire === 0.0` 则源于演化把换边头 `b_rew` 压低至代数上界 `u_rew <= -0.7895 < 0`（LIF）或自适应关停，仍未涌现真正“活跃脉冲抑制协同”与“跨代持续换边”（详析见 [`celltype-graph-v52.md`](../../experiments/06-celltype-graph/celltype-graph-v52.md)）。

---

## 二、离线重建与本地查看命令

```powershell
# 查看全部已注册大脑 (11)、世界 (13)、优化器 (6) 与预设 (8) 元数据
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 在终端检查 V5.2 预设规格与兼容信息
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v52

# 从 data/celltype-graph/ 重建 V0-V5.2 86 臂统一离线曲线看板与冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5,v51,v52 --out docs/evidence/celltype-graph-v52/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v52/celltype_v0_v52_unified_summary.json
```
