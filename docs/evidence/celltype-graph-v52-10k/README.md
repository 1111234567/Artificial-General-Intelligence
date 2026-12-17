# 无流体多细胞类型稀疏有向图 V0–V5.2 统一汇总与 `10,240` 代续训上限看板证据（`celltype-graph-v52-10k`）

> **正式实验公式与完整审计文档**：本目录是专题 `06-celltype-graph`（V0–V5.2 共 **`86`** 个受控实验臂）的**第 `18` 套冻结证据包**，专门归档 V5.2 两臂由 `5,120` 代无损续训至 **`10,240` 代**后的统一汇总 JSON 与离线交互式通用曲线看板（JSON 受 `.gitattributes` `-text` 原始字节保护）。前序只读档案全部原样保留：V0–V5.2 `86` 臂 **`5,120` 代基线快照**在 [`celltype-graph-v52/`](../celltype-graph-v52/README.md)，V0–V5 `82` 臂档案在 [`celltype-graph-v5/`](../celltype-graph-v5/README.md)，V0–V4 `70` 臂档案在 [`celltype-graph-v4/`](../celltype-graph-v4/README.md)，V0–V3 `58` 臂基线在 [`celltype-graph-v1/`](../celltype-graph-v1/README.md)。各代独立完整数学公式、全维基因解码表、源码核验、正/负结果剖析与复现命令详见：
> - [**V5.2（`2` 臂 `pond_satiety` × `ga_spatial`；§1–§7 为 `5,120` 代完训剖析，§8 为 `5,120 → 10,240` 代无损续训上限实证与机制对照）**](../../experiments/06-celltype-graph/celltype-graph-v52.md)
> - [**V5.1（`2` 臂 `pond_homeostat` × `ga_natural` × `5,120` 代，完训审计直接催生 V5.2）**](../../experiments/06-celltype-graph/celltype-graph-v51.md)
> - [**V5（`12` 臂 `412D` 方案甲 · 固定解剖 + 原味双通道内感受 + 双型 `4-GLU` + `u_rew` 换边 + 右壁 `2×4` 全局广播）**](../../experiments/06-celltype-graph/celltype-graph-v5.md)
> - [**V4（`12` 臂 `183D` 原味 2D GRU × `2,560` 代 `PondWorld`）**](../../experiments/06-celltype-graph/celltype-graph-v4.md)
> - [**V3（`24` 臂 `PondWorld` × `1,280` 代）**](../../experiments/06-celltype-graph/celltype-graph-v3.md) · [V2（`12` 臂）](../../experiments/06-celltype-graph/celltype-graph-v2.md) · [V1（`10` 臂）](../../experiments/06-celltype-graph/celltype-graph-v1.md) · [V0（`12` 臂）](../../experiments/06-celltype-graph/celltype-graph-v0.md)

> **核心归档产物**：
> - **统一接口与三层正交平台源码**：[`experiments/evo/README.md`](../../../experiments/evo/README.md)、[`dashboard/interface.py`](../../../experiments/evo/dashboard/interface.py)（全版本 `v0/v1/v2/v3/v4/v5/v51/v52` 共 `86` 臂注册表；V5.2 默认优先加载 `data/celltype-graph/v52_10k_runs/` 并在缺失时回退 `v52_g4_runs/`，以 `_resolve_v52_runtime_spec` 按实载代数与里程碑非破坏性地返回运行时规格 `default_evo_gens=10240`、`eval_milestones=[2560, 5120, 7680, 10240]`）、[`dashboard/builder.py`](../../../experiments/evo/dashboard/builder.py)（零外部 CDN 单文件交互看板生成器，配套 [`pages_brain.py`](../../../experiments/evo/dashboard/pages_brain.py) · [`pages_ops.py`](../../../experiments/evo/dashboard/pages_ops.py) · [`pages_world.py`](../../../experiments/evo/dashboard/pages_world.py)）、[`pond_satiety.py`](../../../experiments/evo/worlds/pond_satiety.py) · [`ga_spatial.py`](../../../experiments/evo/ops/ga_spatial.py)、[`celltype_v5.py`](../../../experiments/evo/brains/celltype_v5.py) · [`celltype_v5_kernel.py`](../../../experiments/evo/brains/celltype_v5_kernel.py)、[`presets.py`](../../../experiments/evo/presets.py) · [`runner.py`](../../../experiments/evo/runner.py) 与 [`test_evo_dashboard.py`](../../../experiments/evo/tests/test_evo_dashboard.py)（含 `test_v52_10k_dynamic_spec_milestones_and_dir_preference`）；
> - **V0–V5.2（`10,240` 代上限）通用离线交互式曲线看板**：[**`celltype_dashboard.html`**](celltype_dashboard.html)（`20,642,294` 字节，SHA-256 `07f09421c4d6e530b86aab5e90fc39d23bfc782472a32bf90287c1e6c3dd8316`，覆盖 V0 `12` + V1 `10` + V2 `12` + V3 `24` + V4 `12` + V5 `12` + V5.1 `2` + V5.2 `2` 共 **`86` 臂**，内嵌完整无 NaN/Inf 归一化序列、`0` 个外部 `http(s)://` 链接、V5.2 `@2560 / @5120 / @7680 / @10240` 四里程碑切换、`Brain × World × Op` 正交筛选、演化适应度/基因参数与外环生态曲线、对称去中性化后半程收敛审计、全版本活体解剖与 `12` 段成体生命周期、`13` 项配对因果消融、`4-GLU` 与核团广播解码表、扩展加试以及 2D 池塘轨迹回放）；
> - **冻结统一汇总 JSON**：[**`celltype_v0_v52_10k_unified_summary.json`**](celltype_v0_v52_10k_unified_summary.json)（`1,506,014` 字节，SHA-256 `1b64cc24b35038c4eb30c0a0b77a7d905a340a605c7aba4c051d20a794267d9b`；V0–V5 `82` 臂规范摘要 `canonical_82_sha256 = bef7a7de1f508ab70c86ce0dff77508f4c6bf0692e6f295de3b6ca33bb98a8ca` 与前序档案逐字节一致，证明本次只替换了 V5.2 数据源）。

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
| **V5.2（`10,240` 代上限）** | `2` | `412D`（冻结 V5 脑） | `pond_satiety × ga_spatial`（`5,120 → 10,240` 代无损续训） | **`v52_fish_lif_rewire`** | **`J_life = +0.0398`** | **`+0.0334 / +0.0334`** | `data/celltype-graph/v52_10k_runs/` |

> 前序 `5,120` 代 V5.2 行（`J_life = +0.0303`，全臂均值 `+0.0219`，归档目录 `data/celltype-graph/v52_g4_runs/`）保留在只读快照 [`celltype-graph-v52/README.md`](../celltype-graph-v52/README.md)。

---

## 二、V5.2 `5,120 → 10,240` 代续训上限实证摘要

续训在 AutoDL `2 × RTX 4090D` 上分别从两臂 `5,120` 代断点（`checkpoints/*_state.pt`）精确恢复（日志首行 `Resumed [... | ga_spatial | 4x48 T=7200 s0] from gen 5120/10240`），种群 `192`、网格 `4×48`、`T=7200` 与 `412D` 基因组维数均不变，本轮实耗 `¥18.00`（V5.2 累计 `¥18.09 + ¥18.00 = ¥36.09`）；两臂累计训练耗时 `32,783.48 s / 31,988.57 s`（`2.94 / 2.91 s/gen`）。下列数字全部取自 `data/celltype-graph/v52_10k_runs/` 的 `eval/`、`extra/` 与 `summary/v52_summary.{json,md}`：

### 2.1 留出盲测里程碑轨迹（`20` 世 `EVAL 5201..5220`，`J_life`）

| 臂 | `@2560` | `@5120` | `5k_final`（前序快照） | `@7680` | `@10240` | **`10k_final`** |
|---|---:|---:|---:|---:|---:|---:|
| `v52_fish_lif_rewire` | `-0.02410` | `+0.02486` | `+0.03030` | `+0.03537` | `+0.03856` | **`+0.03980 ± 0.01019`** |
| `v52_fish_postanh_rewire` | `-0.00322` | `+0.01304` | `+0.01342` | `+0.02568` | `+0.02343` | **`+0.02705 ± 0.01789`** |

### 2.2 `10k_final` 关键指标

| 臂 | 世界为正 | `s0 / s1 / s2 / s3` | `MinEpoch` | `Flip240` | `MeanS` | `InBand / Starve / Bloat` | 占 `oracle_satiety` |
|---|---:|---|---:|---:|---:|---|---:|
| `v52_fish_lif_rewire` | **`20/20`** | `+0.0458 / +0.0378 / +0.0361 / +0.0395` | **`+0.0052`** | `+0.0252` | `0.4998` | `87.82% / 9.60% / 2.58%` | `+0.03980 / +0.09200 ≈ 43.3%` |
| `v52_fish_postanh_rewire` | `19/20` | `+0.0444 / +0.0254 / +0.0200 / +0.0184` | `-0.0098` | `-0.0139` | `0.3849` | `80.41% / 18.80% / 0.79%` | `+0.02705 / +0.09232 ≈ 29.3%` |

### 2.3 `13` 项配对因果消融（`10k_final`，$\Delta J_{\text{life}}$ = 原分 − 消融分）

| 臂 | `no_plast` | `freeze_mid_plast` | `shuf_intero` | `omit_intero` | `omit_satiety` | `omit_body` | `zero_glob` | `zero_semi` | `no_rewire` | `ablate_inhib` | `omit_sens` | `euclid_topo` | `zero_h_mid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v52_fish_lif_rewire` | `+0.1880` | `+0.1841` | `+0.0122`（`p_holm=0.639`） | `-0.0010` | `+0.1837` | `+0.1837` | `+0.1409` | `-0.0006` | `0.0000` | `0.0000` | `+0.1867` | `+0.1006` | `-0.0041` |
| `v52_fish_postanh_rewire` | `+0.1743` | `+0.1727` | `+0.1604` | `+0.1570` | `+0.0533` | `+0.1788` | `+0.1750` | `+0.0511` | `0.0000` | `0.0000` | `+0.1741` | `+0.1725` | `+0.0009` |

### 2.4 `3` 项扩展加试（`extra/{arm}_s0_extra.json`）

| 臂 | 扩脑 `N=384 / 768 / 1152` | `2×` 寿命 | `25%` 损伤 |
|---|---|---:|---|
| `v52_fish_lif_rewire` | `+0.0462 / +0.0393 / +0.0293` | `+0.0397` | `+0.0370`（保留 `94.3%`，`p_exact=0.6387`） |
| `v52_fish_postanh_rewire` | `-0.0771 / +0.0267 / +0.0027` | `+0.0215` | `-0.0935`（保留 `-350.7%`，`p_exact=2e-6`） |

> **关键读数**：
> 1. **两臂在 `10,240` 代均继续抬升且未见封顶回落**：`lif` 由 `5,120` 代 `+0.03030` 升至 `+0.03980`（`MinEpoch` 首次转正、`InBand 83.97% → 87.82%`、`MeanS 0.4616 → 0.4998` 贴近健康峰值 $s=0.5$），`postanh` 由 `+0.01342` 翻倍至 `+0.02705`（`18/20 → 19/20` 世为正），但两者仍只达 `oracle_satiety` 天际线的约 `43%` 与 `29%`。
> 2. **`lif` 的承重通路发生迁移**：`zero_glob` 由 `+0.0353` 跃升至 `+0.1409`、`25%` 损伤保留率由 `48.5%` 升至 `94.3%`（差异已不显著），而 `shuf_intero` 不再 Holm 显著；成体出现运行时换边 `rewire_cnt = 36,890.4`（`70.30%` 指向活跃节点），`Inhib` 占比 `9.34% → 12.10%`（`s2m = [662, 34]`），但 `no_rewire` 与 `ablate_inhib` 仍**精确为 `0.0`**。
> 3. **`postanh` 维持 `100% Exc`、`0` 换边且继续依赖内感受与广播**（`omit_intero +0.1570`、`zero_semi +0.0511`、`zero_glob +0.1750`、`omit_satiety +0.0533`），扩脑 `N=384` 与 `25%` 损伤仍脆弱为负。
>
> 上述两项 `0.0` 消融的源码级根因、四窗收敛斜率与 `dim 403` 中性漂移等机制剖析见正式文档 [`celltype-graph-v52.md` §8](../../experiments/06-celltype-graph/celltype-graph-v52.md)。

---

## 三、离线重建与本地查看命令

```powershell
# 查看全部已注册大脑 (11)、世界 (13)、优化器 (6) 与预设 (8) 元数据
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 在终端检查 V5.2 预设规格与兼容信息
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v52

# 从 data/celltype-graph/ 重建 V0-V5.2 86 臂（V5.2 取 10,240 代续训归档）统一离线曲线看板与冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5,v51,v52 --extra-run v52:data/celltype-graph/v52_10k_runs --out docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v52-10k/celltype_v0_v52_10k_unified_summary.json

# 校验本目录两件归档的字节数与 SHA-256
Get-FileHash docs/evidence/celltype-graph-v52-10k/celltype_dashboard.html, docs/evidence/celltype-graph-v52-10k/celltype_v0_v52_10k_unified_summary.json -Algorithm SHA256
```
