# 无流体多细胞类型稀疏有向图 V0–V5 统一汇总与通用曲线看板证据（`celltype-graph-v5`）

> **正式实验公式与完整审计文档**：本目录仅作为专题 `06-celltype-graph`（V0–V5 共 `82` 个受控实验臂）的**冻结统一汇总 JSON 与离线交互式通用曲线看板归档**（JSON 受 `.gitattributes` `-text` 原始字节保护；前序 V0–V4 `70` 臂档案保留在 [`celltype-graph-v4/`](../celltype-graph-v4/README.md)，V0–V3 `58` 臂基线保留在 [`celltype-graph-v1/`](../celltype-graph-v1/README.md) 原始只读档案）。各代独立完整数学公式、全维基因解码表、源码核验、正/负结果剖析与复现命令详见：
> - [**V5 终版（`12` 臂 `412D` 方案甲 · 固定解剖 + 原味双通道内感受 + 双型 `4-GLU` + `u_rew` 换边 + 右壁 `2×4` 全局广播）**：`celltype-graph-v5.md`](../../experiments/06-celltype-graph/celltype-graph-v5.md)
> - [**V4（`12` 臂 `183D` 原味 2D GRU × `2,560` 代 `PondWorld` + 双状态 `(e, W)` 与主导型门控审计）**：`celltype-graph-v4.md`](../../experiments/06-celltype-graph/celltype-graph-v4.md)
> - [**V3（`24` 臂 `PondWorld` × `1,280` 代 + 成体权重与动趋向性审计）**：`celltype-graph-v3.md`](../../experiments/06-celltype-graph/celltype-graph-v3.md)
> - [**V2（`12` 臂全员减法 + `3` 类独立 `f_plast`）**：`celltype-graph-v2.md`](../../experiments/06-celltype-graph/celltype-graph-v2.md)
> - [**V1（`10` 臂 Dale E/I 真分家 + 三路激活 + `BLX-0.30`）**：`celltype-graph-v1.md`](../../experiments/06-celltype-graph/celltype-graph-v1.md)
> - [**V0（`12` 臂 `5` 类细胞 + 固定器官区 + 三读出）**：`celltype-graph-v0.md`](../../experiments/06-celltype-graph/celltype-graph-v0.md)

> **核心归档产物**：
> - **统一接口与看板源码**：[`dashboard/interface.py`](../../../experiments/evo/dashboard/interface.py)（全版本 `v0/v1/v2/v3/v4/v5` 共 `82` 臂注册表、V5 灭绝细胞型 `glu4_inhib_norm/glu4_exc_norm/glu4_norm` 对称去中性化 Spearman $\rho$ 审计、`shuf_rew / shuf_intero` 自适应因果统计与 V5 `4-GLU`/广播审计提取）、[`dashboard/builder.py`](../../../experiments/evo/dashboard/builder.py)（零外部 CDN 单文件交互看板生成器，含 `static/rewire` 拓扑筛选、`ShufIn / ZeroG` 概览、双型 `4-GLU` 范数拆分、`rewire_cnt` 计数缩写、`g0~r` 峰值互相关与 `active_pos_frac` / `g0` / `g1` 12 段成体生命周期切换，及模块化页面 [`pages_brain.py`](../../../experiments/evo/dashboard/pages_brain.py) · [`pages_ops.py`](../../../experiments/evo/dashboard/pages_ops.py) · [`pages_world.py`](../../../experiments/evo/dashboard/pages_world.py)）、[`__init__.py`](../../../experiments/evo/__init__.py) · [`__main__.py`](../../../experiments/evo/__main__.py)、[`test_evo_dashboard.py`](../../../experiments/evo/tests/test_evo_dashboard.py)；
> - **V0–V5 通用离线交互式曲线看板**：[**`celltype_dashboard.html`**](celltype_dashboard.html)（`7,688,309` 字节，SHA-256 `7712f0ca8f63cbda83a67a11dc84164bc1b0475a66565bdf828143c9b4042cfe`，覆盖 V0 `12` + V1 `10` + V2 `12` + V3 `24` + V4 `12` + V5 `12` 共 **`82` 臂**，默认进入最新 `V5` 视图，内含多代切换与 `V0–V5` 跨代总览、演化适应度/分组基因物理参数双联动曲线、对称去中性化后半程收敛审计、全版本活体解剖 & `12` 段成体 `(e, w, rewire, g0, g1)` 生命周期、V5 `13` 项配对因果消融热力图、`4-GLU` 与核团广播解码表、Top-4 扩展加试以及 `PondWorld-V5` 2D 池塘轨迹交互回放与动趋向性速度表）；
> - **冻结统一汇总 JSON**：[**`celltype_v0_v5_unified_summary.json`**](celltype_v0_v5_unified_summary.json)（`1,082,855` 字节，SHA-256 `9e3aac6f43f92075e87716b67ffba11caae0307ebb2854bc577711b9c84ff270`）。

---

## 一、V0–V5 跨代主线快照汇总（均来自本机实跑归档重建）

| 版本 | 实验臂数 | 基因组维数 | 基准环境与寿命 | 冠军臂 | 冠军盲测分 | 全臂均值 / 中位 | 本机运行归档目录 |
|---|---:|---|---|---|---:|---:|---|
| **V0** | `12` | `425D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `c1_5type_ro4_perm` | `MIX-2400 = 31.09%` | `29.45% / 29.48%` | `data/celltype-graph/v0_g4_runs/` |
| **V1** | `10` | `455D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `v1_bitanh_ei` | `MIX-2400 = 32.81%` | `29.03% / 29.66%` | `data/celltype-graph/v1_g4_runs/` |
| **V2** | `12` | `156D / 216D` | `ep3_a4`（`pulse`, `era=2400`, `420` 代） | `v2_bitanh_diff_mlp` | `MIX-2400 = 36.96%` | `28.81% / 25.44%` | `data/celltype-graph/v2_g4_runs/` |
| **V3** | `24` | `150D / 210D` | `PondWorld`（$D_b\equiv 1$, `T=7200`, `1280` 代） | `v3_jelly_bitanh_diff_mlp` | `J_life = +0.1204` | `+0.0421 / +0.0411` | `data/celltype-graph/v3_g4_runs/` |
| **V4** | `12` | `183D`（全 2D GRU） | `PondWorld`（$D_b\equiv 1$, `T=7200`, `2560` 代） | `v4_jelly_bitanh_state_gru2d` | `J_life = +0.1566` | `+0.0751 / +0.0585` | `data/celltype-graph/v4_g4_runs/` |
| **V5** | `12` | `412D`（双型 4-GLU） | `PondWorld-V5`（零外部 `r_env`, `Zone 4`, `2560` 代） | **`v5_fish_lif_rewire`** | **`J_life = +0.0545`** | `+0.0040 / -0.0003` | `data/celltype-graph/v5_g4_runs/` |

> **V5 关键实证摘要**：在彻底拔除外部净奖赏 `r_env(t)`、强制感官边严格非负并固定解剖口后，**#1 `v5_fish_lif_rewire` 实现游鱼 `20/20` 世全正（`fail=0%`）、彻底治愈 V4 LIF `31.5%` 常亮癫痫（`alw1=0.0%`），并首次实锤右壁自产全局广播 $g_0, g_1$ 演化为滞后 `2–5` 拍的负价毒物警报通道且严格因果承重（`zero_glob Δ=-0.0579, p_holm=2.5e-5`）**；同时如实归档其余 `11/12` 臂滞留 `412D` 零外部奖赏冷启动悬崖、`#1` 单型极化（`100% Exc`）与核团单核塌缩（`551/552`）及 `no_fog` 节律依赖等未解限制（详析见 [`celltype-graph-v5.md`](../../experiments/06-celltype-graph/celltype-graph-v5.md)）。

---

## 二、离线重建与本地查看命令

```powershell
# 查看全部已注册大脑、世界、优化器与预设元数据
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 在终端检查 V5 预设规格与兼容信息
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v5

# 从 data/celltype-graph/ 重建 V0-V5 82 臂统一离线曲线看板与冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4,v5 --out docs/evidence/celltype-graph-v5/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v5/celltype_v0_v5_unified_summary.json
```
