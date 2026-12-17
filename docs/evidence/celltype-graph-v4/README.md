# 无流体多细胞类型稀疏有向图 V0–V4 统一汇总与通用曲线看板证据（`celltype-graph-v4`）

> **正式实验公式与完整审计文档**：本目录仅作为专题 `06-celltype-graph`（V0–V4 共 `70` 个受控实验臂）的**冻结统一汇总 JSON 与离线交互式通用曲线看板归档**（JSON 受 `.gitattributes` `-text` 原始字节保护；前序 V0–V3 `58` 臂基线保留在 [`celltype-graph-v1/`](../celltype-graph-v1/README.md) 原始只读档案）。各代独立完整数学公式、全维基因解码表、源码核验、负结果剖析与复现命令详见：
> - [**V4 终版（`12` 臂 `183D` 原味 2D GRU × `2,560` 代 `PondWorld` + 双状态 `(e, W)` 与主导型门控审计）**：`celltype-graph-v4.md`](../../experiments/06-celltype-graph/celltype-graph-v4.md)
> - [**V3（`24` 臂 `PondWorld` × `1,280` 代 + 成体权重与动趋向性审计）**：`celltype-graph-v3.md`](../../experiments/06-celltype-graph/celltype-graph-v3.md)
> - [**V2（`12` 臂全员减法 + `3` 类独立 `f_plast`）**：`celltype-graph-v2.md`](../../experiments/06-celltype-graph/celltype-graph-v2.md)
> - [**V1（`10` 臂 Dale E/I 真分家 + 三路激活 + `BLX-0.30`）**：`celltype-graph-v1.md`](../../experiments/06-celltype-graph/celltype-graph-v1.md)
> - [**V0（`12` 臂 `5` 类细胞 + 固定器官区 + 三读出）**：`celltype-graph-v0.md`](../../experiments/06-celltype-graph/celltype-graph-v0.md)

> **核心归档产物**：
> - **统一接口与看板源码**：[`dashboard/interface.py`](../../../experiments/evo/dashboard/interface.py)（全版本 `v0/v1/v2/v3/v4` 注册表、运行调度器、对称 `Exc/Inhib` 去中性化参数趋势审计、V4 主导型 `gru2d_audit` 补全与轨迹运动学提取）、[`dashboard/builder.py`](../../../experiments/evo/dashboard/builder.py)（零外部 CDN 单文件交互看板生成器，含 `e(t)` 双状态生命期切换与原味 2D GRU 四门分位数审计卡片，及模块化页面 [`pages_brain.py`](../../../experiments/evo/dashboard/pages_brain.py) · [`pages_ops.py`](../../../experiments/evo/dashboard/pages_ops.py) · [`pages_world.py`](../../../experiments/evo/dashboard/pages_world.py)）、[`__init__.py`](../../../experiments/evo/__init__.py) · [`__main__.py`](../../../experiments/evo/__main__.py)、[`test_evo_dashboard.py`](../../../experiments/evo/tests/test_evo_dashboard.py)；
> - **通用离线交互式曲线看板**：[**`celltype_dashboard.html`**](celltype_dashboard.html)（`5,310,044` 字节，SHA-256 `891eebcd47b3e17cdd02cdbaec57235066ebcfe9093ab9fa70e0d50d06e1ed2e`，覆盖 V0 `12` + V1 `10` + V2 `12` + V3 `24` + V4 `12` 共 **`70` 臂**，统一跨代布局与格式，默认进入最新 `V4` 视图，内含多代切换与跨代总览、演化适应度/分组基因物理参数双联动曲线、对称去中性化后半程收敛审计、全版本活体解剖 & V3/V4 `12` 段成体 `(e(t), W(t))` 生命周期、严格配对因果消融热力图、V2/V3 `f_plast` 原点雅可比对比、V4 34D 原味 2D GRU 主导型四门 `[p10/med/p90]` 审计、Top-K 扩展加试以及 V3/V4 `PondWorld` 2D 池塘轨迹交互回放与动趋向性速度表）；
> - **冻结统一汇总 JSON**：[**`celltype_v0_v4_unified_summary.json`**](celltype_v0_v4_unified_summary.json)（`710,514` 字节，SHA-256 `951cf33ba9cf33d53b5b1f1b805a14b124c5ea0581d57456a4610addbefb1cb0`）。

---

## 一、V0–V4 跨代主线快照汇总（均来自本机实跑归档重建）

| 版本 | 实验臂数 | 基因组维数 | 基准环境与寿命 | 冠军臂 | 冠军盲测分 | 全臂均值 / 中位 | 本机运行归档目录 |
|---|---:|---|---|---|---:|---:|---|
| **V0** | `12` | `425D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `c1_5type_ro4_perm` | `MIX-2400 = 31.09%` | `29.45% / 29.48%` | `data/celltype-graph/v0_g4_runs/` |
| **V1** | `10` | `455D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `v1_bitanh_ei` | `MIX-2400 = 32.81%` | `29.03% / 29.66%` | `data/celltype-graph/v1_g4_runs/` |
| **V2** | `12` | `156D / 216D` | `ep3_a4`（`pulse`, `era=2400`, `420` 代） | `v2_bitanh_diff_mlp` | `MIX-2400 = 36.96%` | `28.81% / 25.44%` | `data/celltype-graph/v2_g4_runs/` |
| **V3** | `24` | `150D / 210D` | `PondWorld`（$D_b\equiv 1$, `T=7200`, `1280` 代） | `v3_jelly_bitanh_diff_mlp` | `J_life = +0.1204` | `+0.0421 / +0.0411` | `data/celltype-graph/v3_g4_runs/` |
| **V4** | `12` | `183D`（全 2D GRU） | `PondWorld`（$D_b\equiv 1$, `T=7200`, `2560` 代） | `v4_jelly_bitanh_state_gru2d` | `J_life = +0.1566` | `+0.0752 / +0.0585` | `data/celltype-graph/v4_g4_runs/` |

---

## 二、离线重建与本地查看命令

```powershell
# 查看全部已注册大脑、世界、优化器与预设元数据
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 在终端检查 V4 预设规格与兼容信息
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v4

# 从 data/celltype-graph/ 重建 V0-V4 70 臂统一离线曲线看板与冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3,v4 --out docs/evidence/celltype-graph-v4/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v4/celltype_v0_v4_unified_summary.json
```
