# 无流体多细胞类型稀疏有向图 V0–V3 统一汇总与通用曲线看板证据（`celltype-graph-v1`）

> **正式实验公式与完整审计文档**：本目录仅作为专题 `06-celltype-graph`（V0–V3 共 `58` 个受控实验臂）的**冻结统一汇总 JSON 与离线交互式通用曲线看板归档**（JSON 受 `.gitattributes` `-text` 原始字节保护）。各代独立完整数学公式、全维基因解码表、源码核验、负结果剖析与复现命令详见：
> - [**V3 终版（`24` 臂 `PondWorld` × `1,280` 代 + 成体权重与动趋向性审计）**：`celltype-graph-v3.md`](../../experiments/06-celltype-graph/celltype-graph-v3.md)
> - [**V2（`12` 臂全员减法 + `3` 类独立 `f_plast`）**：`celltype-graph-v2.md`](../../experiments/06-celltype-graph/celltype-graph-v2.md)
> - [**V1（`10` 臂 Dale E/I 真分家 + 三路激活 + `BLX-0.30`）**：`celltype-graph-v1.md`](../../experiments/06-celltype-graph/celltype-graph-v1.md)
> - [**V0（`12` 臂 `5` 类细胞 + 固定器官区 + 三读出）**：`celltype-graph-v0.md`](../../experiments/06-celltype-graph/celltype-graph-v0.md)

> **核心归档产物**：
> - **统一接口与看板源码**：[`dashboard/interface.py`](../../../experiments/evo/dashboard/interface.py)（全版本 `v0/v1/v2/v3` 注册表、运行调度器、去中性化参数趋势审计与轨迹运动学提取）、[`dashboard/builder.py`](../../../experiments/evo/dashboard/builder.py)（零外部 CDN 单文件交互看板生成器，及模块化页面 [`pages_brain.py`](../../../experiments/evo/dashboard/pages_brain.py) · [`pages_ops.py`](../../../experiments/evo/dashboard/pages_ops.py) · [`pages_world.py`](../../../experiments/evo/dashboard/pages_world.py)）、[`__init__.py`](../../../experiments/evo/__init__.py) · [`__main__.py`](../../../experiments/evo/__main__.py)、[`test_evo_dashboard.py`](../../../experiments/evo/tests/test_evo_dashboard.py)；
> - **通用离线交互式曲线看板**：[**`celltype_dashboard.html`**](celltype_dashboard.html)（`3,252,396` 字节，SHA-256 `5b6952e7e4702beacbdb86c0a887c7172c6dbaeb3124de9b86f5e86950350f63`，覆盖 V0 `12` + V1 `10` + V2 `12` + V3 `24` 共 **`58` 臂**，统一跨代布局与格式，内含多代切换、演化适应度/分组基因物理参数双联动曲线、去中性化后半程收敛审计、全版本活体解剖 & V3 `12` 段成体权重 $W(t)$ 生命周期、严格配对因果消融热力图、V2/V3 `f_plast` 原点雅可比对比、Top-K 扩展加试以及 V3 `24` 臂 `PondWorld` 2D 池塘轨迹交互回放与动趋向性速度表）；
> - **冻结统一汇总 JSON**：[**`celltype_v0_v3_unified_summary.json`**](celltype_v0_v3_unified_summary.json)（`499,403` 字节，SHA-256 `b851a0e6d36ae2f92beada573b50a94f2407f5478265a356ab10c17ad7668b9b`）。

---

## 一、V0–V3 跨代主线快照汇总（均来自本机实跑归档重建）

| 版本 | 实验臂数 | 基因组维数 | 基准环境与寿命 | 冠军臂 | 冠军盲测分 | 全臂均值 / 中位 | 本机运行归档目录 |
|---|---:|---|---|---|---:|---:|---|
| **V0** | `12` | `425D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `c1_5type_ro4_perm` | `MIX-2400 = 31.09%` | `29.45% / 29.48%` | `data/celltype-graph/v0_g4_runs/` |
| **V1** | `10` | `455D` | `ep3_a4`（`pulse`, `era=2400`, `360` 代） | `v1_bitanh_ei` | `MIX-2400 = 32.81%` | `29.03% / 29.66%` | `data/celltype-graph/v1_g4_runs/` |
| **V2** | `12` | `156D / 216D` | `ep3_a4`（`pulse`, `era=2400`, `420` 代） | `v2_bitanh_diff_mlp` | `MIX-2400 = 36.96%` | `28.81% / 25.44%` | `data/celltype-graph/v2_g4_runs/` |
| **V3** | `24` | `150D / 210D` | `PondWorld`（$D_b\equiv 1$, `T=7200`, `1280` 代） | `v3_jelly_bitanh_diff_mlp` | `J_life = +0.1204` | `+0.0421 / +0.0411` | `data/celltype-graph/v3_g4_runs/` |

---

## 二、离线重建与本地查看命令

```powershell
# 查看全部已注册大脑、世界、优化器与预设元数据
.\.venv\Scripts\python.exe -B -m experiments.evo list

# 在终端检查任意版本（如 v3）的预设规格与兼容信息
.\.venv\Scripts\python.exe -B -m experiments.evo inspect --preset v3

# 从 data/celltype-graph/ 重建统一离线曲线看板与冻结摘要 JSON
.\.venv\Scripts\python.exe -uB -m experiments.evo dashboard --versions v0,v1,v2,v3 --out docs/evidence/celltype-graph-v1/celltype_dashboard.html --summary-out docs/evidence/celltype-graph-v1/celltype_v0_v3_unified_summary.json
```
