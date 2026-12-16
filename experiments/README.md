# 实验代码包索引

2026-12-01 全仓精简后，`experiments/` 现按研究阶段维护**三套边界清晰、互不耦合的独立 Python 包**（早期 10–11 月历史脚本已封存于远端 Git Tag `archive/pre-v3-2026-12-01`）：

| 实验包 | 核心定位与包含模块 | 证据与文档 |
|---|---|---|
| [**`celltype_graph/`**](celltype_graph/README.md) | **最新前沿（阶段 06 `06-celltype-graph`：无流体多细胞类型稀疏有向图，V0–V5 共 `82` 臂全量收官）**：彻底脱离 3D 流体，严守局部 3D 拓扑与零 `S->M` 直连：<br>- **统一接口与离线看板（`V0–V5` 共 `82` 臂收口）**：`__init__.py`, `__main__.py`, `celltype_interface.py`, `celltype_dashboard.py`, [`tests/test_celltype_unified.py`](celltype_graph/tests/test_celltype_unified.py)<br>- **V5（最新已完训归档，`412D` 方案甲、`12` 臂 × `2,560` 代 AutoDL 内蒙 B 区 `5×RTX 4090` 全量收官 `¥51.65`，`#1 v5_fish_lif_rewire = +0.05454 ± 0.00902` 游鱼 `20/20` 世全正 `fail=0%` 且 `alw1 = 0.0%`，自产毒物广播首过 `zero_glob`）**：固定 `20` 感官 / `4` 运动解剖端口与鱼嘴前移 $r_{\text{mouth}}=0.14$、左壁 `Zone 4` 输入 `[G_food, G_food, G_poison, G_poison]` 原味双通道内感受取代外部 `r_env`、中层纯组织恢复轻量 `G=4` 核团配 `W_film 4×3` 与 $\pi$-加权半局部均值 $\bar{p}^{\text{nuc}}_k$、右壁固定 `2×4` 普通输出神经元 `N_out=8` 含 `4` 肌肉+`4` 全局广播神经元均值构成 $g_0, g_1$、相平面 `(h_t, Δh_t)` 配 `Exc / Inhib` 双套独立 **`105D 4-GLU` 解耦 `(f,i)` 门 + 直出 `u_rew` 换边头**、纯非负 $w \in [0, 1]$ 与胞体单乘 $s_W$ 配 `(e=0, w=0)` 静默试探环形换边；模块：`celltype_v5_{pond,model,kernel,g4}.py` 与 [`tests/test_celltype_v5.py`](celltype_graph/tests/test_celltype_v5.py)<br>- **V4（`183D` 统一维数、共享 `34D` 裸输入原味 2D GRU + 逐节点 `s_W, b_z` + 档 1 全维 DE/混合杂交、`12` 臂 × `2,560` 代 AutoDL 全量收官，`#1 v4_jelly_bitanh_state_gru2d = +0.1566 ± 0.0096`）**：`celltype_v4_model.py`, `celltype_v4_kernel.py`, `celltype_v4_g4.py`, [`tests/test_celltype_v4.py`](celltype_graph/tests/test_celltype_v4.py)<br>- **V3（`PondWorld` 连续二维物理环境，`jelly/fish × 3 激活 × 2 迹 × 2 可塑性` 24 臂 × `1,280` 代 AutoDL `2×RTX 4090` 全量收官，`#1 v3_jelly_bitanh_diff_mlp = +0.12037 ± 0.0076`）**：`celltype_v3_pond.py`, `celltype_v3_model.py`, `celltype_v3_kernel.py`, `celltype_v3_g4.py`, [`tests/test_celltype_v3.py`](celltype_graph/tests/test_celltype_v3.py)<br>- **V2 终版（`156D hand / 216D mlp` 全员统一减法 + 每外拍三类独立 `f_plast_{exc,inhib,mot}` + `3 激活 × 2 迹 × 2 可塑性` 12 臂 × 420 代 G4 盲测收官，`#1 v2_bitanh_diff_mlp = 0.3696`）**：`celltype_v2_model.py`, `celltype_v2_kernel.py`, `celltype_v2_g4.py`, [`tests/test_celltype_v2.py`](celltype_graph/tests/test_celltype_v2.py)<br>- **V1（`455D` 严格 Dale E/I 真分家 + 各类型独立基础参数 + `BiTanh / PosTanh / LIF` 三路激活与差分赫布 10 臂 G4 盲测收官 + 融合发育/双缓冲提速）**：`celltype_v1_model.py`, `celltype_v1_kernel.py`, `celltype_v1_g4.py`, [`tests/test_celltype_v1.py`](celltype_graph/tests/test_celltype_v1.py)<br>- **V0（`425D` 5 类神经元 + 固定器官区 + 三读出 12 臂 G4 盲测收官）**：`celltype_v0_model.py`, `celltype_v0_kernel.py`, `celltype_v0_g4.py`, [`tests/test_celltype_v0.py`](celltype_graph/tests/test_celltype_v0.py) | [celltype_graph 模块说明](celltype_graph/README.md) · [单元测试说明](celltype_graph/tests/README.md) · [**V5 412D 方案甲实测（最新）**](../docs/experiments/06-celltype-graph/celltype-graph-v5.md) · [V4 2D GRU 实测](../docs/experiments/06-celltype-graph/celltype-graph-v4.md) · [V3 24 臂实测](../docs/experiments/06-celltype-graph/celltype-graph-v3.md) · [V2 12 臂实测](../docs/experiments/06-celltype-graph/celltype-graph-v2.md) · [V1 10 臂实测](../docs/experiments/06-celltype-graph/celltype-graph-v1.md) · [V0 12 臂实测](../docs/experiments/06-celltype-graph/celltype-graph-v0.md) · [**V0–V5 离线看板**](../docs/evidence/celltype-graph-v5/celltype_dashboard.html) · [设计主文档](../docs/design.md) |
| [**`genomic_agent/`**](genomic_agent/README.md) | **历史与前序主线（阶段 02–05）**：<br>- **MAC NS V8–V10-A（局部信用三臂、51D 纯出端、`ep3_a4`、`meta4i_v3` 与 416D 拼图发育）**：`mac_ns_v10a_puzzle.py`, `mac_ns_v10a_g4.py`, `mac_ns_v9_outgoing.py`, `mac_ns_v9_ga.py`, `mac_ns_v9_kernel.py`, `mac_ns_v9_kernel_g4.py`, `mac_ns_v9_g4.py`, `mac_ns_v8_credit.py`, `mac_ns_v8_kernel*.py`, `mac_ns_v8_{4060ti,l4,g4}.py`, [`tests/test_mac_ns_v10a_puzzle.py`](genomic_agent/tests/test_mac_ns_v10a_puzzle.py)<br>- **交错网格 Navier-Stokes 与闭环/封闭盒/虚空源汇/V7 纯正五核心（`mac-ns-fluid-v1`）**：`mac_ns_interface.py`, `mac_ns_dashboard.py`, `mac_ns_v2_abc.py`, `mac_ns_v3_neuforce.py`, `mac_ns_v4_box.py`, `mac_ns_v5_box768.py`, `mac_ns_v6_ioflow.py`, `mac_ns_v6_grid16.py`, `mac_ns_v7_pure.py`, `mac_ns_v7_kernel_sm89.py`, `mac_ns_v7_kernel_sm120.py`, [`tests/test_mac_ns_fluid.py`](genomic_agent/tests/test_mac_ns_fluid.py)<br>- **极简非对称 3D 层流矢量场与 18D Speciated SHADE（`laminar-fluid-18d-v1`）**：`laminar_fluid_kernel.py`, `highres_fluid_genetics.py`, [`tests/test_highres_fluid_genetics.py`](genomic_agent/tests/test_highres_fluid_genetics.py)<br>- **无界演化高分辨率 3D 稀疏空间流场（`highres-fluid-v1`）**：`highres_fluid_kernel.py`, `highres_fluid_probe.py`, `kernel_fluid_kernel.py`, `kernel_fluid_probe.py`<br>- **零补丁三方程玩具流场证伪与真步进稠密基线（`minimal-flow-toy-v1` / `true-step-act-wb-v1`）**：`minimal_flow_toy.py`, `unified_tissue_kernel.py`, `unified_tissue_probe.py`<br>- **无读出统一空间组织与空间高斯蓝图（`spatial-readout-free-v1`）**：`readout_free_kernel.py`, `readout_free_probe.py`, `spatial_local_kernel.py`, `spatial_local_probe.py`<br>- **照妖镜 A/B 与 1 跳对称 `Q-TD` 参考底盘（`minimal-graph-v2`）**：`litmus_worlds.py`, `minimal_v2_kernel.py`, `minimal_v2_benchmark.py`<br>- **极简去生物化有向图套件（`minimal-graph-v1`）**：`minimal_cuda_kernel.py`, `minimal_ablation_study.py`, `minimal_compact_study.py`, `minimal_floor_study.py`, [`tests/test_minimal_graph.py`](genomic_agent/tests/test_minimal_graph.py)<br>- **`v3` 四方程生物 RC 重建版 / `v2` 等参数主线 / `v1` 冻结原型基线**：`v3_*.py`, `iso_genome.py`, `v2_*.py`, `world.py` | [基因发育模块说明](genomic_agent/README.md) · [单元测试说明](genomic_agent/tests/README.md) · [V10-A 文档](../docs/experiments/05-mac-navier-stokes/mac-ns-v10a-puzzle-dev.md) · [mac-ns-fluid-v1 证据报告](../docs/evidence/mac-ns-fluid-v1/README.md) · [laminar-fluid-18d-v1 证据报告](../docs/evidence/laminar-fluid-18d-v1/README.md) · [highres-fluid-v1 证据报告](../docs/evidence/highres-fluid-v1/README.md) · [spatial-readout-free-v1 证据报告](../docs/evidence/spatial-readout-free-v1/README.md) · [minimal-graph-v2 证据报告](../docs/evidence/minimal-graph-v2/README.md) · [minimal-graph-v1 证据报告](../docs/evidence/minimal-graph-v1/README.md) |
| [**`continual_benchmark/`**](continual_benchmark/README.md) | **跨版本外部持续学习统一基准**：已彻底解耦对历史模块的依赖，直接基于公开 MNIST / Fashion-MNIST 构建 `seq_fashion_delay`、`seq_pmnist_delay`、`seq_rotmnist` 与离线 `synthetic_seq_delay`，并提供 $2^{20}$ 精确配对置换 + Holm/BH-FDR 统计内核。<br>- 模块：`tasks.py`, `models.py`, `stats.py`, `runner.py`, [`tests/test_continual_benchmark.py`](continual_benchmark/tests/test_continual_benchmark.py) | [外标包说明](continual_benchmark/README.md) · [单元测试说明](continual_benchmark/tests/README.md) · [评测标准 v1](../docs/benchmark-standard-v1.md) · [8 臂基线报告](../docs/evidence/continual-standard-v1/README.md) |

## 常用运行命令

```powershell
# 运行全部活跃实验单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/celltype_graph experiments/genomic_agent experiments/continual_benchmark

# 统一接口列出 V0-V5 全量 82 臂、查看 V5 收敛并导出 V0-V5 零 CDN 离线曲线看板
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph list
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph inspect --version v5
.\.venv\Scripts\python.exe -B -m experiments.celltype_graph dashboard --out docs\evidence\celltype-graph-v5\celltype_dashboard.html --summary-out docs\evidence\celltype-graph-v5\celltype_v0_v5_unified_summary.json

# 运行最新前沿 06-celltype-graph V5 / V4 / V3 / V2 / V1 / V0 预检与打包（CUDA）
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v4_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph g4 --version v3 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v2_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v2_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode pack
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v0_g4 --mode preflight

# 运行前沿 MAC NS V7/V6/V4/V3/V2 与层流、无读出统一空间组织探针（CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v7_pure --mode preflight --world mirror_a4 --input-mode pulse --mem-mode leaky --spatial-mode multinuclei --gpu-profile sm89
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_ioflow --mode preflight --topo box192_k32
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v6_grid16 --mode preflight --no-bench
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v4_box --mode preflight
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v3_neuforce --mode preflight
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.mac_ns_v2_abc --preflight-only
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --preflight --device cuda

# 运行 minimal-graph-v1 预检与全套三轮研究（CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda

# 运行 genomic-agent-v2 完整 exp2a~exp3b 评测
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda

# 运行外部公开持续学习基准（使用已锁定超参 LOCKED_HPARAMS_V1）
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --device cuda --output data/continual_standard_eval20.json
```
