# `experiments/celltype_graph`（`06-celltype-graph`：无流体多细胞类型稀疏有向图）

脱离三维 Navier-Stokes 流场后的独立前沿实验包：死守严格局部三维拓扑（零长程捷径、零 `S->M` 直连、纯 FP32 `dual_perm == 0.0`），以**工作记忆 = 局部激活流动、长期记忆 = 突触参数结构**为物理底座，探索多细胞类型分工、静止零平台（`PosTanh` / `LIF`）与零反传在线信用分配。

## 模块结构

- **V1（`2026-12-14` Colab `gpu-g4` 10 臂全量收官，完整公式、455D 基因表与实测审计见 [`celltype-graph-v1.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v1.md)）**：
  - `celltype_v1_model.py`：`455D` 七块拼图基因组（5 类细胞各自独立 6D 基础参数 `type6[0..4]` + 独立运动端 `mot6` + 4 核团空间调制 + `g_cell` + 4 路并行 `f_wire`）、严格 Dale 正负权分家（`Exc(+)` / `Inhib(-)` / `Mul` / `Gate` / 完整成年可塑局部 `Mod`，彻底移除全局 `W_mod_in` 捷径与冻结）、三路激活对照（`BiTanh` / `PosTanh` 0 左侧平线 / `LIF {0,1}` 硬复位 + STDP 前迹）、状态积 vs 差分赫布迹（`state` / `diff`）及 10 臂全矩阵与活体拓扑/混沌取证；配套接入融合发育核、快速出度统计与 GPU 种子缓存。
  - `celltype_v1_kernel.py`：零外部依赖纯 FP32（`allow_tf32=False`, `--fmad=false`）NVRTC CUDA 内核，含零溢出融合发育核 `v1_develop_wire_fused`（`21.00×` 发育提速）与双缓冲 `v1_rollout_chunk`（`NO_ABL / TWO_TYPE` 特化，提速 `1.28×–2.09×`），全面支持 `BiTanh / PosTanh / LIF` 与 `state / diff` 迹、任意 $N_{\text{mid}} \in \{192, 384, 768, 1152\}$，`0 B` 寄存器溢出校验。
  - `celltype_v1_g4.py`：Stage 0 硬门禁预检、Colab `gpu-g4` 最小自包含打包器与 10 臂 360 代 + Top-3 扩展加试（`mirror_a4 / mirror_b4 SNR / N={384,768,1152}`）断点编排器；G4 `1.41 h` 全量实测 `#1 v1_bitanh_ei = 0.3281` 首次实锤抑制神经元真因果分工（`ablate_inhib -5.20 pp p=4.0e-6`、`omit_ctx -1.70 pp p=0.0271`）。
  - `tests/test_celltype_v1.py`：12 项离线 CPU 回归单测，覆盖 `455D` 编解码与零退化、严格 Dale 正负权分家、`BiTanh / PosTanh / LIF` 暗室归零与 `dual_perm == 0.0`、`tax_neg005`、差分赫布迹、动态扩脑与 `meta4i_v3`（`BLX-0.30`）仿射不变性。
- **V0（`2026-12-13` Colab `gpu-g4` 12 臂全量收官，报告见 [`celltype-graph-v0.md`](../../docs/experiments/06-celltype-graph/celltype-graph-v0.md)）**：
  - `celltype_v0_model.py` / `celltype_v0_kernel.py` / `celltype_v0_g4.py` / `tests/test_celltype_v0.py`（12 项）：`425D` 5 类极简神经元（`Drive / Mul / Gate / Inhib / Mod`）、固定器官区（`typed` vs `full_perm`）与三读出（`ro4_direct / ro2_sign / ro4_wta`）12 臂对照；Top-5 全员 `0.3033–0.3109` 全面反超带 3D 流场的 V10-A，`ro4_direct` 完胜，并经图可达性与活体动力学取证锁定“双向 `tanh` 缺 0 平台致 96–98% 混沌全亮 + 30% 负负得正假关联”及“非 `Drive` 细胞死角隔离”两大根因，直接催生 V1。
- [单元测试说明](tests/README.md)（[test_celltype_v1.py](tests/test_celltype_v1.py) · [test_celltype_v0.py](tests/test_celltype_v0.py)）。

## 常用运行命令

```powershell
# 运行 06-celltype-graph 全套 CPU 离线单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/celltype_graph

# V1 本地 RTX 4060 Ti Stage 0 预检与 G4 打包
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v1_g4 --mode pack

# V0 本地预检与打包
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v0_g4 --mode preflight
.\.venv\Scripts\python.exe -uB -m experiments.celltype_graph.celltype_v0_g4 --mode pack
```
