# `celltype_graph` 单元测试

验证无流体多细胞类型稀疏有向图（`06-celltype-graph` V0 / V1）的纯 CPU 离线回归测试：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/celltype_graph
```

| 套件 | 测什么 | 测试文件 |
|---|---|---|
| `06-celltype-graph` V1 455D 真分家与三路激活平台测试（12 项） | 检验 `455D` 七块基因编解码/零退化与 `canonicalize_nuclei_by_x` `0.0` 等价、5 类独立基础参数 + 运动端 `mot6`、严格 Dale 正负权分离（`Exc>=0 / Inhib>=0` 减性抑制）、完整可塑局部 `Mod`（零 `W_mod_in` 捷径）、`BiTanh / PosTanh / LIF` 暗室归零与严格唯一最大读出（`tie_cnt == 1`）、`dual_perm == 0.0`、`tax_neg005`、差分赫布迹、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3`（`BLX-0.30`）仿射不变性与 10 臂 G4 编排器 | [test_celltype_v1.py](test_celltype_v1.py) |
| `06-celltype-graph` V0 425D 5 类细胞稀疏有向图测试（12 项） | 检验 `425D` 七块基因编解码/零退化与 `canonicalize_nuclei_by_x` `0.0` 等价、`K_in=12` 拓扑零 `S->M` 直连、5 类细胞机制、三套读出（`ro4_direct / ro2_sign / ro4_wta`）暗室归零/`tax_neg005`/`dual_perm==0.0`、动态 $N_{\text{mid}}$ 缩放、`meta4i_v3` 仿射不变性与配对消融不变量 | [test_celltype_v0.py](test_celltype_v0.py) |
