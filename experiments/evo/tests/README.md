# `experiments/evo` 单元测试

验证三层正交演化平台（`brains/` × `worlds/` × `ops/`）、统一 `presets` / `runner` CLI、模块化 4 页看板（`dashboard/`）以及 `06-celltype-graph` V0–V5.2 全代脑模型与核函数的离线纯 CPU 回归单测（`9` 套共 `103` 项；全仓总计 `19` 套 `178` 项）：

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/evo
```

包入口见 [`__init__.py`](__init__.py)，模块总览见 [`../README.md`](../README.md)。

| 测试套件 | 覆盖范围与核心断言 | 测试文件 |
|---|---|---|
| **三层正交核心与底座回归**（`13` 项） | 检验 `11` brains / `13` worlds / `6` ops 注册表完整性、`validate_compatibility` 正反矩阵、全部 `6` 个优化器通过 `run_op` 在球面基准上的收敛性、`ga_natural` 黄金数值与 `ga_spatial` 单测及 `run_op` 精确断点续跑、环面拓扑与繁殖/衰老/只读观测器算子、`pond_v3` / `pond_v5` / `pond_homeostat` / `pond_satiety` 纯 FP32 基线与 Warp-25 CUDA 片段、全部 `9` 个 `pulse_worlds` 冒烟，以及 `legacy_fluid` `5` 个历史适配器的初始化/边界/解码 | [`test_evo_core.py`](test_evo_core.py) |
| **V5.2 饱腹世界、空间外环与全链路端到端回归**（`7` 项） | 四支柱检验：`pond_satiety` 物理/多翻转连续波形/零进食与过饱诚实/`9` 控制器基线/双端置换等变；`ga_spatial` `4×48` 拉伸环面 `3×3` 择偶/重尾交叉/双分布无保底突变/Weibull 衰老与严格边际替换/分层终选；`celltype_v5` + `celltype_v5_kernel` 接入 `pond_satiety` 的 `13` 项消融/`zero_h_mid@600`/`32` 变体 `0 B` spill 与 CUDA/PyTorch 等价（`< 1e-5`）；`v52` `runner` 2 代端到端/最小闭包打包/V0–V5.2 `86` 臂看板加载与渲染 | [`test_v52.py`](test_v52.py) |
| **统一接口与 4 页离线看板**（`9` 项） | 检验 V0–V5 `82` 臂 + V5.1 `2` 臂 + V5.2 `2` 臂共 `86` 臂注册与规格目录、V0–V5.2 统一运行时 `init/decode/develop`、对称去中性化（含 V5 灭绝 `glu4` 过滤）Spearman $\rho$ 审计与成体状态分型、合成 V3–V5 与 V5.1/V5.2 数据加载及四页模块化 HTML（`Overview` + `Brain` / `Ops` / `World`，零 CDN 外链与内嵌 JSON）、冻结摘要回退与真实 82 臂归档一致性、以及 `dashboard` 离线 CLI 冒烟 | [`test_evo_dashboard.py`](test_evo_dashboard.py) |
| **V5 / V5.1 / V5.2 统一 `412D` 大脑与多世界回归**（`16` 项） | 检验 `412D` 基因组布局/区块/核团排序规范化/零退化、`20/4` 端口与 `pond_v5` / `pond_homeostat` / `pond_satiety` 多世界 `dual_perm == 0.0`、核团 $\pi$-加权树归约与 `s_W` 缩放/右壁双广播、手动纯 FP32 `4-GLU` 可塑性与环形换边、分块精确一致性、动态 `N_mid` 缩放、V5/V5.1/V5.2 `13` 项配对因果消融（含 `omit_body`、`zero_h_fog`、`zero_h_mid @ t%600==0`、`p_exact`/`p_holm`）、`celltype_v5_kernel` 拼接多世界内核 `0 B` spill 与 CUDA/PyTorch 等价（`< 1e-5`）、`train_v5_arm` 冒烟及 `presets` / `runner` 离线 `preflight` / `pack` / `summary` | [`test_brain_v5.py`](test_brain_v5.py) |
| **V4 `183D` 原味 2D GRU 回归**（`7` 项） | 检验 `183D` 统一基因组布局/边界/`12` 臂、`V4_WHOLE_BLOCKS = ()` 三路混合杂交/全维 DE 与里程碑回调、零退化/普通化运动神经元/严格 Dale、原味 2D GRU 精确方程与 `s_W` 凸包锁界/三大定理、10 项消融/分块一致/`N_mid` 缩放/打包与 summary 重建、`_atomic_write_json` 对 HOF 张量序列化清理、以及 `compute_v4_gru2d_audit` 主导型对齐与双型真值表 | [`test_brain_v4.py`](test_brain_v4.py) |
| **V3 `PondWorld` `150D / 210D` 回归**（`9` 项） | 检验双维基因组区块与 `24` 臂、拓扑与双零退化、普通化运动神经元与 `ablate_inhib`、季节反转双子定理/SplitMix32/动量与守恒律、全 `24` 臂暗室/`dual_perm == 0.0`/`omit_ctx`/`tax_neg005`、全 `10` 项消融与 `evaluate_full`、跨倍寿命/跨机身/`N_mid` 缩放/25% 损伤/分块一致、`meta4i_v3` 仿射不变与 `build_stream_fn` 钩子、以及 `presets` 24 臂解析/机身过滤/Top-K/打包/summary 与 `check_docs.REQUIRED` 注册校验 | [`test_brain_v3.py`](test_brain_v3.py) |
| **V2 `156D hand / 216D mlp` 回归**（`18` 项） | 检验双维基因组与 `12` 臂、精确欧氏 12 近邻零退化、去核团均匀盒发育与 `5D` 类型隔离、砍除 `a_act` 与 `* lam_u`、Dale `Inhib` 负号资格迹、无偏线性 RPE（`25/75` 零均值）、LIF 有界 EMA 与 `rho_bar` 衰减、`f_plast` 全拍运行/静默零漂移/`W2==0` 退化、三类独立 `f_plast` 零串扰、全 `12` 臂暗室与 `ro4` 唯一最大值拒判、差分迹稳态归零、全 `12` 臂 `dual_perm == 0.0` 与 `tax_neg005`、全 `9` 项消融、`N_mid=192..1152` 缩放、`meta4i_v3` `1000*f+500` 仿射不变与整块保护、`always_1_frac` 诊断及 `LPT D_b` 排序/420 代默认值 | [`test_brain_v2.py`](test_brain_v2.py) |
| **V1 `455D` 严格 Dale 回归**（`12` 项） | 检验 `455D` 基因组区块与零退化、`canonicalize_nuclei_by_x` 严格等价、5 类与 `mot6` 独立基础参数、严格 Dale 正负权分家、解冻 `Mod` 局部可塑与零全局捷径、三路激活（`BiTanh`/`PosTanh`/`LIF`）暗室归零与硬复位、全模式 `dual_perm == 0.0` 与 `tax_neg005`、差分赫布迹稳态归零、动态 `N_mid` 缩放与零 `S->M`、`meta4i_v3` 整块保护与仿射不变，以及活体诊断与 `presets`/`runner` 助手 | [`test_brain_v1.py`](test_brain_v1.py) |
| **V0 `425D` 5 类神经元回归**（`12` 项） | 检验 `425D` 5 类细胞 12 臂解码不变式、`canonicalize_nuclei_by_x` 零漂移、零退化纯 `Drive` 欧氏图、零 `S->M` 直连/零 `W_mod_in` 边界、`typed` vs `full_perm` 器官区与 `no_plast` 25% 线、暗室归零、`tax_neg005`、纯 FP32 `dual_perm == 0.0`、三套读出（`ro4_direct / ro2_sign / ro4_wta`）与全消融、动态 `N_mid` 缩放、`meta4i_v3` 仿射不变与整块保护，以及诊断与 `presets`/`runner` 助手 | [`test_brain_v0.py`](test_brain_v0.py) |
