# `T3-Local`（反捷径局部连接 + 零退火零先验 `meta4i_v3` GA）6 种子正式评测与消融摘要（Colab NVIDIA L4）

## 一、运行配置、优化器升级（`meta4i_v3`）与 L4 硬件校验

- **正式超参**（`--preset local --optimizer ga`）：`gens=360`、`n_pop=96`（4 岛 × 24 父代 + 96 子代 = 192 候选/代）、`n_dev=4`、`era_len=2400`（单生命周期 `7,200` 拍）、`n_mid=192`、`k_syn=8`、`max_d=24`、`max_lsyn=0.15`、`fluid_substeps=1`、`echo_steps=3`、`mid_glob_weight=0.0`、`raw_bound=5.0`、`val_n=16`、`eval_reps=2`（20 个配对盲测世界）。
- **四岛 GA 升级至 `meta4i_v3`（[t3_meta_ga.py](../t3_meta_ga.py)）**：
  - 彻底移除 `meta4i_v2` 中的玻尔兹曼模拟退火温度与绝对分数先验开关，对任意正仿射变换 $f \mapsto a f + b\ (a>0)$ 严格保持轨迹不变（由 `test_t3_meta4i_v3_zero_sa_affine_invariance_and_resume` 断言误差 `< 1e-5`）；
  - 采用四层纯净生存筛选（前 `12.5%` 验证精英 + 中位数准入新人 + `k=3` 概率锦标赛 + 上半区最远点多样性 Top-Half Farthest-Point Diversity）、IQR 温和新人保守项、无量纲停滞水位线与 `age >= 3` 殿堂验证，并在 [t3_slow_vortex.py](../t3_slow_vortex.py) 与 [run_t3_suite.py](../run_t3_suite.py) 接入原子 `_state.pt` 断点续跑与 `--resume`。
- **Colab NVIDIA L4（`sm_89`, 58 SMs, 22 GiB）纯 FP32 NVRTC 校验**：
  - 正式开跑前完成 `verify_t3_cuda_parity(era_len=3, k_syn=8, tol=1e-4)` 全部 **18/18** 世界与消融变体逐张量对照，全部满足 `hit_diff=0`、`max_diff <= 1.067e-05`、`local_spill_bytes=0 B`、`2 blocks/SM`（`regs=126`、`strict_fp32=True`）。
  - 6 种子 × 360 代总墙钟 **`9,949.54 s`**（约 `165.8 min`，`failures=0`）。
- **本目录产物**（前序 RTX 4060 Ti `meta4i_v2` 6 种子基线完整保留于 [../runs_local/](../runs_local/README.md)）：
  - 汇总清单：[t3_local_suite_summary.json](t3_local_suite_summary.json)
  - `mirror_a`：[t3_local_train_mirror_a_s0.json](t3_local_train_mirror_a_s0.json) / [s1](t3_local_train_mirror_a_s1.json) / [s2](t3_local_train_mirror_a_s2.json)
  - `mirror_s_long`：[t3_local_train_mirror_s_long_s0.json](t3_local_train_mirror_s_long_s0.json) / [s1](t3_local_train_mirror_s_long_s1.json) / [s2](t3_local_train_mirror_s_long_s2.json)

---

## 二、6 种子正式盲测与配对因果消融汇总

> 下表 `full_late3` 报告 20 个盲测世界上的 `late3_mean_acc ± t_ci95_half`；`commit` / `no_plast` / `shuf_rew` 报告 `commit_acc`；其余消融列报告相对 `full` 的配对 `diff_mean (p_exact)`。全部 6 颗种子 `dead_motor_frac = 0.00000`。

| World | Seed | `D` | `best_val` | `full_late3` (±tCI95) | `commit` | `curl_rms` | `echo_v_rms` | `frozen_fluid` | `no_fwd_flow` | `no_echo` | `zero_force` | `omit_cue1` | `no_plast` | `shuf_rew` | `wall_sec` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mirror_a` | 0 | 4 | 0.50989 | 0.49770 ± 0.00630 | 0.47473 | 6.56177 | 0.00004 | +0.00238 (p=0.6272) | +0.00094 (p=0.8669) | -0.00048 (p=0.879) | -0.00040 (p=0.9098) | +0.00757 (p=0.0655) | 0.23777 | 0.25778 | 3536.2 |
| `mirror_a` | 1 | 23 | 0.50736 | 0.49313 ± 0.01298 | 0.48210 | 1.17106 | 0.00007 | +0.00228 (p=0.6989) | -0.01026 (p=0.2801) | +0.00164 (p=0.6766) | -0.00810 (p=0.3933) | -0.00640 (p=0.4723) | 0.23703 | 0.19373 | 3613.1 |
| `mirror_a` | 2 | 7 | 0.50830 | 0.49990 ± 0.00878 | 0.47899 | 0.56434 | 0.00000 | **-0.24863 (p=2e-06)** | **-0.22466 (p=2e-06)** | **-0.02857 (p=0.000761)** | **-0.22270 (p=2e-06)** | -0.00998 (p=0.1102) | 0.24825 | 0.25109 | 3340.7 |
| `mirror_s_long` | 0 | 24 | 0.41330 | 0.36950 ± 0.01803 | 0.34385 | 0.00242 | 0.00000 | +0.01106 (p=0.1266) | +0.00344 (p=0.5444) | +0.00689 (p=0.3711) | +0.00254 (p=0.6624) | — | 0.25342 | 0.24611 | 2947.8 |
| `mirror_s_long` | 1 | 24 | 0.39139 | 0.36507 ± 0.02147 | 0.33687 | 0.02109 | 0.00004 | +0.00253 (p=0.8194) | +0.00386 (p=0.6614) | +0.00814 (p=0.4278) | +0.00004 (p=0.9962) | — | 0.25293 | 0.25247 | 3016.6 |
| `mirror_s_long` | 2 | 24 | 0.39406 | 0.35333 ± 0.01678 | 0.32860 | 0.00285 | 0.00003 | -0.01674 (p=0.08911) | -0.00335 (p=0.7777) | -0.01726 (p=0.09118) | -0.00351 (p=0.7355) | — | 0.25075 | 0.24393 | 2825.0 |

---

## 三、对比 `meta4i_v2` 基线与核心诊断结论

1. **双世界 3 种子均值均略高于 `meta4i_v2`（零退火、零先验下无精度损失）**：
   - `mirror_a` 3 种子 `full_late3` 均值为 **`0.49691`**（vs `meta4i_v2` `0.49582`，`+0.00109`）；
   - `mirror_s_long` 3 种子 `full_late3` 均值为 **`0.36263`**（vs `meta4i_v2` `0.36153`，`+0.00110`），且 3/3 种子全部自发演化至上限展开深 `D = 24`。
2. **流体因果依赖存在种子级策略分化，且 `mirror_a` 的 `0.50` 偏置上限得到再次确认**：
   - `mirror_a s2`（`D=7`, `full_late3=0.49990`）呈现完整的“前向流场 + 奖励回声”双通道强因果依赖：`frozen_fluid = -0.24863 (p=2e-06)`、`no_fwd_flow = -0.22466 (p=2e-06)`、`zero_force = -0.22270 (p=2e-06)`、`no_echo = -0.02857 (p=0.000761)`，切断流体或体力即彻底塌回 `~0.25` 随机基线；`s0 / s1` 则主要靠局部突触图达到同级 `0.493–0.498`（冻结流体无显著掉分）。
   - 全部 3 颗 `mirror_a` 种子的 `omit_cue1` 仍不显著（`p >= 0.065`），再次确认 `mirror_a` 单纯追求 `late3` 会被每时代 2 动作偏置上限（`~0.50`）封顶。
   - `mirror_s_long` 上 `s2` 出现边际回声耦合趋势（`frozen_fluid = -0.01674, p=0.089`、`no_echo = -0.01726, p=0.091`），`s0 / s1` 则在无显著流体依赖下分别达到 `0.36950 / 0.36507`（全部 6 颗种子 `no_plasticity` 与 `shuffled_reward` 均严格落回 `0.19–0.26` 随机基线）。
