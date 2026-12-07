"""
Lab 01 · 水库问题（Reservoir problem）最小实验 —— 纯 numpy，Mac CPU 1~2 分钟跑完。

一句话：比较 "随机池塘 + 只学岸边读出" 和 "池塘自己也学" 到底差多少（= 原项目的 freeze_middle 检验）。

结构（单步试次：看一眼 -> 按一个按钮 -> 立刻拿奖惩 ±1）：
    16 只眼睛 x --W_in--> 池塘 N 个神经元 h = tanh(W_in x + b [+ 抖动 eps]) --W_out--> 2 个按钮

学习规则（全部局部 + 一个全局惊奇，零反传）：
    岸边读出（按钮版三因子）: 每个按钮预测 "按我能得几分" q_a = W_out[a]·h
                               按了 a 之后: 惊奇 delta = r - q_a ;  W_out[a] += lr_out * delta * h / |h|^2
    池塘 NP   : W_in[i,k] += lr_in * delta * eps_i * x_k            （故意抖一下，看结果好坏）
    池塘 Hebb : W_in[i,k] += lr_in * delta * (h_i - h_i近期均值) * x_k （一起活跃 × 惊奇）

考卷（2 选 1，瞎蒙 = 50%；3 个时代 r0 -> r1 -> r0，第 3 时代是突袭回访）：
    规则：3 个信号 bit 的 "奇偶性"（3 位 XOR）决定该按哪个按钮；r1 时代把按钮对调。
          直接看眼睛的线性读出对 3 位 XOR 无能为力（≈50%）—— 必须靠池塘造出非线性特征。
    easy : 每个信号 bit 复制到 4 个固定端口 + 4 个噪声端口。三个时代信号端口不变，只对调按钮。
    hard : 16 个端口全是同幅度 ±1 随机数；每个时代随机选 3 个端口当信号（第 3 时代换回第 1 时代的端口），
           其余 13 个是噪声 —— 模仿原项目的 mirror_b4。

公平协议（仿照原项目）：每个实验臂先在 dev 种子上扫学习率挑最好，再在从没见过的 eval 种子上报告。
同一个种子下，所有实验臂出生时的池塘完全一样，所以可以做严格的配对比较。
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

P, A = 16, 2
DEV_SEEDS = list(range(0, 10))
EVAL_SEEDS = list(range(1000, 1020))


# ----------------------------------------------------------------------------- 考卷
def make_world(seed: int, kind: str, era_len: int):
    """返回 X (T,P) 输入, target (T,) 正确按钮, era (T,) 时代编号。"""
    rng = np.random.default_rng(seed * 7919 + (0 if kind == "easy" else 1))
    T = 3 * era_len
    bits = rng.choice([-1.0, 1.0], size=(T, 3))
    parity = (bits.prod(1) > 0).astype(int)  # 3 位 XOR
    era = np.repeat(np.arange(3), era_len)
    flip = np.array([0, 1, 0])[era]  # r1 时代按钮对调
    target = parity ^ flip

    if kind == "easy":
        X = np.empty((T, P))
        for g in range(3):
            X[:, 4 * g : 4 * g + 4] = bits[:, g : g + 1] * np.array([1, -1, 1, -1])
        X[:, 12:] = rng.choice([-1.0, 1.0], size=(T, 4))
        X = X[:, rng.permutation(P)]  # 打乱端口顺序
    elif kind in ("medium", "hard"):
        X = rng.choice([-1.0, 1.0], size=(T, P))
        if kind == "medium":  # 只有 8 个端口有东西（3 信号 + 5 噪声），另 8 个恒为 0
            X[:, rng.choice(P, 8, replace=False)] = 0.0
            live = np.flatnonzero(X[0] != 0)
        else:
            live = np.arange(P)
        ports0 = rng.choice(live, 3, replace=False)
        ports1 = rng.choice(np.setdiff1d(live, ports0), 3, replace=False)
        for e, ports in enumerate([ports0, ports1, ports0]):
            sl = slice(e * era_len, (e + 1) * era_len)
            for g in range(3):  # 这个时代的 3 个信号端口换成信号 bit，其余 13 个保持噪声
                X[sl, ports[g]] = bits[sl, g]
    else:
        raise ValueError(kind)
    return X, target, era


# ----------------------------------------------------------------------------- 智能体
@dataclass
class Arm:
    name: str
    n_pond: int  # 0 = 没有池塘，按钮直接看眼睛
    internal: str  # "frozen" / "np" / "hebb"
    lr_out: float = 0.2
    lr_in: float = 0.0
    sigma_eps: float = 0.2  # NP 抖动幅度
    beta: float = 5.0  # 选按钮的果断程度（越大越少瞎试）
    gain: float = 1.0  # 池塘输入权重出生尺度
    center: bool = True  # 读出前是否去直流


def run_arm(arm: Arm, seeds: list[int], kind: str, era_len: int, return_state: bool = False):
    """把多个种子当一个 batch 并行跑。返回每个种子每个试次是否答对 (B,T)。"""
    worlds = [make_world(s, kind, era_len) for s in seeds]
    X = np.stack([w[0] for w in worlds])  # (B,T,P)
    tgt = np.stack([w[1] for w in worlds])  # (B,T)
    B, T, _ = X.shape
    N = arm.n_pond

    rng = np.random.default_rng([*seeds, 17])  # 行为随机性
    init = [np.random.default_rng(s * 101 + 7) for s in seeds]  # 出生随机性（与实验臂无关）
    if N > 0:
        W_in = np.stack([r.normal(0, arm.gain / np.sqrt(P), size=(N, P)) for r in init])
        b_in = np.stack([r.normal(0, 0.5, size=N) for r in init])
        W_in0 = W_in.copy()
    feat = (N if N > 0 else P) + 1  # +1 = 常数偏置
    dc = np.zeros((B, feat - 1))  # 特征的长期均值（用于去直流）
    W_out = np.zeros((B, A, feat))
    h_mean = np.zeros((B, max(N, 1)))
    correct = np.zeros((B, T), dtype=bool)
    bidx = np.arange(B)

    for t in range(T):
        x = X[:, t]
        if N > 0:
            eps = rng.normal(0, arm.sigma_eps, size=(B, N)) if arm.internal == "np" else 0.0
            h = np.tanh(np.einsum("bnp,bp->bn", W_in, x) + b_in + eps)
        else:
            h = x
        if arm.center:  # 去直流：减掉每个特征的长期均值，只留 "和平时不一样" 的部分
            hc = h - dc
            dc += 0.01 * (h - dc)
        else:
            hc = h
        hb = np.concatenate([hc, np.ones((B, 1))], 1)
        q = np.einsum("baf,bf->ba", W_out, hb)  # 每个按钮的 "预期得分"
        z = arm.beta * q
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        a = (rng.random((B, 1)) < p.cumsum(1)).argmax(1)
        ok = a == tgt[:, t]
        correct[:, t] = ok
        r = np.where(ok, 1.0, -1.0)

        delta = r - q[bidx, a]  # 惊奇 = 实际 - 这个按钮的预期
        W_out[bidx, a] += arm.lr_out * delta[:, None] * hb / (hb * hb).sum(1, keepdims=True)

        if N > 0 and arm.internal == "np":
            W_in += arm.lr_in * delta[:, None, None] * eps[:, :, None] * x[:, None, :]
        elif N > 0 and arm.internal == "hebb":
            W_in += arm.lr_in * delta[:, None, None] * (h - h_mean)[:, :, None] * x[:, None, :]
        if N > 0:
            h_mean += 0.05 * (h - h_mean)
            if arm.internal != "frozen":  # 防止权重无限长大：每行范数不超过出生时的 3 倍
                norm = np.linalg.norm(W_in, axis=2, keepdims=True)
                W_in *= np.minimum(1.0, 3.0 * arm.gain / (norm + 1e-8))

    if return_state and N > 0:
        return correct, {"W_in": W_in, "W_in0": W_in0, "worlds": worlds}
    return correct


# ----------------------------------------------------------------------------- 指标与统计
def metrics(correct: np.ndarray, era_len: int) -> dict:
    T = correct.shape[1]
    tail = era_len // 4
    return {
        "overall": float(correct.mean()),
        "era0_end": float(correct[:, era_len - tail : era_len].mean()),
        "era1_end": float(correct[:, 2 * era_len - tail : 2 * era_len].mean()),
        "era2_end": float(correct[:, T - tail :].mean()),
        "revisit_first50": float(correct[:, 2 * era_len : 2 * era_len + 50].mean()),
    }


def paired_perm_p(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """配对符号翻转置换检验：两臂在同一批种子上的差异，是不是碰巧出现的。"""
    d = a - b
    signs = np.random.default_rng(seed).choice([-1, 1], size=(n, d.size))
    null = np.abs((signs * d).mean(1))
    return float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


# ----------------------------------------------------------------------------- 实验臂与扫参
ARMS = [
    Arm("无池塘(眼睛直连按钮)", 0, "frozen"),
    Arm("随机池塘64(冻住)", 64, "frozen"),
    Arm("池塘64+NP学习", 64, "np"),
    Arm("池塘64+Hebb学习", 64, "hebb"),
    Arm("大随机池塘512(冻住)", 512, "frozen"),
]
LR_OUT_GRID = [0.05, 0.1, 0.2, 0.4]
LR_IN_GRID = [0.01, 0.03, 0.1, 0.3]


def tune(arm: Arm, kind: str, era_len: int) -> Arm:
    best, best_score = arm, -1.0
    in_grid = LR_IN_GRID if arm.internal != "frozen" else [0.0]
    for lo, li in itertools.product(LR_OUT_GRID, in_grid):
        cand = Arm(**{**asdict(arm), "lr_out": lo, "lr_in": li})
        score = run_arm(cand, DEV_SEEDS, kind, era_len).mean()
        if score > best_score:
            best, best_score = cand, score
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era-len", type=int, default=3000)
    ap.add_argument("--worlds", default="easy,hard")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = ap.parse_args()

    results = {"era_len": args.era_len, "worlds": {}}
    for kind in args.worlds.split(","):
        print(f"\n===== 考卷 {kind}：每时代 {args.era_len} 题 × 3 个时代，2 选 1，瞎蒙 = 50% =====")
        rows, curves, per_seed = [], {}, {}
        for arm in ARMS:
            t0 = time.time()
            tuned = tune(arm, kind, args.era_len)
            corr = run_arm(tuned, EVAL_SEEDS, kind, args.era_len)
            m = metrics(corr, args.era_len)
            per_seed[arm.name] = corr.mean(1)
            k = 200
            curves[arm.name] = np.convolve(corr.mean(0), np.ones(k) / k, mode="valid")[::10].tolist()
            rows.append({"arm": arm.name, "lr_out": tuned.lr_out, "lr_in": tuned.lr_in, **m})
            print(
                f"{arm.name:<16s} 总体 {m['overall']*100:5.1f}% | 各时代末 {m['era0_end']*100:5.1f} / "
                f"{m['era1_end']*100:5.1f} / {m['era2_end']*100:5.1f} | 回访前50题 {m['revisit_first50']*100:5.1f}% "
                f"(lr_out={tuned.lr_out}, lr_in={tuned.lr_in}, {time.time()-t0:.0f}s)"
            )
        base = per_seed["随机池塘64(冻住)"]
        comps = {}
        for name in ["池塘64+NP学习", "池塘64+Hebb学习", "大随机池塘512(冻住)", "无池塘(眼睛直连按钮)"]:
            d = float((per_seed[name] - base).mean())
            p = paired_perm_p(per_seed[name], base)
            comps[name] = {"diff_vs_frozen64": d, "p": p}
            print(f"   配对比较: {name:<14s} 减 冻住池塘64 = {d*100:+5.1f} 分  (p = {p:.4f})")
        results["worlds"][kind] = {"rows": rows, "comparisons": comps, "curves": curves}

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"\n结果已保存: {args.out}")


if __name__ == "__main__":
    main()
