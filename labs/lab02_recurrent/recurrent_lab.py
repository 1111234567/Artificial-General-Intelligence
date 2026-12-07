"""
Lab 02 · 给池塘加上循环：波纹能记多久？池塘自己学能不能记得更久？

纯 numpy，Mac CPU 几分钟跑完。

结构：池塘神经元每个微步都把上一步的自己也当输入（循环连线 W_rec）
    h_t = tanh( rho * W_rec h_{t-1}  +  W_in x_t  +  b  [+ NP 抖动] )
    rho = "回声强度"（谱半径）：0 = 没有循环（前馈）；<1 波纹慢慢消失；>1 容易进入混沌

每道题（一个试次）由 d+1 个微步组成，池塘状态在题与题之间不清零（不断电）：
    第 0 步  : 提示 —— 4 个端口亮出 bit1（第二个任务里还有别的）
    第 1..d-1 步 : 等待 —— 信号端口为 0，只有 8 个干扰端口在乱闪
    第 d 步  : 作答 —— 读出层看此刻的池塘，按 2 个按钮之一
    任务 copy       : 答案 = 第 0 步看到的 bit1                    （纯记忆）
    任务 delayed_xor: 第 d 步再亮出 bit2，答案 = bit1 XOR bit2     （记忆 + 非线性组合）

学习规则（全部局部 + 一个全局惊奇，零反传）：
    读出层 : 按钮版三因子 + 去直流（同 Lab 01）
    池塘 NP + 资格迹 : 每个微步抖一下 eps_t，并在便利贴上记账
                      e_in  += eps_t ⊗ x_t ,  e_rec += eps_t ⊗ h_{t-1}
                      作答拿到奖惩后： W += lr_in * delta * e，然后便利贴清零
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
SIG1 = slice(0, 4)  # bit1 的 4 个端口（正反交替复制）
SIG2 = slice(4, 8)  # bit2 的 4 个端口
NOISE = slice(8, 16)  # 8 个干扰端口，每个微步都在乱闪
PATTERN = np.array([1.0, -1.0, 1.0, -1.0])
DEV_SEEDS = list(range(0, 10))
EVAL_SEEDS = list(range(1000, 1020))


@dataclass
class Cfg:
    task: str = "copy"  # copy / delayed_xor
    delay: int = 4
    rho: float = 0.9
    n_pond: int = 128
    internal: str = "frozen"  # frozen / np
    lr_out: float = 0.2
    lr_in: float = 0.0
    sigma_eps: float = 0.1
    noise_amp: float = 0.5
    beta: float = 5.0
    trials: int = 4000
    coherent: bool = False  # True = 一道题内只抖一次（CoherentNP），同一个 eps 用到底


def make_pond(seed: int, n: int):
    r = np.random.default_rng(seed * 101 + 7)
    W_in = r.normal(0, 1.0 / np.sqrt(P), size=(n, P))
    W_rec = r.normal(0, 1.0, size=(n, n))
    W_rec /= np.max(np.abs(np.linalg.eigvals(W_rec)))  # 归一化到谱半径 1，再乘 rho
    b = r.normal(0, 0.3, size=n)
    return W_in, W_rec, b


def run(cfg: Cfg, seeds: list[int]):
    """多个种子并行。返回每个种子每题是否答对 (B, trials)。"""
    B, N, d = len(seeds), cfg.n_pond, max(cfg.delay, 0)
    ponds = [make_pond(s, N) for s in seeds]
    W_in = np.stack([p[0] for p in ponds])
    W_rec = np.stack([p[1] for p in ponds]) * cfg.rho
    b = np.stack([p[2] for p in ponds])
    rng = np.random.default_rng([*seeds, cfg.delay, 99])
    world = np.random.default_rng([*seeds, 5])

    W_out = np.zeros((B, A, N + 1))
    dc = np.zeros((B, N))
    h = np.zeros((B, N))
    correct = np.zeros((B, cfg.trials), dtype=bool)
    bidx = np.arange(B)
    learn_in = cfg.internal == "np"

    for t in range(cfg.trials):
        bit1 = world.choice([-1.0, 1.0], size=B)
        bit2 = world.choice([-1.0, 1.0], size=B)
        if cfg.task == "copy":
            target = (bit1 > 0).astype(int)
        else:
            target = ((bit1 * bit2) > 0).astype(int)
        if learn_in:
            e_in = np.zeros((B, N, P))
            e_rec = np.zeros((B, N, N))

        for step in range(d + 1):
            x = np.zeros((B, P))
            x[:, NOISE] = cfg.noise_amp * world.choice([-1.0, 1.0], size=(B, 8))
            if step == 0:
                x[:, SIG1] = bit1[:, None] * PATTERN
            if step == d and cfg.task == "delayed_xor":
                x[:, SIG2] = bit2[:, None] * PATTERN
            pre = np.einsum("bij,bj->bi", W_rec, h) + np.einsum("bip,bp->bi", W_in, x) + b
            if learn_in:
                if step == 0 or not cfg.coherent:
                    eps = rng.normal(0, cfg.sigma_eps, size=(B, N))
                e_in += eps[:, :, None] * x[:, None, :]
                e_rec += eps[:, :, None] * h[:, None, :]
                pre = pre + eps
            h = np.tanh(pre)

        # 作答：读出层看此刻（第 d 步）的池塘
        hc = h - dc
        dc += 0.01 * (h - dc)
        hb = np.concatenate([hc, np.ones((B, 1))], 1)
        q = np.einsum("baf,bf->ba", W_out, hb)
        z = cfg.beta * q
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        a = (rng.random((B, 1)) < p.cumsum(1)).argmax(1)
        ok = a == target
        correct[:, t] = ok
        r = np.where(ok, 1.0, -1.0)
        delta = r - q[bidx, a]
        W_out[bidx, a] += cfg.lr_out * delta[:, None] * hb / (hb * hb).sum(1, keepdims=True)

        if learn_in:
            W_in += cfg.lr_in * delta[:, None, None] * e_in
            W_rec += cfg.lr_in * delta[:, None, None] * e_rec
            # 防发散：把循环连线的整体强度限制在出生时的 1.5 倍以内（Frobenius 范数）
            nr = np.linalg.norm(W_rec, axis=(1, 2), keepdims=True)
            W_rec *= np.minimum(1.0, 1.5 * max(cfg.rho, 0.1) * np.sqrt(N) / (nr + 1e-8))
    return correct


def tune(cfg: Cfg, lr_out_grid, lr_in_grid) -> Cfg:
    best, best_s = cfg, -1.0
    for lo, li in itertools.product(lr_out_grid, lr_in_grid if cfg.internal != "frozen" else [0.0]):
        c = Cfg(**{**asdict(cfg), "lr_out": lo, "lr_in": li})
        s = run(c, DEV_SEEDS)[:, -1000:].mean()
        if s > best_s:
            best, best_s = c, s
    return best


def paired_perm_p(a, b, n=20000, seed=0):
    d = a - b
    signs = np.random.default_rng(seed).choice([-1, 1], size=(n, d.size))
    null = np.abs((signs * d).mean(1))
    return float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (n + 1))


def exp_memory_curve(out: dict):
    """实验 1：冻住的池塘，不同回声强度 rho × 不同等待长度 d，看最后 1000 题的答对率。"""
    print("\n===== 实验 1：波纹能记多久？（池塘冻住，只学读出层；瞎蒙 = 50%）=====")
    delays = [1, 2, 4, 8, 12, 16]
    rhos = [0.0, 0.5, 0.9, 1.1, 1.5]
    res = {}
    for task in ["copy", "delayed_xor"]:
        res[task] = {}
        print(f"\n任务 {task}:   " + "".join(f"d={d:<6d}" for d in delays))
        for rho in rhos:
            row = []
            for d in delays:
                c = tune(Cfg(task=task, delay=d, rho=rho), [0.1, 0.3], [0.0])
                acc = float(run(c, EVAL_SEEDS)[:, -1000:].mean())
                row.append(acc)
            res[task][str(rho)] = row
            print(f"  rho={rho:<4}  " + "".join(f"{a*100:5.1f}  " for a in row))
    out["memory_curve"] = {"delays": delays, "rhos": rhos, "acc": res}


def exp_learning(out: dict):
    """实验 2：池塘自己学（NP + 资格迹）vs 冻住 —— 循环版的 freeze_middle 检验。"""
    print("\n===== 实验 2：池塘自己学习能不能记得更久？（NP+资格迹 vs 冻住，配对比较）=====")
    rows = []
    for task, d, rho in [("copy", 8, 0.9), ("copy", 12, 0.9), ("delayed_xor", 2, 0.9), ("delayed_xor", 4, 0.9)]:
        t0 = time.time()
        fro = tune(Cfg(task=task, delay=d, rho=rho), [0.1, 0.3], [0.0])
        lrn = tune(Cfg(task=task, delay=d, rho=rho, internal="np"), [0.1, 0.3], [0.003, 0.01, 0.03])
        cf, cl = run(fro, EVAL_SEEDS), run(lrn, EVAL_SEEDS)
        af, al = cf[:, -1000:].mean(1), cl[:, -1000:].mean(1)
        p = paired_perm_p(al, af)
        k = 200
        rows.append({
            "task": task, "delay": d, "rho": rho,
            "frozen": float(af.mean()), "np": float(al.mean()), "diff": float((al - af).mean()), "p": p,
            "lr_in": lrn.lr_in,
            "curve_frozen": np.convolve(cf.mean(0), np.ones(k) / k, "valid")[::10].tolist(),
            "curve_np": np.convolve(cl.mean(0), np.ones(k) / k, "valid")[::10].tolist(),
        })
        print(f"  {task:<12s} d={d:<3d} 冻住 {af.mean()*100:5.1f}%   NP学习 {al.mean()*100:5.1f}%   "
              f"差 {((al-af).mean())*100:+5.1f}  (p={p:.4f}, lr_in={lrn.lr_in}, {time.time()-t0:.0f}s)")
    out["learning"] = rows


def exp_noise_control(out: dict):
    """实验 3：拆开 "抖动本身" 和 "学习" 的影响。"""
    print("\n===== 实验 3：是抖动害的，还是学习害的？ =====")
    rows = []
    for task, d in [("copy", 8), ("delayed_xor", 2), ("delayed_xor", 4)]:
        base = dict(task=task, delay=d, rho=0.9)
        arms = {
            "冻住": Cfg(**base),
            "只抖不学(每步抖)": Cfg(**base, internal="np"),
            "NP学习(每步抖)": Cfg(**base, internal="np"),
            "只抖不学(一题抖一次)": Cfg(**base, internal="np", coherent=True),
            "NP学习(一题抖一次)": Cfg(**base, internal="np", coherent=True),
        }
        res = {}
        for name, c in arms.items():
            lr_in_grid = [0.0] if ("不学" in name or name == "冻住") else [0.003, 0.01, 0.03]
            best, best_s = c, -1.0
            for lo, li in itertools.product([0.1, 0.3], lr_in_grid):
                cc = Cfg(**{**asdict(c), "lr_out": lo, "lr_in": li})
                s = run(cc, DEV_SEEDS)[:, -1000:].mean()
                if s > best_s:
                    best, best_s = cc, s
            res[name] = float(run(best, EVAL_SEEDS)[:, -1000:].mean())
        rows.append({"task": task, "delay": d, **res})
        print(f"  {task:<12s} d={d:<3d} " + "  ".join(f"{k} {v*100:5.1f}%" for k, v in res.items()))
    out["noise_control"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="1,2")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = ap.parse_args()
    out = {}
    if "1" in args.exp:
        exp_memory_curve(out)
    if "2" in args.exp:
        exp_learning(out)
    if "3" in args.exp:
        exp_noise_control(out)
    prev = Path(args.out)
    if prev.exists() and prev.read_text().strip() not in ("", "{}"):  # 合并已有结果，只覆盖本次跑的实验
        out = {**json.loads(prev.read_text()), **out}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n结果已保存: {args.out}")


if __name__ == "__main__":
    main()
