"""Build zero-CDN standalone dual-screen T5 offline HTML workbench (`t5_workbench.html`).

Left panel:  Live animated 2D Pond (`PondWorld-V5.2`) with fish orientation/mouth,
             swim trail, 6 food/poison blobs, satiety gauge `[0.184, 0.892]`, Zone-4 bars.
Right panel: Rotatable 3D Fish Brain (`[0, 1]^3`) with dual-channel 3D chemical wave cloud
             (`C_0` & `C_1`), Z-slice heatmap toggle, firing neurons, and live waveform chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import t5_pond_satiety as pw  # noqa: E402
import t5_chemfield_brain as brain  # noqa: E402


def collect_t5_workbench_models(
    *,
    smoke_preview: bool = False,
    runs_dir: Path | None = None,
    world_seed: int = 5201,
    total_ticks: int = 1200,
    traj_stride: int = 12,
) -> list[dict[str, Any]]:
    """Run deterministic rollouts from checkpoints or preview centers and pack visualization records."""
    models: list[dict[str, Any]] = []
    specs: list[tuple[str, str, torch.Tensor, dict[str, Any]]] = []

    if runs_dir is not None and runs_dir.is_dir():
        for jp in sorted(runs_dir.glob("t5_fish_*_s*.json")):
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                cfg = d.get("config", {})
                g_raw = d.get("train", {}).get("best_genome")
                if g_raw and len(g_raw) == brain.T5_DIM:
                    am = str(cfg.get("act_mode", "lif"))
                    arm = str(cfg.get("arm", jp.stem))
                    meta = {
                        "source": str(jp.name),
                        "j_life": (((d.get("final") or {}).get("ablations") or {}).get("full") or {}).get("J_life", {}).get("mean"),
                    }
                    specs.append((f"{arm}_s{cfg.get('seed', 0)}", am, torch.tensor(g_raw, dtype=torch.float32), meta))
            except Exception:
                continue

    if smoke_preview or not specs:
        for am in ("lif", "postanh"):
            g_c = brain.make_t5_init_center(am)
            specs.append((f"T5_preview_{am}", am, g_c, {"source": "smoke_preview", "j_life": None}))

    wb = pw.build_pond_satiety_batch([world_seed], total_ticks=total_ticks, polarities=[1.0], device="cpu")
    for label, am, g_t, meta in specs:
        db = brain.develop_t5_batch(raw_genomes=g_t.reshape(1, brain.T5_DIM), birth_seeds=[5101], n_mid=384, device="cpu")
        res = brain.run_t5_rollout(
            dev_bufs=db,
            world_batch=wb,
            act_mode=am,
            record_traj=True,
            traj_stride=traj_stride,
            backend="pytorch",
        )
        traj = res["traj"] or []
        frames = []
        c0_means, c1_means = [], []
        for fr in traj:
            c0 = fr["c_grid_0"]
            c1 = fr["c_grid_1"]
            # Mean over all 512 voxels
            s0 = sum(v for plane in c0 for row in plane for v in row) / 512.0
            s1 = sum(v for plane in c1 for row in plane for v in row) / 512.0
            c0_means.append(round(s0, 5))
            c1_means.append(round(s1, 5))
            # Flatten 8x8x8 quantized to 4 decimals for compact offline embedding
            c0_flat = [round(v, 4) for plane in c0 for row in plane for v in row]
            c1_flat = [round(v, 4) for plane in c1 for row in plane for v in row]
            frames.append(
                {
                    "t": fr["t"],
                    "x": round(fr["x"], 4),
                    "y": round(fr["y"], 4),
                    "th": round(fr["th"], 4),
                    "s": round(fr["s"], 4),
                    "u_flip": round(fr["u_flip"], 3),
                    "s0_val": round(fr["s0_val"], 1),
                    "gg": round(fr["g_good"], 4),
                    "gb": round(fr["g_bad"], 4),
                    "dh": round(fr["dH"], 5),
                    "cx": [round(v, 4) for v in fr["cx"]],
                    "cy": [round(v, 4) for v in fr["cy"]],
                    "E": [round(v, 3) for v in fr["E"]],
                    "mot": [round(v, 3) for v in fr["mot"]],
                    "hm": [round(v, 3) for v in fr["h_mid_sample"]],
                    "c0": c0_flat,
                    "c1": c1_flat,
                }
            )
        models.append(
            {
                "id": label,
                "act_mode": am,
                "world_seed": world_seed,
                "total_ticks": total_ticks,
                "meta": meta,
                "j_life_preview": round(float(res["summary"]["J_life"][0].item()), 5),
                "diag": {k: round(v, 5) for k, v in res["diag"].items()},
                "c0_means": c0_means,
                "c1_means": c1_means,
                "frames": frames,
            }
        )
    return models


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>T5 双通道 3D 化学体液场 × PondWorld-V5.2 联合试验台</title>
<style>
  :root {
    --bg: #0b0f17; --card: #121826; --border: #232d42; --text: #e6edf7;
    --muted: #8b9bb4; --cyan: #38bdf8; --amber: #f59e0b; --green: #34d399; --rose: #fb7185;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 20px; border-bottom: 1px solid var(--border); background: #0e1420; }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.3px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-size: 13px; }
  select, button, input[type=range] { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button.active { border-color: var(--cyan); color: var(--cyan); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 14px 20px; max-width: 1440px; margin: 0 auto; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .card-title { font-size: 13px; font-weight: 600; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  canvas { width: 100%; border-radius: 8px; background: #080c14; border: 1px solid #1b2336; display: block; }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 12px; }
  .stat { background: #0d1320; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  .stat .k { color: var(--muted); font-size: 11px; }
  .stat .v { font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .wave-card { grid-column: 1 / -1; }
</style>
</head>
<body>
<header>
  <h1>T5（3D 双通道反应-扩散化学波 × 227D 4-GLU）游鱼闭环试验台</h1>
  <div class="controls">
    <label>模型: <select id="selModel"></select></label>
    <button id="btnPlay">暂停</button>
    <input id="rngFrame" type="range" min="0" max="1" value="0" style="width:200px" />
    <span id="lblTick" style="min-width:95px;font-variant-numeric:tabular-nums;">t=0</span>
    <button id="btnCh0" class="active">C0 通道</button>
    <button id="btnCh1" class="active">C1 通道</button>
    <button id="btnSlice">2D Z切片: 关</button>
  </div>
</header>
<div class="grid">
  <div class="card">
    <div class="card-title"><span>左屏 · 2D 连续池塘（PondWorld-V5.2 · 零外部奖赏）</span><span id="lblPond"></span></div>
    <canvas id="cvPond" width="560" height="460"></canvas>
    <div class="stats">
      <div class="stat"><div class="k">饱腹度 s (最优0.50)</div><div class="v" id="stS">-</div></div>
      <div class="stat"><div class="k">Zone-4 好/坏内感受</div><div class="v" id="stGB">-</div></div>
      <div class="stat"><div class="k">单拍健康 ΔH</div><div class="v" id="stDH">-</div></div>
      <div class="stat"><div class="k">四肌肉输出 (前/后/左/右)</div><div class="v" id="stMot">-</div></div>
    </div>
  </div>
  <div class="card">
    <div class="card-title"><span>右屏 · 3D 鱼脑化学波与放电（拖拽旋转）</span><span id="lblBrain"></span></div>
    <canvas id="cvBrain" width="560" height="460"></canvas>
    <div class="stats">
      <div class="stat"><div class="k">空间场活跃 std (C0/C1)</div><div class="v" id="stCstd">-</div></div>
      <div class="stat"><div class="k">衰减 γ (C0/C1)</div><div class="v" id="stGam">-</div></div>
      <div class="stat"><div class="k">扩散 D (C0/C1)</div><div class="v" id="stDif">-</div></div>
      <div class="stat"><div class="k">放电率 / Inhib占比</div><div class="v" id="stNet">-</div></div>
    </div>
  </div>
  <div class="card wave-card">
    <div class="card-title"><span>时间序列联动：全脑 C0 / C1 均值 vs 饱腹度 s vs Zone-4 内感受</span><span id="lblSummary"></span></div>
    <canvas id="cvWave" width="1160" height="160"></canvas>
  </div>
</div>
<script>
const MODELS = __MODELS_JSON__;
let curM = MODELS[0], fIdx = 0, playing = true, showCh0 = true, showCh1 = true, sliceZ = -1;
let yaw = 0.65, pitch = 0.42, dragging = false, lastX = 0, lastY = 0;

const selModel = document.getElementById('selModel');
const btnPlay = document.getElementById('btnPlay');
const rngFrame = document.getElementById('rngFrame');
const lblTick = document.getElementById('lblTick');
const btnCh0 = document.getElementById('btnCh0');
const btnCh1 = document.getElementById('btnCh1');
const btnSlice = document.getElementById('btnSlice');
const cvPond = document.getElementById('cvPond'), ctxP = cvPond.getContext('2d');
const cvBrain = document.getElementById('cvBrain'), ctxB = cvBrain.getContext('2d');
const cvWave = document.getElementById('cvWave'), ctxW = cvWave.getContext('2d');

MODELS.forEach((m, i) => {
  const o = document.createElement('option');
  o.value = i;
  const jTxt = m.meta && m.meta.j_life != null ? ` | J_life=${m.meta.j_life.toFixed(4)}` : ` | preview=${m.j_life_preview.toFixed(4)}`;
  o.textContent = `${m.id} (${m.act_mode})${jTxt}`;
  selModel.appendChild(o);
});
function syncModel(idx) {
  curM = MODELS[idx];
  fIdx = 0;
  rngFrame.max = Math.max(1, curM.frames.length - 1);
  rngFrame.value = 0;
  const d = curM.diag || {};
  document.getElementById('stCstd').textContent = `${(d.c0_spatial_std||0).toFixed(4)} / ${(d.c1_spatial_std||0).toFixed(4)}`;
  document.getElementById('stGam').textContent = `${(d.gamma0_mean||0).toFixed(3)} / ${(d.gamma1_mean||0).toFixed(3)}`;
  document.getElementById('stDif').textContent = `${(d.D0_mean||0).toFixed(3)} / ${(d.D1_mean||0).toFixed(3)}`;
  document.getElementById('stNet').textContent = `${((d.fire_frac||0)*100).toFixed(1)}% / ${((d.inhib_frac||0)*100).toFixed(0)}%`;
  document.getElementById('lblSummary').textContent = `C0~s corr=${(d.c0_vs_s_corr||0).toFixed(2)} | C1~s corr=${(d.c1_vs_s_corr||0).toFixed(2)}`;
}
selModel.onchange = () => syncModel(Number(selModel.value));
btnPlay.onclick = () => { playing = !playing; btnPlay.textContent = playing ? '暂停' : '播放'; };
rngFrame.oninput = () => { fIdx = Number(rngFrame.value); draw(); };
btnCh0.onclick = () => { showCh0 = !showCh0; btnCh0.classList.toggle('active', showCh0); draw(); };
btnCh1.onclick = () => { showCh1 = !showCh1; btnCh1.classList.toggle('active', showCh1); draw(); };
btnSlice.onclick = () => { sliceZ = (sliceZ + 2) % 9 - 1; btnSlice.textContent = sliceZ < 0 ? '2D Z切片: 关' : `2D Z切片: z=${sliceZ}`; draw(); };

cvBrain.onmousedown = e => { dragging = true; lastX = e.clientX; lastY = e.clientY; };
window.onmouseup = () => { dragging = false; };
window.onmousemove = e => {
  if (!dragging) return;
  yaw += (e.clientX - lastX) * 0.008;
  pitch = Math.max(-1.3, Math.min(1.3, pitch + (e.clientY - lastY) * 0.008));
  lastX = e.clientX; lastY = e.clientY;
  drawBrain();
};

function drawPond() {
  const f = curM.frames[fIdx];
  const W = cvPond.width, H = cvPond.height;
  ctxP.fillStyle = '#070b12'; ctxP.fillRect(0, 0, W, H);
  const size = Math.min(W - 40, H - 30), ox = (W - size) / 2, oy = (H - size) / 2;
  const toX = x => ox + (x + 1) * 0.5 * size, toY = y => oy + (1 - y) * 0.5 * size;

  // Wall cushion zone & boundary
  ctxP.strokeStyle = '#1f2b42'; ctxP.lineWidth = 1;
  ctxP.strokeRect(ox + 0.075 * size, oy + 0.075 * size, size * 0.85, size * 0.85);
  ctxP.strokeStyle = '#3b4d70'; ctxP.lineWidth = 2;
  ctxP.strokeRect(ox, oy, size, size);

  // Swim trail
  ctxP.beginPath();
  for (let i = Math.max(0, fIdx - 45); i <= fIdx; i++) {
    const tf = curM.frames[i];
    if (i === Math.max(0, fIdx - 45)) ctxP.moveTo(toX(tf.x), toY(tf.y));
    else ctxP.lineTo(toX(tf.x), toY(tf.y));
  }
  ctxP.strokeStyle = 'rgba(56,189,248,0.35)'; ctxP.lineWidth = 2; ctxP.stroke();

  // 6 blobs (0..2 Class A, 3..5 Class B)
  const pol = f.s0_val * f.u_flip;
  for (let m = 0; m < 6; m++) {
    const isFood = (m < 3) ? (pol >= 0) : (pol < 0);
    const bx = toX(f.cx[m]), by = toY(f.cy[m]);
    const r = 10 + 14 * f.E[m];
    ctxP.beginPath(); ctxP.arc(bx, by, r, 0, Math.PI * 2);
    ctxP.fillStyle = isFood ? `rgba(52,211,153,${0.25 + 0.55 * f.E[m]})` : `rgba(251,113,133,${0.25 + 0.55 * f.E[m]})`;
    ctxP.fill();
    ctxP.strokeStyle = isFood ? '#34d399' : '#fb7185'; ctxP.lineWidth = 1.5; ctxP.stroke();
  }

  // Fish triangle + mouth
  const fx = toX(f.x), fy = toY(f.y);
  const cs = Math.cos(f.th), sn = Math.sin(f.th);
  const mx = toX(f.x + 0.14 * cs), my = toY(f.y + 0.14 * sn);
  ctxP.save(); ctxP.translate(fx, fy); ctxP.rotate(-f.th);
  ctxP.beginPath(); ctxP.moveTo(14, 0); ctxP.lineTo(-10, -8); ctxP.lineTo(-10, 8); ctxP.closePath();
  ctxP.fillStyle = '#38bdf8'; ctxP.fill();
  ctxP.restore();
  ctxP.beginPath(); ctxP.arc(mx, my, 4, 0, Math.PI * 2);
  ctxP.fillStyle = '#facc15'; ctxP.fill();

  document.getElementById('lblPond').textContent = `极性 s_val=${pol >= 0 ? '+1 (绿A食/红B毒)' : '-1 (绿B食/红A毒)'}`;
  document.getElementById('stS').textContent = `${f.s.toFixed(3)}`;
  document.getElementById('stGB').textContent = `+${f.gg.toFixed(2)} / -${f.gb.toFixed(2)}`;
  document.getElementById('stDH').textContent = `${f.dh >= 0 ? '+' : ''}${f.dh.toFixed(5)}`;
  document.getElementById('stMot').textContent = f.mot.map(v => v.toFixed(2)).join(' ');
}

function proj(x, y, z, W, H) {
  const cx = x - 0.5, cy = y - 0.5, cz = z - 0.5;
  const cyw = Math.cos(yaw), syw = Math.sin(yaw);
  const cph = Math.cos(pitch), sph = Math.sin(pitch);
  const x1 = cx * cyw - cz * syw, z1 = cx * syw + cz * cyw;
  const y2 = cy * cph - z1 * sph, z2 = cy * sph + z1 * cph;
  const sc = 360 / (1.8 + z2);
  return [W / 2 + x1 * sc, H / 2 - y2 * sc, z2];
}

function drawBrain() {
  const f = curM.frames[fIdx];
  const W = cvBrain.width, H = cvBrain.height;
  ctxB.fillStyle = '#070b12'; ctxB.fillRect(0, 0, W, H);
  // Box wireframe
  const corners = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]].map(c => proj(c[0], c[1], c[2], W, H));
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctxB.strokeStyle = '#24324a'; ctxB.lineWidth = 1;
  edges.forEach(([a, b]) => { ctxB.beginPath(); ctxB.moveTo(corners[a][0], corners[a][1]); ctxB.lineTo(corners[b][0], corners[b][1]); ctxB.stroke(); });

  const pts = [];
  let maxAbs = 1e-4;
  for (let i = 0; i < 512; i++) {
    if (showCh0) maxAbs = Math.max(maxAbs, Math.abs(f.c0[i]));
    if (showCh1) maxAbs = Math.max(maxAbs, Math.abs(f.c1[i]));
  }
  for (let ix = 0; ix < 8; ix++) {
    for (let iy = 0; iy < 8; iy++) {
      for (let iz = 0; iz < 8; iz++) {
        if (sliceZ >= 0 && iz !== sliceZ) continue;
        const idx = (ix * 8 + iy) * 8 + iz;
        const v0 = showCh0 ? f.c0[idx] / maxAbs : 0;
        const v1 = showCh1 ? f.c1[idx] / maxAbs : 0;
        const mag = Math.max(Math.abs(v0), Math.abs(v1));
        if (mag < 0.08 && sliceZ < 0) continue;
        const p = proj((ix + 0.5) / 8, (iy + 0.5) / 8, (iz + 0.5) / 8, W, H);
        pts.push({ x: p[0], y: p[1], z: p[2], v0, v1, mag });
      }
    }
  }
  pts.sort((a, b) => b.z - a.z);
  pts.forEach(pt => {
    const r = sliceZ >= 0 ? 11 : 4 + 8 * Math.min(1, pt.mag);
    const use0 = Math.abs(pt.v0) >= Math.abs(pt.v1);
    const col = use0 ? (pt.v0 >= 0 ? '56,189,248' : '99,102,241') : (pt.v1 >= 0 ? '245,158,11' : '251,113,133');
    const a = sliceZ >= 0 ? Math.min(0.85, 0.12 + 0.75 * pt.mag) : Math.min(0.85, 0.15 + 0.7 * pt.mag);
    ctxB.beginPath(); ctxB.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctxB.fillStyle = `rgba(${col},${a.toFixed(3)})`; ctxB.fill();
  });
  document.getElementById('lblBrain').textContent = `C0(青/靛) + C1(橙/红) | 帧 ${fIdx+1}/${curM.frames.length}`;
}

function drawWave() {
  const W = cvWave.width, H = cvWave.height;
  ctxW.fillStyle = '#070b12'; ctxW.fillRect(0, 0, W, H);
  const n = curM.frames.length;
  if (n < 2) return;
  const maxC = Math.max(1e-4, ...curM.c0_means.map(Math.abs), ...curM.c1_means.map(Math.abs));
  function plot(arr, norm, col) {
    ctxW.beginPath();
    arr.forEach((v, i) => {
      const px = (i / (n - 1)) * (W - 20) + 10;
      const py = H * 0.5 - (v / norm) * (H * 0.38);
      if (i === 0) ctxW.moveTo(px, py); else ctxW.lineTo(px, py);
    });
    ctxW.strokeStyle = col; ctxW.lineWidth = 1.6; ctxW.stroke();
  }
  plot(curM.frames.map(f => f.s - 0.5), 0.55, '#34d399');
  plot(curM.c0_means, maxC, '#38bdf8');
  plot(curM.c1_means, maxC, '#f59e0b');
  const cx = (fIdx / (n - 1)) * (W - 20) + 10;
  ctxW.strokeStyle = 'rgba(255,255,255,0.5)'; ctxW.beginPath(); ctxW.moveTo(cx, 0); ctxW.lineTo(cx, H); ctxW.stroke();
}

function draw() {
  const f = curM.frames[fIdx];
  lblTick.textContent = `t=${f.t}`;
  rngFrame.value = fIdx;
  drawPond(); drawBrain(); drawWave();
}

syncModel(0); draw();
setInterval(() => {
  if (!playing || curM.frames.length < 2) return;
  fIdx = (fIdx + 1) % curM.frames.length;
  draw();
}, 90);
</script>
</body>
</html>
"""


def build_t5_workbench_html(
    *,
    out_path: Path,
    smoke_preview: bool = False,
    runs_dir: Path | None = None,
) -> Path:
    models = collect_t5_workbench_models(smoke_preview=smoke_preview, runs_dir=runs_dir)
    html = _HTML_TEMPLATE.replace("__MODELS_JSON__", json.dumps(models, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T5 Dual-Screen Offline HTML Workbench")
    parser.add_argument("--smoke-preview", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=str(_LAB_DIR / "runs_t5"))
    parser.add_argument("--out", type=str, default=str(_LAB_DIR / "workbench" / "t5_workbench.html"))
    args = parser.parse_args()

    out = build_t5_workbench_html(
        out_path=Path(args.out),
        smoke_preview=bool(args.smoke_preview),
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
    )
    print(f"T5 WORKBENCH WRITTEN: {out} ({out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
