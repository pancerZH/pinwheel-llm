"""Generate a self-contained single-file HTML Canvas replay viewer (plus optional ASCII debug view) for 《进化》.

Usage:
    # Preview Teacher episodes right now:
    .venv/bin/python scripts/evolution_replay.py --teacher --episodes 6 --steps 160 --out runs/evo19a/teacher_replay.html
    # Or convert an existing episodes JSON file produced by scripts/evolution_eval.py:
    .venv/bin/python scripts/evolution_replay.py --from_json runs/evo19a/rollouts.json --out runs/evo19a/replay.html
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pinwheel import evolution as evo

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1419; --panel: #171f27; --border: #26323e; --text: #e6edf3; --muted: #8b9bb0;
    --accent: #4fd1c5; --warn: #f6ad55; --danger: #fc8181;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  .wrap { max-width: 1240px; margin: 0 auto; }
  header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
  h1 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: 0.3px; }
  .sub { color: var(--muted); font-size: 13px; }
  .controls {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 14px; margin-bottom: 14px;
  }
  button, select {
    background: #212c38; color: var(--text); border: 1px solid #334354; border-radius: 7px;
    padding: 6px 11px; font-size: 13px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.primary { background: #1e4d4b; border-color: var(--accent); color: #e6fffa; }
  input[type="range"] { accent-color: var(--accent); }
  .main { display: grid; grid-template-columns: 1fr 330px; gap: 14px; align-items: start; }
  @media (max-width: 880px) { .main { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px;
  }
  .card h2 { margin: 0 0 8px 0; font-size: 14px; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; }
  canvas { display: block; border-radius: 6px; background: #0b1015; image-rendering: pixelated; max-width: 100%; height: auto; }
  .stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; font-size: 13px; }
  .stat { background: #111820; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .stat .k { color: var(--muted); font-size: 11px; }
  .stat .v { font-size: 16px; font-weight: 650; margin-top: 2px; }
  .bar { height: 7px; background: #22303c; border-radius: 99px; overflow: hidden; margin-top: 6px; }
  .bar > div { height: 100%; background: linear-gradient(90deg, #f6ad55, #4fd1c5); transition: width 0.1s; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px 14px; margin-top: 12px; font-size: 12px; color: var(--muted); }
  .lg { display: inline-flex; align-items: center; gap: 6px; }
  .sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
  .badge { padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 600; }
  .ok { background: #163d34; color: #68d391; }
  .bad { background: #4a1c24; color: #fc8181; }
  .evo-banner {
    display: none; align-items: center; justify-content: space-between; gap: 10px;
    background: #132230; border: 1px solid #2b4c65; border-radius: 9px;
    padding: 9px 14px; margin-bottom: 12px; font-size: 13px;
  }
  .evo-banner.show { display: flex; flex-wrap: wrap; }
  .evo-event { color: #fde047; font-weight: 650; }
  .evo-pill { background: #1e3a5f; color: #7dd3fc; padding: 3px 9px; border-radius: 99px; font-weight: 650; font-size: 12px; }
  .evo-pill.active { background: #164e3f; color: #6ee7b7; border: 1px solid #34d399; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>__TITLE__</h1>
    <div class="sub" id="meta"></div>
  </header>

  <div class="controls">
    <select id="epSel"></select>
    <button id="playBtn" class="primary">暂停</button>
    <button id="prevBtn">上一步</button>
    <button id="nextBtn">下一步</button>
    <button id="resetBtn">重播</button>
    <label style="font-size:13px;color:var(--muted)">步数
      <input id="stepSlider" type="range" min="0" max="0" value="0" style="width:180px;vertical-align:middle" />
    </label>
    <label style="font-size:13px;color:var(--muted)">速度
      <select id="fpsSel">
        <option value="3">3 fps</option>
        <option value="6" selected>6 fps</option>
        <option value="12">12 fps</option>
        <option value="24">24 fps</option>
      </select>
    </label>
  </div>

  <div id="evoBanner" class="evo-banner">
    <div><span id="evoStage" style="font-weight:650"></span> <span id="evoEvent" class="evo-event" style="margin-left:10px"></span></div>
    <div style="display:flex;gap:8px;align-items:center">
      <span id="evoHeads" class="evo-pill" style="display:none">外扩头: 0</span>
      <span id="evoNeurons" class="evo-pill">外扩神经元: 0</span>
      <span id="evoRewinds" class="evo-pill">死亡倒带: 0</span>
    </div>
  </div>

  <div class="main">
    <div class="card">
      <h2><span id="worldTitle">沙盒大世界 (虚线框为草履虫 9×9 视野)</span><span id="epBadge"></span></h2>
      <canvas id="worldCv" width="700" height="700"></canvas>
      <div class="legend">
        <span class="lg"><span class="sw" style="background:#38bdf8;border-radius:50%"></span>@ 草履虫</span>
        <span class="lg"><span class="sw" style="background:#4ade80;border-radius:50%"></span>* 食物</span>
        <span class="lg"><span class="sw" style="background:#ef4444"></span>P 捕食者</span>
        <span class="lg"><span class="sw" style="background:#f97316"></span>^ 尖刺</span>
        <span class="lg"><span class="sw" style="background:#2d6a4f"></span>~ 窄缝(P禁入)</span>
        <span class="lg"><span class="sw" style="background:#c084fc"></span>&amp; 蘑菇(无害)</span>
        <span class="lg"><span class="sw" style="background:#eab308"></span>B 甲虫(无害)</span>
        <span class="lg"><span class="sw" style="background:#94a3b8"></span>W 大兽(无害)</span>
        <span class="lg"><span class="sw" style="background:#334155"></span># 墙</span>
        <span class="lg"><span class="sw" style="background:#05070a;border:1px solid #334155"></span>? 黑夜迷雾</span>
      </div>
    </div>

    <div class="card">
      <h2><span>模型看到的 9×9 视野</span><span id="actBadge"></span></h2>
      <canvas id="viewCv" width="297" height="297"></canvas>
      <div class="stats">
        <div class="stat"><div class="k">步数 / 总步数</div><div class="v" id="stStep">0</div></div>
        <div class="stat"><div class="k">吃到食物</div><div class="v" id="stFood">0</div></div>
        <div class="stat" style="grid-column:span 2">
          <div class="k">能量 (Energy)</div>
          <div class="v" id="stEnergy">0</div>
          <div class="bar"><div id="energyBar" style="width:100%"></div></div>
        </div>
        <div class="stat"><div class="k">动作 / Teacher 最优</div><div class="v" id="stAct">-</div></div>
        <div class="stat"><div class="k">本局最优一致率</div><div class="v" id="stOpt">-</div></div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const epSel = document.getElementById("epSel");
const playBtn = document.getElementById("playBtn");
const prevBtn = document.getElementById("prevBtn");
const nextBtn = document.getElementById("nextBtn");
const resetBtn = document.getElementById("resetBtn");
const stepSlider = document.getElementById("stepSlider");
const fpsSel = document.getElementById("fpsSel");
const worldCv = document.getElementById("worldCv");
const viewCv = document.getElementById("viewCv");
const wCtx = worldCv.getContext("2d");
const vCtx = viewCv.getContext("2d");

let epIdx = 0, frameIdx = 0, playing = true, timer = null;

function initSelect() {
  epSel.innerHTML = "";
  DATA.episodes.forEach((ep, i) => {
    const o = document.createElement("option");
    const mode = ep.fog_radius ? `黑夜 r=${ep.fog_radius}` : "白天";
    const end = ep.alive ? "存活" : `死亡(${ep.death_cause})`;
    o.value = i;
    o.textContent = `#${i+1} ${ep.label || ""} [${mode}] ${ep.steps}步 吃${ep.food_eaten} ${end}`;
    epSel.appendChild(o);
  });
  document.getElementById("meta").textContent = DATA.subtitle || "";
}

function drawCell(ctx, ch, x, y, s) {
  // Floor
  ctx.fillStyle = ch === "?" ? "#05070a" : (ch === "#" ? "#2c3847" : "#111a22");
  ctx.fillRect(x, y, s, s);
  ctx.strokeStyle = "#17222d";
  ctx.lineWidth = 0.7;
  ctx.strokeRect(x, y, s, s);

  const cx = x + s / 2, cy = y + s / 2;
  if (ch === "#") {
    ctx.fillStyle = "#3a4a5e";
    ctx.fillRect(x + 2, y + 2, s - 4, s - 4);
  } else if (ch === "~") {
    ctx.fillStyle = "#1b4332";
    ctx.fillRect(x + 1, y + 1, s - 2, s - 2);
    ctx.strokeStyle = "#52b788";
    ctx.lineWidth = Math.max(1.5, s * 0.08);
    ctx.beginPath();
    ctx.moveTo(x + s*0.2, cy - s*0.14); ctx.quadraticCurveTo(cx, cy - s*0.32, x + s*0.8, cy - s*0.14);
    ctx.moveTo(x + s*0.2, cy + s*0.18); ctx.quadraticCurveTo(cx, cy, x + s*0.8, cy + s*0.18);
    ctx.stroke();
  } else if (ch === "*") {
    ctx.fillStyle = "#4ade80";
    ctx.beginPath(); ctx.arc(cx, cy, s * 0.28, 0, Math.PI * 2); ctx.fill();
  } else if (ch === "^") {
    ctx.fillStyle = "#f97316";
    ctx.beginPath();
    ctx.moveTo(cx, y + s * 0.16); ctx.lineTo(x + s * 0.84, y + s * 0.84); ctx.lineTo(x + s * 0.16, y + s * 0.84);
    ctx.closePath(); ctx.fill();
  } else if (ch === "&") {
    ctx.fillStyle = "#c084fc";
    ctx.beginPath(); ctx.arc(cx, cy - s*0.06, s * 0.28, Math.PI, 0); ctx.fill();
    ctx.fillStyle = "#e9d5ff";
    ctx.fillRect(cx - s*0.09, cy - s*0.06, s*0.18, s*0.32);
  } else if (ch === "B") {
    ctx.fillStyle = "#eab308";
    ctx.beginPath(); ctx.ellipse(cx, cy, s*0.28, s*0.21, 0, 0, Math.PI*2); ctx.fill();
  } else if (ch === "W") {
    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(x + s*0.18, y + s*0.22, s*0.64, s*0.56);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(x + s*0.28, y + s*0.34, s*0.12, s*0.12);
    ctx.fillRect(x + s*0.60, y + s*0.34, s*0.12, s*0.12);
  } else if (ch === "P") {
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(cx, y + s*0.12); ctx.lineTo(x + s*0.88, cy); ctx.lineTo(cx, y + s*0.88); ctx.lineTo(x + s*0.12, cy);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillRect(cx - s*0.16, cy - s*0.1, s*0.1, s*0.1);
    ctx.fillRect(cx + s*0.06, cy - s*0.1, s*0.1, s*0.1);
  } else if (ch === "@") {
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath(); ctx.ellipse(cx, cy, s*0.36, s*0.28, -0.35, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#e0f2fe";
    ctx.beginPath(); ctx.arc(cx + s*0.08, cy - s*0.06, s*0.1, 0, Math.PI*2); ctx.fill();
  } else if (ch === "?") {
    ctx.fillStyle = "#1e293b";
    ctx.font = `${Math.floor(s*0.42)}px monospace`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("?", cx, cy);
  }
}

function render() {
  const ep = DATA.episodes[epIdx];
  const f = ep.frames[frameIdx];
  const ms = ep.map_size;
  document.getElementById("worldTitle").textContent = `沙盒大世界 (${ms}×${ms}，虚线框为草履虫 9×9 视野)`;
  const ws = worldCv.width / ms;
  wCtx.clearRect(0, 0, worldCv.width, worldCv.height);
  for (let r = 0; r < ms; r++) {
    for (let c = 0; c < ms; c++) {
      drawCell(wCtx, f.full[r][c], c * ws, r * ws, ws);
    }
  }
  // Highlight 9x9 view box around self_pos so '@' stands out clearly on large 50x50+ maps
  const [sr, sc] = f.self_pos;
  const isRewind = f.event && f.event.includes("倒带");
  wCtx.save();
  wCtx.fillStyle = isRewind ? "rgba(239, 68, 68, 0.22)" : (ep.fog_radius ? "rgba(246, 173, 85, 0.08)" : "rgba(79, 209, 197, 0.08)");
  wCtx.fillRect((sc - 4) * ws, (sr - 4) * ws, 9 * ws, 9 * ws);
  wCtx.strokeStyle = isRewind ? "#ef4444" : (ep.fog_radius ? "#f6ad55" : "#4fd1c5");
  wCtx.lineWidth = isRewind ? 3.2 : 2.2;
  wCtx.setLineDash([5, 4]);
  wCtx.strokeRect((sc - 4) * ws, (sr - 4) * ws, 9 * ws, 9 * ws);
  wCtx.restore();

  // Evolution timeline banner (when present)
  const banner = document.getElementById("evoBanner");
  if (f.stage !== undefined) {
    banner.classList.add("show");
    document.getElementById("evoStage").textContent = f.stage || "";
    document.getElementById("evoEvent").textContent = f.event || "";
    const hp = document.getElementById("evoHeads");
    if (f.heads !== undefined) {
      hp.style.display = "inline-block";
      hp.textContent = `外扩头: ${f.heads}`;
      hp.className = (f.heads && f.heads !== "0") ? "evo-pill active" : "evo-pill";
    } else {
      hp.style.display = "none";
    }
    const np = document.getElementById("evoNeurons");
    const nVal = f.neurons || 0;
    np.textContent = `外扩神经元: ${nVal}`;
    np.className = nVal > 0 ? "evo-pill active" : "evo-pill";
    document.getElementById("evoRewinds").textContent = `死亡倒带: ${f.rewinds || 0}`;
  } else {
    banner.classList.remove("show");
  }

  // Draw 9x9 egocentric view (center cell shows true underlying terrain; draw creature overlay on top)
  const vs = viewCv.width / 9;
  vCtx.clearRect(0, 0, viewCv.width, viewCv.height);
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      drawCell(vCtx, f.view[r][c], c * vs, r * vs, vs);
    }
  }
  // Draw semi-transparent creature marker at center (4,4) without hiding underlying terrain like '~'
  const ccx = 4.5 * vs, ccy = 4.5 * vs;
  vCtx.save();
  vCtx.strokeStyle = "#38bdf8";
  vCtx.fillStyle = "rgba(56, 189, 248, 0.45)";
  vCtx.lineWidth = 2.5;
  vCtx.beginPath(); vCtx.ellipse(ccx, ccy, vs*0.36, vs*0.28, -0.35, 0, Math.PI*2); vCtx.fill(); vCtx.stroke();
  vCtx.fillStyle = "#e0f2fe";
  vCtx.beginPath(); vCtx.arc(ccx + vs*0.08, ccy - vs*0.06, vs*0.09, 0, Math.PI*2); vCtx.fill();
  vCtx.restore();
  // Draw chosen action arrow on 9x9 view
  if (f.action && f.action !== "S") {
    const d = {U:[-1,0], D:[1,0], L:[0,-1], R:[0,1]}[f.action];
    const x1 = 4.5 * vs, y1 = 4.5 * vs, x2 = (4.5 + d[1]*0.9) * vs, y2 = (4.5 + d[0]*0.9) * vs;
    vCtx.strokeStyle = "#fde047"; vCtx.lineWidth = 3;
    vCtx.beginPath(); vCtx.moveTo(x1, y1); vCtx.lineTo(x2, y2); vCtx.stroke();
  }

  // Stats
  stepSlider.max = ep.frames.length - 1;
  stepSlider.value = frameIdx;
  document.getElementById("stStep").textContent = `${f.t} / ${ep.steps}`;
  document.getElementById("stFood").textContent = f.food_eaten;
  document.getElementById("stEnergy").textContent = `${f.energy} / ${ep.max_energy}`;
  document.getElementById("energyBar").style.width = `${Math.max(0, Math.min(100, (f.energy / ep.max_energy) * 100))}%`;
  document.getElementById("stOpt").textContent = `${(ep.opt_acc * 100).toFixed(1)}%`;

  const hTag = f.heading ? `朝向${f.heading} → ` : "";
  const actText = f.action ? `${hTag}${f.action} (${(f.optimal || []).join("/")})` : (f.death_cause ? `死亡: ${f.death_cause}` : "结束");
  document.getElementById("stAct").textContent = actText;

  const isOpt = f.action && f.optimal && f.optimal.includes(f.action);
  const actBadge = document.getElementById("actBadge");
  if (!f.action) {
    actBadge.innerHTML = f.death_cause ? `<span class="badge bad">💀 ${f.death_cause}</span>` : `<span class="badge ok">完成</span>`;
  } else {
    actBadge.innerHTML = isOpt ? `<span class="badge ok">最优</span>` : `<span class="badge bad">偏离</span>`;
  }
  document.getElementById("epBadge").innerHTML = ep.alive
    ? `<span class="badge ok">存活 ${ep.steps} 步</span>`
    : `<span class="badge bad">死亡: ${ep.death_cause}</span>`;
}

function restartTimer() {
  if (timer) clearInterval(timer);
  if (!playing) return;
  const ms = Math.round(1000 / Number(fpsSel.value));
  timer = setInterval(() => {
    const ep = DATA.episodes[epIdx];
    if (frameIdx < ep.frames.length - 1) {
      frameIdx++;
      render();
    } else {
      playing = false;
      playBtn.textContent = "播放";
      clearInterval(timer);
    }
  }, ms);
}

epSel.onchange = () => { epIdx = Number(epSel.value); frameIdx = 0; render(); };
playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "暂停" : "播放"; restartTimer(); };
prevBtn.onclick = () => { playing = false; playBtn.textContent = "播放"; restartTimer(); frameIdx = Math.max(0, frameIdx - 1); render(); };
nextBtn.onclick = () => { playing = false; playBtn.textContent = "播放"; restartTimer(); frameIdx = Math.min(DATA.episodes[epIdx].frames.length - 1, frameIdx + 1); render(); };
resetBtn.onclick = () => { frameIdx = 0; playing = true; playBtn.textContent = "暂停"; render(); restartTimer(); };
stepSlider.oninput = () => { playing = false; playBtn.textContent = "播放"; restartTimer(); frameIdx = Number(stepSlider.value); render(); };
fpsSel.onchange = () => restartTimer();

initSelect();
render();
restartTimer();
</script>
</body>
</html>
"""


def write_replay_html(episodes: list[dict], out_path: Path, title: str = "《进化》沙盒回放", subtitle: str = "") -> None:
    payload = {"subtitle": subtitle, "episodes": episodes}
    html = (
        HTML_TEMPLATE.replace("__TITLE__", title)
        .replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def print_ascii_frame(ep: dict, step_idx: int = 0) -> None:
    f = ep["frames"][step_idx]
    print(f"=== seed={ep['seed']} t={f['t']} energy={f['energy']} food={f['food_eaten']} act={f['action']} opt={f['optimal']} ===")
    for row in f["view"]:
        print("  " + row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", action="store_true", help="Run epoch-0 paramecium teacher episodes")
    p.add_argument("--from_json", type=Path, help="Build HTML from an existing episodes JSON file")
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=30_000_000)
    p.add_argument("--out", type=Path, default=Path("runs/evo19a/teacher_replay.html"))
    p.add_argument("--title", default="《进化》Epoch-0 草履虫沙盒回放")
    p.add_argument("--ascii", action="store_true", help="Also print the first frame of episode 0 in terminal")
    a = p.parse_args()

    if a.from_json:
        raw = json.loads(a.from_json.read_text(encoding="utf-8"))
        episodes = raw["episodes"] if isinstance(raw, dict) else raw
        subtitle = raw.get("subtitle", "") if isinstance(raw, dict) else ""
    else:
        episodes = []
        for i in range(a.episodes):
            fog = None if i < max(1, a.episodes - 2) else evo.FOG_RADII[i % len(evo.FOG_RADII)]
            rules = replace(evo.EPOCH0_RULES, fog_radius=fog)
            rng_p = np.random.default_rng(a.seed + 1000 + i)
            ep = evo.run_episode(
                lambda v, h, r=rng_p: evo.paramecium_teacher(v, r, h),
                seed=a.seed + i,
                max_steps=a.steps,
                rules=rules,
                record_frames=True,
            )
            ep["label"] = "Teacher"
            episodes.append(ep)
        subtitle = f"Teacher baseline · {len(episodes)} episodes (daylight + night fog)"

    write_replay_html(episodes, a.out, title=a.title, subtitle=subtitle)
    print(f"wrote HTML replay ({len(episodes)} episodes) to {a.out}")
    if a.ascii and episodes:
        print_ascii_frame(episodes[0], 0)


if __name__ == "__main__":
    main()
