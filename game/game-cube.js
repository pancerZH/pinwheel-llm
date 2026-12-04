// 3D Rubik's Cube (CFOP 8-stage) module for Pinwheel Game (1:1 port of pinwheel/cube.py)

const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const FACE_COLORS = ['Y', 'R', 'G', 'W', 'O', 'B'];
export const SOLVED = FACE_COLORS.map((c) => c.repeat(9)).join('');
const STAGES = ['Cross-1', 'Cross-2', 'F2L-1', 'F2L-2', 'F2L-3', 'F2L-4', 'OLL', 'PLL'];
const QUESTION = 'Next stage?';
const MAX_NEW_TOKENS = 48;
const MAX_AUTO_CALLS = 15;

const FACE_SPECS = {
  U: { n: [0, 1, 0],  r: [0, 0, 1],  c: [1, 0, 0] },
  R: { n: [1, 0, 0],  r: [0, -1, 0], c: [0, 0, -1] },
  F: { n: [0, 0, 1],  r: [0, -1, 0], c: [1, 0, 0] },
  D: { n: [0, -1, 0], r: [0, 0, -1], c: [1, 0, 0] },
  L: { n: [-1, 0, 0], r: [0, -1, 0], c: [0, 0, 1] },
  B: { n: [0, 0, -1], r: [0, -1, 0], c: [-1, 0, 0] },
};

const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale3 = (v, s) => [v[0] * s, v[1] * s, v[2] * s];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const rotCw = (v, axis) => add3(scale3(axis, dot3(v, axis)), cross3(v, axis));
const keyOf = (pos, norm) => `${pos[0]},${pos[1]},${pos[2]}|${norm[0]},${norm[1]},${norm[2]}`;

const STICKER_COORDS = [];
const COORD_TO_IDX = new Map();
export const MOVE_PERMS = {};

(function buildGeometry() {
  for (const face of FACES) {
    const { n, r: rv, c: cv } = FACE_SPECS[face];
    for (const r of [-1, 0, 1]) {
      for (const c of [-1, 0, 1]) {
        const pos = add3(add3(n, scale3(rv, r)), scale3(cv, c));
        const idx = STICKER_COORDS.length;
        STICKER_COORDS.push({ pos, norm: n, face, r, c });
        COORD_TO_IDX.set(keyOf(pos, n), idx);
      }
    }
  }
  const basePerms = {};
  for (const face of FACES) {
    const n = FACE_SPECS[face].n;
    const perm = Array.from({ length: 54 }, (_, i) => i);
    for (let src = 0; src < 54; src++) {
      const { pos, norm } = STICKER_COORDS[src];
      if (dot3(pos, n) === 1) {
        const dst = COORD_TO_IDX.get(keyOf(rotCw(pos, n), rotCw(norm, n)));
        perm[dst] = src;
      }
    }
    basePerms[face] = perm;
  }
  const compose = (p1, p2) => Array.from({ length: 54 }, (_, i) => p1[p2[i]]);
  for (const face of FACES) {
    const p1 = basePerms[face];
    const p2 = compose(p1, p1);
    const p3 = compose(p2, p1);
    MOVE_PERMS[face] = p1;
    MOVE_PERMS[`${face}2`] = p2;
    MOVE_PERMS[`${face}'`] = p3;
  }
})();

const idx = (face, r, c) => FACES.indexOf(face) * 9 + r * 3 + c;
const EDGE_SLOTS = [
  [idx('D', 0, 1), idx('F', 2, 1)], [idx('D', 1, 2), idx('R', 2, 1)],
  [idx('D', 2, 1), idx('B', 2, 1)], [idx('D', 1, 0), idx('L', 2, 1)],
  [idx('F', 1, 2), idx('R', 1, 0)], [idx('F', 1, 0), idx('L', 1, 2)],
  [idx('B', 1, 2), idx('L', 1, 0)], [idx('B', 1, 0), idx('R', 1, 2)],
  [idx('U', 2, 1), idx('F', 0, 1)], [idx('U', 1, 2), idx('R', 0, 1)],
  [idx('U', 0, 1), idx('B', 0, 1)], [idx('U', 1, 0), idx('L', 0, 1)],
];
const CORNER_SLOTS = [
  [idx('D', 0, 2), idx('R', 2, 0), idx('F', 2, 2)], [idx('D', 0, 0), idx('F', 2, 0), idx('L', 2, 2)],
  [idx('D', 2, 0), idx('L', 2, 0), idx('B', 2, 2)], [idx('D', 2, 2), idx('B', 2, 0), idx('R', 2, 2)],
  [idx('U', 2, 2), idx('F', 0, 2), idx('R', 0, 0)], [idx('U', 2, 0), idx('L', 0, 2), idx('F', 0, 0)],
  [idx('U', 0, 0), idx('B', 0, 2), idx('L', 0, 0)], [idx('U', 0, 2), idx('R', 0, 2), idx('B', 0, 0)],
];
const EDGE_COLORS = EDGE_SLOTS.map(([a, b]) => [SOLVED[a], SOLVED[b]]);
const CORNER_COLORS = CORNER_SLOTS.map(([a, b, c]) => [SOLVED[a], SOLVED[b], SOLVED[c]]);

export function applyMoveState(st, move) {
  const p = MOVE_PERMS[move];
  let out = '';
  for (let i = 0; i < 54; i++) out += st[p[i]];
  return out;
}

function isCross1Solved(st) {
  for (let i = 0; i < 2; i++) {
    const [a, b] = EDGE_SLOTS[i];
    if (st[a] !== SOLVED[a] || st[b] !== SOLVED[b]) return false;
  }
  return true;
}

function isCrossSolved(st) {
  for (let i = 0; i < 4; i++) {
    const [a, b] = EDGE_SLOTS[i];
    if (st[a] !== SOLVED[a] || st[b] !== SOLVED[b]) return false;
  }
  return true;
}

function isF2LSlotSolved(st, slot) {
  const [ca, cb, cc] = CORNER_SLOTS[slot];
  const [ea, eb] = EDGE_SLOTS[4 + slot];
  return st[ca] === SOLVED[ca] && st[cb] === SOLVED[cb] && st[cc] === SOLVED[cc] && st[ea] === SOLVED[ea] && st[eb] === SOLVED[eb];
}

export function currentStage(st) {
  if (!isCross1Solved(st)) return 'Cross-1';
  if (!isCrossSolved(st)) return 'Cross-2';
  for (let s = 0; s < 4; s++) if (!isF2LSlotSolved(st, s)) return `F2L-${s + 1}`;
  if (st.slice(0, 9) !== 'YYYYYYYYY') return 'OLL';
  if (st !== SOLVED) return 'PLL';
  return null;
}

function stageRank(stage) {
  return stage === null ? STAGES.length : STAGES.indexOf(stage);
}

function permParity(perm) {
  const seen = new Array(perm.length).fill(false);
  let parity = 0;
  for (let i = 0; i < perm.length; i++) {
    if (!seen[i]) {
      let j = i, len = 0;
      while (!seen[j]) { seen[j] = true; j = perm[j]; len++; }
      parity ^= (len - 1) & 1;
    }
  }
  return parity;
}

function shuffleInPlace(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

function randomState() {
  for (let attempt = 0; attempt < 8; attempt++) {
    const cp = [0, 1, 2, 3, 4, 5, 6, 7];
    const ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    shuffleInPlace(cp);
    shuffleInPlace(ep);
    if (permParity(cp) !== permParity(ep)) [ep[0], ep[1]] = [ep[1], ep[0]];
    const co = Array.from({ length: 7 }, () => Math.floor(Math.random() * 3));
    co.push((3 - (co.reduce((a, b) => a + b, 0) % 3)) % 3);
    const eo = Array.from({ length: 11 }, () => Math.floor(Math.random() * 2));
    eo.push(eo.reduce((a, b) => a + b, 0) % 2);
    const stickers = SOLVED.split('');
    for (let slot = 0; slot < 8; slot++) {
      const [a, b, c] = CORNER_SLOTS[slot];
      const cols = CORNER_COLORS[cp[slot]];
      const o = co[slot];
      stickers[a] = cols[(3 - o) % 3];
      stickers[b] = cols[(4 - o) % 3];
      stickers[c] = cols[(5 - o) % 3];
    }
    for (let slot = 0; slot < 12; slot++) {
      const [a, b] = EDGE_SLOTS[slot];
      const [c0, c1] = EDGE_COLORS[ep[slot]];
      if (eo[slot] === 0) { stickers[a] = c0; stickers[b] = c1; }
      else { stickers[a] = c1; stickers[b] = c0; }
    }
    const res = stickers.join('');
    if (res !== SOLVED) return res;
  }
  return applyMoveState(SOLVED, 'R');
}

export function stateText(st) {
  return FACES.map((face, fi) => `${face}: ${st.slice(fi * 9, (fi + 1) * 9).split('').join(' ')}`).join('\n');
}

export function parseAnswer(raw) {
  const text = raw.replace(/<\|end\|>[\s\S]*$/, '').trim();
  const ci = text.indexOf(':');
  if (ci < 0) return { stage: null, moves: null, text };
  const stage = text.slice(0, ci).trim();
  if (!STAGES.includes(stage)) return { stage: null, moves: null, text };
  const moves = text.slice(ci + 1).trim().split(/\s+/).filter(Boolean);
  if (!moves.length || !moves.every((m) => Object.prototype.hasOwnProperty.call(MOVE_PERMS, m))) {
    return { stage, moves: null, text };
  }
  return { stage, moves, text };
}

const ICON_SVG = `<svg viewBox="0 0 64 64" aria-hidden="true">
  <rect width="64" height="64" rx="14" fill="#1a1715"/>
  <polygon points="32,11 52,21.5 32,32 12,21.5" fill="#f2c938"/>
  <polygon points="12,21.5 32,32 32,53 12,42.5" fill="#1f9d55"/>
  <polygon points="52,21.5 32,32 32,53 52,42.5" fill="#d63638"/>
  <path d="M32,11 L52,21.5 L52,42.5 L32,53 L12,42.5 L12,21.5 Z M32,32 L32,53 M32,32 L12,21.5 M32,32 L52,21.5" fill="none" stroke="#1a1715" stroke-width="2.2" stroke-linejoin="round"/>
</svg>`;

const I18N = {
  zh: {
    cur_stage: '当前阶段', moves: '步数', calls: '阶段调用', solved_cnt: '已还原',
    solved_label: '已还原', drag_hint: '拖拽自由旋转 3D 视角',
    view_top: '标准', view_bottom: '看白底',
    solved_title: '魔方已还原', dismiss_overlay: '确定', play_again: '再打乱一盘',
    auto_solve: '自动还原', pause: '暂停', step_stage: '解一阶段', scramble: '打乱',
    manual_turn: '手动转动',
    shortcuts: '<span class="kbd">Space</span> 自动/暂停 · <span class="kbd">N</span> 单阶段 · <span class="kbd">U/D/F/B/L/R</span> 手转',
    full_speed: '全速动画', cadence_norm: '1×', cadence_max: '全速', show_letters: '显示贴纸字母',
    cfop_title: 'CFOP 8 阶段进度',
    output_idle: '点击「自动还原」或「解一阶段」，观察 50M 模型自报阶段并吐出 Singmaster 公式…',
    timing_idle: '等待模型作答…',
    inspector_title: '模型实际读到的文本（54 贴纸）',
    inspector_note: '固定白底 <code>D</code>、黄顶 <code>U</code>、绿前 <code>F</code>，只读 6 行共 54 个大写颜色字母（<code>W Y G B R O</code>，严格 1 贴纸 = 1 token），不提示当前阶段，由模型自报阶段并自回归吐出 <code>U D F B L R</code> 公式。',
    thinking: '思考公式中…',
    stage_timing: (ms, pt, gt) => `本阶段 ${ms} ms · 读入 ${pt} / 生成 ${gt} tokens`,
    stage_done_sub: (n) => n ? `${n} 步` : '已跳过',
    stage_wait_sub: '待解', stage_cur_sub: '当前',
    solved_summary: (mv, calls, ms) => `共 ${mv} 步 (HTM) · 调用模型 ${calls} 次 · 推理总耗时 ${ms} ms`,
    bad_output: (raw) => `模型输出无法解析：${raw || '(空)'}`,
    budget_hit: (n) => `已达 ${n} 次阶段调用上限，暂停自动还原`,
    moves_unit: (n) => `${n} 步`,
  },
  en: {
    cur_stage: 'Stage', moves: 'Moves', calls: 'Calls', solved_cnt: 'Solved',
    solved_label: 'Solved', drag_hint: 'Drag to orbit 3D view',
    view_top: 'Top', view_bottom: 'White D',
    solved_title: 'Cube Solved', dismiss_overlay: 'OK', play_again: 'Scramble Again',
    auto_solve: 'Auto Solve', pause: 'Pause', step_stage: 'Solve Stage', scramble: 'Scramble',
    manual_turn: 'Manual turn',
    shortcuts: '<span class="kbd">Space</span> Auto/Pause · <span class="kbd">N</span> Stage · <span class="kbd">U/D/F/B/L/R</span> Turn',
    full_speed: 'Fast anim', cadence_norm: '1×', cadence_max: 'FAST', show_letters: 'Show sticker letters',
    cfop_title: 'CFOP 8-Stage Progress',
    output_idle: 'Click Auto Solve or Solve Stage to watch the 50M model identify the stage and emit Singmaster moves…',
    timing_idle: 'Waiting for first call…',
    inspector_title: 'Exact Text Prompt Seen by the Model (54 Stickers)',
    inspector_note: 'Orientation is fixed (White <code>D</code>, Yellow <code>U</code>, Green <code>F</code>); the model reads 6 lines of 54 uppercase color letters (<code>W Y G B R O</code>, 1 sticker = 1 token) without stage hints, then emits the full <code>U D F B L R</code> sequence.',
    thinking: 'Thinking…',
    stage_timing: (ms, pt, gt) => `${ms} ms · ${pt} prompt / ${gt} gen tokens`,
    stage_done_sub: (n) => n ? `${n} HTM` : 'skipped',
    stage_wait_sub: 'queued', stage_cur_sub: 'next',
    solved_summary: (mv, calls, ms) => `${mv} moves (HTM) · ${calls} model call${calls === 1 ? '' : 's'} · ${ms} ms think time`,
    bad_output: (raw) => `Unparseable output: ${raw || '(empty)'}`,
    budget_hit: (n) => `Reached ${n}-call budget; paused auto solve`,
    moves_unit: (n) => `${n}m`,
  },
};

// 3D Geometry Constants
const STICKER_HEX = { W: [247, 245, 240], Y: [242, 201, 56], G: [31, 157, 85], B: [34, 100, 209], R: [214, 54, 56], O: [239, 122, 40] };
const STICKER_CSS = { W: '#f7f5f0', Y: '#f2c938', G: '#1f9d55', B: '#2264d1', R: '#d63638', O: '#ef7a28' };
const BODY_RGB = [30, 27, 25];
const CUBIE_FACE_DEFS = [
  { n: [0, 1, 0],  u: [1, 0, 0],  v: [0, 0, 1] },
  { n: [0, -1, 0], u: [1, 0, 0],  v: [0, 0, -1] },
  { n: [0, 0, 1],  u: [1, 0, 0],  v: [0, -1, 0] },
  { n: [0, 0, -1], u: [-1, 0, 0], v: [0, -1, 0] },
  { n: [1, 0, 0],  u: [0, 0, -1], v: [0, -1, 0] },
  { n: [-1, 0, 0], u: [0, 0, 1],  v: [0, -1, 0] },
];

function makeRoundedQuad2D(half, radius, segs = 3) {
  const pts = [];
  const corners = [
    [half - radius, half - radius, 0], [-(half - radius), half - radius, Math.PI / 2],
    [-(half - radius), -(half - radius), Math.PI], [half - radius, -(half - radius), (3 * Math.PI) / 2],
  ];
  for (const [cx, cy, a0] of corners) {
    for (let s = 0; s <= segs; s++) {
      const a = a0 + (s / segs) * (Math.PI / 2);
      pts.push([cx + Math.cos(a) * radius, cy + Math.sin(a) * radius]);
    }
  }
  return pts;
}

const BODY_QUAD_2D = [[-0.478, -0.478], [0.478, -0.478], [0.478, 0.478], [-0.478, 0.478]];
const STICKER_QUAD_2D = makeRoundedQuad2D(0.415, 0.085, 3);
const CUBIES = [];
for (let x = -1; x <= 1; x++) {
  for (let y = -1; y <= 1; y++) {
    for (let z = -1; z <= 1; z++) {
      const pos = [x, y, z];
      const faces = CUBIE_FACE_DEFS.map((fd) => {
        const ext = dot3(pos, fd.n) === 1;
        const stickerIdx = ext ? COORD_TO_IDX.get(keyOf(pos, fd.n)) : -1;
        const isCenter = ext && (Math.abs(x) + Math.abs(y) + Math.abs(z) === 1);
        const faceName = ext ? STICKER_COORDS[stickerIdx].face : '';
        return { ...fd, ext, stickerIdx, isCenter, faceName };
      });
      CUBIES.push({ pos, faces });
    }
  }
}

const LIGHT_DIR = (() => {
  const v = [-0.36, 0.52, 0.77];
  const m = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / m, v[1] / m, v[2] / m];
})();
const CAM_PRESETS = { top: { yaw: -0.60, pitch: 0.48 }, bottom: { yaw: -0.60, pitch: -0.66 } };

function rotAxis(v, axis, cosA, sinA) {
  const d = dot3(v, axis);
  const c = cross3(axis, v);
  const k = 1 - cosA;
  return [
    v[0] * cosA + c[0] * sinA + axis[0] * d * k,
    v[1] * cosA + c[1] * sinA + axis[1] * d * k,
    v[2] * cosA + c[2] * sinA + axis[2] * d * k,
  ];
}
const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const clampByte = (x) => (x < 0 ? 0 : x > 255 ? 255 : Math.round(x));

export function createCubeGame(host) {
  let stageRoot, teleRoot, insRoot;
  let canvas, ctx;
  let canvasCssSize = 425;
  let camYaw = CAM_PRESETS.top.yaw;
  let camPitch = CAM_PRESETS.top.pitch;
  let camTarget = null;
  let camVelYaw = 0, camVelPitch = 0;
  let dragging = false, dragLast = null, hintDismissed = false;
  let showLetters = false;
  let needsRender = true;
  let activeAnim = null;
  let lastFrameMs = 0;
  let isActive = false;

  let cubeState = SOLVED;
  let movesCount = 0;
  let callsCount = 0;
  let totalThinkMs = 0;
  let solvedCount = Number(localStorage.getItem('pinwheel_cube_solved') || 0);
  let stageMoveCounts = {};
  let traceLog = [];
  let lastModelOut = null;
  let lastTiming = null;
  let fullSpeed = false;
  let primeMode = false;
  let animating = false;
  let playingStage = null;
  let busy = false;
  let autoRunning = false;
  let autoToken = 0;
  let sleepTimer = null;
  let sleepResolve = null;

  const qs = (root, sel) => root.querySelector(sel);
  const dict = () => I18N[host.getLang()];

  function resizeCanvas() {
    if (!stageRoot || !canvas) return;
    const rect = qs(stageRoot, '.cube-frame').getBoundingClientRect();
    if (rect.width < 10) return;
    canvasCssSize = Math.max(200, Math.round(rect.width));
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const px = Math.round(canvasCssSize * dpr);
    if (canvas.width !== px || canvas.height !== px) {
      canvas.width = px;
      canvas.height = px;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    needsRender = true;
  }

  function renderCube(nowMs) {
    const size = canvasCssSize;
    ctx.clearRect(0, 0, size, size);

    const shadowY = size * 0.855, shadowRx = size * 0.285, shadowRy = size * 0.052;
    const shGrad = ctx.createRadialGradient(size / 2, shadowY, 4, size / 2, shadowY, shadowRx);
    if (host.getTheme() === 'dark') {
      shGrad.addColorStop(0, 'rgba(0, 0, 0, 0.52)');
      shGrad.addColorStop(0.6, 'rgba(0, 0, 0, 0.18)');
      shGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    } else {
      shGrad.addColorStop(0, 'rgba(54, 34, 20, 0.22)');
      shGrad.addColorStop(0.6, 'rgba(54, 34, 20, 0.08)');
      shGrad.addColorStop(1, 'rgba(54, 34, 20, 0)');
    }
    ctx.save();
    ctx.translate(size / 2, shadowY);
    ctx.scale(1, shadowRy / shadowRx);
    ctx.beginPath();
    ctx.arc(0, 0, shadowRx, 0, Math.PI * 2);
    ctx.fillStyle = shGrad;
    ctx.fill();
    ctx.restore();

    let animAxis = null, animCos = 1, animSin = 0;
    if (activeAnim) {
      const rawT = Math.min(1, Math.max(0, (nowMs - activeAnim.startMs) / activeAnim.durMs));
      const ang = activeAnim.targetAngle * easeInOutCubic(rawT);
      animAxis = activeAnim.axis;
      animCos = Math.cos(ang);
      animSin = Math.sin(ang);
    }

    const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
    const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
    const camDist = 7.4, focal = size * 1.09, half = size / 2, centerY = size * 0.485;

    const toCam = (v) => {
      const x1 = v[0] * cy + v[2] * sy;
      const z1 = -v[0] * sy + v[2] * cy;
      return [x1, v[1] * cp - z1 * sp, v[1] * sp + z1 * cp];
    };
    const project = (vc) => {
      const inv = focal / (camDist - vc[2]);
      return [half + vc[0] * inv, centerY - vc[1] * inv, inv];
    };

    const camWorldDir = [-sy * cp, sp, cy * cp];
    let groups;
    if (animAxis) {
      const slabs = { '-1': [], '0': [], '1': [] };
      for (const cubie of CUBIES) slabs[String(dot3(cubie.pos, animAxis))].push(cubie);
      const order = dot3(camWorldDir, animAxis) >= 0 ? ['-1', '0', '1'] : ['1', '0', '-1'];
      groups = order.map((k) => slabs[k]);
    } else {
      groups = [CUBIES];
    }

    for (const group of groups) {
      const list = group.map((cubie) => {
        const rotating = animAxis !== null && dot3(cubie.pos, animAxis) === 1;
        const wPos = rotating ? rotAxis(cubie.pos, animAxis, animCos, animSin) : cubie.pos;
        const cPos = toCam(wPos);
        const dz = camDist - cPos[2];
        return { cubie, rotating, wPos, distSq: cPos[0] * cPos[0] + cPos[1] * cPos[1] + dz * dz };
      });
      list.sort((a, b) => b.distSq - a.distSq);

      for (const { cubie, rotating, wPos } of list) {
        for (const f of cubie.faces) {
          const wN = rotating ? rotAxis(f.n, animAxis, animCos, animSin) : f.n;
          const cN = toCam(wN);
          const faceCenterW = add3(wPos, scale3(wN, 0.478));
          const faceCenterC = toCam(faceCenterW);
          const toEyeDot = -faceCenterC[0] * cN[0] - faceCenterC[1] * cN[1] + (camDist - faceCenterC[2]) * cN[2];
          if (toEyeDot <= 0) continue;

          const wU = rotating ? rotAxis(f.u, animAxis, animCos, animSin) : f.u;
          const wV = rotating ? rotAxis(f.v, animAxis, animCos, animSin) : f.v;
          const ndl = Math.max(0, dot3(cN, LIGHT_DIR));
          const bodyShade = 0.68 + 0.55 * ndl;

          ctx.beginPath();
          for (let i = 0; i < BODY_QUAD_2D.length; i++) {
            const [ou, ov] = BODY_QUAD_2D[i];
            const [sx, sy2] = project(toCam([
              faceCenterW[0] + wU[0] * ou + wV[0] * ov,
              faceCenterW[1] + wU[1] * ou + wV[1] * ov,
              faceCenterW[2] + wU[2] * ou + wV[2] * ov,
            ]));
            if (i === 0) ctx.moveTo(sx, sy2); else ctx.lineTo(sx, sy2);
          }
          ctx.closePath();
          ctx.fillStyle = `rgb(${clampByte(BODY_RGB[0] * bodyShade)},${clampByte(BODY_RGB[1] * bodyShade)},${clampByte(BODY_RGB[2] * bodyShade)})`;
          ctx.fill();
          ctx.strokeStyle = 'rgba(10, 8, 7, 0.55)';
          ctx.lineWidth = 0.85;
          ctx.stroke();

          if (f.ext) {
            const colChar = cubeState[f.stickerIdx];
            const base = STICKER_HEX[colChar];
            const shade = 0.77 + 0.28 * ndl;
            const spec = Math.pow(ndl, 8) * 18;
            const stickerCenterW = add3(wPos, scale3(wN, 0.484));
            ctx.beginPath();
            for (let i = 0; i < STICKER_QUAD_2D.length; i++) {
              const [ou, ov] = STICKER_QUAD_2D[i];
              const [sx, sy2] = project(toCam([
                stickerCenterW[0] + wU[0] * ou + wV[0] * ov,
                stickerCenterW[1] + wU[1] * ou + wV[1] * ov,
                stickerCenterW[2] + wU[2] * ou + wV[2] * ov,
              ]));
              if (i === 0) ctx.moveTo(sx, sy2); else ctx.lineTo(sx, sy2);
            }
            ctx.closePath();
            ctx.fillStyle = `rgb(${clampByte(base[0] * shade + spec)},${clampByte(base[1] * shade + spec)},${clampByte(base[2] * shade + spec)})`;
            ctx.fill();
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.16)';
            ctx.lineWidth = 0.7;
            ctx.stroke();

            if (showLetters) {
              const [cx2, cy2, inv] = project(toCam(add3(wPos, scale3(wN, 0.49))));
              const facing = toEyeDot / Math.hypot(-faceCenterC[0], -faceCenterC[1], camDist - faceCenterC[2]);
              if (facing > 0.28) {
                ctx.save();
                ctx.globalAlpha = Math.min(0.88, (facing - 0.2) * 1.35);
                ctx.font = `700 ${Math.max(10, Math.round(inv * 0.27))}px "JetBrains Mono", monospace`;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillStyle = (colChar === 'W' || colChar === 'Y') ? '#1d1917' : '#ffffff';
                ctx.fillText(f.isCenter ? `${f.faceName}·${colChar}` : colChar, cx2, cy2);
                ctx.restore();
              }
            }
          }
        }
      }
    }
  }

  function tick(now) {
    const dt = lastFrameMs ? Math.min(50, now - lastFrameMs) : 16;
    lastFrameMs = now;
    if (isActive) {
      if (camTarget) {
        const factor = 1 - Math.exp(-dt * 0.014);
        const dyaw = camTarget.yaw - camYaw;
        const dpitch = camTarget.pitch - camPitch;
        camYaw += dyaw * factor;
        camPitch += dpitch * factor;
        needsRender = true;
        if (Math.abs(dyaw) < 0.002 && Math.abs(dpitch) < 0.002) {
          camYaw = camTarget.yaw; camPitch = camTarget.pitch; camTarget = null;
        }
      } else if (!dragging && (Math.abs(camVelYaw) > 0.0002 || Math.abs(camVelPitch) > 0.0002)) {
        camYaw += camVelYaw;
        camPitch = Math.max(-1.42, Math.min(1.42, camPitch + camVelPitch));
        const decay = Math.pow(0.88, dt / 16);
        camVelYaw *= decay; camVelPitch *= decay;
        needsRender = true;
      }
      if (activeAnim) {
        needsRender = true;
        if (now - activeAnim.startMs >= activeAnim.durMs) {
          const done = activeAnim;
          activeAnim = null;
          cubeState = applyMoveState(cubeState, done.move);
          done.resolve();
        }
      }
      if (needsRender) {
        needsRender = false;
        renderCube(now);
      }
    }
    requestAnimationFrame(tick);
  }

  function setCameraPreset(name) {
    const p = CAM_PRESETS[name];
    const twoPi = Math.PI * 2;
    const diff = ((((p.yaw - camYaw) % twoPi) + Math.PI * 3) % twoPi) - Math.PI;
    camTarget = { yaw: camYaw + diff, pitch: p.pitch };
    camVelYaw = 0; camVelPitch = 0;
    qs(stageRoot, '.cam-top').classList.toggle('active', name === 'top');
    qs(stageRoot, '.cam-bottom').classList.toggle('active', name === 'bottom');
    needsRender = true;
  }

  function animateMove(move) {
    const face = move[0], suf = move.slice(1);
    const axis = FACE_SPECS[face].n;
    const targetAngle = suf === "'" ? Math.PI / 2 : suf === '2' ? -Math.PI : -Math.PI / 2;
    const baseDur = fullSpeed ? 65 : 220;
    const durMs = suf === '2' ? Math.round(baseDur * 1.38) : baseDur;
    return new Promise((resolve) => {
      activeAnim = { move, axis, targetAngle, startMs: performance.now(), durMs, resolve };
      needsRender = true;
    });
  }

  function renderMoveBanner(stage, moves, activeIdx) {
    const pill = qs(stageRoot, '.move-pill');
    if (!stage || !moves || !moves.length) { pill.classList.remove('show'); return; }
    qs(stageRoot, '.mp-stage').textContent = stage;
    const start = Math.max(0, activeIdx - 3);
    const end = Math.min(moves.length, start + 9);
    const spans = [];
    if (start > 0) { const s = document.createElement('span'); s.className = 'mp-tok'; s.textContent = '…'; spans.push(s); }
    for (let i = start; i < end; i++) {
      const s = document.createElement('span');
      s.className = 'mp-tok' + (i === activeIdx ? ' active' : i < activeIdx ? ' done' : '');
      s.textContent = moves[i];
      spans.push(s);
    }
    if (end < moves.length) { const s = document.createElement('span'); s.className = 'mp-tok'; s.textContent = '…'; spans.push(s); }
    qs(stageRoot, '.mp-seq').replaceChildren(...spans);
    pill.classList.add('show');
  }

  function renderOutputBox() {
    const box = qs(teleRoot, '.output-box');
    if (!lastModelOut) { box.innerHTML = `<span class="out-idle">${dict().output_idle}</span>`; return; }
    if (lastModelOut.error) {
      const s = document.createElement('span'); s.className = 'out-err'; s.textContent = lastModelOut.error;
      box.replaceChildren(s); return;
    }
    const st = document.createElement('span'); st.className = 'out-stage'; st.textContent = `${lastModelOut.stage}:`;
    const nodes = [st];
    lastModelOut.moves.forEach((m, i) => {
      const tok = document.createElement('span');
      tok.className = `out-tok ${i === lastModelOut.activeIdx ? 'active' : i < lastModelOut.activeIdx ? 'done' : 'pending'}`;
      tok.textContent = m;
      nodes.push(tok);
    });
    box.replaceChildren(...nodes);
  }

  function renderStageStepper() {
    const cur = playingStage ?? currentStage(cubeState);
    const curIdx = stageRank(cur);
    const d = dict();
    const cards = STAGES.map((st, i) => {
      const el = document.createElement('div');
      const isDone = i < curIdx, isCur = i === curIdx;
      el.className = 'stage-chip' + (isDone ? ' done' : isCur ? ' current' : '');
      el.innerHTML = `<div class="st-top"><span>${st}</span><span>${isDone ? '✓' : isCur ? '●' : ''}</span></div>
        <div class="st-sub">${isDone ? d.stage_done_sub(stageMoveCounts[st] || 0) : isCur ? d.stage_cur_sub : d.stage_wait_sub}</div>`;
      return el;
    });
    qs(teleRoot, '.stage-grid').replaceChildren(...cards);
  }

  function renderTraceLog() {
    const list = qs(teleRoot, '.trace-list');
    const d = dict();
    const rows = traceLog.map((item) => {
      const row = document.createElement('div');
      row.className = 'trace-row';
      row.innerHTML = `<span class="tr-stage${item.warn ? ' warn' : ''}">${item.stage}</span>
        <span class="tr-moves">${item.moves.join(' ')}</span>
        <span class="tr-meta">${d.moves_unit(item.moves.length)} · ${item.ms}ms</span>`;
      return row;
    });
    list.replaceChildren(...rows);
    list.scrollTop = list.scrollHeight;
  }

  function renderNetAndPrompt() {
    qs(insRoot, 'pre').textContent = `${stateText(cubeState)}\n\nQuestion: ${QUESTION}`;
    const layout = [[null, 'U', null, null], ['L', 'F', 'R', 'B'], [null, 'D', null, null]];
    const els = [];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 4; c++) {
        const f = layout[r][c];
        if (!f) { els.push(document.createElement('div')); continue; }
        const faceEl = document.createElement('div');
        faceEl.className = 'net-face';
        const fi = FACES.indexOf(f);
        for (let i = 0; i < 9; i++) {
          const ch = cubeState[fi * 9 + i];
          const cell = document.createElement('div');
          cell.className = 'net-cell';
          cell.style.background = STICKER_CSS[ch];
          if (i === 4) cell.textContent = f;
          faceEl.appendChild(cell);
        }
        els.push(faceEl);
      }
    }
    qs(insRoot, '.net-grid').replaceChildren(...els);
  }

  function updateControls() {
    const isSolved = cubeState === SOLVED;
    const btnAuto = qs(stageRoot, '.btn-auto');
    btnAuto.classList.toggle('running', autoRunning);
    btnAuto.disabled = isSolved && !autoRunning;
    qs(stageRoot, '.auto-label').textContent = autoRunning ? dict().pause : dict().auto_solve;
    qs(stageRoot, '.cadence-tag').textContent = fullSpeed ? dict().cadence_max : dict().cadence_norm;
    qs(stageRoot, '.btn-step').disabled = autoRunning || busy || animating || isSolved;
    stageRoot.querySelectorAll('.face-btns .fbtn:not(.prime-toggle)').forEach((b) => {
      b.disabled = autoRunning || busy || animating;
    });
  }

  function updateStatsUI() {
    const cur = playingStage ?? currentStage(cubeState);
    qs(stageRoot, '.val-stage').textContent = cur || dict().solved_label;
    qs(stageRoot, '.val-moves').textContent = String(movesCount);
    qs(stageRoot, '.val-calls').textContent = String(callsCount);
    qs(stageRoot, '.val-solved').textContent = String(solvedCount);
    renderStageStepper();
    renderNetAndPrompt();
    updateControls();
  }

  function interruptSleep() {
    if (sleepTimer) { clearTimeout(sleepTimer); sleepTimer = null; }
    if (sleepResolve) { const r = sleepResolve; sleepResolve = null; r(); }
  }
  function cancellableSleep(ms) {
    return new Promise((resolve) => {
      sleepResolve = resolve;
      sleepTimer = setTimeout(() => { sleepTimer = null; sleepResolve = null; resolve(); }, ms);
    });
  }

  function stopAuto() {
    autoRunning = false;
    autoToken += 1;
    interruptSleep();
    host.setBusy(false);
    updateControls();
  }

  function scrambleCube() {
    stopAuto();
    if (activeAnim) { const done = activeAnim; activeAnim = null; done.resolve(); }
    cubeState = randomState();
    movesCount = 0; callsCount = 0; totalThinkMs = 0;
    stageMoveCounts = {}; traceLog = []; lastModelOut = null; lastTiming = null; playingStage = null;
    qs(stageRoot, '.board-overlay').classList.remove('show');
    qs(teleRoot, '.stage-badge').textContent = '—';
    qs(teleRoot, '.timing-text').textContent = dict().timing_idle;
    renderMoveBanner(null, null, -1);
    renderOutputBox();
    renderTraceLog();
    updateStatsUI();
    needsRender = true;
  }

  async function doManualMove(move) {
    if (autoRunning || busy || animating) return;
    qs(stageRoot, '.board-overlay').classList.remove('show');
    animating = true;
    updateControls();
    renderMoveBanner(dict().manual_turn, [move], 0);
    try {
      await animateMove(move);
      movesCount += 1;
      updateStatsUI();
    } finally {
      animating = false;
      renderMoveBanner(null, null, -1);
      updateControls();
    }
  }

  async function predictStage(st) {
    const prompt = `<|bos|><|user|>${stateText(st)}\n\nQuestion: ${QUESTION}<|end|><|assistant|>`;
    const t0 = performance.now();
    const r = await host.complete({
      prompt,
      max_tokens: MAX_NEW_TOKENS,
      temperature: 0,
      top_k: 1,
      cache_prompt: false,
    });
    const ms = Math.round(performance.now() - t0);
    const parsed = parseAnswer(r.choices?.[0]?.text || '');
    const promptTokens = r.timings?.prompt_n ?? r.usage?.prompt_tokens ?? 84;
    const genTokens = r.timings?.predicted_n ?? r.usage?.completion_tokens ?? 0;
    return { ...parsed, ms, promptTokens, genTokens };
  }

  function handleSolvedIfDone() {
    if (cubeState !== SOLVED) return false;
    solvedCount += 1;
    localStorage.setItem('pinwheel_cube_solved', String(solvedCount));
    updateStatsUI();
    qs(stageRoot, '.over-summary').textContent = dict().solved_summary(movesCount, callsCount, totalThinkMs);
    qs(stageRoot, '.board-overlay').classList.add('show');
    return true;
  }

  async function executeOneStage(myToken = null) {
    if (cubeState === SOLVED) return 'solved';
    const expected = currentStage(cubeState);
    const expRank = stageRank(expected);
    busy = true;
    host.setBusy(true);
    updateControls();
    qs(teleRoot, '.stage-badge').textContent = dict().thinking;

    let pred;
    try {
      pred = await predictStage(cubeState);
    } finally {
      busy = false;
    }

    if (myToken !== null && (!autoRunning || myToken !== autoToken)) {
      host.setBusy(false);
      updateControls();
      return 'cancelled';
    }

    callsCount += 1;
    totalThinkMs += pred.ms;
    lastTiming = { ms: pred.ms, promptTokens: pred.promptTokens, genTokens: pred.genTokens };
    qs(teleRoot, '.timing-text').textContent = dict().stage_timing(pred.ms, pred.promptTokens, pred.genTokens);

    if (!pred.moves) {
      lastModelOut = { error: dict().bad_output(pred.text) };
      qs(teleRoot, '.stage-badge').textContent = 'ERR';
      renderOutputBox();
      updateStatsUI();
      host.setBusy(false);
      return 'error';
    }

    qs(teleRoot, '.stage-badge').textContent = `${pred.stage} · ${pred.ms} ms`;
    lastModelOut = { stage: pred.stage, moves: pred.moves, activeIdx: 0 };
    renderOutputBox();

    animating = true;
    playingStage = expected;
    updateControls();
    let executed = 0;
    try {
      for (let i = 0; i < pred.moves.length; i++) {
        if (myToken !== null && (!autoRunning || myToken !== autoToken)) break;
        lastModelOut.activeIdx = i;
        renderOutputBox();
        renderMoveBanner(pred.stage, pred.moves, i);
        await animateMove(pred.moves[i]);
        executed += 1;
        movesCount += 1;
        updateStatsUI();
      }
    } finally {
      animating = false;
      playingStage = null;
      renderMoveBanner(null, null, -1);
    }

    lastModelOut.activeIdx = executed;
    renderOutputBox();

    if (executed === pred.moves.length) {
      const nxtRank = stageRank(currentStage(cubeState));
      const ok = pred.stage === expected && nxtRank > expRank;
      if (ok) stageMoveCounts[pred.stage] = pred.moves.length;
      traceLog.push({ stage: pred.stage, moves: pred.moves, ms: pred.ms, warn: !ok });
      renderTraceLog();
      updateStatsUI();
    }

    if (handleSolvedIfDone()) { host.setBusy(false); return 'solved'; }
    return 'ok';
  }

  async function runSingleStage() {
    if (busy || animating || cubeState === SOLVED) return;
    if (autoRunning) stopAuto();
    try { await executeOneStage(null); }
    catch (e) { console.error(e); }
    finally { host.setBusy(false); updateControls(); }
  }

  async function startAuto() {
    if (cubeState === SOLVED) return;
    if (autoRunning) { stopAuto(); return; }
    autoRunning = true;
    const myToken = ++autoToken;
    host.setBusy(true);
    updateControls();
    try { await host.ensureModel(); }
    catch { if (myToken === autoToken) stopAuto(); return; }

    let autoCalls = 0;
    while (autoRunning && myToken === autoToken && cubeState !== SOLVED) {
      if (autoCalls >= MAX_AUTO_CALLS) {
        lastModelOut = { error: dict().budget_hit(MAX_AUTO_CALLS) };
        renderOutputBox();
        stopAuto();
        break;
      }
      autoCalls += 1;
      let res;
      try { res = await executeOneStage(myToken); }
      catch (e) { console.error(e); stopAuto(); break; }
      if (res !== 'ok' || !autoRunning || myToken !== autoToken || cubeState === SOLVED) break;
      await cancellableSleep(fullSpeed ? 45 : 240);
    }
    if (myToken === autoToken) {
      autoRunning = false;
      host.setBusy(false);
      updateControls();
    }
  }

  function applyTexts() {
    const d = dict();
    for (const root of [stageRoot, teleRoot, insRoot]) {
      root.querySelectorAll('[data-t]').forEach((el) => {
        const k = el.dataset.t;
        if (typeof d[k] === 'string') el.innerHTML = d[k];
      });
    }
    if (lastTiming) qs(teleRoot, '.timing-text').textContent = d.stage_timing(lastTiming.ms, lastTiming.promptTokens, lastTiming.genTokens);
    else qs(teleRoot, '.timing-text').textContent = d.timing_idle;
    renderOutputBox();
    renderTraceLog();
    updateStatsUI();
    if (cubeState === SOLVED) qs(stageRoot, '.over-summary').textContent = d.solved_summary(movesCount, callsCount, totalThinkMs);
  }

  function updateFaceButtonLabels() {
    stageRoot.querySelectorAll('.face-btns .fbtn[data-face]').forEach((b) => {
      b.querySelector('.flbl').textContent = primeMode ? `${b.dataset.face}'` : b.dataset.face;
    });
    qs(stageRoot, '.prime-toggle').classList.toggle('active', primeMode);
  }

  return {
    id: 'cube',
    iconSvg: ICON_SVG,
    meta: {
      zh: { title: '3D 魔方', sub: 'CFOP · 100.0%' },
      en: { title: '3D Cube', sub: 'CFOP · 100.0%' },
    },
    mount(sPane, tPane, iPane) {
      stageRoot = sPane;
      teleRoot = tPane;
      insRoot = iPane;

      sPane.innerHTML = `
        <div class="stage">
          <div class="metrics-strip">
            <div class="metric accent"><div class="label" data-t="cur_stage">当前阶段</div><div class="val val-stage">Cross-1</div></div>
            <div class="metric"><div class="label" data-t="moves">步数</div><div class="val val-moves">0</div></div>
            <div class="metric"><div class="label" data-t="calls">阶段调用</div><div class="val val-calls">0</div></div>
            <div class="metric"><div class="label" data-t="solved_cnt">已还原</div><div class="val val-solved">0</div></div>
          </div>

          <div class="cube-frame">
            <div class="move-banner"><div class="move-pill"><span class="mp-stage"></span><span class="mp-seq"></span></div></div>
            <canvas class="cube-canvas" aria-label="Interactive 3D Rubik's Cube"></canvas>
            <div class="canvas-hint" data-t="drag_hint">拖拽自由旋转 3D 视角</div>
            <div class="cam-controls">
              <button class="cam-btn cam-top active" data-t="view_top">标准</button>
              <button class="cam-btn cam-bottom" data-t="view_bottom">看白底</button>
            </div>
            <div class="board-overlay">
              <h2 data-t="solved_title">魔方已还原</h2>
              <p class="over-summary"></p>
              <div class="overlay-actions">
                <button class="btn btn-dismiss" data-t="dismiss_overlay">确定</button>
                <button class="btn btn-primary btn-again" data-t="play_again">再打乱一盘</button>
              </div>
            </div>
          </div>

          <div class="controls-bar">
            <button class="btn btn-primary btn-auto">
              <span class="pulse-dot"></span>
              <span class="auto-label" data-t="auto_solve">自动还原</span>
              <span class="cadence-tag">1×</span>
            </button>
            <button class="btn btn-step"><span>↦</span><span data-t="step_stage">解一阶段</span></button>
            <button class="btn btn-reset"><span>↻</span><span data-t="scramble">打乱</span></button>
          </div>

          <div class="manual-bar">
            <span class="manual-label" data-t="manual_turn">手动转动</span>
            <div class="face-btns">
              <button class="fbtn" data-face="U"><span class="fdot" style="background:#f2c938"></span><span class="flbl">U</span></button>
              <button class="fbtn" data-face="D"><span class="fdot" style="background:#f7f5f0"></span><span class="flbl">D</span></button>
              <button class="fbtn" data-face="F"><span class="fdot" style="background:#1f9d55"></span><span class="flbl">F</span></button>
              <button class="fbtn" data-face="B"><span class="fdot" style="background:#2264d1"></span><span class="flbl">B</span></button>
              <button class="fbtn" data-face="L"><span class="fdot" style="background:#ef7a28"></span><span class="flbl">L</span></button>
              <button class="fbtn" data-face="R"><span class="fdot" style="background:#d63638"></span><span class="flbl">R</span></button>
              <button class="fbtn prime-toggle" title="Counter-clockwise">'</button>
            </div>
          </div>

          <div class="board-foot">
            <span class="shortcuts-hint" data-t="shortcuts"></span>
            <div class="foot-toggles">
              <label class="letter-toggle"><input type="checkbox" class="chk-fullspeed"><span data-t="full_speed">全速动画</span></label>
              <label class="letter-toggle"><input type="checkbox" class="chk-letters"><span data-t="show_letters">显示贴纸字母</span></label>
            </div>
          </div>
        </div>`;

      tPane.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h2 data-t="cfop_title">CFOP 8 阶段进度</h2>
            <span class="meta stage-badge">—</span>
          </div>
          <div class="stage-grid"></div>
          <div class="output-box"></div>
          <div class="trace-list"></div>
          <div class="timing-row">
            <span class="timing-text" data-t="timing_idle">等待模型作答…</span>
            <span class="threads-text"></span>
          </div>
        </div>`;

      iPane.innerHTML = `
        <details class="inspector">
          <summary data-t="inspector_title">模型实际读到的文本（54 贴纸）</summary>
          <div class="ins-body">
            <p class="ins-note" data-t="inspector_note"></p>
            <div class="net-wrap"><div class="net-grid"></div></div>
            <pre></pre>
          </div>
        </details>`;

      canvas = qs(sPane, '.cube-canvas');
      ctx = canvas.getContext('2d');

      canvas.addEventListener('pointerdown', (e) => {
        dragging = true; camTarget = null; camVelYaw = 0; camVelPitch = 0;
        dragLast = [e.clientX, e.clientY];
        canvas.classList.add('dragging');
        canvas.setPointerCapture(e.pointerId);
        if (!hintDismissed) { hintDismissed = true; qs(sPane, '.canvas-hint').classList.add('faded'); }
      });
      canvas.addEventListener('pointermove', (e) => {
        if (!dragging || !dragLast) return;
        const dx = e.clientX - dragLast[0], dy = e.clientY - dragLast[1];
        dragLast = [e.clientX, e.clientY];
        camVelYaw = dx * 0.0085; camVelPitch = dy * 0.0085;
        camYaw += camVelYaw;
        camPitch = Math.max(-1.42, Math.min(1.42, camPitch + camVelPitch));
        qs(sPane, '.cam-top').classList.toggle('active', camPitch >= -0.05);
        qs(sPane, '.cam-bottom').classList.toggle('active', camPitch < -0.05);
        needsRender = true;
      });
      const endDrag = () => { dragging = false; dragLast = null; canvas.classList.remove('dragging'); };
      canvas.addEventListener('pointerup', endDrag);
      canvas.addEventListener('pointercancel', endDrag);
      canvas.addEventListener('dblclick', () => setCameraPreset('top'));

      qs(sPane, '.cam-top').onclick = () => setCameraPreset('top');
      qs(sPane, '.cam-bottom').onclick = () => setCameraPreset('bottom');
      qs(sPane, '.btn-auto').onclick = () => startAuto();
      qs(sPane, '.btn-step').onclick = () => runSingleStage();
      qs(sPane, '.btn-reset').onclick = () => scrambleCube();
      qs(sPane, '.btn-dismiss').onclick = () => qs(sPane, '.board-overlay').classList.remove('show');
      qs(sPane, '.btn-again').onclick = () => scrambleCube();
      qs(sPane, '.chk-letters').onchange = (e) => { showLetters = e.target.checked; needsRender = true; };
      qs(sPane, '.chk-fullspeed').onchange = (e) => { fullSpeed = e.target.checked; updateControls(); if (fullSpeed) interruptSleep(); };
      qs(sPane, '.prime-toggle').onclick = () => { primeMode = !primeMode; updateFaceButtonLabels(); };
      sPane.querySelectorAll('.face-btns .fbtn[data-face]').forEach((btn) => {
        btn.addEventListener('click', (e) => doManualMove((primeMode ^ e.shiftKey) ? `${btn.dataset.face}'` : btn.dataset.face));
      });

      const ro = new ResizeObserver(resizeCanvas);
      ro.observe(qs(sPane, '.cube-frame'));
      scrambleCube();
      applyTexts();
      updateFaceButtonLabels();
      requestAnimationFrame(tick);
    },
    onActivate() { isActive = true; resizeCanvas(); needsRender = true; },
    onDeactivate() { isActive = false; stopAuto(); },
    onLangChange() { applyTexts(); },
    onThemeChange() { needsRender = true; },
    onRuntimeChange(lbl) { if (teleRoot) qs(teleRoot, '.threads-text').textContent = lbl; },
    onKeyDown(e) {
      if (e.key === 'Escape' && qs(stageRoot, '.board-overlay').classList.contains('show')) {
        qs(stageRoot, '.board-overlay').classList.remove('show');
        return;
      }
      if (e.code === 'Space') { e.preventDefault(); startAuto(); }
      else if (e.key === 'n' || e.key === 'N' || e.key === 'Enter') { e.preventDefault(); runSingleStage(); }
      else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        const up = e.key.toUpperCase();
        if (FACES.includes(up)) { e.preventDefault(); doManualMove((e.shiftKey ^ primeMode) ? `${up}'` : up); }
      }
    },
    debug: {
      getState: () => cubeState,
      SOLVED,
      stepOnce: () => runSingleStage(),
    },
  };
}
