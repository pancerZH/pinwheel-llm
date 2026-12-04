// 2048 game module for Pinwheel Game (exact bitboard semantics from pinwheel/tiles.py)

const ALPHABET = 'abcdefghijklmnop';
const MOVES = ['up', 'down', 'left', 'right'];
const ARROWS = { up: '↑', down: '↓', left: '←', right: '→' };
const MOVE_IDS = { up: 619, down: 1162, left: 1883, right: 1015 };
const LOGIT_BIAS = { 619: 50, 1162: 50, 1883: 50, 1015: 50 };
const STEP_INTERVAL_MS = 500;

const ICON_SVG = `<svg viewBox="0 0 64 64" aria-hidden="true">
  <rect width="64" height="64" rx="14" fill="#1a1715"/>
  <rect x="9" y="9" width="21" height="21" rx="5.5" fill="#f5e4d3"/>
  <rect x="34" y="9" width="21" height="21" rx="5.5" fill="#dc764b"/>
  <rect x="9" y="34" width="21" height="21" rx="5.5" fill="#d9a03b"/>
  <rect x="34" y="34" width="21" height="21" rx="5.5" fill="#0d7680" stroke="#e6b85c" stroke-width="1.8"/>
</svg>`;

const I18N = {
  zh: {
    score: '得分', max_tile: '最高格', moves: '步数', best: '最佳',
    game_over: '本局结束', dismiss_overlay: '确定', play_again: '再来一局',
    auto_play: '自动玩', pause: '暂停', step_once: '走一步', new_game: '新局',
    shortcuts: '<span class="kbd">Space</span> 自动/暂停 · <span class="kbd">N</span> 单步 · 方向键手操',
    full_speed: '全速运行', cadence_max: '全速', show_letters: '显示字母编码',
    decision_title: '模型这一步怎么想',
    dir_up: '上', dir_down: '下', dir_left: '左', dir_right: '右',
    timing_idle: '等待模型走子…', recent_moves: '近期走法',
    inspector_title: '模型实际读到的文本（一步前瞻）',
    inspector_note: '每格用 1 个字母表示指数（<code>a</code>=空, <code>b</code>=2, …, <code>l</code>=2048），并把四个方向走一步后的局面拼进提示，让模型输出下一个 token（<code>up</code> / <code>down</code> / <code>left</code> / <code>right</code>），非法方向会被屏蔽。',
    thinking: '推理中…',
    step_timing: (ms, toks) => `本步 ${ms} ms · 读入 ${toks} tokens`,
    milestone: (v) => `达成 ${v}！继续冲分`,
    over_summary: (s, mx, mv) => `得分 ${s.toLocaleString()} · 最高 ${mx} · 共 ${mv} 步`,
    dir_name: { up: '上', down: '下', left: '左', right: '右' },
    illegal_tag: '不可走',
  },
  en: {
    score: 'Score', max_tile: 'Max Tile', moves: 'Moves', best: 'Best',
    game_over: 'Game Over', dismiss_overlay: 'OK', play_again: 'Play Again',
    auto_play: 'Auto Play', pause: 'Pause', step_once: 'Step', new_game: 'New',
    shortcuts: '<span class="kbd">Space</span> Auto/Pause · <span class="kbd">N</span> Step · Arrows to play',
    full_speed: 'Full speed', cadence_max: 'MAX', show_letters: 'Show letter tokens',
    decision_title: 'Model Move Probabilities',
    dir_up: 'Up', dir_down: 'Down', dir_left: 'Left', dir_right: 'Right',
    timing_idle: 'Waiting for first move…', recent_moves: 'Recent',
    inspector_title: 'Exact Text Prompt Seen by the Model (1-Step Lookahead)',
    inspector_note: 'Each cell is one letter token (<code>a</code>=empty, <code>b</code>=2, …, <code>l</code>=2048), followed by the four one-move lookahead boards. The model predicts one direction token (<code>up</code> / <code>down</code> / <code>left</code> / <code>right</code>), with illegal moves masked.',
    thinking: 'Thinking…',
    step_timing: (ms, toks) => `${ms} ms · ${toks} prompt tokens`,
    milestone: (v) => `Reached ${v}! Keep going`,
    over_summary: (s, mx, mv) => `Score ${s.toLocaleString()} · Max ${mx} · ${mv} moves`,
    dir_name: { up: 'Up', down: 'Down', left: 'Left', right: 'Right' },
    illegal_tag: 'blocked',
  },
};

function emptyGrid() {
  return [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
}

function slideLineValues(line) {
  const nz = line.filter((e) => e > 0);
  const out = [];
  let pts = 0;
  let i = 0;
  while (i < nz.length) {
    if (i + 1 < nz.length && nz[i] === nz[i + 1] && nz[i] < 15) {
      const merged = nz[i] + 1;
      out.push(merged);
      pts += (1 << merged);
      i += 2;
    } else {
      out.push(nz[i]);
      i += 1;
    }
  }
  while (out.length < 4) out.push(0);
  return { out, pts };
}

function simulateMove(g, dir) {
  const next = emptyGrid();
  let pts = 0;
  let moved = false;
  for (let i = 0; i < 4; i++) {
    let line;
    if (dir === 'left') line = [g[i][0], g[i][1], g[i][2], g[i][3]];
    else if (dir === 'right') line = [g[i][3], g[i][2], g[i][1], g[i][0]];
    else if (dir === 'up') line = [g[0][i], g[1][i], g[2][i], g[3][i]];
    else line = [g[3][i], g[2][i], g[1][i], g[0][i]];
    const res = slideLineValues(line);
    pts += res.pts;
    for (let j = 0; j < 4; j++) {
      const v = res.out[j];
      let r, c;
      if (dir === 'left') { r = i; c = j; }
      else if (dir === 'right') { r = i; c = 3 - j; }
      else if (dir === 'up') { r = j; c = i; }
      else { r = 3 - j; c = i; }
      next[r][c] = v;
      if (v !== g[r][c]) moved = true;
    }
  }
  return { next, pts, moved };
}

function legalMoves(g) {
  return MOVES.filter((m) => simulateMove(g, m).moved);
}

function boardText(g) {
  return g.map((row) => row.map((e) => ' ' + ALPHABET[e]).join('')).join('\n');
}

function lookaheadText(g) {
  const afters = MOVES.map((m) => {
    const { next, moved } = simulateMove(g, m);
    return moved ? `${m}:\n${boardText(next)}` : `${m}: -`;
  }).join('\n');
  return `${boardText(g)}\n\n${afters}`;
}

export function create2048Game(host) {
  let stageRoot, teleRoot, insRoot;
  let grid = emptyGrid();
  let tiles = [];
  let nextTileId = 1;
  let score = 0;
  let bestScore = Number(localStorage.getItem('pinwheel_2048_best') || 0);
  let movesCount = 0;
  let gameOver = false;
  let reachedMilestones = new Set();
  let moveHistory = [];
  let lastDecision = null;
  let fullSpeed = false;
  let busy = false;
  let autoRunning = false;
  let autoToken = 0;
  let sleepTimer = null;
  let sleepResolve = null;
  let toastTimer = null;

  const qs = (root, sel) => root.querySelector(sel);
  const dict = () => I18N[host.getLang()];

  function maxTile() {
    let mx = 0;
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) if (grid[r][c] > mx) mx = grid[r][c];
    return mx ? (1 << mx) : 0;
  }

  function tileClass(exp) {
    const val = 1 << exp;
    return val <= 4096 ? `t-${val}` : 't-super';
  }

  function createTileEl(t, cls = '') {
    const el = document.createElement('div');
    el.className = 'tile' + (cls ? ' ' + cls : '');
    el.style.setProperty('--r', t.r);
    el.style.setProperty('--c', t.c);
    const inner = document.createElement('div');
    inner.className = `tile-inner ${tileClass(t.exp)}`;
    const num = document.createElement('span');
    num.className = 'num';
    num.textContent = String(1 << t.exp);
    const letEl = document.createElement('span');
    letEl.className = 'tok-letter';
    letEl.textContent = ALPHABET[t.exp];
    inner.append(num, letEl);
    el.appendChild(inner);
    qs(stageRoot, '.tiles-layer').appendChild(el);
    return el;
  }

  function spawnRandomTile() {
    const empties = [];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) if (grid[r][c] === 0) empties.push([r, c]);
    if (!empties.length) return;
    const [r, c] = empties[Math.floor(Math.random() * empties.length)];
    const exp = Math.random() < 0.9 ? 1 : 2;
    grid[r][c] = exp;
    const t = { id: nextTileId++, r, c, exp, dom: null };
    t.dom = createTileEl(t, 'new');
    tiles.push(t);
  }

  function flashEdge(dir) {
    const el = qs(stageRoot, `.edge-pulse.${dir}`);
    if (!el) return;
    el.classList.add('lit');
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.remove('lit'), 260);
  }

  function showScorePop(pts) {
    if (pts <= 0 || fullSpeed) return;
    const pop = document.createElement('span');
    pop.className = 'score-pop';
    pop.textContent = `+${pts}`;
    qs(stageRoot, '.score-box').appendChild(pop);
    setTimeout(() => pop.remove(), 700);
  }

  function showMilestone(val) {
    const toast = qs(stageRoot, '.milestone-toast');
    toast.textContent = dict().milestone(val);
    toast.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('show'), 2600);
  }

  function applyMove(dir, by = 'ai') {
    if (gameOver) return false;
    if (!simulateMove(grid, dir).moved) return false;

    const byPos = Array.from({ length: 4 }, () => Array(4).fill(null));
    for (const t of tiles) byPos[t.r][t.c] = t;

    const newGrid = emptyGrid();
    const nextTiles = [];
    const dyingDoms = [];
    let gained = 0;

    for (let i = 0; i < 4; i++) {
      const coords = [];
      for (let j = 0; j < 4; j++) {
        if (dir === 'left') coords.push([i, j]);
        else if (dir === 'right') coords.push([i, 3 - j]);
        else if (dir === 'up') coords.push([j, i]);
        else coords.push([3 - j, i]);
      }
      const lineTiles = coords.map(([r, c]) => byPos[r][c]).filter(Boolean);
      let outIdx = 0;
      let k = 0;
      while (k < lineTiles.length) {
        const [dr, dc] = coords[outIdx];
        const a = lineTiles[k];
        if (k + 1 < lineTiles.length && a.exp === lineTiles[k + 1].exp && a.exp < 15) {
          const b = lineTiles[k + 1];
          const mExp = a.exp + 1;
          gained += (1 << mExp);
          newGrid[dr][dc] = mExp;
          for (const src of [a, b]) {
            src.dom.classList.remove('new', 'merged');
            src.dom.classList.add('dying');
            src.dom.style.setProperty('--r', dr);
            src.dom.style.setProperty('--c', dc);
            dyingDoms.push(src.dom);
          }
          const merged = { id: nextTileId++, r: dr, c: dc, exp: mExp, dom: null };
          merged.dom = createTileEl(merged, 'merged');
          nextTiles.push(merged);
          k += 2;
        } else {
          newGrid[dr][dc] = a.exp;
          a.r = dr; a.c = dc;
          a.dom.classList.remove('new', 'merged');
          a.dom.style.setProperty('--r', dr);
          a.dom.style.setProperty('--c', dc);
          nextTiles.push(a);
          k += 1;
        }
        outIdx += 1;
      }
    }

    if (dyingDoms.length) {
      if (fullSpeed) dyingDoms.forEach((d) => d.remove());
      else setTimeout(() => dyingDoms.forEach((d) => d.remove()), 160);
    }

    grid = newGrid;
    tiles = nextTiles;
    score += gained;
    movesCount += 1;
    if (score > bestScore) {
      bestScore = score;
      localStorage.setItem('pinwheel_2048_best', String(bestScore));
    }

    spawnRandomTile();
    flashEdge(dir);
    showScorePop(gained);

    moveHistory.push({ move: dir, by });
    if (moveHistory.length > 18) moveHistory.shift();

    const mx = maxTile();
    for (const m of [2048, 4096, 8192]) {
      if (mx >= m && !reachedMilestones.has(m)) {
        reachedMilestones.add(m);
        showMilestone(m);
      }
    }

    if (legalMoves(grid).length === 0) {
      gameOver = true;
      stopAuto();
      qs(stageRoot, '.over-summary').textContent = dict().over_summary(score, mx, movesCount);
      qs(stageRoot, '.board-overlay').classList.add('show');
    }

    updateStatsUI();
    renderHistory();
    updatePromptPreview();
    return true;
  }

  function updateStatsUI() {
    qs(stageRoot, '.val-score').textContent = score.toLocaleString();
    qs(stageRoot, '.val-max').textContent = String(maxTile());
    qs(stageRoot, '.val-moves').textContent = movesCount.toLocaleString();
    qs(stageRoot, '.val-best').textContent = bestScore.toLocaleString();
  }

  function renderHistory() {
    const box = qs(teleRoot, '.history-ribbon');
    const lbl = box.firstElementChild;
    const chips = moveHistory.map((item, idx) => {
      const span = document.createElement('span');
      span.className = 'h-chip' + (idx === moveHistory.length - 1 ? ' latest' : '') + (item.by === 'human' ? ' human' : '');
      span.textContent = ARROWS[item.move];
      return span;
    });
    box.replaceChildren(lbl, ...chips);
  }

  function updatePromptPreview() {
    qs(insRoot, 'pre').textContent = `${lookaheadText(grid)}\n\nQuestion: Which way?`;
  }

  function renderProbs(dec) {
    lastDecision = dec;
    const d = dict();
    qs(teleRoot, '.chosen-badge').textContent = `${ARROWS[dec.chosen]} ${d.dir_name[dec.chosen]} · ${Math.round(dec.probs[dec.chosen] * 100)}%`;
    qs(teleRoot, '.timing-text').textContent = d.step_timing(dec.ms, dec.promptTokens);
    teleRoot.querySelectorAll('.prob-row').forEach((row) => {
      const m = row.dataset.move;
      const isLegal = dec.legal.includes(m);
      const pct = dec.probs[m] * 100;
      row.classList.toggle('chosen', m === dec.chosen);
      row.classList.toggle('illegal', !isLegal);
      row.querySelector('.prob-bar').style.width = `${Math.max(pct, 0.5).toFixed(1)}%`;
      row.querySelector('.prob-pct').textContent = isLegal
        ? (pct >= 99.95 ? '100%' : pct < 0.1 ? '<0.1%' : `${pct.toFixed(1)}%`)
        : d.illegal_tag;
    });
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

  function updateAutoButton() {
    const btn = qs(stageRoot, '.btn-auto');
    btn.classList.toggle('running', autoRunning);
    btn.disabled = gameOver;
    qs(stageRoot, '.auto-label').textContent = autoRunning ? dict().pause : dict().auto_play;
    qs(stageRoot, '.cadence-tag').textContent = fullSpeed ? dict().cadence_max : '0.5s';
    qs(stageRoot, '.btn-step').disabled = autoRunning || busy || gameOver;
  }

  function stopAuto() {
    autoRunning = false;
    autoToken += 1;
    interruptSleep();
    host.setBusy(false);
    updateAutoButton();
  }

  function resetGame() {
    stopAuto();
    qs(stageRoot, '.tiles-layer').replaceChildren();
    grid = emptyGrid();
    tiles = [];
    score = 0;
    movesCount = 0;
    gameOver = false;
    reachedMilestones = new Set();
    moveHistory = [];
    lastDecision = null;
    qs(stageRoot, '.board-overlay').classList.remove('show');
    qs(teleRoot, '.chosen-badge').textContent = '—';
    qs(teleRoot, '.timing-text').textContent = dict().timing_idle;
    teleRoot.querySelectorAll('.prob-row').forEach((row) => {
      row.classList.remove('chosen', 'illegal');
      row.querySelector('.prob-bar').style.width = '0%';
      row.querySelector('.prob-pct').textContent = '—';
    });
    spawnRandomTile();
    spawnRandomTile();
    updateStatsUI();
    renderHistory();
    updatePromptPreview();
    updateAutoButton();
  }

  async function predictMove(g) {
    const legal = legalMoves(g);
    if (!legal.length) return null;
    const prompt = `<|bos|><|user|>${lookaheadText(g)}\n\nQuestion: Which way?<|end|><|assistant|>`;
    const t0 = performance.now();
    let r;
    let tops = null;
    try {
      r = await host.complete({
        prompt,
        max_tokens: 1,
        temperature: 0,
        top_k: 1,
        logprobs: 4,
        logit_bias: LOGIT_BIAS,
        cache_prompt: false,
      });
      tops = r.choices?.[0]?.logprobs?.content?.[0]?.top_logprobs || [];
    } catch (e) {
      // Fallback without logprobs if a raw byte-level BPE tail token trips wllama's UTF-8 JSON serializer
      if (!/UTF-8|json\.exception/i.test(String(e?.message || e))) throw e;
      r = await host.complete({
        prompt,
        max_tokens: 1,
        temperature: 0,
        top_k: 1,
        cache_prompt: false,
      });
    }
    const ms = Math.round(performance.now() - t0);
    const promptTokens = r.timings?.prompt_n ?? r.usage?.prompt_tokens ?? 108;
    if (!tops) {
      const txt = (r.choices?.[0]?.text || '').trim();
      const chosen = legal.includes(txt) ? txt : legal[0];
      const probs = Object.fromEntries(MOVES.map((m) => [m, m === chosen ? 1 : 0]));
      return { chosen, legal, probs, ms, promptTokens };
    }
    const logp = {};
    for (const m of MOVES) {
      const hit = tops.find((x) => x.id === MOVE_IDS[m]);
      logp[m] = hit ? hit.logprob : -100;
    }
    const maxLp = Math.max(...MOVES.map((m) => logp[m]));
    const exps = {};
    let sumExp = 0;
    for (const m of MOVES) { exps[m] = Math.exp(logp[m] - maxLp); sumExp += exps[m]; }
    const probs = {};
    for (const m of MOVES) probs[m] = exps[m] / sumExp;
    let bestM = legal[0];
    for (const m of legal) if (logp[m] > logp[bestM]) bestM = m;
    return { chosen: bestM, legal, probs, ms, promptTokens };
  }

  async function runSingleStep() {
    if (busy || gameOver) return;
    if (autoRunning) stopAuto();
    busy = true;
    host.setBusy(true);
    updateAutoButton();
    qs(teleRoot, '.chosen-badge').textContent = dict().thinking;
    try {
      const dec = await predictMove(grid);
      if (dec && !gameOver) {
        renderProbs(dec);
        applyMove(dec.chosen, 'ai');
      }
    } catch (e) {
      console.error(e);
    } finally {
      busy = false;
      host.setBusy(false);
      updateAutoButton();
    }
  }

  async function startAuto() {
    if (gameOver) return;
    if (autoRunning) { stopAuto(); return; }
    autoRunning = true;
    const myToken = ++autoToken;
    host.setBusy(true);
    updateAutoButton();
    try {
      await host.ensureModel();
    } catch {
      if (myToken === autoToken) stopAuto();
      return;
    }
    while (autoRunning && myToken === autoToken && !gameOver) {
      const t0 = performance.now();
      busy = true;
      try {
        const dec = await predictMove(grid);
        if (!autoRunning || myToken !== autoToken) break;
        if (!dec) break;
        renderProbs(dec);
        applyMove(dec.chosen, 'ai');
      } catch (e) {
        console.error(e);
        stopAuto();
        break;
      } finally {
        busy = false;
        updateAutoButton();
      }
      if (!autoRunning || myToken !== autoToken || gameOver) break;
      if (!fullSpeed) {
        const wait = Math.max(0, STEP_INTERVAL_MS - (performance.now() - t0));
        if (wait > 0) await cancellableSleep(wait);
      }
    }
    if (myToken === autoToken) {
      autoRunning = false;
      host.setBusy(false);
      updateAutoButton();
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
    updateAutoButton();
    if (lastDecision) renderProbs(lastDecision);
    else qs(teleRoot, '.timing-text').textContent = d.timing_idle;
    if (gameOver) qs(stageRoot, '.over-summary').textContent = d.over_summary(score, maxTile(), movesCount);
  }

  return {
    id: '2048',
    iconSvg: ICON_SVG,
    meta: {
      zh: { title: '2048', sub: '91.5% · 均分 55.1k' },
      en: { title: '2048', sub: '91.5% · 55.1k mean' },
    },
    mount(sPane, tPane, iPane) {
      stageRoot = sPane;
      teleRoot = tPane;
      insRoot = iPane;

      sPane.innerHTML = `
        <div class="stage">
          <div class="metrics-strip cols-2048">
            <div class="metric score-box">
              <div class="label" data-t="score">得分</div>
              <div class="val val-score">0</div>
            </div>
            <div class="metric accent">
              <div class="label" data-t="max_tile">最高格</div>
              <div class="val val-max">2</div>
            </div>
            <div class="metric">
              <div class="label" data-t="moves">步数</div>
              <div class="val val-moves">0</div>
            </div>
            <div class="metric">
              <div class="label" data-t="best">最佳</div>
              <div class="val val-best">0</div>
            </div>
          </div>

          <div class="board-frame">
            <div class="edge-pulse up"></div>
            <div class="edge-pulse down"></div>
            <div class="edge-pulse left"></div>
            <div class="edge-pulse right"></div>
            <div class="milestone-toast"></div>
            <div class="board-grid">
              ${'<div class="slot"></div>'.repeat(16)}
              <div class="tiles-layer"></div>
            </div>
            <div class="board-overlay">
              <h2 data-t="game_over">本局结束</h2>
              <p class="over-summary"></p>
              <div class="overlay-actions">
                <button class="btn btn-dismiss" data-t="dismiss_overlay">确定</button>
                <button class="btn btn-primary btn-retry" data-t="play_again">再来一局</button>
              </div>
            </div>
          </div>

          <div class="controls-bar">
            <button class="btn btn-primary btn-auto">
              <span class="pulse-dot"></span>
              <span class="auto-label" data-t="auto_play">自动玩</span>
              <span class="cadence-tag">0.5s</span>
            </button>
            <button class="btn btn-step">
              <span>↦</span>
              <span data-t="step_once">走一步</span>
            </button>
            <button class="btn btn-reset">
              <span>↻</span>
              <span data-t="new_game">新局</span>
            </button>
          </div>

          <div class="board-foot">
            <span class="shortcuts-hint" data-t="shortcuts"></span>
            <div class="foot-toggles">
              <label class="letter-toggle"><input type="checkbox" class="chk-fullspeed"><span data-t="full_speed">全速运行</span></label>
              <label class="letter-toggle"><input type="checkbox" class="chk-letters"><span data-t="show_letters">显示字母编码</span></label>
            </div>
          </div>
        </div>`;

      tPane.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h2 data-t="decision_title">模型这一步怎么想</h2>
            <span class="meta chosen-badge">—</span>
          </div>
          <div class="probs">
            <div class="prob-row" data-move="up"><div class="prob-dir"><span class="arrow">↑</span><span data-t="dir_up">上</span></div><div class="prob-track"><div class="prob-bar"></div></div><div class="prob-pct">—</div></div>
            <div class="prob-row" data-move="down"><div class="prob-dir"><span class="arrow">↓</span><span data-t="dir_down">下</span></div><div class="prob-track"><div class="prob-bar"></div></div><div class="prob-pct">—</div></div>
            <div class="prob-row" data-move="left"><div class="prob-dir"><span class="arrow">←</span><span data-t="dir_left">左</span></div><div class="prob-track"><div class="prob-bar"></div></div><div class="prob-pct">—</div></div>
            <div class="prob-row" data-move="right"><div class="prob-dir"><span class="arrow">→</span><span data-t="dir_right">右</span></div><div class="prob-track"><div class="prob-bar"></div></div><div class="prob-pct">—</div></div>
          </div>
          <div class="timing-row">
            <span class="timing-text" data-t="timing_idle">等待模型走子…</span>
            <span class="threads-text"></span>
          </div>
          <div class="history-ribbon"><span class="h-lbl" data-t="recent_moves">近期走法</span></div>
        </div>`;

      iPane.innerHTML = `
        <details class="inspector">
          <summary data-t="inspector_title">模型实际读到的文本（一步前瞻）</summary>
          <div class="ins-body">
            <p class="ins-note" data-t="inspector_note"></p>
            <pre></pre>
          </div>
        </details>`;

      qs(sPane, '.btn-auto').onclick = () => startAuto();
      qs(sPane, '.btn-step').onclick = () => runSingleStep();
      qs(sPane, '.btn-reset').onclick = () => resetGame();
      qs(sPane, '.btn-dismiss').onclick = () => qs(sPane, '.board-overlay').classList.remove('show');
      qs(sPane, '.btn-retry').onclick = () => resetGame();
      qs(sPane, '.chk-letters').onchange = (e) => qs(sPane, '.board-frame').classList.toggle('show-letters', e.target.checked);
      qs(sPane, '.chk-fullspeed').onchange = (e) => {
        fullSpeed = e.target.checked;
        qs(sPane, '.board-frame').classList.toggle('full-speed', fullSpeed);
        updateAutoButton();
        if (fullSpeed) interruptSleep();
      };

      let touchStart = null;
      const bf = qs(sPane, '.board-frame');
      bf.addEventListener('touchstart', (e) => {
        if (e.touches.length === 1) touchStart = [e.touches[0].clientX, e.touches[0].clientY];
      }, { passive: true });
      bf.addEventListener('touchend', (e) => {
        if (!touchStart || autoRunning || busy) return;
        const dx = e.changedTouches[0].clientX - touchStart[0];
        const dy = e.changedTouches[0].clientY - touchStart[1];
        touchStart = null;
        if (Math.hypot(dx, dy) < 28) return;
        applyMove(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 'right' : 'left') : (dy > 0 ? 'down' : 'up'), 'human');
      }, { passive: true });

      resetGame();
      applyTexts();
    },
    onDeactivate() { stopAuto(); },
    onLangChange() { applyTexts(); },
    onRuntimeChange(lbl) { if (teleRoot) qs(teleRoot, '.threads-text').textContent = lbl; },
    onKeyDown(e) {
      if (e.key === 'Escape' && qs(stageRoot, '.board-overlay').classList.contains('show')) {
        qs(stageRoot, '.board-overlay').classList.remove('show');
        return;
      }
      if (e.code === 'Space') { e.preventDefault(); startAuto(); }
      else if (e.key === 'n' || e.key === 'N' || e.key === 'Enter') { e.preventDefault(); runSingleStep(); }
      else if (!autoRunning && !busy) {
        const map = { ArrowUp: 'up', w: 'up', W: 'up', ArrowDown: 'down', s: 'down', S: 'down', ArrowLeft: 'left', a: 'left', A: 'left', ArrowRight: 'right', d: 'right', D: 'right' };
        if (map[e.key]) { e.preventDefault(); applyMove(map[e.key], 'human'); }
      }
    },
    debug: {
      getMoves: () => movesCount,
      getScore: () => score,
      stepOnce: () => runSingleStep(),
    },
  };
}
