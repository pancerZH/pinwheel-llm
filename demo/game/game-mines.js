// 9x9 Minesweeper (10 mines) game module for Pinwheel Game (1:1 port of pinwheel/mines.py)

const H = 9;
const W = 9;
const N_CELLS = H * W;
const N_MINES = 10;
const SAFE_TARGET = N_CELLS - N_MINES; // 71
const ROWS = 'abcdefghi';
const CENTER = 4 * W + 4; // e5
const QUESTION = 'Safe cell?';
const MAX_NEW_TOKENS = 6;
const STEP_INTERVAL_MS = 420;

const CELL_NAMES = Array.from({ length: N_CELLS }, (_, i) => `${ROWS[Math.floor(i / W)]}${(i % W) + 1}`);
const NAME_TO_IDX = Object.fromEntries(CELL_NAMES.map((name, i) => [name, i]));

const NEIGHBORS = Array.from({ length: N_CELLS }, (_, i) => {
  const r = Math.floor(i / W), c = i % W;
  const nb = [];
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      if (dr === 0 && dc === 0) continue;
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < H && nc >= 0 && nc < W) nb.push(nr * W + nc);
    }
  }
  return nb;
});

const CENTER_SAFE = new Set([CENTER, ...NEIGHBORS[CENTER]]);
const MINE_POOL = Array.from({ length: N_CELLS }, (_, i) => i).filter((i) => !CENTER_SAFE.has(i));

export function boardText(visible, nMines = N_MINES) {
  const lines = [`Mines: ${nMines}`, '  123456789'];
  for (let r = 0; r < H; r++) {
    let rowStr = '';
    for (let c = 0; c < W; c++) {
      const v = visible[r * W + c];
      rowStr += v < 0 ? '#' : String(v);
    }
    lines.push(`${ROWS[r]}:${rowStr}`);
  }
  return lines.join('\n');
}

export function parseMove(raw) {
  const clean = raw.replace(/<\|end\|>[\s\S]*$/, '').trim();
  const tok = clean.split(/\s+/)[0];
  if (!tok || !Object.prototype.hasOwnProperty.call(NAME_TO_IDX, tok)) return null;
  return NAME_TO_IDX[tok];
}

const ICON_SVG = `<svg viewBox="0 0 64 64" aria-hidden="true">
  <rect width="64" height="64" rx="14" fill="#1a1715"/>
  <rect x="9" y="9" width="21" height="21" rx="5" fill="#ebe0d7"/>
  <text x="19.5" y="24.5" text-anchor="middle" font-family="monospace" font-weight="800" font-size="15" fill="#2264d1">1</text>
  <rect x="34" y="9" width="21" height="21" rx="5" fill="#ebe0d7"/>
  <text x="44.5" y="24.5" text-anchor="middle" font-family="monospace" font-weight="800" font-size="15" fill="#1f8a4c">2</text>
  <rect x="9" y="34" width="21" height="21" rx="5" fill="#3a322d" stroke="#5b5049" stroke-width="1.2"/>
  <rect x="34" y="34" width="21" height="21" rx="5" fill="#9e2541"/>
  <circle cx="44.5" cy="44.5" r="5.5" fill="#fff6e0"/>
  <path d="M44.5,36.5 L44.5,52.5 M36.5,44.5 L52.5,44.5 M39,39 L50,50 M50,39 L39,50" stroke="#fff6e0" stroke-width="2" stroke-linecap="round"/>
</svg>`;

const I18N = {
  zh: {
    progress: '安全格', mines_left: '地雷数', moves: '步数', wins: '胜场',
    win_title: '排雷成功！', boom_title: '踩雷了',
    dismiss_overlay: '确定', play_again: '再来一局',
    auto_play: '自动扫雷', pause: '暂停', step_once: '走一步', new_game: '新局',
    shortcuts: '<span class="kbd">Space</span> 自动/暂停 · <span class="kbd">N</span> 单步 · 点击格子手玩（右键插旗）',
    full_speed: '全速运行', cadence_max: '全速', show_coords: '显示坐标',
    decision_title: '模型这一步怎么想',
    row_head: '行预测 (a–i)', col_head: '列预测 (1–9)',
    timing_idle: '等待模型选格…', recent_moves: '翻格轨迹',
    inspector_title: '模型实际读到的文本（9×9 网格）',
    inspector_note: '开局固定翻开中心 <code>e5</code>（周围 3×3 无雷）。棋盘以对齐表头和 <code>#</code>/<code>0-8</code> 紧挨编码（严格 1 格 = 1 token），模型自回归输出 2 个 token 的安全坐标（行 <code>a..i</code> + 列 <code>1..9</code>），不插旗直接翻格。',
    thinking: '推理中…',
    step_timing: (ms, toks) => `本步 ${ms} ms · 读入 ${toks} tokens`,
    over_win: (mv, ms) => `扫完 71 个安全格 · 共 ${mv} 步 · 模型思考 ${ms} ms`,
    over_boom: (rev, mv, coord) => `点到 ${coord} 踩雷 · 已翻开 ${rev} / 71 格 · 共 ${mv} 步`,
    bad_move: (raw) => `无效或重复坐标：${raw || '(空)'}`,
  },
  en: {
    progress: 'Safe', mines_left: 'Mines', moves: 'Steps', wins: 'Wins',
    win_title: 'Board Cleared!', boom_title: 'Hit a Mine',
    dismiss_overlay: 'OK', play_again: 'Play Again',
    auto_play: 'Auto Sweep', pause: 'Pause', step_once: 'Step', new_game: 'New',
    shortcuts: '<span class="kbd">Space</span> Auto/Pause · <span class="kbd">N</span> Step · Click to play (right-click flag)',
    full_speed: 'Full speed', cadence_max: 'MAX', show_coords: 'Show coords',
    decision_title: 'Model Coordinate Prediction',
    row_head: 'Row token (a–i)', col_head: 'Col token (1–9)',
    timing_idle: 'Waiting for first step…', recent_moves: 'Opened',
    inspector_title: 'Exact Text Prompt Seen by the Model (9×9 Grid)',
    inspector_note: 'Every game starts with center <code>e5</code> opened (3×3 neighborhood mine-free). Cells are encoded tightly as <code>#</code> or <code>0-8</code> (1 cell = 1 token); the model outputs a 2-token safe coordinate (row <code>a..i</code> + col <code>1..9</code>) without flagging.',
    thinking: 'Thinking…',
    step_timing: (ms, toks) => `${ms} ms · ${toks} prompt tokens`,
    over_win: (mv, ms) => `Cleared all 71 safe cells · ${mv} steps · ${ms} ms think time`,
    over_boom: (rev, mv, coord) => `Mine at ${coord} · ${rev} / 71 revealed · ${mv} steps`,
    bad_move: (raw) => `Invalid or already-open move: ${raw || '(empty)'}`,
  },
};

export function createMinesGame(host) {
  let stageRoot, teleRoot, insRoot;
  let minesSet = new Set();
  let counts = new Array(N_CELLS).fill(0);
  let visible = new Array(N_CELLS).fill(-1);
  let flagged = new Set();
  let revealed = 0;
  let movesCount = 0;
  let totalThinkMs = 0;
  let winsCount = Number(localStorage.getItem('pinwheel_mines_wins') || 0);
  let done = false;
  let won = false;
  let boomIdx = -1;
  let lastAiIdx = -1;
  let history = []; // [{ coord, by: 'ai'|'human', boom }]
  let lastDec = null;
  let fullSpeed = false;
  let busy = false;
  let autoRunning = false;
  let autoToken = 0;
  let sleepTimer = null;
  let sleepResolve = null;

  const qs = (root, sel) => root.querySelector(sel);
  const dict = () => I18N[host.getLang()];

  function openCell(idx, by = 'ai') {
    if (done || visible[idx] !== -1) return 'noop';
    flagged.delete(idx);
    if (by === 'ai') lastAiIdx = idx;
    movesCount += 1;
    if (minesSet.has(idx)) {
      done = true;
      won = false;
      boomIdx = idx;
      history.push({ coord: CELL_NAMES[idx], by, boom: true });
      if (history.length > 20) history.shift();
      stopAuto();
      renderBoard();
      renderHistory();
      updateStatsUI();
      qs(stageRoot, '.over-title').textContent = dict().boom_title;
      qs(stageRoot, '.over-summary').textContent = dict().over_boom(revealed, movesCount, CELL_NAMES[idx]);
      qs(stageRoot, '.board-overlay').classList.add('show');
      return 'boom';
    }

    const q = [idx];
    visible[idx] = counts[idx];
    revealed += 1;
    while (q.length) {
      const u = q.shift();
      if (counts[u] === 0) {
        for (const nb of NEIGHBORS[u]) {
          if (visible[nb] === -1 && !minesSet.has(nb)) {
            visible[nb] = counts[nb];
            flagged.delete(nb);
            revealed += 1;
            if (counts[nb] === 0) q.push(nb);
          }
        }
      }
    }

    history.push({ coord: CELL_NAMES[idx], by, boom: false });
    if (history.length > 20) history.shift();

    if (revealed === SAFE_TARGET) {
      done = true;
      won = true;
      winsCount += 1;
      localStorage.setItem('pinwheel_mines_wins', String(winsCount));
      stopAuto();
      renderBoard();
      renderHistory();
      updateStatsUI();
      qs(stageRoot, '.over-title').textContent = dict().win_title;
      qs(stageRoot, '.over-summary').textContent = dict().over_win(movesCount, totalThinkMs);
      qs(stageRoot, '.board-overlay').classList.add('show');
      return 'win';
    }

    renderBoard();
    renderHistory();
    updateStatsUI();
    return 'ok';
  }

  function newGame() {
    stopAuto();
    const pool = MINE_POOL.slice();
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    minesSet = new Set(pool.slice(0, N_MINES));
    counts = new Array(N_CELLS).fill(0);
    for (const m of minesSet) {
      for (const nb of NEIGHBORS[m]) counts[nb] += 1;
    }
    visible = new Array(N_CELLS).fill(-1);
    flagged = new Set();
    revealed = 0;
    movesCount = 0;
    totalThinkMs = 0;
    done = false;
    won = false;
    boomIdx = -1;
    lastAiIdx = -1;
    history = [];
    lastDec = null;

    // Standard opening: center e5 revealed (does not count as a player step)
    const q = [CENTER];
    visible[CENTER] = counts[CENTER];
    revealed = 1;
    while (q.length) {
      const u = q.shift();
      if (counts[u] === 0) {
        for (const nb of NEIGHBORS[u]) {
          if (visible[nb] === -1 && !minesSet.has(nb)) {
            visible[nb] = counts[nb];
            revealed += 1;
            if (counts[nb] === 0) q.push(nb);
          }
        }
      }
    }

    qs(stageRoot, '.board-overlay').classList.remove('show');
    qs(teleRoot, '.chosen-badge').textContent = '—';
    qs(teleRoot, '.timing-text').textContent = dict().timing_idle;
    renderConfBars(null);
    renderBoard();
    renderHistory();
    updateStatsUI();
    updateControls();
  }

  function renderBoard() {
    const cells = stageRoot.querySelectorAll('.mcell');
    cells.forEach((btn, i) => {
      const v = visible[i];
      btn.className = 'mcell';
      if (v >= 0) {
        btn.classList.add('open');
        if (i === lastAiIdx) btn.classList.add('last-ai');
        if (v > 0) btn.classList.add(`mn-${v}`);
        btn.innerHTML = v > 0 ? String(v) : '';
      } else if (done && minesSet.has(i)) {
        btn.classList.add(i === boomIdx ? 'boom' : 'mine-reveal');
        btn.innerHTML = '✹';
      } else {
        btn.classList.add('hidden');
        if (flagged.has(i)) {
          btn.classList.add('flagged');
          btn.innerHTML = '⚑';
        } else {
          btn.innerHTML = `<span class="m-coord">${CELL_NAMES[i]}</span>`;
        }
      }
    });
    qs(insRoot, 'pre').textContent = `${boardText(visible)}\n\nQuestion: ${QUESTION}`;
  }

  function updateStatsUI() {
    qs(stageRoot, '.val-prog').textContent = `${revealed}/${SAFE_TARGET}`;
    qs(stageRoot, '.val-mines').textContent = String(N_MINES - flagged.size);
    qs(stageRoot, '.val-moves').textContent = String(movesCount);
    qs(stageRoot, '.val-wins').textContent = String(winsCount);
    updateControls();
  }

  function renderHistory() {
    const box = qs(teleRoot, '.history-ribbon');
    const lbl = box.firstElementChild;
    const chips = history.map((item, idx) => {
      const span = document.createElement('span');
      span.className = 'h-chip' + (item.boom ? ' boom' : idx === history.length - 1 ? ' latest' : '') + (item.by === 'human' && !item.boom ? ' human' : '');
      span.textContent = item.coord;
      return span;
    });
    box.replaceChildren(lbl, ...chips);
  }

  function renderConfList(el, items) {
    if (!items || !items.length) {
      el.innerHTML = '<div class="mc-row"><span class="mc-tok">—</span><div class="prob-track"><div class="prob-bar" style="width:0%"></div></div><span class="prob-pct">—</span></div>';
      return;
    }
    const rows = items.slice(0, 4).map((it, idx) => {
      const pct = it.prob * 100;
      const pctStr = pct >= 99.95 ? '100%' : pct < 0.1 ? '<0.1%' : `${pct.toFixed(1)}%`;
      return `<div class="mc-row${idx === 0 ? ' top' : ''}">
        <span class="mc-tok">${it.tok}</span>
        <div class="prob-track"><div class="prob-bar" style="width:${Math.max(pct, 1).toFixed(1)}%"></div></div>
        <span class="prob-pct">${pctStr}</span>
      </div>`;
    });
    el.innerHTML = rows.join('');
  }

  function renderConfBars(dec) {
    const rowBox = qs(teleRoot, '.conf-rows');
    const colBox = qs(teleRoot, '.conf-cols');
    if (!dec) {
      renderConfList(rowBox, null);
      renderConfList(colBox, null);
      return;
    }
    renderConfList(rowBox, dec.rowTops);
    renderConfList(colBox, dec.colTops);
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

  function updateControls() {
    const btn = qs(stageRoot, '.btn-auto');
    btn.classList.toggle('running', autoRunning);
    btn.disabled = done;
    qs(stageRoot, '.auto-label').textContent = autoRunning ? dict().pause : dict().auto_play;
    qs(stageRoot, '.cadence-tag').textContent = fullSpeed ? dict().cadence_max : '0.4s';
    qs(stageRoot, '.btn-step').disabled = autoRunning || busy || done;
  }

  function stopAuto() {
    autoRunning = false;
    autoToken += 1;
    interruptSleep();
    host.setBusy(false);
    updateControls();
  }

  function extractTops(lpItem, allowedRe) {
    if (!lpItem || !lpItem.top_logprobs) return [];
    const byTok = new Map();
    for (const x of lpItem.top_logprobs) {
      const tok = String(x.token ?? '').replace(/^Ġ/, '').trim();
      if (!allowedRe.test(tok)) continue;
      const p = Math.exp(x.logprob);
      byTok.set(tok, (byTok.get(tok) || 0) + p);
    }
    return Array.from(byTok.entries())
      .map(([tok, prob]) => ({ tok, prob }))
      .sort((a, b) => b.prob - a.prob);
  }

  async function predictStep() {
    const prompt = `<|bos|><|user|>${boardText(visible)}\n\nQuestion: ${QUESTION}<|end|><|assistant|>`;
    const t0 = performance.now();
    const r = await host.complete({
      prompt,
      max_tokens: MAX_NEW_TOKENS,
      temperature: 0,
      top_k: 1,
      logprobs: 6,
      cache_prompt: false,
    });
    const ms = Math.round(performance.now() - t0);
    const raw = r.choices?.[0]?.text || '';
    const idx = parseMove(raw);
    const lp = r.choices?.[0]?.logprobs?.content || [];
    const rowTops = extractTops(lp[0], /^[a-i]$/);
    const colTops = extractTops(lp[1], /^[1-9]$/);
    const joint = (rowTops[0]?.prob ?? 1) * (colTops[0]?.prob ?? 1);
    const promptTokens = r.timings?.prompt_n ?? r.usage?.prompt_tokens ?? 139;
    return { idx, raw: raw.trim(), rowTops, colTops, joint, ms, promptTokens };
  }

  function renderDecision(dec) {
    lastDec = dec;
    qs(teleRoot, '.timing-text').textContent = dict().step_timing(dec.ms, dec.promptTokens);
    renderConfBars(dec);
    if (dec.idx === null || dec.invalid) {
      qs(teleRoot, '.chosen-badge').textContent = 'ERR';
    } else {
      qs(teleRoot, '.chosen-badge').textContent = `${CELL_NAMES[dec.idx]} · ${Math.round(dec.joint * 100)}%`;
    }
  }

  async function runSingleStep() {
    if (busy || done) return;
    if (autoRunning) stopAuto();
    busy = true;
    host.setBusy(true);
    updateControls();
    qs(teleRoot, '.chosen-badge').textContent = dict().thinking;
    try {
      const dec = await predictStep();
      totalThinkMs += dec.ms;
      if (dec.idx === null || visible[dec.idx] !== -1) {
        dec.invalid = true;
        renderDecision(dec);
        qs(teleRoot, '.timing-text').textContent = dict().bad_move(dec.raw);
      } else {
        renderDecision(dec);
        openCell(dec.idx, 'ai');
      }
    } catch (e) {
      console.error(e);
    } finally {
      busy = false;
      host.setBusy(false);
      updateControls();
    }
  }

  async function startAuto() {
    if (done) return;
    if (autoRunning) { stopAuto(); return; }
    autoRunning = true;
    const myToken = ++autoToken;
    host.setBusy(true);
    updateControls();
    try {
      await host.ensureModel();
    } catch {
      if (myToken === autoToken) stopAuto();
      return;
    }
    while (autoRunning && myToken === autoToken && !done) {
      const t0 = performance.now();
      busy = true;
      try {
        const dec = await predictStep();
        if (!autoRunning || myToken !== autoToken) break;
        totalThinkMs += dec.ms;
        if (dec.idx === null || visible[dec.idx] !== -1) {
          dec.invalid = true;
          renderDecision(dec);
          qs(teleRoot, '.timing-text').textContent = dict().bad_move(dec.raw);
          stopAuto();
          break;
        }
        renderDecision(dec);
        openCell(dec.idx, 'ai');
      } catch (e) {
        console.error(e);
        stopAuto();
        break;
      } finally {
        busy = false;
        updateControls();
      }
      if (!autoRunning || myToken !== autoToken || done) break;
      if (!fullSpeed) {
        const wait = Math.max(0, STEP_INTERVAL_MS - (performance.now() - t0));
        if (wait > 0) await cancellableSleep(wait);
      }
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
    updateControls();
    if (lastDec) renderDecision(lastDec);
    else qs(teleRoot, '.timing-text').textContent = d.timing_idle;
    if (done) {
      qs(stageRoot, '.over-title').textContent = won ? d.win_title : d.boom_title;
      qs(stageRoot, '.over-summary').textContent = won
        ? d.over_win(movesCount, totalThinkMs)
        : d.over_boom(revealed, movesCount, CELL_NAMES[boomIdx]);
    }
  }

  return {
    id: 'mines',
    iconSvg: ICON_SVG,
    meta: {
      zh: { title: '9×9 扫雷', sub: '10 雷 · 93.1% 胜率' },
      en: { title: '9×9 Mines', sub: '10 mines · 93.1% win' },
    },
    mount(sPane, tPane, iPane) {
      stageRoot = sPane;
      teleRoot = tPane;
      insRoot = iPane;

      let rowsHtml = '';
      for (let r = 0; r < H; r++) {
        let cells = '';
        for (let c = 0; c < W; c++) {
          const idx = r * W + c;
          cells += `<button class="mcell hidden" data-idx="${idx}" aria-label="${CELL_NAMES[idx]}"></button>`;
        }
        rowsHtml += `<div class="mines-row"><span class="mines-rlbl">${ROWS[r]}</span>${cells}</div>`;
      }

      sPane.innerHTML = `
        <div class="stage">
          <div class="metrics-strip">
            <div class="metric accent">
              <div class="label" data-t="progress">安全格</div>
              <div class="val val-prog">0/71</div>
            </div>
            <div class="metric">
              <div class="label" data-t="mines_left">地雷数</div>
              <div class="val val-mines">10</div>
            </div>
            <div class="metric">
              <div class="label" data-t="moves">步数</div>
              <div class="val val-moves">0</div>
            </div>
            <div class="metric">
              <div class="label" data-t="wins">胜场</div>
              <div class="val val-wins">0</div>
            </div>
          </div>

          <div class="mines-frame">
            <div class="mines-col-head"><span></span>${'123456789'.split('').map((n) => `<span>${n}</span>`).join('')}</div>
            <div class="mines-rows">${rowsHtml}</div>
            <div class="board-overlay">
              <h2 class="over-title" data-t="win_title">排雷成功！</h2>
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
              <span class="auto-label" data-t="auto_play">自动扫雷</span>
              <span class="cadence-tag">0.4s</span>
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
              <label class="letter-toggle"><input type="checkbox" class="chk-coords"><span data-t="show_coords">显示坐标</span></label>
            </div>
          </div>
        </div>`;

      tPane.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h2 data-t="decision_title">模型这一步怎么想</h2>
            <span class="meta chosen-badge">—</span>
          </div>
          <div class="mines-conf-grid">
            <div class="mines-conf-col">
              <h3 data-t="row_head">行预测 (a–i)</h3>
              <div class="conf-rows"></div>
            </div>
            <div class="mines-conf-col">
              <h3 data-t="col_head">列预测 (1–9)</h3>
              <div class="conf-cols"></div>
            </div>
          </div>
          <div class="timing-row">
            <span class="timing-text" data-t="timing_idle">等待模型选格…</span>
            <span class="threads-text"></span>
          </div>
          <div class="history-ribbon"><span class="h-lbl" data-t="recent_moves">翻格轨迹</span></div>
        </div>`;

      iPane.innerHTML = `
        <details class="inspector">
          <summary data-t="inspector_title">模型实际读到的文本（9×9 网格）</summary>
          <div class="ins-body">
            <p class="ins-note" data-t="inspector_note"></p>
            <pre></pre>
          </div>
        </details>`;

      qs(sPane, '.btn-auto').onclick = () => startAuto();
      qs(sPane, '.btn-step').onclick = () => runSingleStep();
      qs(sPane, '.btn-reset').onclick = () => newGame();
      qs(sPane, '.btn-dismiss').onclick = () => qs(sPane, '.board-overlay').classList.remove('show');
      qs(sPane, '.btn-retry').onclick = () => newGame();
      qs(sPane, '.chk-coords').onchange = (e) => qs(sPane, '.mines-frame').classList.toggle('show-coords', e.target.checked);
      qs(sPane, '.chk-fullspeed').onchange = (e) => {
        fullSpeed = e.target.checked;
        updateControls();
        if (fullSpeed) interruptSleep();
      };

      sPane.querySelectorAll('.mcell').forEach((btn) => {
        const idx = Number(btn.dataset.idx);
        btn.addEventListener('click', () => {
          if (autoRunning || busy || done) return;
          if (flagged.has(idx)) return;
          openCell(idx, 'human');
        });
        btn.addEventListener('contextmenu', (e) => {
          e.preventDefault();
          if (autoRunning || busy || done || visible[idx] >= 0) return;
          if (flagged.has(idx)) flagged.delete(idx);
          else flagged.add(idx);
          renderBoard();
          updateStatsUI();
        });
      });

      newGame();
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
    },
    debug: {
      getState: () => ({ visible: visible.slice(), mines: Array.from(minesSet), revealed, done, won, movesCount }),
      boardText: () => boardText(visible),
      stepOnce: () => runSingleStep(),
    },
  };
}
