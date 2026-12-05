// 8x8 Othello game module for Pinwheel Game (rules and board text ported from pinwheel/othello.py)
//
// The model was trained on boards turned to their canonical orientation (the smallest of the 8 symmetries), so it
// reads the canonical board and its move is turned back. It answers with two tokens, column (' a'..' h') then row
// ('1'..'8'); like scripts/othello_eval.py --decode masked, it plays the legal move with the highest joint log-prob.

const COLS = 'abcdefgh';
const ROWS = '12345678';
const QUESTION = 'Move?';
const EMPTY = 0, BLACK = 1, WHITE = 2;
const STEP_INTERVAL_MS = 500;
const TOP_N = 8;
const COL_IDS = [265, 285, 276, 298, 307, 289, 322, 303]; // ' a'..' h' in tok8192
const ROW_IDS = [24, 25, 26, 27, 28, 29, 30, 31]; // '1'..'8'

const SQ_NAMES = Array.from({ length: 64 }, (_, sq) => `${COLS[sq & 7]}${ROWS[sq >> 3]}`);
const DIRS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

// Symmetry t of the square (as othello.transform): transpose if t & 4, then mirror columns if t & 1, rows if t & 2.
const SYM_SQ = Array.from({ length: 8 }, (_, t) => Array.from({ length: 64 }, (_, sq) => {
  let r = sq >> 3, c = sq & 7;
  if (t & 4) [r, c] = [c, r];
  if (t & 1) c = 7 - c;
  if (t & 2) r = 7 - r;
  return r * 8 + c;
}));
const SYM_INV_SQ = SYM_SQ.map((m) => {
  const inv = new Array(64);
  m.forEach((s, sq) => { inv[s] = sq; });
  return inv;
});

function flipsFor(cells, sq, me) {
  if (cells[sq] !== EMPTY) return [];
  const opp = 3 - me;
  const out = [];
  for (const [dr, dc] of DIRS) {
    let r = (sq >> 3) + dr, c = (sq & 7) + dc;
    const line = [];
    while (r >= 0 && r < 8 && c >= 0 && c < 8 && cells[r * 8 + c] === opp) {
      line.push(r * 8 + c);
      r += dr; c += dc;
    }
    if (line.length && r >= 0 && r < 8 && c >= 0 && c < 8 && cells[r * 8 + c] === me) out.push(...line);
  }
  return out;
}

function legalSquares(cells, me) {
  const out = [];
  for (let sq = 0; sq < 64; sq++) if (flipsFor(cells, sq, me).length) out.push(sq);
  return out;
}

function bitboard(cells, who) {
  let bb = 0n;
  for (let sq = 0; sq < 64; sq++) if (cells[sq] === who) bb |= 1n << BigInt(sq);
  return bb;
}

// The board from the mover's side (1 = me, 2 = opponent) turned to its canonical orientation, as othello.canonical:
// the smallest (me, opp) bitboard pair over the 8 symmetries, ties to the smallest t.
export function canonical(cells, me) {
  const rel = cells.map((v) => (v === EMPTY ? EMPTY : v === me ? 1 : 2));
  let best = null;
  for (let t = 0; t < 8; t++) {
    const turned = new Array(64).fill(EMPTY);
    rel.forEach((v, sq) => { turned[SYM_SQ[t][sq]] = v; });
    const key = [bitboard(turned, 1), bitboard(turned, 2)];
    if (!best || key[0] < best.key[0] || (key[0] === best.key[0] && key[1] < best.key[1])) best = { rel: turned, t, key };
  }
  return { rel: best.rel, t: best.t };
}

// othello.board_text(me, opp, show_legal=False) of a mover-relative board.
export function boardText(rel) {
  const lines = ['Othello', `  ${COLS}`];
  for (let r = 0; r < 8; r++) {
    let row = '';
    for (let c = 0; c < 8; c++) row += '+XO'[rel[r * 8 + c]];
    lines.push(`${ROWS[r]}:${row}`);
  }
  return lines.join('\n');
}

const ICON_SVG = `<svg viewBox="0 0 64 64" aria-hidden="true">
  <rect width="64" height="64" rx="14" fill="#1a1715"/>
  <rect x="8" y="8" width="48" height="48" rx="7" fill="#2f7a55"/>
  <path d="M32 8V56M8 32H56" stroke="#1f5a3d" stroke-width="1.6"/>
  <circle cx="20" cy="20" r="8.5" fill="#f4efe8"/>
  <circle cx="44" cy="44" r="8.5" fill="#f4efe8"/>
  <circle cx="44" cy="20" r="8.5" fill="#15110f"/>
  <circle cx="20" cy="44" r="8.5" fill="#15110f"/>
</svg>`;

const I18N = {
  zh: {
    black: '黑子', white: '白子', moves: '手数', record: '你的战绩',
    win_title: '你赢了！', lose_title: '模型赢了', draw_title: '平局', over_title: '终局',
    dismiss_overlay: '确定', play_again: '再来一局',
    auto_play: '模型自对弈', pause: '暂停', step_once: '模型走一步', new_game: '新局',
    play_white: '我执白（模型先手）',
    shortcuts: '<span class="kbd">Space</span> 自对弈/暂停 · <span class="kbd">N</span> 模型代走一步 · 点击带点的格子落子',
    full_speed: '全速运行', cadence_max: '全速', show_hints: '显示可落子点',
    decision_title: '模型这一步下哪里',
    pick_idle: '点击带点的格子落子，模型会接着应手；也可以点「模型自对弈」观战。',
    pick_idle_sub: '只在合法步中选联合概率最高的一步',
    pick_detail: (side, flips) => `${side} · 翻转 ${flips} 子`,
    pick_human: '你落子',
    pick_ai: (ms, calls) => `模型输出 · ${ms} ms · ${calls} 次前向`,
    pass: (side) => `${side}无子可下，跳过`,
    timing_idle: '等待模型落子…', recent_moves: '棋谱',
    cand_title: '候选（模型给出该坐标的概率）',
    inspector_title: '模型实际读到的文本（规范朝向的棋盘）',
    inspector_note: '棋盘总是从<b>该走的一方</b>看：<code>X</code> 是自己，<code>O</code> 是对手，<code>+</code> 是空格，每格 1 个 token。模型训练时只见过<b>规范朝向</b>：把棋盘在 8 种旋转/翻转里取最小的一种，所以这里显示的可能和上面的棋盘方向不同，模型的回答会再转回来。答案是 2 个 token 的坐标（列 <code>a..h</code> + 行 <code>1..8</code>），只在合法步里选概率最高的一步。',
    thinking: '推理中…',
    step_timing: (ms, toks) => `本步 ${ms} ms · 读入 ${toks} tokens`,
    over_summary: (b, w) => `黑 ${b} : 白 ${w}`,
    canon_note: (t) => (t ? `（已变换到规范朝向，对称 #${t}）` : '（原朝向即规范朝向）'),
  },
  en: {
    black: 'Black', white: 'White', moves: 'Moves', record: 'Your W-D-L',
    win_title: 'You Win!', lose_title: 'Model Wins', draw_title: 'Draw', over_title: 'Game Over',
    dismiss_overlay: 'OK', play_again: 'Play Again',
    auto_play: 'Self-play', pause: 'Pause', step_once: 'Model Move', new_game: 'New',
    play_white: 'I play White (model first)',
    shortcuts: '<span class="kbd">Space</span> Self-play/Pause · <span class="kbd">N</span> Model moves for you · Click a dotted cell to play',
    full_speed: 'Full speed', cadence_max: 'MAX', show_hints: 'Show legal moves',
    decision_title: 'Model Next Move',
    pick_idle: 'Click a dotted cell to play and the model replies, or watch it play itself with Self-play.',
    pick_idle_sub: 'Picks the legal move with the highest joint probability',
    pick_detail: (side, flips) => `${side} · flips ${flips}`,
    pick_human: 'Your move',
    pick_ai: (ms, calls) => `Model pick · ${ms} ms · ${calls} forward passes`,
    pass: (side) => `${side} has no legal move: pass`,
    timing_idle: 'Waiting for first move…', recent_moves: 'Moves',
    cand_title: 'Candidates (model probability of that answer)',
    inspector_title: 'Exact Text Prompt Seen by the Model (canonical board)',
    inspector_note: 'The board is always shown from the <b>side to move</b>: <code>X</code> is self, <code>O</code> the opponent, <code>+</code> empty, one token per cell. The model was trained only on the <b>canonical orientation</b>, the smallest of the 8 rotations/reflections, so this may be turned relative to the board above; its answer is turned back. It answers a 2-token coordinate (column <code>a..h</code> + row <code>1..8</code>) and plays the most probable legal move.',
    thinking: 'Thinking…',
    step_timing: (ms, toks) => `${ms} ms · ${toks} prompt tokens`,
    over_summary: (b, w) => `Black ${b} : White ${w}`,
    canon_note: (t) => (t ? ` (turned to canonical orientation, symmetry #${t})` : ' (already canonical)'),
  },
};

export function createOthelloGame(host) {
  let stageRoot, teleRoot, insRoot;
  let cells = [];
  let toMove = BLACK;
  let humanSide = BLACK;
  let done = false;
  let ply = 0;
  let lastSq = -1;
  let lastAiSq = -1;
  let history = []; // [{ text, by: 'ai'|'human'|'pass' }]
  let lastDec = null;
  let humanPlayed = false;
  let gameId = 0;
  let record = JSON.parse(localStorage.getItem('pinwheel_othello_record') || '[0,0,0]');
  let fullSpeed = false;
  let showHints = true;
  let busy = false;
  let autoRunning = false;
  let autoToken = 0;
  let sleepTimer = null;
  let sleepResolve = null;

  const qs = (root, sel) => root.querySelector(sel);
  const dict = () => I18N[host.getLang()];
  const sideName = (side) => (side === BLACK ? dict().black : dict().white);
  const count = (v) => cells.filter((x) => x === v).length;

  function pushHistory(item) {
    history.push(item);
    if (history.length > 64) history.shift();
  }

  // Place a disc for the side to move, then hand the turn over, passing when that side has no legal move.
  function play(sq, by, extra = {}) {
    const flips = flipsFor(cells, sq, toMove);
    if (done || !flips.length) return false;
    cells[sq] = toMove;
    for (const f of flips) cells[f] = toMove;
    lastSq = sq;
    if (by === 'ai') lastAiSq = sq;
    if (by === 'human') humanPlayed = true;
    ply += 1;
    lastDec = { sq, by, side: toMove, flips: flips.length, ...extra };
    pushHistory({ text: SQ_NAMES[sq], by });
    toMove = 3 - toMove;
    if (!legalSquares(cells, toMove).length) {
      if (!legalSquares(cells, 3 - toMove).length) {
        finish();
      } else {
        pushHistory({ text: dict().pass(sideName(toMove)), by: 'pass' });
        toMove = 3 - toMove;
      }
    }
    renderAll();
    return true;
  }

  function finish() {
    done = true;
    stopAuto();
    const b = count(BLACK), w = count(WHITE);
    if (humanPlayed) {
      const mine = humanSide === BLACK ? b : w, theirs = humanSide === BLACK ? w : b;
      record[mine > theirs ? 0 : mine === theirs ? 1 : 2] += 1;
      localStorage.setItem('pinwheel_othello_record', JSON.stringify(record));
    }
    showOverlay();
  }

  function overTitle() {
    const d = dict();
    const b = count(BLACK), w = count(WHITE);
    if (!humanPlayed) return d.over_title;
    const mine = humanSide === BLACK ? b : w, theirs = humanSide === BLACK ? w : b;
    return mine > theirs ? d.win_title : mine === theirs ? d.draw_title : d.lose_title;
  }

  function showOverlay() {
    qs(stageRoot, '.over-title').textContent = overTitle();
    qs(stageRoot, '.over-summary').textContent = dict().over_summary(count(BLACK), count(WHITE));
    qs(stageRoot, '.board-overlay').classList.add('show');
  }

  function newGame() {
    stopAuto();
    gameId += 1;
    cells = new Array(64).fill(EMPTY);
    cells[27] = WHITE; cells[36] = WHITE; // d4, e5
    cells[28] = BLACK; cells[35] = BLACK; // e4, d5
    toMove = BLACK;
    done = false;
    ply = 0;
    lastSq = -1;
    lastAiSq = -1;
    history = [];
    lastDec = null;
    humanPlayed = false;
    qs(stageRoot, '.board-overlay').classList.remove('show');
    qs(teleRoot, '.chosen-badge').textContent = '—';
    qs(teleRoot, '.timing-text').textContent = dict().timing_idle;
    qs(teleRoot, '.oth-cands').replaceChildren();
    renderAll();
    if (humanSide !== toMove) modelReply();
  }

  function renderBoard() {
    const legal = new Set(!done && toMove === humanSide && showHints ? legalSquares(cells, toMove) : []);
    stageRoot.querySelectorAll('.ocell').forEach((btn, sq) => {
      btn.className = 'ocell';
      const v = cells[sq];
      if (v !== EMPTY) {
        btn.innerHTML = `<span class="disc ${v === BLACK ? 'black' : 'white'}"></span>`;
        if (sq === lastSq) btn.classList.add(sq === lastAiSq ? 'last-ai' : 'last');
      } else {
        btn.innerHTML = legal.has(sq) ? '<span class="hint"></span>' : '';
        if (legal.has(sq)) btn.classList.add('legal');
      }
    });
    const { rel, t } = canonical(cells, toMove);
    qs(insRoot, 'pre').textContent = `${boardText(rel)}\n\nQuestion: ${QUESTION}`;
    qs(insRoot, '.canon-note').textContent = done ? '' : dict().canon_note(t);
  }

  function renderStats() {
    qs(stageRoot, '.val-black').textContent = String(count(BLACK));
    qs(stageRoot, '.val-white').textContent = String(count(WHITE));
    qs(stageRoot, '.val-moves').textContent = String(ply);
    qs(stageRoot, '.val-record').textContent = record.join('-');
    qs(stageRoot, '.turn-black').classList.toggle('on', !done && toMove === BLACK);
    qs(stageRoot, '.turn-white').classList.toggle('on', !done && toMove === WHITE);
  }

  function renderHistory() {
    const box = qs(teleRoot, '.history-ribbon');
    const lbl = box.firstElementChild;
    const chips = history.map((item, i) => {
      const span = document.createElement('span');
      span.className = 'h-chip' + (item.by === 'human' ? ' human' : '') + (item.by === 'pass' ? ' pass' : '')
        + (i === history.length - 1 && item.by === 'ai' ? ' latest' : '');
      span.textContent = item.text;
      return span;
    });
    box.replaceChildren(lbl, ...chips);
  }

  function renderLatestPick() {
    const d = dict();
    const coordEl = qs(teleRoot, '.mines-pick-coord');
    const detailEl = qs(teleRoot, '.mines-pick-detail');
    const subEl = qs(teleRoot, '.mines-pick-sub');
    if (!lastDec) {
      coordEl.className = 'mines-pick-coord idle';
      coordEl.textContent = '—';
      detailEl.textContent = d.pick_idle;
      subEl.textContent = d.pick_idle_sub;
      return;
    }
    coordEl.className = 'mines-pick-coord' + (lastDec.by === 'human' ? ' human' : '');
    coordEl.textContent = SQ_NAMES[lastDec.sq];
    detailEl.textContent = d.pick_detail(sideName(lastDec.side), lastDec.flips);
    subEl.textContent = lastDec.by === 'human' ? d.pick_human : d.pick_ai(lastDec.ms, lastDec.calls);
  }

  function renderCands(cands) {
    const box = qs(teleRoot, '.oth-cands');
    const rows = cands.slice(0, 5).map((c, i) => {
      const row = document.createElement('div');
      row.className = 'oth-cand' + (i === 0 ? ' chosen' : '');
      const pct = 100 * Math.exp(c.lp);
      row.innerHTML = `<span class="oc-sq">${SQ_NAMES[c.sq]}</span><span class="prob-track"><span class="prob-bar" style="width:${pct.toFixed(1)}%"></span></span><span class="oc-pct">${pct < 0.1 ? '<0.1' : pct.toFixed(1)}%</span>`;
      return row;
    });
    box.replaceChildren(...rows);
  }

  function renderAll() {
    renderBoard();
    renderStats();
    renderHistory();
    renderLatestPick();
    updateControls();
  }

  // Raw log-probs of the allowed tokens at the end of prompt. top_logprobs come from the unbiased logits; logit_bias
  // only keeps the sampled token legal, which is what a fallback without logprobs relies on. reuse: the prompt extends
  // the one just run by a token, so only that token is computed; a model that reads its prompt both ways (attention
  // non-causal within a batch) needs it, else that token would be read as part of the prompt. A new board is always run
  // whole: a cached prefix of another board's prompt was computed seeing that board.
  async function allowedLogprobs(prompt, ids, reuse = false) {
    const bias = Object.fromEntries(ids.map((id) => [id, 100]));
    const base = { prompt, max_tokens: 1, temperature: 0, top_k: 1, logit_bias: bias, cache_prompt: reuse };
    let r;
    try {
      r = await host.complete({ ...base, logprobs: TOP_N });
      const tops = r.choices?.[0]?.logprobs?.content?.[0]?.top_logprobs || [];
      const lp = new Map(tops.filter((x) => ids.includes(x.id)).map((x) => [x.id, x.logprob]));
      if (lp.size) return { lp, r };
    } catch (e) {
      // wllama serializes top_logprobs as JSON: a raw byte token of tok8192 in the tail is invalid UTF-8.
      if (!/UTF-8|json\.exception/i.test(String(e?.message || e))) throw e;
    }
    r = await host.complete(base);
    const text = (r.choices?.[0]?.text || '').trim();
    const id = ids.find((x) => (COL_IDS.includes(x) ? COLS[COL_IDS.indexOf(x)] : ROWS[ROW_IDS.indexOf(x)]) === text);
    return { lp: new Map([[id ?? ids[0], 0]]), r };
  }

  // The legal move with the highest log P(column) + log P(row | column), on the canonical board. Columns are tried
  // from the most probable down and stop once no remaining column can beat the best move found: log P(row) <= 0.
  async function predictMove() {
    const { rel, t } = canonical(cells, toMove);
    const legal = legalSquares(rel, 1);
    const prompt = `<|bos|><|user|>${boardText(rel)}\n\nQuestion: ${QUESTION}<|end|><|assistant|>`;
    const t0 = performance.now();
    const byCol = new Map();
    for (const sq of legal) byCol.set(sq & 7, [...(byCol.get(sq & 7) || []), sq]);
    const first = await allowedLogprobs(prompt, [...byCol.keys()].map((c) => COL_IDS[c]));
    let calls = 1;
    const cols = [...byCol.keys()].filter((c) => first.lp.has(COL_IDS[c]))
      .sort((a, b) => first.lp.get(COL_IDS[b]) - first.lp.get(COL_IDS[a]));
    const cands = [];
    let best = -Infinity;
    const colPromptN = [];
    for (const c of cols) {
      const colLp = first.lp.get(COL_IDS[c]);
      if (colLp <= best) break;
      const sqs = byCol.get(c);
      const second = await allowedLogprobs(`${prompt} ${COLS[c]}`, sqs.map((sq) => ROW_IDS[sq >> 3]), true);
      calls += 1;
      colPromptN.push(second.r.timings?.prompt_n ?? -1);
      for (const sq of sqs) {
        const rowLp = second.lp.get(ROW_IDS[sq >> 3]);
        if (rowLp === undefined) continue;
        cands.push({ sq, lp: colLp + rowLp });
        best = Math.max(best, colLp + rowLp);
      }
    }
    // Ties go to the smaller coordinate name, like best_scored in scripts/othello_eval.py.
    cands.sort((a, b) => b.lp - a.lp || SQ_NAMES[a.sq].localeCompare(SQ_NAMES[b.sq]));
    const ms = Math.round(performance.now() - t0);
    const promptTokens = first.r.timings?.prompt_n ?? first.r.usage?.prompt_tokens ?? 0;
    const pick = cands.length ? cands[0].sq : legal[0];
    return {
      sq: SYM_INV_SQ[t][pick],
      cands: cands.map((c) => ({ sq: SYM_INV_SQ[t][c.sq], lp: c.lp })),
      ms, calls, promptTokens, colPromptN,
    };
  }

  async function modelMove() {
    qs(teleRoot, '.chosen-badge').textContent = dict().thinking;
    const game = gameId;
    const dec = await predictMove();
    if (game !== gameId) return null; // a new game started while the model was thinking
    qs(teleRoot, '.timing-text').textContent = dict().step_timing(dec.ms, dec.promptTokens);
    qs(teleRoot, '.chosen-badge').textContent = `${SQ_NAMES[dec.sq]} · ${dec.ms} ms`;
    renderCands(dec.cands);
    play(dec.sq, 'ai', { ms: dec.ms, calls: dec.calls });
    return dec;
  }

  function showError(e) {
    console.error(e);
    qs(teleRoot, '.chosen-badge').textContent = 'ERR';
    qs(teleRoot, '.timing-text').textContent = String(e.message || e);
  }

  // After the human moves (or at the start as White), the model plays until it is the human's turn again.
  async function modelReply() {
    if (busy || done || autoRunning) return;
    busy = true;
    host.setBusy(true);
    updateControls();
    try {
      await host.ensureModel();
      while (!done && toMove !== humanSide && !autoRunning) {
        const t0 = performance.now();
        await modelMove();
        const wait = fullSpeed ? 0 : Math.max(0, STEP_INTERVAL_MS - (performance.now() - t0));
        if (!done && toMove !== humanSide && wait > 0) await cancellableSleep(wait);
      }
    } catch (e) {
      showError(e);
    } finally {
      busy = false;
      host.setBusy(false);
      renderAll();
    }
  }

  async function runSingleStep() {
    if (busy || done) return;
    if (autoRunning) stopAuto();
    busy = true;
    host.setBusy(true);
    updateControls();
    try {
      await modelMove();
    } catch (e) {
      showError(e);
    } finally {
      busy = false;
      host.setBusy(false);
      renderAll();
    }
    if (!done && toMove !== humanSide) modelReply();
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
    btn.disabled = done || (busy && !autoRunning);
    qs(stageRoot, '.auto-label').textContent = autoRunning ? dict().pause : dict().auto_play;
    qs(stageRoot, '.cadence-tag').textContent = fullSpeed ? dict().cadence_max : '0.5s';
    qs(stageRoot, '.btn-step').disabled = autoRunning || busy || done;
  }

  function stopAuto() {
    autoRunning = false;
    autoToken += 1;
    interruptSleep();
    host.setBusy(false);
    if (stageRoot) updateControls();
  }

  async function startAuto() {
    if (done) return;
    if (autoRunning) { stopAuto(); return; }
    if (busy) return;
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
        await modelMove();
      } catch (e) {
        showError(e);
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
      renderAll();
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
    if (!lastDec) qs(teleRoot, '.timing-text').textContent = d.timing_idle;
    renderAll();
    if (done) {
      qs(stageRoot, '.over-title').textContent = overTitle();
      qs(stageRoot, '.over-summary').textContent = d.over_summary(count(BLACK), count(WHITE));
    }
  }

  return {
    id: 'othello',
    iconSvg: ICON_SVG,
    meta: {
      zh: { title: '黑白棋', sub: '8×8 · 对 ab4 46.2%' },
      en: { title: 'Othello', sub: '8×8 · 46.2% vs ab4' },
    },
    mount(sPane, tPane, iPane) {
      stageRoot = sPane;
      teleRoot = tPane;
      insRoot = iPane;

      let rowsHtml = '';
      for (let r = 0; r < 8; r++) {
        let row = '';
        for (let c = 0; c < 8; c++) {
          const sq = r * 8 + c;
          row += `<button class="ocell" data-sq="${sq}" aria-label="${SQ_NAMES[sq]}"></button>`;
        }
        rowsHtml += `<div class="oth-row"><span class="mines-rlbl">${ROWS[r]}</span>${row}</div>`;
      }

      sPane.innerHTML = `
        <div class="stage">
          <div class="metrics-strip">
            <div class="metric turn-black">
              <div class="label" data-t="black">黑子</div>
              <div class="val val-black">2</div>
            </div>
            <div class="metric turn-white">
              <div class="label" data-t="white">白子</div>
              <div class="val val-white">2</div>
            </div>
            <div class="metric">
              <div class="label" data-t="moves">手数</div>
              <div class="val val-moves">0</div>
            </div>
            <div class="metric">
              <div class="label" data-t="record">你的战绩</div>
              <div class="val val-record">0-0-0</div>
            </div>
          </div>

          <div class="oth-frame">
            <div class="oth-col-head"><span></span>${COLS.split('').map((ch) => `<span>${ch}</span>`).join('')}</div>
            <div class="oth-board">${rowsHtml}</div>
            <div class="board-overlay">
              <h2 class="over-title">终局</h2>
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
              <span class="auto-label" data-t="auto_play">模型自对弈</span>
              <span class="cadence-tag">0.5s</span>
            </button>
            <button class="btn btn-step">
              <span>↦</span>
              <span data-t="step_once">模型走一步</span>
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
              <label class="letter-toggle"><input type="checkbox" class="chk-white"><span data-t="play_white">我执白（模型先手）</span></label>
              <label class="letter-toggle"><input type="checkbox" class="chk-hints" checked><span data-t="show_hints">显示可落子点</span></label>
            </div>
          </div>
        </div>`;

      tPane.innerHTML = `
        <div class="card">
          <div class="card-head">
            <h2 data-t="decision_title">模型这一步下哪里</h2>
            <span class="meta chosen-badge">—</span>
          </div>
          <div class="mines-latest-box">
            <div class="mines-pick">
              <span class="mines-pick-coord idle">—</span>
              <div>
                <div class="mines-pick-detail"></div>
                <div class="mines-pick-sub"></div>
              </div>
            </div>
          </div>
          <div class="oth-cands-head" data-t="cand_title">候选</div>
          <div class="oth-cands"></div>
          <div class="timing-row">
            <span class="timing-text" data-t="timing_idle">等待模型落子…</span>
            <span class="threads-text"></span>
          </div>
          <div class="history-ribbon"><span class="h-lbl" data-t="recent_moves">棋谱</span></div>
        </div>`;

      iPane.innerHTML = `
        <details class="inspector">
          <summary data-t="inspector_title">模型实际读到的文本</summary>
          <div class="ins-body">
            <p class="ins-note" data-t="inspector_note"></p>
            <p class="ins-note canon-note"></p>
            <pre></pre>
          </div>
        </details>`;

      qs(sPane, '.btn-auto').onclick = () => startAuto();
      qs(sPane, '.btn-step').onclick = () => runSingleStep();
      qs(sPane, '.btn-reset').onclick = () => newGame();
      qs(sPane, '.chk-white').onchange = (e) => {
        humanSide = e.target.checked ? WHITE : BLACK;
        newGame();
      };
      qs(sPane, '.btn-dismiss').onclick = () => qs(sPane, '.board-overlay').classList.remove('show');
      qs(sPane, '.btn-retry').onclick = () => newGame();
      qs(sPane, '.chk-hints').onchange = (e) => { showHints = e.target.checked; renderBoard(); };
      qs(sPane, '.chk-fullspeed').onchange = (e) => {
        fullSpeed = e.target.checked;
        updateControls();
        if (fullSpeed) interruptSleep();
      };

      sPane.querySelectorAll('.ocell').forEach((btn) => {
        const sq = Number(btn.dataset.sq);
        btn.addEventListener('click', () => {
          if (autoRunning || busy || done || toMove !== humanSide) return;
          if (play(sq, 'human')) modelReply();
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
      getState: () => ({ cells: cells.slice(), toMove, done, ply, black: count(BLACK), white: count(WHITE) }),
      setBoard: (c, side) => { cells = c.slice(); toMove = side; done = false; renderAll(); },
      predict: () => predictMove(),
      canonical: () => canonical(cells, toMove),
      boardText: () => boardText(canonical(cells, toMove).rel),
    },
  };
}
