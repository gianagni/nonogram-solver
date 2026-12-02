// Nonogram solver: exact line solving by dynamic programming, propagation
// to a fixed point, then depth-first search that branches on whole line
// placements of the most constrained line. Deterministic: every budget is
// counted in work units, never read from the clock, so two runs write
// identical bytes. Node 22, no dependencies beyond node builtins.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget for the whole set, counted in line solves. A line solve on a
// 70 cell line costs on the order of a thousand small steps, so this keeps a
// full set comfortably inside the 60 second wall on one CPU while leaving
// the search real room on the hard instances.
const MAX_WORK = 600000;
const MAX_WORK_PER_INSTANCE = 100000;
const MAX_PROBE_WORK = 100000;
const MAX_NODES_PER_INSTANCE = 100000;
const MAX_PLACEMENT_BRANCH = 64;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line) => {
    const t = line.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells and `clue`
// its block lengths. Writes every cell into `out`: the forced value where
// all consistent placements agree, UNKNOWN where they differ. Returns false
// when no placement of the blocks fits the line at all.
//
// The method is a forward/backward pass over placements. fwd[j][i] says the
// first j blocks fit inside the prefix before i, bwd[j][i] says blocks j and
// on fit inside the suffix from i. A cell can be empty when some split of
// the blocks fits around it, and can be filled when some block placement
// covering it fits on both sides.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;

  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const empty = canEmpty[c] === 1;
    if (!canFill && !empty) return false;
    out[c] = canFill && empty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of a line's blocks consistent with its cells, and
// how often each cell is filled across them. The forward pass counts ways
// to place the first j blocks in a prefix, the backward pass ways to place
// the rest in a suffix, and a cell's fill count sums, over every block
// placement covering it, the ways on both sides. Counts are plain floats:
// exact while small, and only their ratios are used once they grow large.
function lineStats(line, clue) {
  const L = line.length;
  const k = clue.length;
  const filledBefore = new Int32Array(L + 1);
  const emptyBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let total = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) total += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) total += fwd[prev + s - 1];
      }
      fwd[base + i] = total;
    }
  }
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let total = line[i] !== FILLED ? bwd[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) total += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) total += bwd[next + e + 1];
      }
      bwd[base + i] = total;
    }
  }
  const total = fwd[k * W1 + L];
  const fillCount = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s]
        : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e]
        : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right;
      for (let c = s; c < e; c++) fillCount[c] += w;
    }
  }
  return { total, fillCount };
}

// List every placement of a line's blocks consistent with its cells, at most
// `cap` of them, in leftmost-first order. A placement is a full line of
// FILLED/EMPTY values.
function listPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      const p = new Int8Array(L);
      for (let i = 0; i < L; i++) p[i] = cur[i] === FILLED ? FILLED : EMPTY;
      out.push(p);
      return;
    }
    const len = clue[j];
    let tail = 0;
    for (let t = j + 1; t < k; t++) tail += clue[t] + 1;
    const maxStart = L - len - tail;
    for (let s = pos; s <= maxStart; s++) {
      if (out.length >= cap) return;
      let bad = false;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) { bad = true; break; }
      }
      if (bad) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) { bad = true; break; }
      }
      if (bad) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      const e = s + len;
      if (j < k - 1 && line[e] === FILLED) {
        for (let i = s; i < s + len; i++) cur[i] = 0;
        continue;
      }
      rec(j + 1, j < k - 1 ? e + 1 : e);
      for (let i = s; i < s + len; i++) cur[i] = 0;
    }
  };
  rec(0, 0);
  return out;
}

// Propagate line solving over the grid until nothing moves, solving only
// the lines flagged in `rowDirty`/`colDirty` (null means every line).
// Returns 'solved', 'stuck', 'contradiction', or 'budget'. `work` counts
// the line solves spent, against the shared budget.
function propagate(puzzle, grid, work, cap, rowDirty, colDirty) {
  const W = puzzle.width;
  const H = puzzle.height;
  if (!rowDirty) rowDirty = new Uint8Array(H).fill(1);
  if (!colDirty) colDirty = new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > cap) return 'budget';
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > cap) return 'budget';
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return 'solved';
}

// Dirty sets for a child grid built by setting one whole line: only the
// lines crossing it can change, the rest is already at a fixed point.
function perpDirty(puzzle, branch) {
  const rowDirty = new Uint8Array(puzzle.height);
  const colDirty = new Uint8Array(puzzle.width);
  if (branch.isRow) {
    for (let x = 0; x < puzzle.width; x++) colDirty[x] = 1;
  } else {
    for (let y = 0; y < puzzle.height; y++) rowDirty[y] = 1;
  }
  return [rowDirty, colDirty];
}

// Pick the line to branch on: the row with the fewest unknown cells and
// the column with the fewest, then the one of the two with fewer consistent
// placements. Returns the line's cells, its clue, and its placement stats.
function pickBranch(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const candidates = [];
  let rowBest = null;
  let rowCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < rowCount) {
      rowCount = n;
      rowBest = { isRow: true, index: y, unknowns: n };
    }
  }
  if (rowBest) candidates.push(rowBest);
  let colBest = null;
  let colCount = Infinity;
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < colCount) {
      colCount = n;
      colBest = { isRow: false, index: x, unknowns: n };
    }
  }
  if (colBest) candidates.push(colBest);
  if (candidates.length === 0) return null;
  let best = null;
  for (const cand of candidates) {
    const L = cand.isRow ? W : H;
    const line = new Int8Array(L);
    if (cand.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[cand.index * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + cand.index];
    }
    const clue = cand.isRow ? puzzle.rows[cand.index] : puzzle.cols[cand.index];
    cand.line = line;
    cand.clue = clue;
    cand.stats = lineStats(line, clue);
    if (!best || cand.stats.total < best.stats.total ||
        (cand.stats.total === best.stats.total && cand.unknowns < best.unknowns)) {
      best = cand;
    }
  }
  return best;
}

function applyPlacement(grid, puzzle, branch, placement) {
  const W = puzzle.width;
  if (branch.isRow) {
    for (let x = 0; x < W; x++) grid[branch.index * W + x] = placement[x];
  } else {
    const H = puzzle.height;
    for (let y = 0; y < H; y++) grid[y * W + branch.index] = placement[y];
  }
}

// Whether a fully set grid satisfies every clue. A cheap guard run once a
// search claims a solution, so a bad placement can never slip through.
function verifyPuzzle(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const cells = [];
    for (let x = 0; x < W; x++) cells.push(grid[y * W + x]);
    if (!same(lineClue(cells), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells = [];
    for (let y = 0; y < H; y++) cells.push(grid[y * W + x]);
    if (!same(lineClue(cells), puzzle.cols[x])) return false;
  }
  return true;
}

// Probing: for each unknown cell, try it filled and empty, propagating
// each trial on its own copy. A value that contradicts is ruled out, so
// the cell takes the other one; cells both trials agree on (in the tried
// cell's own row and column) are fixed too. Repeats until a full pass
// moves nothing. Returns 'solved', 'stuck', 'contradiction', or 'budget'.
// Probing is what cracks puzzles where line solving stalls but single
// guesses already decide cells; it runs before the search, on a bounded
// share of the instance's work.
function probe(puzzle, grid, work, cap) {
  const W = puzzle.width;
  const H = puzzle.height;
  const status = propagate(puzzle, grid, work, cap, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const rdA = new Uint8Array(H);
      const cdA = new Uint8Array(W);
      rdA[y] = 1;
      cdA[x] = 1;
      const sA = propagate(puzzle, gA, work, cap, rdA, cdA);
      if (work.n > cap) return 'budget';
      if (sA === 'solved') {
        if (verifyPuzzle(puzzle, gA)) {
          grid.set(gA);
          return 'solved';
        }
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rdB = new Uint8Array(H);
      const cdB = new Uint8Array(W);
      rdB[y] = 1;
      cdB[x] = 1;
      const sB = propagate(puzzle, gB, work, cap, rdB, cdB);
      if (work.n > cap) return 'budget';
      if (sB === 'solved') {
        if (verifyPuzzle(puzzle, gB)) {
          grid.set(gB);
          return 'solved';
        }
      }
      if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
      if (sA === 'contradiction') {
        grid.set(gB);
        moved = true;
      } else if (sB === 'contradiction') {
        grid.set(gA);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = propagate(puzzle, grid, work, cap, null, null);
          if (r !== 'stuck') return r;
        }
      }
    }
  }
  return 'stuck';
}

// Depth-first search for one solution. Returns the solved grid, or null
// when the tree is exhausted or a budget runs out. `cap` is the absolute
// work limit for this instance's search.
//
// The search runs on an explicit stack, not recursion: hard instances grow
// search trees thousands of nodes deep, past the call stack's limit.
//
// At each node the branching line is tried placement by placement, each
// propagated on its own copy. The placements that survive are kept: cells
// they all agree on are fixed at once (a placement-level probe), and only
// then does the search descend into the survivors. When a line has too many
// placements to try, the search branches on the line's most balanced
// unknown cell instead, trying the more frequent value first.
function search(puzzle, start, work, cap) {
  const W = puzzle.width;
  const H = puzzle.height;
  let nodes = 0;
  const over = () => work.n > cap || nodes > MAX_NODES_PER_INSTANCE;
  const stack = [{ grid: start, rowDirty: null, colDirty: null, phase: 'enter' }];
  while (stack.length > 0) {
    if (stack.length > 5000 || over()) return null;
    const frame = stack[stack.length - 1];
    if (frame.phase === 'enter') {
      const status = propagate(puzzle, frame.grid, work, cap, frame.rowDirty, frame.colDirty);
      if (status === 'solved') {
        if (verifyPuzzle(puzzle, frame.grid)) return frame.grid;
        stack.pop();
        continue;
      }
      if (status !== 'stuck') { stack.pop(); continue; }
      if (++nodes > MAX_NODES_PER_INSTANCE) return null;
      const branch = pickBranch(puzzle, frame.grid);
      if (!branch) { stack.pop(); continue; }
      frame.branch = branch;
      if (branch.stats.total <= MAX_PLACEMENT_BRANCH) {
        const placements = listPlacements(branch.line, branch.clue, MAX_PLACEMENT_BRANCH);
        const survivors = [];
        let solved = null;
        for (const placement of placements) {
          const next = frame.grid.slice();
          applyPlacement(next, puzzle, branch, placement);
          const st = propagate(puzzle, next, work, cap, ...perpDirty(puzzle, branch));
          if (st === 'solved') {
            if (verifyPuzzle(puzzle, next)) { solved = next; break; }
            continue;
          }
          if (st === 'stuck') survivors.push(next);
          if (over()) return null;
        }
        if (solved) return solved;
        if (survivors.length === 0) { stack.pop(); continue; }
        const changedRows = new Uint8Array(H);
        const changedCols = new Uint8Array(W);
        let agreed = false;
        for (let i = 0; i < frame.grid.length; i++) {
          if (frame.grid[i] !== UNKNOWN) continue;
          const v = survivors[0][i];
          if (v === UNKNOWN) continue;
          let all = true;
          for (let s = 1; s < survivors.length; s++) {
            if (survivors[s][i] !== v) { all = false; break; }
          }
          if (all) {
            frame.grid[i] = v;
            agreed = true;
            changedRows[(i / W) | 0] = 1;
            changedCols[i % W] = 1;
          }
        }
        if (agreed) {
          frame.rowDirty = changedRows;
          frame.colDirty = changedCols;
          continue;
        }
        frame.survivors = survivors;
        frame.index = 0;
        frame.phase = 'placements';
      } else {
        let cell = -1;
        let bestGap = Infinity;
        let firstValue = FILLED;
        for (let c = 0; c < branch.line.length; c++) {
          if (branch.line[c] !== UNKNOWN) continue;
          const freq = branch.stats.fillCount[c] / branch.stats.total;
          const gap = Math.abs(freq - 0.5);
          if (gap < bestGap) {
            bestGap = gap;
            cell = branch.isRow ? branch.index * W + c : c * W + branch.index;
            firstValue = freq >= 0.5 ? FILLED : EMPTY;
          }
        }
        if (cell < 0) { stack.pop(); continue; }
        frame.cell = cell;
        frame.firstValue = firstValue;
        frame.tried = 0;
        frame.phase = 'cells';
      }
    } else if (frame.phase === 'placements') {
      if (frame.index >= frame.survivors.length) { stack.pop(); continue; }
      const next = frame.survivors[frame.index++];
      stack.push({ grid: next, rowDirty: new Uint8Array(H), colDirty: new Uint8Array(W), phase: 'enter' });
    } else {
      if (frame.tried >= 2) { stack.pop(); continue; }
      const value = frame.tried === 0
        ? frame.firstValue
        : frame.firstValue === FILLED ? EMPTY : FILLED;
      frame.tried++;
      const next = frame.grid.slice();
      next[frame.cell] = value;
      const rowDirty = new Uint8Array(H);
      const colDirty = new Uint8Array(W);
      rowDirty[(frame.cell / W) | 0] = 1;
      colDirty[frame.cell % W] = 1;
      stack.push({ grid: next, rowDirty, colDirty, phase: 'enter' });
    }
  }
  return null;
}

function gridText(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function solveInstance(puzzle, work) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  // No single instance may eat the whole set's budget: the cap leaves room
  // for the instances that come after it.
  const cap = Math.min(MAX_WORK, work.n + MAX_WORK_PER_INSTANCE);
  const probeCap = Math.min(cap, work.n + MAX_PROBE_WORK);
  const probed = probe(puzzle, grid, work, probeCap);
  if (probed === 'solved') return grid;
  if (probed === 'contradiction') return grid;
  const found = search(puzzle, grid, work, cap);
  return found ?? grid;
}

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
}));
// Bank the easy wins first: smaller grids before larger ones, hardest last.
puzzles.sort((a, b) => (a.puzzle.width * a.puzzle.height) - (b.puzzle.width * b.puzzle.height));

const work = { n: 0 };
for (const { id, puzzle } of puzzles) {
  const grid = solveInstance(puzzle, work);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
