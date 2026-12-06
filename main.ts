// Rubik's Cube solver: Kociemba's two-phase algorithm, implemented from first
// principles in this file. No solver code is imported or copied: the cubie
// model, move tables, pruning tables and search below are all derived here.
//
// A cube is held as cubies: cp[8]/co[8] corners, ep[12]/eo[12] edges.
// Corner positions: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edge positions:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB,
//                   8 FR, 9 FL, 10 BL, 11 BR.
// A move is face*3 + power: power 0 quarter turn clockwise, 1 half turn,
// 2 counter-clockwise quarter turn. Faces: U=0, R=1, F=2, D=3, L=4, B=5.
// Applying move m: newCp[i] = cp[CP[m][i]], newCo[i] = (co[CP[m][i]] +
// CO[m][i]) mod 3, and likewise for edges mod 2.
//
// Phase 1 reaches the subgroup G1 (all corners and edges oriented, the four
// UD-slice edges inside the UD slice) with any of the 18 moves. Phase 2
// finishes inside G1 with the 10 moves U, U2, U', D, D2, D', R2, L2, F2, B2.
// Both phases are searched by iterative-deepening A* over coordinates, with
// pruning tables built by breadth-first search at startup. The search is
// budgeted by a fixed number of nodes, never by the wall clock, so two runs
// on the same set write byte-identical answers.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// The six quarter turns, as cubie permutations and orientation changes.
// CP[m][i] is the position the cubie now at position i came from; CO[m][i]
// is the twist added at position i. (These six tables are the definition of
// the six face turns in the competition's notation; the 18 moves are built
// from them by composition below.)
// ---------------------------------------------------------------------------
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// Compose two move tables: apply a, then b.
function composeMove(a, b) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = a.cp[b.cp[i]];
    co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = a.ep[b.ep[i]];
    eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves: move face*3 + power, power 0 quarter, 1 half, 2 counter.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const q = { cp: BASIC_CP[f], co: BASIC_CO[f], ep: BASIC_EP[f], eo: BASIC_EO[f] };
  const h = composeMove(q, q);
  MOVES.push(q, h, composeMove(h, q));
}
const MCP = MOVES.map((m) => m.cp);
const MCO = MOVES.map((m) => m.co);
const MEP = MOVES.map((m) => m.ep);
const MEO = MOVES.map((m) => m.eo);
const MOVE_NAMES = [
  'U', 'U2', "U'", 'R', 'R2', "R'", 'F', 'F2', "F'",
  'D', 'D2', "D'", 'L', 'L2', "L'", 'B', 'B2', "B'",
];
// Phase-2 moves (the subgroup G1's generators) and their faces.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U U2 U' D D2 D' R2 L2 F2 B2
const P2_FACE = [0, 0, 0, 3, 3, 3, 1, 4, 2, 5];

// ---------------------------------------------------------------------------
// Facelet string <-> cubie state (Kociemba order: faces U, R, F, D, L, B).
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const CORNER_BY_COLORS = new Map();
for (let j = 0; j < 8; j++) {
  CORNER_BY_COLORS.set([...CORNER_COLOR[j]].sort().join(''), j);
}
const EDGE_BY_COLORS = new Map();
for (let j = 0; j < 12; j++) {
  EDGE_BY_COLORS.set([...EDGE_COLOR[j]].sort().join(''), j);
}

function fromFacelets(s) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELET[i];
    const key = [s[f[0]], s[f[1]], s[f[2]]].sort().join('');
    const j = CORNER_BY_COLORS.get(key);
    cp[i] = j;
    // The cubie's U/D colour sits at facelet (n + co) of this corner; find n.
    const primary = CORNER_COLOR[j][0];
    co[i] = s[f[0]] === primary ? 0 : s[f[1]] === primary ? 1 : 2;
  }
  for (let i = 0; i < 12; i++) {
    const f = EDGE_FACELET[i];
    const key = [s[f[0]], s[f[1]]].sort().join('');
    const j = EDGE_BY_COLORS.get(key);
    ep[i] = j;
    eo[i] = s[f[0]] === EDGE_COLOR[j][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

function toFacelets(st) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELET[i][(n + st.co[i]) % 3]] = CORNER_COLOR[st.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELET[i][(n + st.eo[i]) % 2]] = EDGE_COLOR[st.ep[i]][n];
    }
  }
  return out.join('');
}

function applyMove(st, m) {
  const p = MCP[m];
  const o = MCO[m];
  const q = MEP[m];
  const r = MEO[m];
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[i] = st.cp[p[i]];
    co[i] = (st.co[p[i]] + o[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[i] = st.ep[q[i]];
    eo[i] = (st.eo[q[i]] + r[i]) % 2;
  }
  return { cp, co, ep, eo };
}

function isSolved(st) {
  for (let i = 0; i < 8; i++) if (st.cp[i] !== i || st.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (st.ep[i] !== i || st.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Coordinates. Twist: corner orientation as a base-3 number over the first
// seven corners (3^7 = 2187). Flip: edge orientation as bits over the first
// eleven edges (2^11 = 2048). Slice: which four of the twelve positions hold
// the UD-slice edges, as a combination index (C(12,4) = 495). Corner
// permutation and the two edge permutations are Lehmer codes (8! = 40320,
// 4! = 24).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++) {
    if (k === 0 || k === n) BINOM[n][k] = 1;
    else if (k > n) BINOM[n][k] = 0;
    else BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
  }
}
const Cnk = (n, k) => (n < 0 || k < 0 || k > n ? 0 : BINOM[n][k]);

function twistOf(co) {
  let v = 0;
  for (let i = 6; i >= 0; i--) v = v * 3 + co[i];
  return v;
}
function flipOf(eo) {
  let v = 0;
  for (let i = 10; i >= 0; i--) v = (v << 1) | eo[i];
  return v;
}
function sliceOf(ep) {
  // Positions of the four UD-slice edges, ascending. Ranked so the solved
  // set {8,9,10,11} is 0: reflect each position about 11 before ranking.
  let idx = 0;
  const pos = [];
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) pos.push(p);
  for (let j = 0; j < 4; j++) idx += Cnk(11 - pos[3 - j], j + 1);
  return idx;
}
function lehmer(a) {
  let idx = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function cpIndexOf(cp) {
  return lehmer(cp);
}
function ep8IndexOf(ep) {
  const a = [];
  for (let i = 0; i < 12; i++) if (ep[i] < 8) a.push(ep[i]);
  return lehmer(a);
}
function sliceEpIndexOf(ep) {
  const a = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) a.push(ep[i] - 8);
  return lehmer(a);
}

function coFromTwist(v) {
  const co = new Array(8).fill(0);
  let s = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = v % 3;
    s += co[i];
    v = (v / 3) | 0;
  }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
function eoFromFlip(v) {
  const eo = new Array(12).fill(0);
  let parity = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = v & 1;
    parity ^= eo[i];
    v >>= 1;
  }
  // Edge flips sum to an even number, so the twelfth edge is forced.
  eo[11] = parity;
  return eo;
}
function epFromSlice(v) {
  // Unrank the reflected positions, then reflect back: v = 0 is the solved
  // set {8,9,10,11}.
  const r = new Array(4);
  let rem = v;
  for (let k = 3; k >= 0; k--) {
    let n = k;
    while (Cnk(n + 1, k + 1) <= rem) n++;
    r[k] = n;
    rem -= Cnk(n, k + 1);
  }
  const pos = new Array(4);
  for (let k = 0; k < 4; k++) pos[k] = 11 - r[3 - k];
  const ep = new Array(12);
  let si = 0;
  let ni = 0;
  for (let p = 0; p < 12; p++) {
    if (si < 4 && pos[si] === p) {
      ep[p] = 8 + si;
      si++;
    } else {
      ep[p] = ni++;
    }
  }
  return ep;
}
function unlehmer(v, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const a = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = (v / f) | 0;
    v -= d * f;
    a[i] = avail.splice(d, 1)[0];
  }
  return a;
}
function cpFromIndex(v) {
  return unlehmer(v, 8);
}
function ep8FromIndex(v) {
  const a = unlehmer(v, 8);
  const ep = new Array(12);
  for (let p = 0; p < 8; p++) ep[p] = a[p];
  for (let p = 8; p < 12; p++) ep[p] = p;
  return ep;
}
function sliceEpFromIndex(v) {
  const a = unlehmer(v, 4);
  const ep = new Array(12);
  for (let p = 0; p < 8; p++) ep[p] = p;
  for (let p = 8; p < 12; p++) ep[p] = 8 + a[p - 8];
  return ep;
}

// Apply one move to a single coordinate array (corners or edges only).
function applyCp(cp, m) {
  const p = MCP[m];
  const n = new Array(8);
  for (let i = 0; i < 8; i++) n[i] = cp[p[i]];
  return n;
}
function applyCo(co, m) {
  const p = MCP[m];
  const o = MCO[m];
  const n = new Array(8);
  for (let i = 0; i < 8; i++) n[i] = (co[p[i]] + o[i]) % 3;
  return n;
}
function applyEp(ep, m) {
  const q = MEP[m];
  const n = new Array(12);
  for (let i = 0; i < 12; i++) n[i] = ep[q[i]];
  return n;
}
function applyEo(eo, m) {
  const q = MEP[m];
  const r = MEO[m];
  const n = new Array(12);
  for (let i = 0; i < 12; i++) n[i] = (eo[q[i]] + r[i]) % 2;
  return n;
}

// ---------------------------------------------------------------------------
// Move tables over coordinates, then pruning tables by breadth-first search.
// ---------------------------------------------------------------------------
let twM; // twistMove[2187][18]
let flM; // flipMove[2048][18]
let slM; // sliceMove[495][18]
let cpM; // cornerPermMove[40320][10] (phase-2 moves)
let e8M; // edgePermMove[40320][10]
let seM; // sliceEdgePermMove[24][10]
let twD; // twist depth[2187]
let flD; // flip depth[2048]
let slD; // slice depth[495]
let tfD; // twist+flip depth[2187*2048]
let stD; // slice+twist depth[495*2187]
let sfD; // slice+flip depth[495*2048]
let cpD; // corner perm depth[40320]
let e8D; // edge perm depth[40320]
let seD; // slice edge perm depth[24]
let cpSeD; // corner perm + slice edge perm depth[40320*24]
let e8SeD; // edge perm + slice edge perm depth[40320*24]

function buildMoveTables() {
  twM = new Uint16Array(2187 * 18);
  for (let v = 0; v < 2187; v++) {
    const co = coFromTwist(v);
    for (let m = 0; m < 18; m++) twM[v * 18 + m] = twistOf(applyCo(co, m));
  }
  flM = new Uint16Array(2048 * 18);
  for (let v = 0; v < 2048; v++) {
    const eo = eoFromFlip(v);
    for (let m = 0; m < 18; m++) flM[v * 18 + m] = flipOf(applyEo(eo, m));
  }
  slM = new Uint16Array(495 * 18);
  for (let v = 0; v < 495; v++) {
    const ep = epFromSlice(v);
    for (let m = 0; m < 18; m++) slM[v * 18 + m] = sliceOf(applyEp(ep, m));
  }
  cpM = new Uint16Array(40320 * 10);
  for (let v = 0; v < 40320; v++) {
    const cp = cpFromIndex(v);
    for (let mi = 0; mi < 10; mi++) cpM[v * 10 + mi] = cpIndexOf(applyCp(cp, P2_MOVES[mi]));
  }
  e8M = new Uint16Array(40320 * 10);
  for (let v = 0; v < 40320; v++) {
    const ep = ep8FromIndex(v);
    for (let mi = 0; mi < 10; mi++) e8M[v * 10 + mi] = ep8IndexOf(applyEp(ep, P2_MOVES[mi]));
  }
  seM = new Uint8Array(24 * 10);
  for (let v = 0; v < 24; v++) {
    const ep = sliceEpFromIndex(v);
    for (let mi = 0; mi < 10; mi++) seM[v * 10 + mi] = sliceEpIndexOf(applyEp(ep, P2_MOVES[mi]));
  }
}

// Breadth-first search over a coordinate space with a stored move table.
function bfs(n, moveTable, nMoves) {
  const depth = new Int8Array(n).fill(-1);
  const queue = new Uint32Array(n);
  let head = 0;
  let tail = 0;
  depth[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s = queue[head++];
    const d = depth[s] + 1;
    const base = s * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const t = moveTable[base + m];
      if (depth[t] < 0) {
        depth[t] = d;
        queue[tail++] = t;
      }
    }
  }
  return depth;
}

function buildPruningTables() {
  twD = bfs(2187, twM, 18);
  flD = bfs(2048, flM, 18);
  slD = bfs(495, slM, 18);
  cpD = bfs(40320, cpM, 10);
  e8D = bfs(40320, e8M, 10);
  seD = bfs(24, seM, 10);

  // Combined twist+flip table: 2187*2048 states, indexed (twist<<11)|flip.
  tfD = new Int8Array(2187 * 2048).fill(-1);
  {
    const queue = new Uint32Array(2187 * 2048);
    let head = 0;
    let tail = 0;
    tfD[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const s = queue[head++];
      const d = tfD[s] + 1;
      const tw = s >> 11;
      const fl = s & 2047;
      const twBase = tw * 18;
      const flBase = fl * 18;
      for (let m = 0; m < 18; m++) {
        const t = (twM[twBase + m] << 11) | flM[flBase + m];
        if (tfD[t] < 0) {
          tfD[t] = d;
          queue[tail++] = t;
        }
      }
    }
  }
  // Combined slice+twist table: 495*2187 states, indexed slice*2187+twist.
  stD = new Int8Array(495 * 2187).fill(-1);
  {
    const queue = new Uint32Array(495 * 2187);
    let head = 0;
    let tail = 0;
    stD[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const s = queue[head++];
      const d = stD[s] + 1;
      const sl = (s / 2187) | 0;
      const tw = s - sl * 2187;
      const slBase = sl * 18;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const t = slM[slBase + m] * 2187 + twM[twBase + m];
        if (stD[t] < 0) {
          stD[t] = d;
          queue[tail++] = t;
        }
      }
    }
  }
  // Combined slice+flip table: 495*2048 states, indexed (slice<<11)|flip.
  sfD = new Int8Array(495 * 2048).fill(-1);
  {
    const queue = new Uint32Array(495 * 2048);
    let head = 0;
    let tail = 0;
    sfD[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const s = queue[head++];
      const d = sfD[s] + 1;
      const sl = s >> 11;
      const fl = s & 2047;
      const slBase = sl * 18;
      const flBase = fl * 18;
      for (let m = 0; m < 18; m++) {
        const t = (slM[slBase + m] << 11) | flM[flBase + m];
        if (sfD[t] < 0) {
          sfD[t] = d;
          queue[tail++] = t;
        }
      }
    }
  }

  // Combined corner-perm + slice-edge-perm table: 40320*24 states, indexed cp*24+se.
  cpSeD = new Int8Array(40320 * 24).fill(-1);
  {
    const queue = new Uint32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    cpSeD[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const s = queue[head++];
      const d = cpSeD[s] + 1;
      const cp = (s / 24) | 0;
      const se = s - cp * 24;
      const cpBase = cp * 10;
      const seBase = se * 10;
      for (let mi = 0; mi < 10; mi++) {
        const t = cpM[cpBase + mi] * 24 + seM[seBase + mi];
        if (cpSeD[t] < 0) {
          cpSeD[t] = d;
          queue[tail++] = t;
        }
      }
    }
  }
  // Combined edge-perm + slice-edge-perm table: 40320*24 states, indexed e8*24+se.
  e8SeD = new Int8Array(40320 * 24).fill(-1);
  {
    const queue = new Uint32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    e8SeD[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const s = queue[head++];
      const d = e8SeD[s] + 1;
      const e8 = (s / 24) | 0;
      const se = s - e8 * 24;
      const e8Base = e8 * 10;
      const seBase = se * 10;
      for (let mi = 0; mi < 10; mi++) {
        const t = e8M[e8Base + mi] * 24 + seM[seBase + mi];
        if (e8SeD[t] < 0) {
          e8SeD[t] = d;
          queue[tail++] = t;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Search. A fixed node budget per attempt keeps the run deterministic: the
// same input always yields the same output, whatever the machine's speed.
// ---------------------------------------------------------------------------
const NODES_PER_CUBE = 6000000;
const ATTEMPT_BUDGET = 2000000; // nodes allowed for one (total depth, phase-1 depth) try
const P13_BUDGET = 4000000; // nodes allowed for a phase-1 depth 13 try (costly when it fails)
const PHASE1_MAX = 13; // phase 1 can need 13 moves to reach G1 for the shortest total
const PHASE1_MAX_A = 12; // phase A (finding any solution) never needs more than 12
const PHASE_A = [21, 22, 23, 24]; // total depths tried to find any solution

let nodesUsed = 0;
let nodeLimit = 0;
let aborted = false;
let solMoves = [];
let rootState = null;

function replay(moves) {
  let st = rootState;
  for (const m of moves) st = applyMove(st, m);
  return st;
}

function phase1Heuristic(tw, fl, sl) {
  let h = tfD[(tw << 11) | fl];
  const a = slD[sl];
  if (a > h) h = a;
  const b = stD[sl * 2187 + tw];
  if (b > h) h = b;
  const c = sfD[(sl << 11) | fl];
  if (c > h) h = c;
  return h;
}

function dfs2(cp, e8, se, depth, maxDepth, lastFace) {
  if (aborted) return false;
  let h = cpD[cp];
  const a = e8D[e8];
  if (a > h) h = a;
  const b = seD[se];
  if (b > h) h = b;
  const c = cpSeD[cp * 24 + se];
  if (c > h) h = c;
  const d = e8SeD[e8 * 24 + se];
  if (d > h) h = d;
  if (h === 0) return true;
  if (depth + h > maxDepth) return false;
  if (++nodesUsed > nodeLimit) {
    aborted = true;
    return false;
  }
  for (let mi = 0; mi < 10; mi++) {
    const f = P2_FACE[mi];
    if (f === lastFace) continue;
    // Opposite faces commute: only allow them in one order.
    if (f === (lastFace ^ 3) && f < lastFace) continue;
    solMoves.push(P2_MOVES[mi]);
    if (dfs2(cpM[cp * 10 + mi], e8M[e8 * 10 + mi], seM[se * 10 + mi], depth + 1, maxDepth, f)) return true;
    solMoves.pop();
    if (aborted) return false;
  }
  return false;
}

function dfs1(tw, fl, sl, depth, totalDepth, phase1Limit, lastFace) {
  if (aborted) return false;
  const h = phase1Heuristic(tw, fl, sl);
  if (h === 0) {
    // In the phase-1 subgroup: finish with phase-2 moves.
    const st = replay(solMoves);
    if (dfs2(cpIndexOf(st.cp), ep8IndexOf(st.ep), sliceEpIndexOf(st.ep), 0, totalDepth - depth, lastFace)) return true;
    return false;
  }
  // Phase 1 has its own depth limit: it never needs more than 12 moves to
  // reach the subgroup, and a tight limit keeps the search on paths that
  // actually get there instead of wandering deep in the full cube.
  if (depth + h > phase1Limit) return false;
  if (++nodesUsed > nodeLimit) {
    aborted = true;
    return false;
  }
  const twBase = tw * 18;
  const flBase = fl * 18;
  const slBase = sl * 18;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (f === (lastFace ^ 3) && f < lastFace) continue;
    solMoves.push(m);
    if (dfs1(twM[twBase + m], flM[flBase + m], slM[slBase + m], depth + 1, totalDepth, phase1Limit, f)) return true;
    solMoves.pop();
    if (aborted) return false;
  }
  return false;
}

function searchAtDepth(root, totalDepth, phase1Limit, limit) {
  rootState = root;
  nodesUsed = 0;
  nodeLimit = limit;
  aborted = false;
  solMoves = [];
  const ok = dfs1(twistOf(root.co), flipOf(root.eo), sliceOf(root.ep), 0, totalDepth, phase1Limit, -1);
  return { solution: ok ? solMoves.slice() : null, nodes: nodesUsed, aborted };
}

function verifySolution(root, moves) {
  let st = root;
  for (const m of moves) st = applyMove(st, m);
  return isSolved(st);
}

function solveCube(root) {
  const h1root = phase1Heuristic(twistOf(root.co), flipOf(root.eo), sliceOf(root.ep));
  let best = null;
  let remaining = NODES_PER_CUBE;
  let triedP13 = false;
  // Try one (total depth, phase-1 depth) combination; returns a solution or null.
  const attempt = (totalDepth, phase1Limit) => {
    if (remaining <= 0) return null;
    const cap = phase1Limit >= 13 ? P13_BUDGET : ATTEMPT_BUDGET;
    const budget = Math.min(cap, remaining);
    const res = searchAtDepth(root, totalDepth, phase1Limit, budget);
    remaining -= res.nodes;
    if (res.solution && verifySolution(root, res.solution)) return res.solution;
    return null;
  };
  // Phase A: find any solution, starting at the total depth where one is
  // likeliest, with the phase-1 depth rising from its lower bound (to 12).
  outer: for (const totalDepth of PHASE_A) {
    for (let p1 = h1root; p1 <= Math.min(PHASE1_MAX_A, totalDepth); p1++) {
      const sol = attempt(totalDepth, p1);
      if (sol) {
        best = sol;
        break outer;
      }
      if (remaining <= 0) break outer;
    }
  }
  if (!best) return null;
  // Phase B: try to shorten it, one total depth at a time, while budget remains.
  // A phase-1 depth of 13 is tried at most once per cube, and only while the
  // solution is still 20 moves or longer: it can shave a move off, but an
  // exhaustive depth-13 search is far costlier than the shallower ones.
  for (let totalDepth = best.length - 1; totalDepth >= 18; totalDepth--) {
    let improved = false;
    const allowP13 = !triedP13 && best.length >= 21;
    const pMax = allowP13 ? PHASE1_MAX : PHASE1_MAX_A;
    for (let p1 = h1root; p1 <= Math.min(pMax, totalDepth); p1++) {
      if (p1 >= 13) triedP13 = true;
      const sol = attempt(totalDepth, p1);
      if (sol) {
        best = sol;
        improved = true;
        break;
      }
      if (remaining <= 0) break;
    }
    if (!improved) break;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Entry point: solve every cube in the input directory.
// ---------------------------------------------------------------------------
function main() {
  buildMoveTables();
  buildPruningTables();
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const entries = readdirSync(inputDir, { withFileTypes: true });
  const ids = entries.filter((e) => e.isDirectory()).map((e) => e.name).sort();
  for (const id of ids) {
    const facelets = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
    const root = fromFacelets(facelets);
    const sol = solveCube(root);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(
      join(outputDir, id, 'solution.txt'),
      (sol ? sol.map((m) => MOVE_NAMES[m]).join(' ') : '') + '\n',
    );
  }
}

main();
