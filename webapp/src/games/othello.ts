import { Game, GameState, Player } from "./types";

const DIRS: [number, number][] = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

/**
 * Othello on an n x n board (mirrors games/othello.py). X (+1) is black and moves first.
 * action = row * n + col, plus n * n = pass, which is legal only when the mover has no other
 * move (an explicit action so turns always alternate for the search). The game ends when
 * neither side can move; most discs wins.
 */
export class OthelloState implements GameState {
  readonly outcome: number | null;
  readonly terminal: boolean;
  /** The mover's legal moves on the board, ascending (empty when the mover must pass). */
  readonly moves: number[];
  constructor(readonly board: Int8Array, readonly player: Player, readonly n: number) {
    this.moves = movesFor(board, player, n);
    this.terminal = this.moves.length === 0 && movesFor(board, -player as Player, n).length === 0;
    if (this.terminal) { const [x, o] = discCounts(board); this.outcome = Math.sign(x - o); }
    else this.outcome = null;
  }
  key(): string { return Array.from(this.board).join(",") + "|" + this.player; }
}

export class Othello implements Game<OthelloState> {
  readonly name: string;
  readonly actionSize: number;
  readonly obsShape: number[];
  readonly rows: number;
  readonly cols: number;
  readonly pass: number;
  constructor(readonly n = 6) {
    this.name = n === 8 ? "othello" : `othello${n}`;
    this.rows = this.cols = n;
    this.pass = n * n;
    this.actionSize = n * n + 1;
    this.obsShape = [4, n, n];
  }
  initial(): OthelloState {
    const n = this.n, m = n / 2, b = new Int8Array(n * n);
    b[(m - 1) * n + m] = b[m * n + m - 1] = 1;          // X on the anti-diagonal of the centre
    b[(m - 1) * n + m - 1] = b[m * n + m] = -1;
    return new OthelloState(b, 1, n);
  }
  legalActions(s: OthelloState): number[] {
    if (s.terminal) return [];
    return s.moves.length ? s.moves : [this.pass];
  }
  next(s: OthelloState, a: number): OthelloState {
    if (s.terminal) throw new Error(`illegal action ${a}: the game is over`);
    if (a === this.pass) {
      if (s.moves.length) throw new Error("pass is only legal without another move");
      return new OthelloState(s.board, -s.player as Player, this.n);
    }
    if (!s.moves.includes(a)) throw new Error(`illegal action ${a}`);
    const b = new Int8Array(s.board);
    for (const i of flips(s.board, s.player, this.n, a)) b[i] = s.player;
    b[a] = s.player;
    return new OthelloState(b, -s.player as Player, this.n);
  }
  /** Squares the move `a` would flip in `s` (empty for a pass). */
  flipped(s: OthelloState, a: number): number[] { return a === this.pass ? [] : flips(s.board, s.player, this.n, a); }
  /** Disc counts [X, O]. */
  score(s: OthelloState): [number, number] { return discCounts(s.board); }
  /** planes: my discs, opponent discs, my legal moves, ones (the board itself; see games/othello.py). */
  encode(s: OthelloState): Float32Array {
    const n2 = this.n * this.n, x = new Float32Array(4 * n2);
    for (let i = 0; i < n2; i++) {
      const v = s.board[i] * s.player;
      if (v === 1) x[i] = 1; else if (v === -1) x[n2 + i] = 1;
      x[3 * n2 + i] = 1;
    }
    if (!s.terminal) for (const a of s.moves) x[2 * n2 + a] = 1;
    return x;
  }
  rewardForMover(s: OthelloState): number | null { return s.outcome === null ? null : s.outcome * s.player; }
  /** The pass has no square: it maps to (n, 0), one row below the board; renderers skip it. */
  actionToRC(a: number): [number, number] { return [Math.floor(a / this.n), a % this.n]; }
  actionToString(a: number): string { return a === this.pass ? "pass" : "abcdefgh"[a % this.n] + (Math.floor(a / this.n) + 1); }
}

function inside(r: number, c: number, n: number): boolean { return r >= 0 && r < n && c >= 0 && c < n; }

function flips(board: Int8Array, p: number, n: number, a: number): number[] {
  const out: number[] = [], r0 = Math.floor(a / n), c0 = a % n;
  for (const [dr, dc] of DIRS) {
    const run: number[] = [];
    let r = r0 + dr, c = c0 + dc;
    while (inside(r, c, n) && board[r * n + c] === -p) { run.push(r * n + c); r += dr; c += dc; }
    if (run.length && inside(r, c, n) && board[r * n + c] === p) out.push(...run);
  }
  return out;
}

function movesFor(board: Int8Array, p: Player, n: number): number[] {
  const out: number[] = [];
  for (let a = 0; a < n * n; a++) if (board[a] === 0 && flips(board, p, n, a).length) out.push(a);
  return out;
}

function discCounts(board: Int8Array): [number, number] {
  let x = 0, o = 0;
  for (const v of board) { if (v === 1) x++; else if (v === -1) o++; }
  return [x, o];
}
