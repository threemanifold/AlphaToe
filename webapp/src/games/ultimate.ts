import { Game, GameState, Player } from "./types";
import { winner3x3 } from "./tictactoe";

export const FULL = 2; // macro value for a full, undecided mini-board

/** action = board * 9 + cell; both row-major (mirrors games/ultimate_tictactoe.py). */
export class UltimateState implements GameState {
  readonly outcome: number | null;
  readonly terminal: boolean;
  constructor(readonly board: Int8Array, readonly macro: Int8Array, readonly active: number, readonly player: Player) {
    const macroWin = winner3x3(macro.map((v) => (v === FULL ? 0 : v)));
    if (macroWin !== 0) this.outcome = macroWin;
    else if (macro.every((v) => v !== 0)) this.outcome = 0;
    else this.outcome = null;
    this.terminal = this.outcome !== null;
  }
  key(): string { return Array.from(this.board).join("") + "|" + Array.from(this.macro).join("") + "|" + this.active + "|" + this.player; }
}

export class UltimateTicTacToe implements Game<UltimateState> {
  readonly name = "ultimate";
  readonly actionSize = 81;
  readonly obsShape = [5, 9, 9];
  readonly rows = 9;
  readonly cols = 9;
  initial(): UltimateState { return new UltimateState(new Int8Array(81), new Int8Array(9), -1, 1); }
  legalActions(s: UltimateState): number[] {
    if (s.terminal) return [];
    const boards = s.active >= 0 && s.macro[s.active] === 0 ? [s.active] : [...Array(9).keys()].filter((b) => s.macro[b] === 0);
    const out: number[] = [];
    for (const b of boards) for (let c = 0; c < 9; c++) if (s.board[b * 9 + c] === 0) out.push(b * 9 + c);
    return out;
  }
  next(s: UltimateState, a: number): UltimateState {
    const b = Math.floor(a / 9), c = a % 9;
    if (s.terminal || s.board[a] !== 0 || s.macro[b] !== 0 || (s.active >= 0 && s.macro[s.active] === 0 && s.active !== b))
      throw new Error(`illegal action ${a}`);
    const board = new Int8Array(s.board); board[a] = s.player;
    const macro = new Int8Array(s.macro);
    const local = board.subarray(b * 9, b * 9 + 9);
    const w = winner3x3(local);
    if (w !== 0) macro[b] = w; else if (local.every((v) => v !== 0)) macro[b] = FULL;
    // the cell index decides the opponent's board; if that board is decided, any open board
    const active = macro[c] === 0 ? c : -1;
    return new UltimateState(board, macro, active, -s.player as Player);
  }
  actionToRC(a: number): [number, number] {
    const b = Math.floor(a / 9), c = a % 9;
    return [Math.floor(b / 3) * 3 + Math.floor(c / 3), (b % 3) * 3 + (c % 3)];
  }
  rcToAction(r: number, c: number): number { return (Math.floor(r / 3) * 3 + Math.floor(c / 3)) * 9 + (r % 3) * 3 + (c % 3); }
  /** planes: mine, theirs, my won boards, their won boards, legal cells; each 9x9 in global (row, col). */
  encode(s: UltimateState): Float32Array {
    const x = new Float32Array(5 * 81);
    const p = s.player;
    for (let a = 0; a < 81; a++) {
      const [r, c] = this.actionToRC(a); const i = r * 9 + c;
      const v = s.board[a] * p;
      if (v === 1) x[i] = 1; else if (v === -1) x[81 + i] = 1;
      const m = s.macro[Math.floor(a / 9)];
      if (m === p) x[162 + i] = 1; else if (m === -p) x[243 + i] = 1;
    }
    for (const a of this.legalActions(s)) { const [r, c] = this.actionToRC(a); x[324 + r * 9 + c] = 1; }
    return x;
  }
  rewardForMover(s: UltimateState): number | null { return s.outcome === null ? null : s.outcome * s.player; }
  actionToString(a: number): string { return `b${Math.floor(a / 9) + 1}c${(a % 9) + 1}`; }
}
