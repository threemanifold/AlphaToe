import { Game, GameState, Player } from "./types";

const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

export function winner3x3(cells: ArrayLike<number>): number {
  for (const [a, b, c] of LINES) {
    const v = cells[a];
    if (v !== 0 && v === cells[b] && v === cells[c]) return v;
  }
  return 0;
}

export class TTTState implements GameState {
  readonly outcome: number | null;
  readonly terminal: boolean;
  constructor(readonly board: Int8Array, readonly player: Player) {
    const w = winner3x3(board);
    const full = board.every((v) => v !== 0);
    this.outcome = w !== 0 ? w : full ? 0 : null;
    this.terminal = this.outcome !== null;
  }
  key(): string { return Array.from(this.board).join(",") + "|" + this.player; }
}

export class TicTacToe implements Game<TTTState> {
  readonly name = "tictactoe";
  readonly actionSize = 9;
  readonly obsShape = [2, 3, 3];
  readonly rows = 3;
  readonly cols = 3;
  initial(): TTTState { return new TTTState(new Int8Array(9), 1); }
  legalActions(s: TTTState): number[] {
    if (s.terminal) return [];
    const out: number[] = [];
    for (let i = 0; i < 9; i++) if (s.board[i] === 0) out.push(i);
    return out;
  }
  next(s: TTTState, a: number): TTTState {
    if (s.terminal || s.board[a] !== 0) throw new Error(`illegal action ${a}`);
    const b = new Int8Array(s.board); b[a] = s.player;
    return new TTTState(b, -s.player as Player);
  }
  encode(s: TTTState): Float32Array {
    const x = new Float32Array(18);
    for (let i = 0; i < 9; i++) {
      const v = s.board[i] * s.player;
      if (v === 1) x[i] = 1; else if (v === -1) x[9 + i] = 1;
    }
    return x;
  }
  rewardForMover(s: TTTState): number | null { return s.outcome === null ? null : s.outcome * s.player; }
  actionToRC(a: number): [number, number] { return [Math.floor(a / 3), a % 3]; }
  actionToString(a: number): string { return "abc"[a % 3] + (Math.floor(a / 3) + 1); }
}
