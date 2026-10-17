/** Shared game contract (mirrors games/base.py). Players are +1 (X) and -1 (O). */
export type Player = 1 | -1;

export interface GameState {
  readonly player: Player;         // player to move
  readonly terminal: boolean;
  readonly outcome: number | null; // +1 X wins, -1 O wins, 0 draw, null if running
  key(): string;                   // hashable identity
}

export interface Game<S extends GameState = GameState> {
  readonly name: string;
  readonly actionSize: number;
  readonly obsShape: number[];     // (planes, rows, cols) for the network input
  readonly rows: number;           // board geometry for the UI
  readonly cols: number;
  initial(): S;
  legalActions(s: S): number[];
  next(s: S, action: number): S;
  /** Canonical observation from the mover's point of view, flattened in C order. */
  encode(s: S): Float32Array;
  /** Terminal reward for the player to move in s (negamax convention), or null. */
  rewardForMover(s: S): number | null;
  /** (row, col) of an action on the rows x cols grid. */
  actionToRC(a: number): [number, number];
  actionToString(a: number): string;
}

export function symbol(v: number): string {
  return v === 1 ? "X" : v === -1 ? "O" : ".";
}
