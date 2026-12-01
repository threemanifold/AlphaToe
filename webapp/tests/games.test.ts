import { describe, expect, it } from "vitest";
import { loadFixture, makeGame, replay } from "./helpers";
import { UltimateTicTacToe } from "../src/games/ultimate";
import { Othello, OthelloState } from "../src/games/othello";

for (const name of ["tictactoe", "ultimate", "othello6"]) {
  describe(`${name} rules match the Python implementation`, () => {
    const fx = loadFixture(name);
    const game = makeGame(name);
    it(`replays ${fx.positions.length} recorded positions with identical player / legal moves / outcome / encoding`, () => {
      for (const p of fx.positions) {
        const s = replay(game, p.moves);
        expect(s.player).toBe(p.player);
        expect(s.terminal).toBe(p.terminal);
        expect(s.outcome).toBe(p.outcome);
        expect(game.legalActions(s)).toEqual(p.legal);
        expect(Array.from(game.encode(s))).toEqual(p.obs);
      }
    });
    it("rejects illegal moves", () => {
      const s = game.initial();
      const a = game.legalActions(s)[0];
      const s2 = game.next(s, a);
      expect(() => game.next(s2, a)).toThrow();
    });
  });
}

describe("ultimate specifics", () => {
  const g = new UltimateTicTacToe();
  it("sends the opponent to the board named by the cell, or anywhere if that board is decided", () => {
    let s = g.initial();
    s = g.next(s, 4 * 9 + 0);            // centre board, top-left cell -> opponent to board 0
    expect(s.active).toBe(0);
    expect(g.legalActions(s).every((a) => Math.floor(a / 9) === 0)).toBe(true);
  });
  it("maps actions to the 9x9 grid and back", () => {
    for (let a = 0; a < 81; a++) { const [r, c] = g.actionToRC(a); expect(g.rcToAction(r, c)).toBe(a); }
  });
});

describe("othello specifics", () => {
  const sq = (g: Othello, t: string) => (Number(t.slice(1)) - 1) * g.n + "abcdefgh".indexOf(t[0]);
  const position = (g: Othello, player: 1 | -1, x: string[], o: string[]) => {
    const b = new Int8Array(g.n * g.n);
    for (const t of x) b[sq(g, t)] = 1;
    for (const t of o) b[sq(g, t)] = -1;
    return new OthelloState(b, player, g.n);
  };
  const perft = (g: Othello, s: OthelloState, d: number): number =>
    d === 0 || s.terminal ? 1 : g.legalActions(s).reduce((sum, a) => sum + perft(g, g.next(s, a), d - 1), 0);

  it("matches the published 8x8 perft counts (OEIS A124004)", () => {
    const g = new Othello(8);
    expect([1, 2, 3, 4, 5].map((d) => perft(g, g.initial(), d))).toEqual([4, 12, 56, 244, 1396]);
  });
  it("flips every bracketed line of a move", () => {
    const g = new Othello(8);
    const s = position(g, 1, ["b2", "d2", "f2"], ["c3", "d3", "e3"]);   // d4 brackets c3, d3 and e3
    expect(g.flipped(s, sq(g, "d4")).sort()).toEqual(["c3", "d3", "e3"].map((t) => sq(g, t)).sort());
    const t = g.next(s, sq(g, "d4"));
    expect(g.score(t)).toEqual([7, 0]);
    expect(t.terminal && t.outcome === 1).toBe(true);
  });
  it("forces a pass when the mover has no move, and only then", () => {
    const g = new Othello(8);
    const s = position(g, -1, ["a1"], ["b1"]);                           // O cannot bracket anything
    expect(s.terminal).toBe(false);
    expect(g.legalActions(s)).toEqual([g.pass]);
    expect(g.actionToString(g.pass)).toBe("pass");
    const t = g.next(s, g.pass);
    expect(t.player).toBe(1);
    expect(g.legalActions(t)).toEqual([sq(g, "c1")]);
    expect(() => g.next(t, g.pass)).toThrow();
    const u = g.next(t, sq(g, "c1"));
    expect(u.terminal && u.outcome === 1).toBe(true);
    expect(g.legalActions(u)).toEqual([]);
  });
});
