import { describe, expect, it } from "vitest";
import { loadFixture, makeGame, replay } from "./helpers";
import { UltimateTicTacToe } from "../src/games/ultimate";

for (const name of ["tictactoe", "ultimate"]) {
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
