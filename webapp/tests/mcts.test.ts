import { describe, expect, it } from "vitest";
import { MCTS, Node } from "../src/search/mcts";
import { TicTacToe } from "../src/games/tictactoe";
import { loadFixture, loadModel, makeGame, replay } from "./helpers";

function runAll<T>(g: Generator<unknown, T>): T { let r = g.next(); while (!r.done) r = g.next(); return r.value; }

describe("MCTS tactics on tic-tac-toe", () => {
  const game = new TicTacToe(), net = loadModel("tictactoe");
  it("takes an immediate win and backs up exact terminal values", () => {
    // X: 0,1  O: 3,4  -> X to move wins at 2
    let s = game.initial(); for (const a of [0, 3, 1, 4]) s = game.next(s, a);
    const m = new MCTS(game, net, { rng: () => 0.5 });
    const root = runAll(m.run(new Node(s, 1), 200));
    expect(m.choose(root)).toBe(2);
    const win = root.children.get(2)!;
    expect(win.state.terminal).toBe(true);
    expect(win.value()).toBeCloseTo(-1, 6);          // stored for O, who is "to move" there
    expect(m.rootInfo(root).q[2]).toBeCloseTo(1, 6); // read from X's view
  });
  it("blocks an immediate threat", () => {
    // X: 0,8  O: 3,4 -> X to move must block at 5
    let s = game.initial(); for (const a of [0, 3, 8, 4]) s = game.next(s, a);
    const m = new MCTS(game, net, { rng: () => 0.5 });
    const root = runAll(m.run(new Node(s, 1), 300));
    expect(m.choose(root)).toBe(5);
  });
  it("emits the expected event sequence for one simulation", () => {
    const m = new MCTS(game, net);
    const root = new Node(game.initial(), 1);
    const types = [...m.run(root, 1)].map((e) => e.type);
    expect(types.slice(0, net.manifest.n_layers! + 1).every((t) => t === "net")).toBe(true);   // root expansion
    expect(types).toContain("select"); expect(types).toContain("leaf"); expect(types).toContain("backup");
    expect(types[types.length - 1]).toBe("simulation");
    expect(root.visits).toBe(1);
  });
});

for (const name of ["tictactoe", "ultimate", "othello6"]) {
  describe(`${name} search agrees with the Python search`, () => {
    const fx = loadFixture(name), net = loadModel(name), game = makeGame(name);
    it("reproduces the seeded, noise-free visit distributions (same argmax, small L1 distance)", () => {
      for (const sr of fx.searches) {
        const s = replay(game, sr.moves);
        const m = new MCTS(game, net, { rng: () => 0.5 });
        const root = runAll(m.run(new Node(s, 1), sr.sims));
        const info = m.rootInfo(root);
        const py = Float32Array.from(sr.visits);
        let l1 = 0; for (let a = 0; a < py.length; a++) l1 += Math.abs(info.visits[a] - py[a]);
        expect(l1 / sr.sims).toBeLessThan(0.15);                     // near-ties can flip a few visits
        const argmaxTs = info.visits.indexOf(Math.max(...info.visits));
        const argmaxPy = sr.visits.indexOf(Math.max(...sr.visits));
        expect(argmaxTs).toBe(argmaxPy);
        expect(Math.abs(info.value - sr.value)).toBeLessThan(0.1);
      }
    }, 60000);
  });
}
