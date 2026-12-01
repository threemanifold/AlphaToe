import { describe, expect, it } from "vitest";
import { loadFixture, loadModel, makeGame, replay } from "./helpers";

for (const name of ["tictactoe", "ultimate", "othello6"]) {
  describe(`${name} network matches PyTorch`, () => {
    const fx = loadFixture(name), net = loadModel(name), game = makeGame(name);
    it("priors and values agree on every recorded non-terminal position", () => {
      let n = 0;
      for (const p of fx.positions) {
        if (p.terminal) continue;
        const s = replay(game, p.moves);
        const mask = new Uint8Array(game.actionSize); for (const a of p.legal) mask[a] = 1;
        const acts = net.forward(game.encode(s), mask);
        expect(Math.abs(acts.value - p.value!)).toBeLessThan(2e-4);
        let sum = 0;
        for (let a = 0; a < game.actionSize; a++) { expect(Math.abs(acts.policy[a] - p.priors![a])).toBeLessThan(2e-4); sum += acts.policy[a]; }
        expect(Math.abs(sum - 1)).toBeLessThan(1e-5);
        n++;
      }
      expect(n).toBeGreaterThan(50);
    }, 60000);
    it("exposes one activation vector per trunk stage", () => {
      const s = game.initial();
      const mask = new Uint8Array(game.actionSize).fill(1);
      const steps = [...net.forwardSteps(game.encode(s), mask)];
      const m = net.manifest, [, rows, cols] = m.obs_shape;
      if (m.arch === "resnet") {                       // input conv + blocks + heads; C x n x n feature maps
        expect(steps.length).toBe(m.n_blocks! + 2);
        expect(steps[0].acts.hidden[0].length).toBe(m.channels! * rows * cols);
      } else {
        expect(steps.length).toBe(m.n_layers! + 1);
        expect(steps[0].acts.hidden[0].length).toBe(m.hidden);
      }
    });
  });
}
