/** The architecture page's simulation keeps the real protocol's invariants and the shape of a run. */
import { describe, expect, it } from "vitest";
import { CFG, Sim } from "../src/arch/sim";

describe("architecture simulation", () => {
  const sim = new Sim(3);
  let overBudget = -Infinity, serverMonotone = true, maxWaiting = 0, prefetchOk = true, loadOk = true;
  const last = sim.servers.map(() => 0), served = sim.servers.map(() => 0);
  for (let t = 0; t < 150; t += 0.25) {
    sim.advance(0.25);
    overBudget = Math.max(overBudget, sim.replay.consumed - CFG.ratio * sim.replay.positions);
    sim.servers.forEach((s, i) => {
      if (s.version < last[i]) serverMonotone = false;
      last[i] = s.version;
      served[i] += s.batch.length;
    });
    maxWaiting = Math.max(maxWaiting, sim.actors.reduce((s, a) => s + a.groups.filter((g) => g.state === "wait").length, 0));
    for (const a of sim.actors) {
      const waiting = a.groups.filter((g) => g.state === "wait").length, load = a.load.reduce((x, y) => x + y, 0);
      if (load < waiting || load > CFG.groups || a.load.some((n) => n < 0)) loadOk = false;
    }
    if (sim.learnerInFlight !== CFG.prefetch) prefetchOk = false;
  }

  it("never trains past the budget", () => { expect(overBudget).toBeLessThanOrEqual(0); });
  it("keeps one request per group in flight at most", () => {
    expect(maxWaiting).toBeLessThanOrEqual(CFG.actors * CFG.groups);
    expect(loadOk).toBe(true);
  });
  it("spreads the requests over every server", () => { for (const n of served) expect(n).toBeGreaterThan(0); });
  it("keeps the learner's prefetch requests in flight", () => { expect(prefetchOk).toBe(true); });
  it("servers only move forward, at most one version behind", () => {
    expect(serverMonotone).toBe(true);
    for (const s of sim.servers) expect(sim.learner.version - s.version).toBeLessThanOrEqual(1);
  });
  it("publishes every publishEvery steps", () => {
    expect(sim.learner.version).toBe(Math.floor(sim.learner.step / CFG.publishEvery));
    expect(sim.learner.version).toBeGreaterThan(3);
  });
  it("has the shape of a run: busy actors, a learner paced by the data", () => {
    const actorBusy = sim.actors.reduce((s, a) => s + a.busy.v, 0) / sim.actors.length;
    expect(actorBusy).toBeGreaterThan(0.7);
    expect(sim.learner.busy.v).toBeLessThan(0.95);
    expect(sim.replay.window.length).toBe(CFG.windowGames);
    const s = sim.now;
    console.log(`games/s ${(sim.replay.games / s).toFixed(1)}  steps/s ${(sim.learner.step / s).toFixed(1)}  ` +
                `publish every ${(s / sim.learner.version).toFixed(1)} s  actors ${actorBusy.toFixed(2)}  ` +
                `servers ${sim.servers.map((x) => x.busy.v.toFixed(2)).join("/")}  learner ${sim.learner.busy.v.toFixed(2)}`);
  });
});
