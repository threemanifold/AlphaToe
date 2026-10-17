/**
 * DOM smoke test (jsdom): mount the app on tic-tac-toe, play a move as X, let AlphaToe answer,
 * toggle inspection mode and check the tree / network views render.
 */
// @vitest-environment jsdom
import { beforeAll, describe, expect, it } from "vitest";
import { App } from "../src/ui/app";
import { loadModel } from "./helpers";

async function until(cond: () => boolean, ms = 8000): Promise<void> {
  const t0 = Date.now();
  while (!cond()) { if (Date.now() - t0 > ms) throw new Error("timeout"); await new Promise((r) => setTimeout(r, 10)); }
}

describe("AlphaToe app", () => {
  let app: App;
  beforeAll(async () => {
    (globalThis as { performance: Performance }).performance ??= { now: () => Date.now() } as Performance;
    document.body.innerHTML = '<div id="app"></div>';
    app = new App(document.getElementById("app")!, async (g) => loadModel(g));
    app.gameName = "tictactoe"; app.sims = 30;
    await app.setGame("tictactoe");
  });

  it("starts with the human as X and an empty board", () => {
    expect(app.state.terminal).toBe(false);
    expect(app.history.length).toBe(1);
    expect(document.querySelector(".status")!.textContent).toContain("Your move");
    expect(document.querySelectorAll("svg.board .hit").length).toBe(9);
  });

  it("applies a human move and AlphaToe replies", async () => {
    app.humanMove(4);
    await until(() => app.history.length >= 3 && !app.thinking);
    expect(app.history[1].action).toBe(4);
    expect(app.history[2].byAgent).toBe(true);
    expect(app.lastInfo).not.toBeNull();
    expect(document.querySelectorAll("svg.board .stone").length).toBe(2);
    expect(document.querySelector(".stats table.moves")).not.toBeNull();
  });

  it("renders the tree and network in inspection mode and animates a search", async () => {
    app.inspect = true; app.speed = 0.03; app.rootEl.classList.add("inspect"); app.sims = 8;
    app.humanMove(app.game.legalActions(app.state)[0]);
    await until(() => app.history.length >= 5 && !app.thinking, 25000);
    expect(document.querySelectorAll("svg.tree .node").length).toBeGreaterThan(1);
    expect(document.querySelectorAll("svg.network .layer").length).toBe(2);        // 2 hidden layers for the TTT net
    expect(document.querySelector(".event-line")!.textContent).toMatch(/re-rooted|AlphaToe plays/);
  }, 30000);

  it("undo returns to the human's previous position and new game resets", async () => {
    const before = app.history.length;
    app.undo();
    expect(app.history.length).toBe(before - 2);
    expect(app.isHuman(app.state.player)).toBe(true);
    app.newGame();
    await new Promise((r) => setTimeout(r, 20));
    expect(app.history.length).toBe(1);
  });

  it("plays a full game in watch mode", async () => {
    app.inspect = false; app.rootEl.classList.remove("inspect");
    app.side = "watch"; app.sims = 15; app.newGame();
    await until(() => app.state.terminal, 30000);
    expect(app.history.length).toBeGreaterThan(5);
    expect(document.querySelector(".status")!.textContent).toMatch(/wins|Draw/);
  });
});
