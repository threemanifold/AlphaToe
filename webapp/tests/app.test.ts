/**
 * DOM smoke test (jsdom): mount the app on tic-tac-toe, play a move as X, let AlphaToe answer,
 * toggle inspection mode and check the tree / network views render.
 */
// @vitest-environment jsdom
import { beforeAll, describe, expect, it } from "vitest";
import { App } from "../src/ui/app";
import { OthelloState } from "../src/games/othello";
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

describe("AlphaToe app on Othello", () => {
  let app: App;
  beforeAll(async () => {
    document.body.innerHTML = '<div id="app"></div>';
    app = new App(document.getElementById("app")!, async (g) => loadModel(g));
    app.sims = 4;
    await app.setGame("othello6");
  });

  it("offers Ultimate and Othello in the selector, names the sides Black / White, hides the layer view", () => {
    const options = [...document.querySelectorAll("header select")[0].querySelectorAll("option")].map((o) => o.textContent);
    expect(options).toEqual(["Ultimate TicTacToe", "Othello 6×6"]);
    expect(document.querySelector(".status")!.textContent).toBe("Your move as Black.");
    expect(document.querySelector(".score")!.textContent).toBe("Black 2 · White 2");
    expect(document.querySelectorAll("svg.board .disc").length).toBe(4);
    expect(document.querySelectorAll("svg.board .hit").length).toBe(4);
    expect(app.rootEl.classList.contains("no-net")).toBe(true);
    expect(document.querySelector(".howto-caption")!.textContent).toMatch(/^Black played [a-f][1-6] and turned over \d+ discs/);
  });

  it("flips discs on a human move and AlphaToe replies as White", async () => {
    app.humanMove(app.game.legalActions(app.state)[0]);
    expect(document.querySelectorAll("svg.board .disc.flipped").length).toBe(1);
    await until(() => app.history.length >= 3 && !app.thinking);
    expect(app.history[2].byAgent).toBe(true);
    expect(document.querySelector(".stats")!.textContent).toContain("resnet 4x64 network");
  });

  it("shows a Pass button when the human's only move is a pass, and passing hands the move over", async () => {
    // White (the human) to move with no bracketing move: a1 X, b1 O
    const board = new Int8Array(36); board[0] = 1; board[1] = -1;
    const s = new OthelloState(board, -1, 6);
    const internals = app as unknown as { renderAll(): void; cancelThinking(): void };
    app.side = "O"; app.newGame(); internals.cancelThinking();       // newGame starts AlphaToe's search as Black
    app.state = s as unknown as typeof app.state; app.history = [{ state: app.state, action: null, info: null, byAgent: false }];
    internals.renderAll();
    const pass = document.querySelector(".pass-btn") as HTMLButtonElement;
    expect(pass.classList.contains("hidden")).toBe(false);
    expect(document.querySelector(".status")!.textContent).toContain("no legal move");
    pass.click();
    expect(app.history[1].action).toBe(36);
    await until(() => app.state.terminal);                       // Black plays c1 and nobody can move
    expect(document.querySelector(".status")!.textContent).toBe("Black wins! AlphaToe wins.");
    expect(pass.classList.contains("hidden")).toBe(true);
  });
});
