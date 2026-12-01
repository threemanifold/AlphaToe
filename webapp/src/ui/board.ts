import { Game, GameState } from "../games/types";
import { UltimateState, FULL } from "../games/ultimate";
import { TTTState } from "../games/tictactoe";
import { OthelloState } from "../games/othello";
import { clear, heatColor, svg } from "./dom";

export interface BoardOverlay {
  heat?: Float32Array | null; labels?: Float32Array | null; lastAction?: number | null; legal?: number[] | null; chosen?: number | null;
  flipped?: number[] | null;      // othello: the discs the last move turned over
}

/** Renders a TicTacToe, Ultimate or Othello position into an <svg>; works for the main board and for tooltips. */
export function drawBoard(root: SVGSVGElement, game: Game<GameState>, state: GameState, size: number, overlay: BoardOverlay = {},
                          onClick?: (action: number) => void): void {
  clear(root);
  if (game.name.startsWith("othello")) { drawOthello(root, game, state as unknown as OthelloState, size, overlay, onClick); return; }
  const n = game.rows, cell = size / n, ultimate = game.name === "ultimate";
  root.setAttribute("viewBox", `0 0 ${size} ${size}`);
  root.append(svg("rect", { x: 0, y: 0, width: size, height: size, rx: size * 0.02, class: "board-bg" }));
  const cells: Int8Array = ultimate ? (state as UltimateState).board : (state as TTTState).board;
  const macro: Int8Array | null = ultimate ? (state as UltimateState).macro : null;
  const active = ultimate ? (state as UltimateState).active : -1;
  const legal = new Set(overlay.legal ?? []);
  // active mini-board shading
  if (ultimate && !state.terminal) {
    for (let b = 0; b < 9; b++) {
      if (macro![b] !== 0) continue;
      if (active === -1 || active === b) {
        const [r, c] = game.actionToRC(b * 9);
        root.append(svg("rect", { x: c * cell, y: r * cell, width: 3 * cell, height: 3 * cell, class: "active-board" }));
      }
    }
  }
  // heat overlay
  if (overlay.heat) {
    let max = 0; for (let a = 0; a < overlay.heat.length; a++) max = Math.max(max, overlay.heat[a]);
    for (let a = 0; a < overlay.heat.length; a++) {
      const p = overlay.heat[a]; if (p <= 0) continue;
      const [r, c] = game.actionToRC(a);
      root.append(svg("rect", { x: c * cell + 1, y: r * cell + 1, width: cell - 2, height: cell - 2, rx: cell * 0.12, fill: heatColor(p / (max || 1)) }));
      if (overlay.labels && size >= 300 && !Number.isNaN(overlay.labels[a]) && p / (max || 1) > 0.05) {
        root.append(svg("text", { x: c * cell + cell / 2, y: r * cell + cell * 0.82, class: "cell-label", "font-size": cell * 0.26, "text-anchor": "middle" },
          [`${(overlay.labels[a] >= 0 ? "+" : "")}${overlay.labels[a].toFixed(2)}`]));
        root.append(svg("text", { x: c * cell + cell / 2, y: r * cell + cell * 0.36, class: "cell-label", "font-size": cell * 0.26, "text-anchor": "middle" },
          [`${Math.round(100 * p)}%`]));
      }
    }
  }
  // grid
  for (let i = 1; i < n; i++) {
    const thick = ultimate && i % 3 === 0;
    root.append(svg("line", { x1: i * cell, y1: 0, x2: i * cell, y2: size, class: thick ? "grid thick" : "grid" }));
    root.append(svg("line", { x1: 0, y1: i * cell, x2: size, y2: i * cell, class: thick ? "grid thick" : "grid" }));
  }
  // stones
  for (let a = 0; a < game.actionSize; a++) {
    const v = cells[a]; if (v === 0) continue;
    const [r, c] = game.actionToRC(a);
    root.append(mark(v, c * cell + cell / 2, r * cell + cell / 2, cell * 0.33, a === overlay.lastAction ? "stone last" : "stone"));
  }
  // won / full mini-boards
  if (macro) {
    for (let b = 0; b < 9; b++) {
      if (macro[b] === 0) continue;
      const [r, c] = game.actionToRC(b * 9);
      root.append(svg("rect", { x: c * cell, y: r * cell, width: 3 * cell, height: 3 * cell, class: "won-board" }));
      if (macro[b] !== FULL) root.append(mark(macro[b], c * cell + 1.5 * cell, r * cell + 1.5 * cell, cell * 1.15, "stone macro"));
    }
  }
  // chosen move ring
  if (overlay.chosen != null) {
    const [r, c] = game.actionToRC(overlay.chosen);
    root.append(svg("rect", { x: c * cell + 2, y: r * cell + 2, width: cell - 4, height: cell - 4, rx: cell * 0.15, class: "chosen" }));
  }
  // click targets
  if (onClick) {
    for (const a of legal) {
      const [r, c] = game.actionToRC(a);
      const hit = svg("rect", { x: c * cell, y: r * cell, width: cell, height: cell, class: "hit" });
      hit.addEventListener("click", () => onClick(a));
      root.append(hit);
    }
  }
}

/** Othello: discs on a green board; dots mark the human's legal moves, rings the last move and its flips.
 *  The pass action has no square, so the heat overlay and click targets skip it (the app offers a Pass button). */
function drawOthello(root: SVGSVGElement, game: Game<GameState>, state: OthelloState, size: number, overlay: BoardOverlay,
                     onClick?: (action: number) => void): void {
  const n = game.rows, cell = size / n, squares = n * n;
  root.setAttribute("viewBox", `0 0 ${size} ${size}`);
  root.append(svg("rect", { x: 0, y: 0, width: size, height: size, rx: size * 0.02, class: "board-bg othello" }));
  if (overlay.heat) {
    let max = 0; for (let a = 0; a < squares; a++) max = Math.max(max, overlay.heat[a]);
    for (let a = 0; a < squares; a++) {
      const p = overlay.heat[a]; if (p <= 0) continue;
      const [r, c] = game.actionToRC(a);
      root.append(svg("rect", { x: c * cell + 1, y: r * cell + 1, width: cell - 2, height: cell - 2, rx: cell * 0.12, fill: heatColor(p / (max || 1)) }));
      if (overlay.labels && size >= 300 && !Number.isNaN(overlay.labels[a]) && p / (max || 1) > 0.05) {
        root.append(svg("text", { x: c * cell + cell / 2, y: r * cell + cell * 0.82, class: "cell-label", "font-size": cell * 0.22, "text-anchor": "middle" },
          [`${(overlay.labels[a] >= 0 ? "+" : "")}${overlay.labels[a].toFixed(2)}`]));
        root.append(svg("text", { x: c * cell + cell / 2, y: r * cell + cell * 0.3, class: "cell-label", "font-size": cell * 0.22, "text-anchor": "middle" },
          [`${Math.round(100 * p)}%`]));
      }
    }
  }
  for (let i = 1; i < n; i++) {
    root.append(svg("line", { x1: i * cell, y1: 0, x2: i * cell, y2: size, class: "grid othello" }));
    root.append(svg("line", { x1: 0, y1: i * cell, x2: size, y2: i * cell, class: "grid othello" }));
  }
  const flipped = new Set(overlay.flipped ?? []);
  for (let a = 0; a < squares; a++) {
    const v = state.board[a]; if (v === 0) continue;
    const [r, c] = game.actionToRC(a), cx = c * cell + cell / 2, cy = r * cell + cell / 2;
    const cls = `stone disc ${v === 1 ? "black" : "white"}${flipped.has(a) ? " flipped" : ""}`;
    root.append(svg("circle", { cx, cy, r: cell * 0.4, class: cls }));
    if (a === overlay.lastAction) root.append(svg("circle", { cx, cy, r: cell * 0.08, class: "last-dot" }));
  }
  const legal = (overlay.legal ?? []).filter((a) => a < squares);
  if (!overlay.heat) for (const a of legal) {
    const [r, c] = game.actionToRC(a);
    root.append(svg("circle", { cx: c * cell + cell / 2, cy: r * cell + cell / 2, r: cell * 0.1, class: "legal-dot" }));
  }
  if (overlay.chosen != null && overlay.chosen < squares) {
    const [r, c] = game.actionToRC(overlay.chosen);
    root.append(svg("rect", { x: c * cell + 2, y: r * cell + 2, width: cell - 4, height: cell - 4, rx: cell * 0.15, class: "chosen" }));
  }
  if (onClick) for (const a of legal) {
    const [r, c] = game.actionToRC(a);
    const hit = svg("rect", { x: c * cell, y: r * cell, width: cell, height: cell, class: "hit" });
    hit.addEventListener("click", () => onClick(a));
    root.append(hit);
  }
}

function mark(v: number, cx: number, cy: number, r: number, cls: string): SVGElement {
  if (v === 1) {
    const g = svg("g", { class: cls + " x" });
    g.append(svg("line", { x1: cx - r, y1: cy - r, x2: cx + r, y2: cy + r }), svg("line", { x1: cx + r, y1: cy - r, x2: cx - r, y2: cy + r }));
    return g;
  }
  return svg("circle", { cx, cy, r: r * 0.95, class: cls + " o" });
}
