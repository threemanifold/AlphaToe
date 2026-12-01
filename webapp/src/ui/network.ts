import { Game, GameState } from "../games/types";
import { MLP } from "../net/mlp";
import { Activations } from "../net/model";
import { clear, heatColor, svg, valueColor } from "./dom";

const PLANE_NAMES: Record<string, string[]> = {
  ultimate: ["my stones", "user's stones", "my boards", "user's boards", "legal"],
  tictactoe: ["my stones", "user's stones"],
};

/** Input planes -> hidden layer strips -> policy heat-map + value gauge, with the active layer highlighted. */
export class NetworkView {
  readonly svg: SVGSVGElement;
  constructor(container: HTMLElement, private game: Game<GameState>, private net: MLP) {
    this.svg = svg("svg", { class: "network" });
    container.append(this.svg);
  }
  setModel(game: Game<GameState>, net: MLP) { this.game = game; this.net = net; }

  render(acts: Activations | null, activeLayer: number | null): void {
    clear(this.svg);
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 300;
    this.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const [planes, rows, cols] = this.game.obsShape;
    const nLayers = this.net.trunk.length;
    const pad = 10, labelW = 70;                       // plane names sit to the left of the input planes
    const colW = (W - labelW) / (nLayers + 2.4), left = pad + labelW;
    // ---- input planes (column 0)
    const names = PLANE_NAMES[this.game.name] ?? [];
    const planeSize = Math.min(colW * 0.95, (H - 30) / planes - 6);
    const cellPx = planeSize / rows;
    for (let p = 0; p < planes; p++) {
      const y0 = 24 + p * (planeSize + 6), x0 = left + (colW * 0.95 - planeSize) / 2;
      const g = svg("g", { class: "plane" + (activeLayer === -1 ? " active" : "") });
      g.append(svg("rect", { x: x0, y: y0, width: planeSize, height: planeSize, class: "plane-bg" }));
      if (acts) for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        if (acts.input[p * rows * cols + r * cols + c] > 0.5)
          g.append(svg("rect", { x: x0 + c * cellPx + 0.5, y: y0 + r * cellPx + 0.5, width: cellPx - 1, height: cellPx - 1, class: "plane-on" }));
      }
      g.append(svg("text", { x: x0 - 6, y: y0 + planeSize / 2 + 3.5, class: "layer-label", "text-anchor": "end" }, [names[p] ?? `plane ${p}`]));
      this.svg.append(g);
    }
    this.svg.append(svg("text", { x: left + colW * 0.475, y: 12, class: "layer-title", "text-anchor": "middle" }, [`input ${planes}×${rows}×${cols}`]));
    // ---- hidden layers (columns 1..n)
    for (let i = 0; i < nLayers; i++) {
      const units = this.net.trunk[i].out, gridCols = Math.ceil(Math.sqrt(units / 2)), gridRows = Math.ceil(units / gridCols);
      const stripW = colW * 0.8, u = Math.min(stripW / gridCols, (H - 50) / gridRows);
      const x0 = left + colW * (i + 1.2) + (colW * 0.8 - u * gridCols) / 2, y0 = 24;
      const g = svg("g", { class: "layer" + (activeLayer === i ? " active" : "") });
      g.append(svg("rect", { x: x0 - 2, y: y0 - 2, width: u * gridCols + 4, height: u * gridRows + 4, class: "layer-bg" }));
      const h = acts?.hidden[i];
      if (h) {
        let max = 0; for (let k = 0; k < h.length; k++) max = Math.max(max, h[k]);
        for (let k = 0; k < units; k++) {
          if (h[k] <= 0) continue;
          g.append(svg("rect", { x: x0 + (k % gridCols) * u, y: y0 + Math.floor(k / gridCols) * u, width: Math.max(u - 0.6, 0.8), height: Math.max(u - 0.6, 0.8), fill: heatColor(h[k] / (max || 1)) }));
        }
      }
      const activeCount = h ? h.reduce((s, v) => s + (v > 0 ? 1 : 0), 0) : 0;
      g.append(svg("text", { x: x0 + u * gridCols / 2, y: 12, class: "layer-title", "text-anchor": "middle" }, [`hidden ${i + 1} · ${units} units`]));
      g.append(svg("text", { x: x0 + u * gridCols / 2, y: y0 + u * gridRows + 14, class: "layer-label", "text-anchor": "middle" }, [h ? `${activeCount} firing` : "ReLU"]));
      this.svg.append(g);
    }
    // ---- heads (last column)
    const hx = left + colW * (nLayers + 1.2), headW = colW * 1.15;
    const g = svg("g", { class: "heads" + (activeLayer === nLayers ? " active" : "") });
    const boardPx = Math.min(headW * 0.85, H * 0.5), cp = boardPx / rows;
    g.append(svg("text", { x: hx + headW / 2, y: 12, class: "layer-title", "text-anchor": "middle" }, ["policy head → move probabilities"]));
    g.append(svg("rect", { x: hx + (headW - boardPx) / 2, y: 24, width: boardPx, height: boardPx, class: "plane-bg" }));
    if (acts && acts.policy.length) {
      let max = 0; for (let a = 0; a < acts.policy.length; a++) max = Math.max(max, acts.policy[a]);
      for (let a = 0; a < acts.policy.length; a++) {
        if (acts.policy[a] <= 0) continue;
        const [r, c] = this.game.actionToRC(a);
        g.append(svg("rect", { x: hx + (headW - boardPx) / 2 + c * cp + 0.5, y: 24 + r * cp + 0.5, width: cp - 1, height: cp - 1, fill: heatColor(acts.policy[a] / (max || 1)) }));
      }
    }
    const vy = 24 + boardPx + 34;
    g.append(svg("text", { x: hx + headW / 2, y: vy - 10, class: "layer-title", "text-anchor": "middle" }, ["value head → tanh"]));
    g.append(svg("rect", { x: hx + headW * 0.1, y: vy, width: headW * 0.8, height: 14, class: "gauge-bg", rx: 7 }));
    if (acts && acts.policy.length) {
      const v = acts.value, mid = hx + headW * 0.5, half = headW * 0.4;
      g.append(svg("rect", { x: v >= 0 ? mid : mid + v * half, y: vy, width: Math.abs(v) * half, height: 14, fill: valueColor(v), rx: 7 }));
      g.append(svg("text", { x: hx + headW / 2, y: vy + 30, class: "layer-label", "text-anchor": "middle" }, [`value for the mover ${v >= 0 ? "+" : ""}${v.toFixed(3)}`]));
    }
    g.append(svg("line", { x1: hx + headW * 0.5, y1: vy - 3, x2: hx + headW * 0.5, y2: vy + 17, class: "gauge-mid" }));
    this.svg.append(g);
  }
}
