import { Game, GameState } from "../games/types";
import { Node } from "../search/mcts";
import { clear, svg, valueColor } from "./dom";
import { drawBoard } from "./board";

export interface TreeHighlight { path?: Node<GameState>[]; active?: Node<GameState> | null; kind?: "select" | "leaf" | "net" | "expand" | "backup" | null }

/** Display budget per zoom level: zooming in reveals more depth and more children per node. */
const DETAIL = [
  { minScale: 0, maxDepth: 3, topK: [5, 3, 2] },
  { minScale: 1.5, maxDepth: 4, topK: [6, 4, 3, 2] },
  { minScale: 2.5, maxDepth: 6, topK: [8, 5, 4, 3, 2, 2] },
];

/** Top-k-per-level layout of the search tree. Node area ~ visits, colour = Q from the root player's view.
 *  The animated path is always drawn in full (beyond the depth budget) so the descent to the leaf is visible.
 *  Wheel = zoom at the cursor, drag = pan, buttons = zoom / fit. */
export class TreeView {
  readonly svg: SVGSVGElement;
  private tooltip: HTMLDivElement;
  private tipBoard: SVGSVGElement;
  private scale = 1; private cx = 0.5; private cy = 0.5;   // zoom factor and view centre as fractions of the base canvas
  private last: { root: Node<GameState> | null; hl: TreeHighlight } = { root: null, hl: {} };
  private drag: { x: number; y: number; cx: number; cy: number } | null = null;
  constructor(container: HTMLElement, private game: Game<GameState>) {
    this.svg = svg("svg", { class: "tree" });
    this.tooltip = document.createElement("div"); this.tooltip.className = "tooltip hidden";
    this.tipBoard = svg("svg", { class: "tip-board", width: 120, height: 120 });
    this.tooltip.append(this.tipBoard, document.createElement("div"));
    const zoomBar = document.createElement("div"); zoomBar.className = "zoom-bar";
    for (const [label, fn, title] of [["+", () => this.zoomBy(1.4), "zoom in"], ["−", () => this.zoomBy(1 / 1.4), "zoom out"], ["fit", () => this.fit(), "reset view"]] as const) {
      const b = document.createElement("button"); b.className = "ctl mini"; b.textContent = label; b.title = title; b.addEventListener("click", fn); zoomBar.append(b);
    }
    this.detailLabel = document.createElement("span"); this.detailLabel.className = "ctl-label"; zoomBar.append(this.detailLabel);
    container.append(zoomBar, this.svg, this.tooltip);
    this.svg.addEventListener("wheel", (e) => { e.preventDefault(); this.zoomAt(e.deltaY < 0 ? 1.25 : 1 / 1.25, e as WheelEvent); }, { passive: false });
    this.svg.addEventListener("pointerdown", (e) => { this.drag = { x: e.clientX, y: e.clientY, cx: this.cx, cy: this.cy }; this.svg.setPointerCapture(e.pointerId); });
    this.svg.addEventListener("pointermove", (e) => {
      if (!this.drag) return;
      const r = this.svg.getBoundingClientRect();
      this.cx = this.drag.cx - (e.clientX - this.drag.x) / (r.width * this.scale);
      this.cy = this.drag.cy - (e.clientY - this.drag.y) / (r.height * this.scale);
      this.applyView();
    });
    this.svg.addEventListener("pointerup", () => { this.drag = null; });
    this.svg.addEventListener("dblclick", () => this.fit());
  }
  private detailLabel: HTMLSpanElement;
  setGame(game: Game<GameState>) { this.game = game; }

  get detail() { let d = DETAIL[0]; for (const t of DETAIL) if (this.scale >= t.minScale) d = t; return d; }
  zoomBy(f: number) { this.scale = Math.min(8, Math.max(1, this.scale * f)); this.rerender(); }
  zoomAt(f: number, e: WheelEvent) {
    const r = this.svg.getBoundingClientRect();
    const px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height;   // cursor in view fractions
    const before = this.detail;
    const newScale = Math.min(8, Math.max(1, this.scale * f));
    // keep the point under the cursor fixed
    const wx = this.cx + (px - 0.5) / this.scale, wy = this.cy + (py - 0.5) / this.scale;
    this.scale = newScale;
    this.cx = wx - (px - 0.5) / this.scale; this.cy = wy - (py - 0.5) / this.scale;
    if (this.detail !== before) this.rerender(); else this.applyView();
  }
  fit() { this.scale = 1; this.cx = 0.5; this.cy = 0.5; this.rerender(); }
  private rerender() { this.render(this.last.root, this.last.hl); }
  private applyView() {
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 360;
    const vw = W / this.scale, vh = H / this.scale;
    this.cx = Math.min(1 - 0.5 / this.scale, Math.max(0.5 / this.scale, this.cx));
    this.cy = Math.min(1 - 0.5 / this.scale, Math.max(0.5 / this.scale, this.cy));
    this.svg.setAttribute("viewBox", `${this.cx * W - vw / 2} ${this.cy * H - vh / 2} ${vw} ${vh}`);
    this.detailLabel.textContent = `zoom ${this.scale.toFixed(1)}× · depth ${this.detail.maxDepth} · top ${this.detail.topK[0]}/${this.detail.topK[1]} children`;
  }

  render(root: Node<GameState> | null, hl: TreeHighlight = {}): void {
    this.last = { root, hl };
    clear(this.svg);
    if (!root) return;
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 360;
    this.applyView();
    const { maxDepth, topK } = this.detail;
    const pathSet = new Set(hl.path ?? []);
    // choose displayed children per node: top-k by visits plus anything on the highlighted path;
    // the highlighted path is followed to its end even beyond the depth budget
    type L = { node: Node<GameState>; depth: number; children: L[]; x: number; width: number };
    const build = (node: Node<GameState>, depth: number): L => {
      const out: L = { node, depth, children: [], x: 0, width: 1 };
      if (!node.expanded) return out;
      const onPath = pathSet.has(node);
      if (depth >= maxDepth && !onPath) return out;
      const k = depth >= maxDepth ? 0 : topK[Math.min(depth, topK.length - 1)];
      const kids = [...node.children.values()].sort((a, b) => b.visits - a.visits || b.prior - a.prior);
      const shown = kids.slice(0, k);
      for (const c of kids) if (pathSet.has(c) && !shown.includes(c)) shown.push(c);
      out.children = shown.map((c) => build(c, depth + 1));
      out.width = Math.max(1, out.children.reduce((s, c) => s + c.width, 0));
      return out;
    };
    const tree = build(root, 0);
    const levels = depthOf(tree) + 1;
    const dy = Math.min(Math.max(120, H / 6), (H - 60) / Math.max(levels - 1, 1)), x0 = 30, usable = W - 60;   // compact when shallow, taller in focus mode
    const place = (l: L, left: number): void => {
      l.x = x0 + (left + l.width / 2) / tree.width * usable;
      let acc = left; for (const c of l.children) { place(c, acc); acc += c.width; }
    };
    place(tree, 0);
    const rootVisits = Math.max(root.visits, 1), rootPlayer = root.state.player;
    const edges = svg("g", { class: "edges" }), nodes = svg("g", { class: "nodes" });
    const walk = (l: L, parent: L | null) => {
      const y = 30 + l.depth * dy;
      if (parent) {
        const py = 30 + parent.depth * dy;
        const onPath = pathSet.has(l.node) && pathSet.has(parent.node);
        edges.append(svg("path", { d: `M${parent.x},${py + 8} C${parent.x},${(py + y) / 2} ${l.x},${(py + y) / 2} ${l.x},${y - 8}`,
          class: "edge" + (onPath ? " on-path" : ""), "stroke-width": 1 + 6 * Math.sqrt(l.node.visits / rootVisits) }));
      }
      const r = 5 + 13 * Math.sqrt(l.node.visits / rootVisits);
      // value from the ROOT player's view: node value is for the mover at the node
      const v = l.node.visits ? l.node.value() * (l.node.state.player === rootPlayer ? 1 : -1) : 0;
      const g = svg("g", { class: "node" + (pathSet.has(l.node) ? " on-path" : "") + (l.node === hl.active ? ` active ${hl.kind ?? ""}` : "") + (l.node.state.terminal ? " terminal" : "") });
      g.append(svg("circle", { cx: l.x, cy: y, r, fill: l.node.visits ? valueColor(v) : "#555" }));
      if (l.node.action !== null && dy * this.scale > 34) g.append(svg("text", { x: l.x, y: y + r + 12, class: "node-label", "text-anchor": "middle" }, [this.game.actionToString(l.node.action)]));
      if (r > 9) g.append(svg("text", { x: l.x, y: y + 4, class: "node-visits", "text-anchor": "middle" }, [String(l.node.visits)]));
      g.addEventListener("mouseenter", (e) => this.showTip(l.node, v, e as MouseEvent));
      g.addEventListener("mousemove", (e) => this.moveTip(e as MouseEvent));
      g.addEventListener("mouseleave", () => this.tooltip.classList.add("hidden"));
      nodes.append(g);
      for (const c of l.children) walk(c, l);
      const hidden = l.node.children.size - l.children.length;
      if (hidden > 0 && (l.depth < maxDepth || l.children.length)) nodes.append(svg("text", { x: l.x, y: y + dy - 14, class: "node-more", "text-anchor": "middle" }, [`+${hidden} more`]));
    };
    walk(tree, null);
    this.svg.append(edges, nodes);
  }

  private showTip(node: Node<GameState>, v: number, e: MouseEvent) {
    drawBoard(this.tipBoard, this.game, node.state, 120, { lastAction: node.action });
    const info = this.tooltip.lastElementChild as HTMLDivElement;
    const mover = node.state.player === 1 ? "X" : "O";
    info.innerHTML = `<b>${node.action === null ? "root" : this.game.actionToString(node.action)}</b> · ${node.visits} visits<br>` +
      `value for root player ${v >= 0 ? "+" : ""}${v.toFixed(2)} · prior ${(100 * node.prior).toFixed(1)}%<br>` +
      (node.state.terminal ? `terminal: ${node.state.outcome === 0 ? "draw" : node.state.outcome === 1 ? "X wins" : "O wins"}` : `${mover} to move · ${node.children.size} children`);
    this.tooltip.classList.remove("hidden"); this.moveTip(e);
  }
  private moveTip(e: MouseEvent) {
    const r = this.svg.getBoundingClientRect();
    this.tooltip.style.left = `${e.clientX - r.left + 14}px`; this.tooltip.style.top = `${e.clientY - r.top + 14 + 30}px`;
  }
}

function depthOf(l: { depth: number; children: { depth: number; children: unknown[] }[] }): number {
  let d = l.depth; for (const c of l.children as never[]) d = Math.max(d, depthOf(c)); return d;
}
