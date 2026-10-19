import { Game, GameState } from "../games/types";
import { Node } from "../search/mcts";
import { clear, svg, valueColor } from "./dom";
import { drawBoard } from "./board";

export interface TreeHighlight { path?: Node<GameState>[]; active?: Node<GameState> | null; kind?: "select" | "leaf" | "net" | "expand" | "backup" | null }

/** Display budget per zoom level (normal view): zooming in reveals more depth and more children per node. */
const DETAIL = [
  { minScale: 0, maxDepth: 3, topK: [5, 3, 2] },
  { minScale: 1.5, maxDepth: 4, topK: [6, 4, 3, 2] },
  { minScale: 2.5, maxDepth: 6, topK: [8, 5, 4, 3, 2, 2] },
];
/** Full-tree view: pixels a leaf needs horizontally and a level needs vertically; the budget is derived from the window. */
const FULL_LEAF_PX = 30, FULL_LEVEL_PX = 64;

/** Layout of the search tree. Node area ~ visits, colour = Q from the root player's view.
 *  Normal view: top-k children per level (tracks the live search). Full-tree view: as many of the most visited
 *  nodes as fit the window. The animated path is always drawn in full (beyond the depth budget) so the descent
 *  to the leaf is visible. Wheel = zoom at the cursor, drag = pan, double-click = reset. */
export class TreeView {
  readonly svg: SVGSVGElement;
  private tooltip: HTMLDivElement;
  private tipBoard: SVGSVGElement;
  private scale = 1; private cx = 0.5; private cy = 0.5;   // zoom factor and view centre as fractions of the base canvas
  private last: { root: Node<GameState> | null; hl: TreeHighlight } = { root: null, hl: {} };
  private drag: { x: number; y: number; cx: number; cy: number } | null = null;
  private focus = false;
  constructor(container: HTMLElement, private game: Game<GameState>) {
    this.svg = svg("svg", { class: "tree" });
    this.tooltip = document.createElement("div"); this.tooltip.className = "tooltip hidden";
    this.tipBoard = svg("svg", { class: "tip-board", width: 120, height: 120 });
    this.tooltip.append(this.tipBoard, document.createElement("div"));
    const zoomBar = document.createElement("div"); zoomBar.className = "zoom-bar";
    this.detailLabel = document.createElement("span"); this.detailLabel.className = "ctl-label"; this.detailLabel.title = "wheel zooms, drag pans, double-click resets the view"; zoomBar.append(this.detailLabel);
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
  /** Full-tree view on/off (the container is resized by CSS before this is called). */
  setFocus(on: boolean) { this.focus = on; this.fit(); }
  private rerender() { this.render(this.last.root, this.last.hl); }
  private applyView() {
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 360;
    const vw = W / this.scale, vh = H / this.scale;
    this.cx = Math.min(1 - 0.5 / this.scale, Math.max(0.5 / this.scale, this.cx));
    this.cy = Math.min(1 - 0.5 / this.scale, Math.max(0.5 / this.scale, this.cy));
    this.svg.setAttribute("viewBox", `${this.cx * W - vw / 2} ${this.cy * H - vh / 2} ${vw} ${vh}`);
  }

  /** Which children of `node` (at `depth`) to draw. Normal view: top-k by visits per level.
   *  Full-tree view: a best-first (most visited) selection of nodes, as many as fit the window. */
  private childPicker(root: Node<GameState>, W: number, H: number): (node: Node<GameState>, depth: number) => Node<GameState>[] {
    const byVisits = (a: Node<GameState>, b: Node<GameState>) => b.visits - a.visits || b.prior - a.prior;
    if (!this.focus) {
      const { maxDepth, topK } = this.detail;
      return (node, depth) => depth >= maxDepth ? [] : [...node.children.values()].sort(byVisits).slice(0, topK[Math.min(depth, topK.length - 1)]);
    }
    const maxDepth = Math.max(2, Math.floor((H * this.scale - 60) / FULL_LEVEL_PX));
    const leafCap = Math.max(4, Math.floor((W * this.scale) / FULL_LEAF_PX));
    const all: { node: Node<GameState>; depth: number }[] = [];
    const collect = (node: Node<GameState>, depth: number) => { for (const c of node.children.values()) if (c.visits > 0 && depth < maxDepth) { all.push({ node: c, depth: depth + 1 }); collect(c, depth + 1); } };
    collect(root, 0);
    all.sort((a, b) => b.node.visits - a.node.visits || a.depth - b.depth || b.node.prior - a.node.prior);
    const chosen = new Set<Node<GameState>>([root]); const kids = new Map<Node<GameState>, number>();
    let leaves = 1;
    for (const { node } of all) {
      const parent = node.parent!; if (!chosen.has(parent)) continue;
      const n = kids.get(parent) ?? 0;
      if (n > 0) { if (leaves >= leafCap) continue; leaves++; }    // the first child replaces its parent as a leaf
      chosen.add(node); kids.set(parent, n + 1);
    }
    return (node, depth) => depth >= maxDepth ? [] : [...node.children.values()].filter((c) => chosen.has(c)).sort(byVisits);
  }

  render(root: Node<GameState> | null, hl: TreeHighlight = {}): void {
    this.last = { root, hl };
    clear(this.svg);
    if (!root) return;
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 360;
    this.applyView();
    this.detailLabel.textContent = describeTree(root);
    const pick = this.childPicker(root, W, H);
    const pathSet = new Set(hl.path ?? []);
    // choose displayed children per node (see childPicker) plus anything on the highlighted path;
    // the highlighted path is followed to its end even beyond the depth budget
    type L = { node: Node<GameState>; depth: number; children: L[]; x: number; width: number };
    const build = (node: Node<GameState>, depth: number): L => {
      const out: L = { node, depth, children: [], x: 0, width: 1 };
      if (!node.expanded) return out;
      const shown = pick(node, depth);
      if (!shown.length && !pathSet.has(node)) return out;
      for (const c of node.children.values()) if (pathSet.has(c) && !shown.includes(c)) shown.push(c);
      out.children = shown.map((c) => build(c, depth + 1));
      out.width = Math.max(1, out.children.reduce((s, c) => s + c.width, 0));
      return out;
    };
    const tree = build(root, 0);
    const levels = depthOf(tree) + 1;
    // normal view: compact when shallow; full-tree view: spread the levels over the whole window
    const dy = this.focus ? Math.min(220, (H - 60) / Math.max(levels - 1, 1)) : Math.min(Math.max(120, H / 6), (H - 60) / Math.max(levels - 1, 1));
    const x0 = 30, usable = W - 60;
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
      if (hidden > 0 && l.children.length) nodes.append(svg("text", { x: l.x, y: y + dy - 14, class: "node-more", "text-anchor": "middle" }, [`+${hidden} more`]));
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

/** "max depth D · N nodes" over the visited part of the tree. */
function describeTree(root: Node<GameState>): string {
  let nodes = 0, depth = 0;
  const walk = (n: Node<GameState>, d: number) => { nodes++; depth = Math.max(depth, d); for (const c of n.children.values()) if (c.visits > 0) walk(c, d + 1); };
  walk(root, 0);
  return `max depth ${depth} · ${nodes} nodes`;
}

function depthOf(l: { depth: number; children: { depth: number; children: unknown[] }[] }): number {
  let d = l.depth; for (const c of l.children as never[]) d = Math.max(d, depthOf(c)); return d;
}
