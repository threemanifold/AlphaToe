import { Game, GameState } from "../games/types";
import { Node } from "../search/mcts";
import { clear, svg, valueColor } from "./dom";
import { drawBoard } from "./board";

export interface TreeHighlight { path?: Node<GameState>[]; active?: Node<GameState> | null; kind?: "select" | "leaf" | "net" | "expand" | "backup" | null }

/** Top-k-per-level layout of the search tree. Node area ~ visits, colour = Q from the root player's view. */
export class TreeView {
  readonly svg: SVGSVGElement;
  private tooltip: HTMLDivElement;
  private tipBoard: SVGSVGElement;
  constructor(container: HTMLElement, private game: Game<GameState>, private maxDepth = 3, private topK = [5, 3, 2]) {
    this.svg = svg("svg", { class: "tree" });
    this.tooltip = document.createElement("div"); this.tooltip.className = "tooltip hidden";
    this.tipBoard = svg("svg", { class: "tip-board", width: 120, height: 120 });
    this.tooltip.append(this.tipBoard, document.createElement("div"));
    container.append(this.svg, this.tooltip);
  }
  setGame(game: Game<GameState>) { this.game = game; }

  render(root: Node<GameState> | null, hl: TreeHighlight = {}): void {
    clear(this.svg);
    if (!root) return;
    const W = this.svg.clientWidth || 640, H = this.svg.clientHeight || 360;
    this.svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const pathSet = new Set(hl.path ?? []);
    // choose displayed children per node: top-k by visits plus anything on the highlighted path
    type L = { node: Node<GameState>; depth: number; children: L[]; x: number; width: number };
    const build = (node: Node<GameState>, depth: number): L => {
      const out: L = { node, depth, children: [], x: 0, width: 1 };
      if (depth >= this.maxDepth || !node.expanded) return out;
      const k = this.topK[Math.min(depth, this.topK.length - 1)];
      const kids = [...node.children.values()].sort((a, b) => b.visits - a.visits || b.prior - a.prior);
      const shown = kids.slice(0, k);
      for (const c of kids) if (pathSet.has(c) && !shown.includes(c)) shown.push(c);
      out.children = shown.map((c) => build(c, depth + 1));
      out.width = Math.max(1, out.children.reduce((s, c) => s + c.width, 0));
      return out;
    };
    const tree = build(root, 0);
    const levels = Math.min(this.maxDepth, depthOf(tree)) + 1;
    const dy = Math.min(120, (H - 60) / Math.max(levels - 1, 1)), x0 = 30, usable = W - 60;   // shallow trees stay compact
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
      if (l.node.action !== null && dy > 40) g.append(svg("text", { x: l.x, y: y + r + 12, class: "node-label", "text-anchor": "middle" }, [this.game.actionToString(l.node.action)]));
      if (r > 9) g.append(svg("text", { x: l.x, y: y + 4, class: "node-visits", "text-anchor": "middle" }, [String(l.node.visits)]));
      g.addEventListener("mouseenter", (e) => this.showTip(l.node, v, e as MouseEvent));
      g.addEventListener("mousemove", (e) => this.moveTip(e as MouseEvent));
      g.addEventListener("mouseleave", () => this.tooltip.classList.add("hidden"));
      nodes.append(g);
      for (const c of l.children) walk(c, l);
      const hidden = l.node.children.size - l.children.length;
      if (hidden > 0 && l.depth < this.maxDepth) nodes.append(svg("text", { x: l.x, y: y + dy - 14, class: "node-more", "text-anchor": "middle" }, [`+${hidden} more`]));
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
    this.tooltip.style.left = `${e.clientX - r.left + 14}px`; this.tooltip.style.top = `${e.clientY - r.top + 14}px`;
  }
}

function depthOf(l: { depth: number; children: { depth: number; children: unknown[] }[] }): number {
  let d = l.depth; for (const c of l.children as never[]) d = Math.max(d, depthOf(c)); return d;
}
