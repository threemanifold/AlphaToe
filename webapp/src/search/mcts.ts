/**
 * PUCT Monte Carlo tree search (mirrors agents/mcts.py), written as a generator so the UI can
 * animate every step. Node values are for the player to move at the node; a parent reads a
 * child as -child.value() (negamax). Terminal nodes return the exact result.
 */
import { Game, GameState } from "../games/types";
import { Activations, PolicyValueModel } from "../net/model";

export class Node<S extends GameState = GameState> {
  visits = 0;
  valueSum = 0;
  children = new Map<number, Node<S>>();
  constructor(readonly state: S, readonly prior: number, readonly parent: Node<S> | null = null, readonly action: number | null = null) {}
  get expanded(): boolean { return this.children.size > 0; }
  value(): number { return this.visits ? this.valueSum / this.visits : 0; }
  depth(): number { let d = 0; for (let n: Node<S> | null = this; n && n.parent; n = n.parent) d++; return d; }
}

export type SearchEvent<S extends GameState> =
  | { type: "select"; node: Node<S>; path: Node<S>[]; scores: Map<number, number> }   // chose `node` from its parent
  | { type: "leaf"; node: Node<S>; path: Node<S>[]; terminal: boolean }
  | { type: "net"; node: Node<S>; layer: number; label: string; acts: Activations }   // one network layer computed
  | { type: "expand"; node: Node<S>; priors: Float32Array; value: number }
  | { type: "backup"; node: Node<S>; value: number; path: Node<S>[] }                  // value added to `node`
  | { type: "simulation"; index: number; total: number };

export interface SearchOptions { c?: number; dirichletAlpha?: number | null; dirichletEps?: number; rng?: () => number }

export class MCTS<S extends GameState> {
  readonly c: number;
  readonly dirichletAlpha: number | null;
  readonly dirichletEps: number;
  readonly rng: () => number;
  constructor(readonly game: Game<S>, readonly net: PolicyValueModel, opts: SearchOptions = {}) {
    this.c = opts.c ?? 1.4;
    this.dirichletAlpha = opts.dirichletAlpha ?? null;
    this.dirichletEps = opts.dirichletEps ?? 0.25;
    this.rng = opts.rng ?? Math.random;
  }

  /** Runs `n` simulations on `root`, yielding events; expands the root first if needed. */
  *run(root: Node<S>, n: number): Generator<SearchEvent<S>, Node<S>> {
    if (!root.expanded && !root.state.terminal) yield* this.expand(root, [root]);
    if (this.dirichletAlpha !== null) this.addRootNoise(root);
    for (let i = 1; i <= n; i++) {
      yield* this.simulate(root);
      yield { type: "simulation", index: i, total: n };
    }
    return root;
  }

  private *simulate(root: Node<S>): Generator<SearchEvent<S>> {
    let node = root; const path = [root];
    while (node.expanded) {
      const { child, scores } = this.selectChild(node);
      node = child; path.push(node);
      yield { type: "select", node, path: [...path], scores };
    }
    yield { type: "leaf", node, path: [...path], terminal: node.state.terminal };
    let value: number;
    if (node.state.terminal) value = this.game.rewardForMover(node.state)!;
    else value = yield* this.expand(node, path);
    for (let i = path.length - 1; i >= 0; i--) {
      path[i].visits += 1; path[i].valueSum += value;
      yield { type: "backup", node: path[i], value, path: [...path] };
      value = -value;
    }
  }

  private *expand(node: Node<S>, path: Node<S>[]): Generator<SearchEvent<S>, number> {
    const legal = this.game.legalActions(node.state);
    const mask = new Uint8Array(this.game.actionSize); for (const a of legal) mask[a] = 1;
    const steps = this.net.forwardSteps(this.game.encode(node.state), mask);
    let r = steps.next();
    while (!r.done) { yield { type: "net", node, layer: r.value.layer, label: r.value.label, acts: r.value.acts }; r = steps.next(); }
    const acts = r.value;
    for (const a of legal) node.children.set(a, new Node(this.game.next(node.state, a), acts.policy[a], node, a));
    yield { type: "expand", node, priors: acts.policy, value: acts.value };
    void path;
    return acts.value;
  }

  selectChild(node: Node<S>): { child: Node<S>; scores: Map<number, number> } {
    const sqrtN = Math.sqrt(node.visits);
    let best: Node<S> | null = null, bestScore = -Infinity;
    const scores = new Map<number, number>();
    for (const [a, child] of node.children) {
      const q = -child.value();
      const score = q + this.c * child.prior * sqrtN / (1 + child.visits);
      scores.set(a, score);
      if (score > bestScore) { best = child; bestScore = score; }
    }
    return { child: best!, scores };
  }

  private addRootNoise(root: Node<S>): void {
    const actions = [...root.children.keys()];
    const g = actions.map(() => gamma(this.dirichletAlpha!, this.rng));
    const s = g.reduce((x, y) => x + y, 0);
    actions.forEach((a, i) => { const c = root.children.get(a)!; (c as { prior: number }).prior = (1 - this.dirichletEps) * c.prior + this.dirichletEps * g[i] / s; });
  }

  /** Visit distribution, Q per action (from the root player's view) and root value. */
  rootInfo(root: Node<S>): { policy: Float32Array; visits: Float32Array; q: Float32Array; priors: Float32Array; value: number } {
    const A = this.game.actionSize;
    const visits = new Float32Array(A), q = new Float32Array(A).fill(NaN), priors = new Float32Array(A);
    let total = 0;
    for (const [a, c] of root.children) { visits[a] = c.visits; priors[a] = c.prior; total += c.visits; if (c.visits) q[a] = -c.value(); }
    const policy = new Float32Array(A);
    for (let a = 0; a < A; a++) policy[a] = total ? visits[a] / total : priors[a];
    return { policy, visits, q, priors, value: root.value() };
  }

  choose(root: Node<S>, temperature = 0): number {
    const actions = [...root.children.keys()];
    const visits = actions.map((a) => root.children.get(a)!.visits);
    if (temperature === 0) {
      const max = Math.max(...visits);
      const best = actions.filter((_, i) => visits[i] === max);
      return best[Math.floor(this.rng() * best.length)];
    }
    const w = visits.map((v) => Math.pow(v, 1 / temperature)); const s = w.reduce((x, y) => x + y, 0);
    let r = this.rng() * s;
    for (let i = 0; i < actions.length; i++) { r -= w[i]; if (r <= 0) return actions[i]; }
    return actions[actions.length - 1];
  }
}

/** Marsaglia-Tsang gamma sampler (shape k, scale 1) for Dirichlet noise. */
function gamma(k: number, rng: () => number): number {
  if (k < 1) return gamma(k + 1, rng) * Math.pow(rng(), 1 / k);
  const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number, v: number;
    do { x = normal(rng); v = 1 + c * x; } while (v <= 0);
    v = v * v * v; const u = rng();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}
function normal(rng: () => number): number {
  const u = 1 - rng(), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
