import { Game, GameState, Player } from "../games/types";
import { TicTacToe } from "../games/tictactoe";
import { UltimateState, UltimateTicTacToe } from "../games/ultimate";
import { Othello, OthelloState } from "../games/othello";
import { MLP } from "../net/mlp";
import { Activations, PolicyValueModel } from "../net/model";
import { MCTS, Node, SearchEvent } from "../search/mcts";
import { drawBoard } from "./board";
import { clear, el, svg } from "./dom";
import { NetworkView } from "./network";
import { TreeView } from "./tree";

export type GameName = "ultimate" | "tictactoe" | "othello6";
export type Side = "X" | "O" | "watch";
export type ModelLoader = (game: GameName) => Promise<PolicyValueModel>;

const GAME_TITLES: Record<GameName, string> = { ultimate: "Ultimate TicTacToe", tictactoe: "TicTacToe", othello6: "Othello 6×6" };
// TicTacToe is still in the code and the tests but not offered in the selector
const VISIBLE_GAMES: GameName[] = ["ultimate", "othello6"];
const SIM_CHOICES: Record<GameName, number[]> = { ultimate: [50, 100, 200, 400, 800], tictactoe: [10, 25, 50, 100, 200, 400], othello6: [50, 100, 200, 400, 800] };
const DEFAULT_SIMS: Record<GameName, number> = { ultimate: 200, tictactoe: 100, othello6: 200 };
// what the two sides are called: Side "X" is always the first player, whatever the game calls it
const PLAYER_NAMES: Record<GameName, [string, string]> = { ultimate: ["X", "O"], tictactoe: ["X", "O"], othello6: ["Black", "White"] };

function makeGame(name: GameName): Game<GameState> {
  const game = name === "ultimate" ? new UltimateTicTacToe() : name === "othello6" ? new Othello(6) : new TicTacToe();
  return game as unknown as Game<GameState>;
}
// animation delay (ms) multipliers per search event, scaled by the speed slider
const STEP_UNITS: Record<SearchEvent<GameState>["type"], number> = { select: 1, leaf: 0.6, net: 1, expand: 1, backup: 0.8, simulation: 0.4 };

interface MoveRecord { state: GameState; action: number | null; info: ReturnType<MCTS<GameState>["rootInfo"]> | null; byAgent: boolean }

export class App {
  // state
  gameName: GameName = "ultimate";
  game: Game<GameState> = new UltimateTicTacToe() as unknown as Game<GameState>;
  net: PolicyValueModel | null = null;
  side: Side = "X";
  sims = 200;
  inspect = false;
  speed = 0.35;                 // 0 = instant .. 1 = slowest
  paused = false;
  history: MoveRecord[] = [];
  state!: GameState;
  root: Node<GameState> | null = null;
  lastInfo: ReturnType<MCTS<GameState>["rootInfo"]> | null = null;
  lastActs: Activations | null = null;
  thinking = false;
  private abortToken = 0;
  private finishRequested = false;
  // dom
  readonly rootEl: HTMLElement;
  private boardSvg!: SVGSVGElement;
  private status!: HTMLElement;
  private score!: HTMLElement;
  private progress!: HTMLElement;
  private passBtn!: HTMLButtonElement;
  private stats!: HTMLElement;
  private spark!: SVGSVGElement;
  private inspectPane!: HTMLElement;
  private howTo!: HTMLElement;
  private howToBody!: HTMLElement;
  private eventLine!: HTMLElement;
  private tree!: TreeView;
  private network!: NetworkView;
  private controls: Record<string, HTMLElement> = {};
  valueHistory: number[] = [];

  constructor(container: HTMLElement, private loadModel: ModelLoader) {
    this.rootEl = container;
    this.buildDom();
    this.state = this.game.initial();
  }

  // ------------------------------------------------------------------ lifecycle
  async start(): Promise<void> {
    await this.setGame(this.gameName);
  }

  async setGame(name: GameName): Promise<void> {
    this.cancelThinking();
    this.gameName = name;
    this.game = makeGame(name);
    this.sims = SIM_CHOICES[name].includes(this.sims) ? this.sims : DEFAULT_SIMS[name];
    this.setStatus(`loading AlphaToe for ${GAME_TITLES[name]}…`);
    this.net = await this.loadModel(name);
    this.tree.setGame(this.game);
    // the layer view draws MLP units; other architectures (the Othello resnet) show the search tree only
    if (this.net instanceof MLP) this.network.setModel(this.game, this.net);
    this.rootEl.classList.toggle("no-net", !(this.net instanceof MLP));
    this.fillHowTo();
    this.refreshControls();
    this.newGame();
  }

  newGame(): void {
    this.cancelThinking();
    this.state = this.game.initial();
    this.history = [{ state: this.state, action: null, info: null, byAgent: false }];
    this.root = null; this.lastInfo = null; this.lastActs = null; this.valueHistory = [];
    this.renderAll();
    void this.maybeAgentMove();
  }

  undo(): void {
    this.cancelThinking();
    // undo to the last position where the human was to move
    while (this.history.length > 1) {
      this.history.pop();
      const s = this.history[this.history.length - 1].state;
      if (this.side === "watch" || this.isHuman(s.player) || this.history.length === 1) break;
    }
    this.state = this.history[this.history.length - 1].state;
    this.root = null; this.lastInfo = this.history[this.history.length - 1].info; this.lastActs = null;
    this.renderAll();
    void this.maybeAgentMove();
  }

  isHuman(p: Player): boolean { return this.side === (p === 1 ? "X" : "O"); }
  /** The game's name for player p ("X" / "O", "Black" / "White"). */
  playerName(p: Player | number): string { return PLAYER_NAMES[this.gameName][p === 1 ? 0 : 1]; }
  get agentTurn(): boolean { return !this.state.terminal && !this.isHuman(this.state.player); }

  // ------------------------------------------------------------------ moves
  humanMove(action: number): void {
    if (this.thinking || this.state.terminal || !this.isHuman(this.state.player)) return;
    if (!this.game.legalActions(this.state).includes(action)) return;
    this.applyMove(action, false, null);
    void this.maybeAgentMove();
  }

  private applyMove(action: number, byAgent: boolean, info: MoveRecord["info"]): void {
    const prev = this.root;
    this.state = this.game.next(this.state, action);
    this.history.push({ state: this.state, action, info, byAgent });
    // tree reuse: the chosen child becomes the new root (the UI shows the re-rooting)
    this.root = prev?.children.get(action) ?? null;
    this.lastInfo = info;
    this.renderAll();
    if (this.inspect && prev && this.root) {
      this.tree.render(this.root, { active: this.root, kind: "expand" });
      this.setEvent(`tree re-rooted at ${this.game.actionToString(action)} · ${this.root.visits} visits carried over`);
    }
  }

  async maybeAgentMove(): Promise<void> {
    if (!this.agentTurn || this.thinking || !this.net) return;
    this.thinking = true;
    this.renderStatus();
    const token = ++this.abortToken;
    const mcts = new MCTS(this.game, this.net);
    const root = this.root && this.root.state.key() === this.state.key() ? this.root : new Node(this.state, 1);
    this.root = root;
    this.finishRequested = false;
    const gen = mcts.run(root, this.sims);
    const t0 = performance.now();
    let lastFrame = t0, eventsSinceDraw = 0;
    for (;;) {
      if (token !== this.abortToken) return;              // cancelled (new game / undo / game switch)
      const r = gen.next();
      if (r.done) break;
      const ev = r.value;
      if (ev.type === "simulation") this.progress.textContent = `${ev.index}/${ev.total}`;
      if (this.inspect && !this.finishRequested && this.speed > 0) {
        this.showEvent(mcts, root, ev);
        const delay = this.stepDelay(ev.type);
        if (delay > 0 || ev.type === "simulation") await sleep(delay);
        while (this.paused && token === this.abortToken) await sleep(50);
      } else if (this.inspect && !this.finishRequested) {
        // instant speed: still show the tree growing, once per frame
        if (ev.type === "simulation" && performance.now() - lastFrame > 24) {
          lastFrame = performance.now(); this.showEvent(mcts, root, ev); await sleep(0);
        }
      } else {
        eventsSinceDraw++;
        if (performance.now() - lastFrame > 24) {               // keep the UI responsive, show live visits
          lastFrame = performance.now(); eventsSinceDraw = 0;
          this.drawBoard(mcts.rootInfo(root).policy);
          await sleep(0);
        }
      }
    }
    if (token !== this.abortToken) return;
    const info = mcts.rootInfo(root);
    const action = mcts.choose(root, 0);
    if (this.inspect) { this.tree.render(root, { active: root.children.get(action)!, kind: "expand" }); this.renderNet(this.lastActs, null); }
    this.valueHistory.push(info.value);
    this.thinking = false;
    this.progress.textContent = "";
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    this.setEvent(this.game.actionToString(action) === "pass" ? `AlphaToe has no legal move and passes (searched ${this.sims} simulations in ${secs}s)`
                                                             : `AlphaToe plays ${this.game.actionToString(action)} after ${this.sims} simulations in ${secs}s`);
    this.applyMove(action, true, info);
    if (this.side === "watch" && !this.state.terminal) { await sleep(this.inspect ? 600 : 250); void this.maybeAgentMove(); }
  }

  private cancelThinking(): void { this.abortToken++; this.thinking = false; this.progress.textContent = ""; }
  private stepDelay(type: SearchEvent<GameState>["type"]): number {
    if (this.speed <= 0) return 0;
    return STEP_UNITS[type] * 1200 * this.speed * this.speed;           // quadratic: fine control at the fast end
  }

  // ------------------------------------------------------------------ rendering
  private showEvent(mcts: MCTS<GameState>, root: Node<GameState>, ev: SearchEvent<GameState>): void {
    const name = (n: Node<GameState>) => n.action === null ? "root" : this.game.actionToString(n.action);
    switch (ev.type) {
      case "select": {
        const best = ev.scores.get(ev.node.action!)!;
        this.setEvent(`select: depth ${ev.path.length - 1} → ${name(ev.node)}  (PUCT ${best.toFixed(3)}, prior ${(100 * ev.node.prior).toFixed(1)}%, ${ev.node.visits} visits)`);
        this.tree.render(root, { path: ev.path, active: ev.node, kind: "select" }); break;
      }
      case "leaf":
        this.setEvent(ev.terminal ? `leaf ${name(ev.node)} is terminal: exact result ${this.game.rewardForMover(ev.node.state)! >= 0 ? "+" : ""}${this.game.rewardForMover(ev.node.state)} for the mover`
                                  : `leaf ${name(ev.node)} reached → ask the network`);
        this.tree.render(root, { path: ev.path, active: ev.node, kind: "leaf" });
        if (!ev.terminal) this.renderNet(null, -1);
        break;
      case "net":
        this.lastActs = ev.acts;
        this.setEvent(`network: ${ev.label} computed for leaf ${name(ev.node)} (${this.playerName(ev.node.state.player)} to move there)`);
        this.renderNet(ev.acts, ev.layer); break;
      case "expand":
        this.setEvent(`expand ${name(ev.node)}: ${ev.node.children.size} children get priors; value ${ev.value >= 0 ? "+" : ""}${ev.value.toFixed(2)}`);
        this.tree.render(root, { path: pathTo(ev.node), active: ev.node, kind: "expand" }); break;
      case "backup":
        this.setEvent(`backup: ${name(ev.node)} gets ${ev.value >= 0 ? "+" : ""}${ev.value.toFixed(2)} → mean ${ev.node.value().toFixed(2)} over ${ev.node.visits}`);
        this.tree.render(root, { path: ev.path, active: ev.node, kind: "backup" }); break;
      case "simulation":
        this.drawBoard(mcts.rootInfo(root).policy);
        this.tree.render(root, {}); break;
    }
  }

  private renderAll(): void {
    this.drawBoard(this.lastInfo?.policy ?? null);
    this.renderStats();
    this.renderStatus();
    if (this.inspect) { this.tree.render(this.root, {}); this.renderNet(this.lastActs, null); }
  }

  private renderNet(acts: Activations | null, layer: number | null): void {
    if (this.net instanceof MLP) this.network.render(acts, layer);
  }

  private drawBoard(heat: Float32Array | null): void {
    const humanTurn = !this.state.terminal && this.isHuman(this.state.player) && !this.thinking;
    let overlayHeat = heat, labels: Float32Array | null = this.lastInfo?.q ?? null;
    // on the human's turn show the raw network "instinct" (one forward pass) as a faint hint
    if (humanTurn && this.controls.instinct && (this.controls.instinct as HTMLInputElement).checked && this.net) {
      const legal = this.game.legalActions(this.state); const mask = new Uint8Array(this.game.actionSize); for (const a of legal) mask[a] = 1;
      const acts = this.net.forward(this.game.encode(this.state), mask);
      overlayHeat = acts.policy; labels = null; this.lastActs = acts;
    }
    const last = this.history[this.history.length - 1], prev = this.history[this.history.length - 2];
    const flipped = this.game instanceof Othello && prev && last.action !== null ? this.game.flipped(prev.state as unknown as OthelloState, last.action) : null;
    const legal = humanTurn ? this.game.legalActions(this.state) : [];
    drawBoard(this.boardSvg, this.game, this.state, 540, {
      heat: this.thinking || !humanTurn || (this.controls.instinct as HTMLInputElement | undefined)?.checked ? overlayHeat : null,
      labels: this.thinking ? null : labels, lastAction: last.action, legal, flipped,
    }, humanTurn ? (a) => this.humanMove(a) : undefined);
    // a forced pass has no square to click
    this.passBtn.classList.toggle("hidden", !(legal.length === 1 && this.game.actionToString(legal[0]) === "pass"));
  }

  private renderStatus(): void {
    const s = this.state, name = (p: number) => this.playerName(p);
    const mustPass = !s.terminal && this.game.legalActions(s).length === 1 && this.game.actionToString(this.game.legalActions(s)[0]) === "pass";
    if (s.terminal) {
      const who = s.outcome === 0 ? "Draw." : `${name(s.outcome!)} wins!`;
      const you = s.outcome !== 0 && this.side !== "watch" ? (this.isHuman(s.outcome as Player) ? " You beat AlphaToe." : " AlphaToe wins.") : "";
      this.setStatus(who + you);
    } else if (this.thinking) this.setStatus(`AlphaToe (${name(s.player)}) is thinking…`);
    else if (this.isHuman(s.player)) this.setStatus(mustPass ? `You have no legal move as ${name(s.player)}: pass.` : `Your move as ${name(s.player)}.`);
    else this.setStatus(`AlphaToe (${name(s.player)}) to move.`);
    if (this.game instanceof Othello) { const [x, o] = this.game.score(s as unknown as OthelloState); this.score.textContent = `${name(1)} ${x} · ${name(-1)} ${o}`; }
    else this.score.textContent = "";
  }

  private renderStats(): void {
    clear(this.stats);
    const info = this.lastInfo;
    const model = this.net ? `${this.net.describe()} network, ${(this.net.nParams / 1e3).toFixed(0)}k parameters` : "";
    this.stats.append(el("div", { class: "muted", text: `AlphaToe · ${model}` }));
    if (info) {
      const v = info.value;
      // value in [-1, 1] for AlphaToe at the root → shown as its expected chance of winning
      this.stats.append(el("div", { class: "stat-row" }, [el("span", { text: "How likely AlphaToe thinks it is to win" }), el("b", { text: `${Math.round(50 * (v + 1))}%` })]));
      const bar = el("div", { class: "value-bar" }); const fill = el("div", { class: "value-fill" });
      fill.style.left = v >= 0 ? "50%" : `${50 + 50 * v}%`; fill.style.width = `${Math.abs(v) * 50}%`; fill.style.background = v >= 0 ? "#4caf78" : "#e0604f";
      bar.append(fill); this.stats.append(bar);
      this.stats.append(el("div", { class: "muted", text: "AlphaToe's analysis of the move it just played" }));
      const top = [...info.visits].map((n, a) => ({ a, n, q: info.q[a], p: info.priors[a] })).filter((x) => x.n > 0).sort((x, y) => y.n - x.n).slice(0, 5);
      const table = el("table", { class: "moves" }, [el("tr", {}, ["move", "visits", "Q", "prior"].map((h) => el("th", { text: h })))]);
      for (const t of top) table.append(el("tr", {}, [el("td", { text: this.game.actionToString(t.a) }), el("td", { text: String(t.n) }),
        el("td", { text: `${t.q >= 0 ? "+" : ""}${t.q.toFixed(2)}` }), el("td", { text: `${(100 * t.p).toFixed(0)}%` })]));
      this.stats.append(table);
    } else this.stats.append(el("div", { class: "muted", text: "Move statistics appear after AlphaToe's first move." }));
    // value sparkline
    clear(this.spark);
    const vals = this.valueHistory; const W = 260, H = 50;
    this.spark.setAttribute("viewBox", `0 0 ${W} ${H}`);
    this.spark.append(svg("line", { x1: 0, y1: H / 2, x2: W, y2: H / 2, class: "spark-mid" }));
    if (vals.length > 1) {
      const pts = vals.map((v, i) => `${(i / (vals.length - 1)) * W},${H / 2 - v * (H / 2 - 2)}`).join(" ");
      this.spark.append(svg("polyline", { points: pts, class: "spark" }));
    }
    this.spark.append(svg("text", { x: 2, y: 10, class: "spark-label" }, ["AlphaToe's confidence over the game"]));
  }

  private setStatus(t: string) { this.status.textContent = t; }
  private setEvent(t: string) { this.eventLine.textContent = t; }

  // ------------------------------------------------------------------ DOM
  private buildDom(): void {
    const c = this.controls;
    const gameSel = el("select", { class: "ctl" }) as HTMLSelectElement;
    for (const v of VISIBLE_GAMES) gameSel.append(el("option", { value: v, text: GAME_TITLES[v] }));
    gameSel.addEventListener("change", () => void this.setGame(gameSel.value as GameName));
    const sideSel = el("select", { class: "ctl" }) as HTMLSelectElement;
    sideSel.addEventListener("change", () => { this.side = sideSel.value as Side; this.newGame(); });
    const simSel = el("select", { class: "ctl" }) as HTMLSelectElement;
    simSel.addEventListener("change", () => { this.sims = Number(simSel.value); });
    const inspectBtn = el("button", { class: "ctl toggle", text: "Live Search" });
    inspectBtn.addEventListener("click", () => { this.inspect = !this.inspect; inspectBtn.classList.toggle("on", this.inspect); this.rootEl.classList.toggle("inspect", this.inspect); this.renderAll(); });
    const newBtn = el("button", { class: "ctl primary", text: "New game" }); newBtn.addEventListener("click", () => this.newGame());
    const undoBtn = el("button", { class: "ctl", text: "Undo" }); undoBtn.addEventListener("click", () => this.undo());
    const instinct = el("input", { type: "checkbox", id: "instinct" }) as HTMLInputElement;
    instinct.addEventListener("change", () => this.renderAll());
    Object.assign(c, { gameSel, sideSel, simSel, inspectBtn, instinct });

    const howToBtn = el("button", { class: "ctl", text: "How to play" });
    howToBtn.addEventListener("click", () => this.toggleHowTo());
    const archBtn = el("button", { class: "ctl", text: "Architecture" });
    archBtn.addEventListener("click", () => { window.location.href = "./architecture.html"; });
    const header = el("header", {}, [
      el("div", { class: "brand" }, [el("span", { class: "logo", text: "⨉○" }), el("h1", { text: "AlphaToe" })]),
      el("div", { class: "controls" }, [gameSel, sideSel, el("label", { class: "ctl-label", text: "simulation budget" }), simSel, newBtn, undoBtn, inspectBtn, howToBtn, archBtn]),
    ]);
    this.boardSvg = svg("svg", { class: "board" });
    this.status = el("div", { class: "status" });
    this.score = el("span", { class: "score" });
    this.progress = el("span", { class: "progress" });
    this.passBtn = el("button", { class: "ctl primary pass-btn hidden", text: "Pass" }) as HTMLButtonElement;
    this.passBtn.addEventListener("click", () => { const legal = this.game.legalActions(this.state); if (legal.length === 1) this.humanMove(legal[0]); });
    this.stats = el("div", { class: "stats" });
    this.spark = svg("svg", { class: "sparkline" });
    this.howTo = this.buildHowTo();
    const boardPane = el("section", { class: "board-pane" }, [
      el("div", { class: "status-row" }, [this.status, this.passBtn, this.score, this.progress]),
      el("div", { class: "board-wrap" }, [this.boardSvg, this.howTo]),
      el("label", { class: "check" }, [instinct, el("span", { text: "show AlphaToe's instinct on my turn" })]),
      this.stats, this.spark,
    ]);
    // inspection pane
    const speed = el("input", { type: "range", min: 0, max: 100, value: String(Math.round(this.speed * 100)), class: "speed" }) as HTMLInputElement;
    speed.addEventListener("input", () => { this.speed = Number(speed.value) / 100; });
    const pauseBtn = el("button", { class: "ctl", text: "Pause" });
    pauseBtn.addEventListener("click", () => { this.paused = !this.paused; pauseBtn.textContent = this.paused ? "Resume" : "Pause"; });
    const finishBtn = el("button", { class: "ctl", text: "Finish search" }); finishBtn.addEventListener("click", () => { this.finishRequested = true; this.paused = false; pauseBtn.textContent = "Pause"; });
    this.eventLine = el("div", { class: "event-line", text: "Inspection mode: every selection, network layer, expansion and backup step is animated." });
    const focusBtn = el("button", { class: "ctl mini focus-btn", text: "⤢ Full tree", title: "give the tree the whole window and show as much of it as fits (Esc to leave)" });
    const treeBox = el("div", { class: "panel tree-box" }, [el("h2", { text: "search tree" }), focusBtn]);
    const setFocus = (on: boolean) => { this.rootEl.classList.toggle("tree-focus", on); focusBtn.textContent = on ? "⤡ Exit full tree" : "⤢ Full tree"; this.tree.setFocus(on); };
    focusBtn.addEventListener("click", () => setFocus(!this.rootEl.classList.contains("tree-focus")));
    window.addEventListener("keydown", (e) => { if (e.key === "Escape" && this.rootEl.classList.contains("tree-focus")) setFocus(false); });
    const netBox = el("div", { class: "panel net-box" }, [el("h2", { text: "policy-value network" })]);
    this.inspectPane = el("section", { class: "inspect-pane" }, [
      el("div", { class: "speed-row" }, [el("span", { class: "ctl-label", text: "instant" }), speed, el("span", { class: "ctl-label", text: "slow" }), pauseBtn, finishBtn]),
      this.eventLine, treeBox, netBox,
    ]);
    this.tree = new TreeView(treeBox, this.game);
    this.network = new NetworkView(netBox, this.game, { trunk: [], manifest: { n_layers: 0, hidden: 0 } } as unknown as MLP);
    const main = el("main", { class: "layout" }, [boardPane, this.inspectPane]);
    this.rootEl.append(header, main);
    window.addEventListener("resize", () => { if (this.inspect) { this.tree.render(this.root, {}); this.renderNet(this.lastActs, null); } });
  }

  // ------------------------------------------------------------------ how to play
  private toggleHowTo(force?: boolean): void {
    const on = force ?? this.howTo.classList.contains("hidden");
    this.howTo.classList.toggle("hidden", !on);
  }

  /** The "How to play" overlay over the board; its card is filled per game by `fillHowTo`. */
  private buildHowTo(): HTMLElement {
    this.howToBody = el("div", { class: "howto-body" });
    const closeBtn = el("button", { class: "ctl mini howto-close", text: "✕", title: "close" });
    closeBtn.addEventListener("click", () => this.toggleHowTo(false));
    const box = el("div", { class: "howto hidden" }, [el("div", { class: "howto-card" }, [closeBtn, el("h2", { text: "How to play" }), this.howToBody])]);
    box.addEventListener("click", (e) => { if (e.target === box) this.toggleHowTo(false); });
    window.addEventListener("keydown", (e) => { if (e.key === "Escape" && !box.classList.contains("hidden")) this.toggleHowTo(false); });
    return box;
  }

  /** A demo position plus the rules in three lines, for the current game. */
  private fillHowTo(): void {
    clear(this.howToBody);
    const demo = svg("svg", { class: "howto-board" });
    let caption: string, rules: [string, string][], hint: string;
    if (this.gameName === "othello6") {
      // a few opening moves, then the black move that flips the most discs, shown with its flips outlined
      const game = new Othello(6);
      let s = game.initial();
      for (const k of [0, 1, 2, 0]) s = game.next(s, game.legalActions(s)[k]);
      const best = game.legalActions(s).reduce((a, b) => (game.flipped(s, b).length > game.flipped(s, a).length ? b : a));
      const flips = game.flipped(s, best);
      drawBoard(demo, game as unknown as Game<GameState>, game.next(s, best) as unknown as GameState, 270, { lastAction: best, flipped: flips });
      caption = `Black played ${game.actionToString(best)} and turned over ${flips.length} discs (outlined)`;
      rules = [
        ["Trap your opponent's discs.", " Place a disc so that a straight line of White's discs sits between it and one of yours: those discs flip to your colour."],
        ["Lines go in all 8 directions.", " One move can flip several lines at once. A move that flips nothing is not allowed."],
        ["No move? You pass.", " The game ends when neither side can move; whoever has more discs wins."],
      ];
      hint = "Black moves first. On your turn, the dots mark your legal moves.";
    } else {
      const game = new UltimateTicTacToe();
      const board = new Int8Array(81), macro = new Int8Array(9);
      const put = (b: number, cells: number[], who: 1 | -1) => { for (const c of cells) board[b * 9 + c] = who; };
      put(0, [0, 4, 8], 1); put(0, [1, 5], -1);           // X wins the top-left grid on the diagonal
      put(1, [3, 4, 5], 1); put(1, [0, 8], -1);           // X wins the top-middle grid on the middle row
      put(2, [2, 4, 6], 1); put(2, [0, 1], -1);           // X wins the top-right grid on the anti-diagonal
      put(4, [0, 1, 2], -1); put(4, [3, 7], 1);           // O took the centre grid
      put(3, [4], -1); put(5, [8], -1); put(6, [2], 1); put(7, [6], -1); put(8, [4], 1);
      macro[0] = macro[1] = macro[2] = 1; macro[4] = -1;
      const state = new UltimateState(board, macro, -1, -1);
      drawBoard(demo, game as unknown as Game<GameState>, state as unknown as GameState, 270, { lastAction: 2 * 9 + 6 });
      caption = "X wins: the three top grids";
      rules = [
        ["Each small 3×3 grid is a normal TicTacToe.", " Three in a row wins that grid."],
        ["The goal is to win the big grid.", " Win three small grids in a row, like X above."],
        ["Your move decides where your opponent plays.", " The cell you take sends them to the small grid in that same position. If that grid is already decided, they may play anywhere open."],
      ];
      hint = "The highlighted grid is where the side to move must play.";
    }
    this.howToBody.append(demo, el("div", { class: "muted howto-caption", text: caption }),
      el("ol", { class: "howto-rules" }, rules.map(([b, t]) => el("li", {}, [el("b", { text: b }), t]))),
      el("div", { class: "muted howto-hint", text: hint }));
  }

  private refreshControls(): void {
    const [first, second] = PLAYER_NAMES[this.gameName];
    const sideSel = this.controls.sideSel as HTMLSelectElement; clear(sideSel);
    for (const [v, t] of [["X", `play ${first} (first)`], ["O", `play ${second} (second)`], ["watch", "watch AlphaToe vs AlphaToe"]])
      sideSel.append(el("option", { value: v, text: t, selected: v === this.side }));
    const simSel = this.controls.simSel as HTMLSelectElement; clear(simSel);
    for (const n of SIM_CHOICES[this.gameName]) simSel.append(el("option", { value: n, text: String(n), selected: n === this.sims }));
    (this.controls.gameSel as HTMLSelectElement).value = this.gameName;
    document.title = `AlphaToe · ${GAME_TITLES[this.gameName]}`;
  }
}

function pathTo(node: Node<GameState>): Node<GameState>[] {
  const p: Node<GameState>[] = []; for (let n: Node<GameState> | null = node; n; n = n.parent) p.unshift(n); return p;
}
function sleep(ms: number): Promise<void> { return new Promise((r) => setTimeout(r, ms)); }
