/**
 * A slow-motion simulation of the async training loop (async_az/): actors on CPU cores, each playing
 * 96 games in 3 groups; inference servers and the learner on GPUs of their own; the replay buffer on a
 * CPU core.
 *
 * The protocol is the real one, reduced to its five flows:
 *   1. a group's leaf positions go to a server as one request (one per group in flight); the actor
 *      sends it to the server holding the fewest of its requests, round-robin on ties;
 *   2. each server batches whatever is waiting and answers with policy + value; while a group
 *      waits, the actor's core advances the others;
 *   3. finished games go to the replay buffer;
 *   4. the buffer grants a batch only while it is owed (samples <= ratio x positions generated); the
 *      learner keeps `prefetch` batch requests out;
 *   5. every `publishEvery` steps the learner publishes weights, which each server picks up between
 *      batches.
 * Durations are display seconds chosen to show the shape of a run (busy actors, a learner paced by
 * the data), not any particular run's speed or settings.
 */
import { Othello, OthelloState } from "../games/othello";
import * as L from "./layout";
import type { Path } from "./layout";

export const CFG = {
  actors: L.ACTORS, servers: L.SERVERS, games: 96, groups: 3, ratio: 4, batch: 256, publishEvery: 25, prefetch: 2,
  positionsPerGame: 32, windowGames: L.WINDOW_CELLS, minGames: 12,
  // display seconds at 1x; travel times are distance / speed
  search: 0.4, speed: 1600, fwdBase: 0.4, fwdPerReq: 0.02, reload: 0.4,
  step: 0.21, requestLatency: 0.03,
};

export type Kind = "request" | "reply" | "game" | "batch" | "weights";
export interface Token { kind: Kind; path: Path; reverse: boolean; t0: number; dur: number; arrive: () => void }

export interface Group { progress: number[]; length: number[]; state: "ready" | "search" | "wait" }
export interface Actor {
  id: number; groups: Group[]; active: number; start: number; until: number; readyQ: number[]; busy: Meter; board: OthelloState;
  load: number[]; rr: number;                     // this actor's requests in flight per server; round-robin cursor
}
export interface Request { actor: number; group: number }
export interface Server {
  id: number; queue: Request[]; batch: Request[]; state: "idle" | "forward" | "reload";
  until: number; start: number; version: number; published: number; busy: Meter;
}
export interface Cell { version: number; t: number }

/** Exponential moving average of "busy" over about `tau` seconds. */
export class Meter {
  v = 0;
  constructor(readonly tau = 4) {}
  update(h: number, on: boolean) { this.v += (1 - Math.exp(-h / this.tau)) * ((on ? 1 : 0) - this.v); }
}

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class Sim {
  now = 0;
  tokens: Token[] = [];
  private timers: { at: number; fn: () => void }[] = [];     // messages that are not drawn
  readonly rand: () => number;
  readonly othello = new Othello(6);
  actors: Actor[] = [];
  servers: Server[] = [];
  learner = { state: "idle" as "idle" | "step", until: 0, ready: 0, step: 0, version: 0, busy: new Meter() };
  replay = { window: [] as Cell[], pending: CFG.prefetch, positions: 0, consumed: 0, games: 0, sampled: [] as { i: number; t: number }[] };

  constructor(seed = 7) {
    this.rand = rng(seed);
    for (let a = 0; a < CFG.actors; a++) {
      const groups: Group[] = [];
      for (let g = 0; g < CFG.groups; g++) {
        const length = Array.from({ length: CFG.games / CFG.groups }, () => this.gameLength());
        groups.push({ length, progress: length.map((n) => Math.floor(this.rand() * n)), state: "ready" });
      }
      // the shown board: one of the actor's games, a few moves in
      let board = this.othello.initial();
      for (let k = Math.floor(this.rand() * 24); k > 0 && !board.terminal; k--) board = this.randomMove(board);
      this.actors.push({ id: a, groups, active: -1, start: 0, until: 0, readyQ: groups.map((_, g) => g), busy: new Meter(), board,
                         load: Array(CFG.servers).fill(0), rr: a % CFG.servers });
    }
    for (let s = 0; s < CFG.servers; s++)
      this.servers.push({ id: s, queue: [], batch: [], state: "idle", until: 0, start: 0, version: 0, published: 0, busy: new Meter() });
  }

  private gameLength(): number { return 29 + Math.floor(this.rand() * 6); }
  private randomMove(s: OthelloState): OthelloState {
    const acts = this.othello.legalActions(s);
    return this.othello.next(s, acts[Math.floor(this.rand() * acts.length)]);
  }

  get owed(): number { return CFG.ratio * this.replay.positions - this.replay.consumed; }

  advance(dt: number) {
    const end = this.now + dt;
    while (this.now < end - 1e-9) {
      const h = Math.min(1 / 120, end - this.now);
      this.now += h;
      this.tick(h);
    }
  }

  private send(kind: Kind, path: Path, arrive: () => void, reverse = false) {
    const dur = Math.max(0.2, L.pathLength(path) / CFG.speed);
    this.tokens.push({ kind, path, reverse, t0: this.now, dur, arrive });
  }

  /** How many of a group's leaf positions are in its next request: filling while it searches, full while it is at the GPU. */
  leaves(a: Actor, g: number): number {
    const grp = a.groups[g], n = grp.progress.length;
    if (grp.state === "wait") return n;
    if (grp.state === "search") return Math.min(n, Math.floor((n * (this.now - a.start)) / (a.until - a.start)));
    return 0;
  }

  private tick(h: number) {
    const now = this.now;
    if (this.tokens.some((t) => now >= t.t0 + t.dur) || this.timers.some((t) => now >= t.at)) {
      const due = [...this.tokens.filter((t) => now >= t.t0 + t.dur).map((t) => t.arrive),
                   ...this.timers.filter((t) => now >= t.at).map((t) => t.fn)];
      this.tokens = this.tokens.filter((t) => now < t.t0 + t.dur);
      this.timers = this.timers.filter((t) => now < t.at);
      for (const fn of due) fn();
    }
    for (const a of this.actors) this.tickActor(a, h);
    for (const s of this.servers) this.tickServer(s, h);
    this.tickReplay();
    this.tickLearner(h);
  }

  // ---- actors: one core, 96 games in groups ----------------------------------------------------
  private tickActor(a: Actor, h: number) {
    if (a.active >= 0 && this.now >= a.until) {
      this.finishSearch(a, a.active);
      a.active = -1;
    }
    if (a.active < 0 && a.readyQ.length) {
      const g = a.readyQ.shift()!;
      a.active = g;
      a.groups[g].state = "search";
      a.start = this.now;
      a.until = this.now + CFG.search * (0.85 + 0.3 * this.rand());
    }
    a.busy.update(h, a.active >= 0);
  }

  /** The group took in its answers, moved its games on, and has its next leaves to evaluate. */
  private finishSearch(a: Actor, g: number) {
    const grp = a.groups[g];
    for (let j = 0; j < grp.progress.length; j++) {
      if (++grp.progress[j] < grp.length[j]) continue;
      const version = Math.max(...this.servers.map((s) => s.version));
      this.send("game", L.gamePath(a.id), () => this.addGame(version));
      grp.progress[j] = 0;
      grp.length[j] = this.gameLength();
    }
    if (g === 0) a.board = a.board.terminal ? this.othello.initial() : this.randomMove(a.board);
    grp.state = "wait";
    // the server with the fewest of this actor's requests in flight, round-robin on ties
    const n = CFG.servers, order = (k: number) => (k - a.rr + n) % n;
    const s = [...Array(n).keys()].sort((x, y) => a.load[x] - a.load[y] || order(x) - order(y))[0];
    a.rr = (s + 1) % n;
    a.load[s]++;
    const req = { actor: a.id, group: g };
    this.send("request", L.requestPath(a.id, s), () => this.servers[s].queue.push(req));
  }

  // ---- inference servers ---------------------------------------------------------------------
  private tickServer(s: Server, h: number) {
    if (s.state === "idle" && s.queue.length) {
      s.batch = s.queue.splice(0);           // whatever is waiting; a server never waits on an actor
      s.state = "forward";
      s.start = this.now;
      s.until = this.now + CFG.fwdBase + CFG.fwdPerReq * s.batch.length;
    } else if (s.state === "forward" && this.now >= s.until) {
      for (const r of s.batch) {
        const a = this.actors[r.actor], grp = a.groups[r.group];
        this.send("reply", L.requestPath(r.actor, s.id), () => { a.load[s.id]--; grp.state = "ready"; a.readyQ.push(r.group); }, true);
      }
      s.batch = [];
      // between batches: newer weights published? load them before the next batch
      if (s.published > s.version) { s.state = "reload"; s.until = this.now + CFG.reload; }
      else s.state = "idle";
    } else if (s.state === "reload" && this.now >= s.until) {
      s.version = s.published;
      s.state = "idle";
    }
    s.busy.update(h, s.state === "forward");
  }

  // ---- replay buffer + the training budget ----------------------------------------------------
  private addGame(version: number) {
    const r = this.replay;
    r.window.push({ version, t: this.now });
    if (r.window.length > CFG.windowGames) r.window.shift();
    r.positions += CFG.positionsPerGame;
    r.games++;
  }

  private tickReplay() {
    const r = this.replay;
    while (r.pending > 0 && r.window.length >= CFG.minGames && this.owed >= CFG.batch) {
      r.pending--;
      r.consumed += CFG.batch;
      for (let k = 0; k < 10; k++) r.sampled.push({ i: Math.floor(this.rand() * r.window.length), t: this.now });
      this.send("batch", L.BATCH_PATH, () => { this.learner.ready++; });
    }
    r.sampled = r.sampled.filter((s) => this.now - s.t < 0.6);
  }

  // ---- learner -------------------------------------------------------------------------------
  private tickLearner(h: number) {
    const l = this.learner;
    if (l.state === "step" && this.now >= l.until) {
      l.step++;
      l.state = "idle";
      if (l.step % CFG.publishEvery === 0) {
        const v = ++l.version;
        for (const s of this.servers) this.send("weights", L.weightsPath(s.id), () => { s.published = Math.max(s.published, v); });
      }
    }
    if (l.state === "idle" && l.ready > 0) {
      l.ready--;
      l.state = "step";
      l.until = this.now + CFG.step;
      // keep `prefetch` batch requests out: ask for the next one now
      this.timers.push({ at: this.now + CFG.requestLatency, fn: () => { this.replay.pending++; } });
    }
    l.busy.update(h, l.state === "step");
  }

  /** Batch requests the learner has out: answered, in transit, or waiting at the buffer. */
  get learnerInFlight(): number {
    return this.learner.ready + this.replay.pending + this.timers.length + this.tokens.filter((t) => t.kind === "batch").length;
  }
}
