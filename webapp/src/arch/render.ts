/** Draws one frame of the simulation onto the 1200 x 600 canvas, in the page's theme colours. */
import * as L from "./layout";
import type { Path, Rect } from "./layout";
import { TIP_R, TIPS } from "./hover";
import { CFG, Server, Sim, Token } from "./sim";

export interface Theme {
  surface: string; surface2: string; text: string; text2: string; muted: string; grid: string; border: string;
  infer: string; games: string; train: string; weights: string; neutral: string;
}

export function readTheme(): Theme {
  const s = getComputedStyle(document.documentElement), v = (n: string) => s.getPropertyValue(n).trim();
  return {
    surface: v("--surface"), surface2: v("--surface-2"), text: v("--text"), text2: v("--text-2"), muted: v("--muted"),
    grid: v("--grid"), border: v("--border"), infer: v("--infer"), games: v("--games"), train: v("--train"),
    weights: v("--weights"), neutral: v("--neutral"),
  };
}

type Ctx = CanvasRenderingContext2D;
const FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif";

function rr(ctx: Ctx, r: Rect, rad = 8) { ctx.beginPath(); ctx.roundRect(r.x, r.y, r.w, r.h, rad); }
function box(ctx: Ctx, r: Rect, fill: string, stroke: string, rad = 8, lw = 1) {
  rr(ctx, r, rad); ctx.fillStyle = fill; ctx.fill();
  if (lw > 0) { ctx.lineWidth = lw; ctx.strokeStyle = stroke; ctx.stroke(); }
}
function text(ctx: Ctx, s: string, x: number, y: number, color: string, size = 12, weight = 400, align: CanvasTextAlign = "left") {
  ctx.font = `${weight} ${size}px ${FONT}`; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = "alphabetic";
  ctx.fillText(s, x, y);
}
function bar(ctx: Ctx, t: Theme, x: number, y: number, w: number, frac: number, color: string) {
  rr(ctx, { x, y, w, h: 6 }, 3); ctx.fillStyle = t.surface2; ctx.fill();
  if (frac > 0) { rr(ctx, { x, y, w: Math.max(6, w * Math.min(1, frac)), h: 6 }, 3); ctx.fillStyle = color; ctx.fill(); }
}
function rgb(c: string): [number, number, number] {
  if (c.startsWith("#")) { const n = parseInt(c.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
  const m = c.match(/\d+/g) ?? ["0", "0", "0"];
  return [+m[0], +m[1], +m[2]];
}
function mix(a: string, b: string, k: number): string {
  const p = rgb(a), q = rgb(b);
  return `rgb(${p.map((x, i) => Math.round(x * (1 - k) + q[i] * k)).join(",")})`;
}
function alpha(c: string, a: number): string { const [r, g, b] = rgb(c); return `rgba(${r},${g},${b},${Math.max(0, a)})`; }

export function draw(ctx: Ctx, sim: Sim, t: Theme, hover: string | null = null) {
  ctx.fillStyle = t.surface;
  ctx.fillRect(0, 0, L.W, L.H);
  drawHardware(ctx, sim, t);
  drawWires(ctx, sim, t);
  sim.actors.forEach((_, i) => drawActor(ctx, sim, t, i));
  drawReplay(ctx, sim, t);
  sim.servers.forEach((s) => drawServer(ctx, sim, t, s));
  drawLearner(ctx, sim, t);
  for (const k of sim.tokens) drawToken(ctx, k, sim.now, t);
  drawTips(ctx, t, hover);
}

/** A "?" after a component's title; hovering it explains the component. */
function placeTip(ctx: Ctx, id: string, title: string, x: number, y: number, size: number) {
  ctx.font = `650 ${size}px ${FONT}`;
  const tip = TIPS.find((k) => k.id === id)!;
  tip.at = { x: x + ctx.measureText(title).width + 8 + TIP_R, y: y - size * 0.36 };
}
/** "GPU 62%" right-aligned at x, with its "?" at the far right. */
function gpuShare(ctx: Ctx, t: Theme, id: string, v: number, x: number, y: number) {
  TIPS.find((k) => k.id === id)!.at = { x: x - TIP_R, y: y - 4 };
  text(ctx, `GPU ${Math.round(v * 100)}%`, x - 2 * TIP_R - 6, y, t.muted, 11.5, 400, "right");
}
function drawTips(ctx: Ctx, t: Theme, hover: string | null) {
  for (const k of TIPS) {
    const on = k.id === hover;
    ctx.beginPath(); ctx.arc(k.at.x, k.at.y, TIP_R, 0, Math.PI * 2);
    ctx.fillStyle = on ? t.text : t.surface; ctx.fill();
    ctx.lineWidth = 1.5; ctx.strokeStyle = on ? t.text : t.muted; ctx.stroke();
    text(ctx, "?", k.at.x, k.at.y + 4.5, on ? t.surface : t.muted, 12.5, 700, "center");
  }
}

// ---- hardware -----------------------------------------------------------------------------------
function drawHardware(ctx: Ctx, sim: Sim, t: Theme) {
  box(ctx, L.CPU, t.surface, t.border, 14, 1.5);
  text(ctx, "CPU", L.CPU.x + 18, L.CPU.y + 28, t.text, 16, 650);
  // one GPU per server, one for the learner
  for (const g of L.GPUS) {
    box(ctx, g, t.surface, t.border, 14, 1.5);
    text(ctx, "GPU", g.x + 18, g.y + 28, t.text, 16, 650);
  }
}

// ---- wires --------------------------------------------------------------------------------------
function trace(ctx: Ctx, p: Path, radius = 10) {
  ctx.beginPath(); ctx.moveTo(p[0].x, p[0].y);
  for (let i = 1; i < p.length - 1; i++) ctx.arcTo(p[i].x, p[i].y, p[i + 1].x, p[i + 1].y, radius);
  ctx.lineTo(p[p.length - 1].x, p[p.length - 1].y);
}
function wire(ctx: Ctx, p: Path, color: string, width: number, ends = true) {
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.lineWidth = width; ctx.strokeStyle = color; trace(ctx, p); ctx.stroke();
  if (!ends) return;
  for (const q of [p[0], p[p.length - 1]]) { ctx.beginPath(); ctx.arc(q.x, q.y, width + 1.5, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill(); }
}
function drawWires(ctx: Ctx, sim: Sim, t: Theme) {
  const req = alpha(t.infer, 0.5);
  // requests: every actor can reach every server through the rail
  for (let a = 0; a < sim.actors.length; a++) {
    wire(ctx, L.requestPath(a, 0).slice(0, 2), req, 2);
    wire(ctx, L.gamePath(a), alpha(t.games, 0.5), 2);
  }
  for (let s = 0; s < sim.servers.length; s++) { const p = L.requestPath(0, s); wire(ctx, p.slice(2), req, 2); }
  const ys = [...sim.actors.map((_, a) => L.requestPath(a, 0)[0].y), ...L.serverPortY];
  wire(ctx, [{ x: L.RAIL_X, y: Math.min(...ys) }, { x: L.RAIL_X, y: Math.max(...ys) }], req, 2, false);
  wire(ctx, L.BATCH_PATH, alpha(t.train, 0.5), 2);
  // weights: thick, and lit while a new version is on its way
  const live = sim.tokens.some((k) => k.kind === "weights");
  for (let s = 0; s < sim.servers.length; s++) wire(ctx, L.weightsPath(s), alpha(t.weights, live ? 0.9 : 0.5), live ? 4.5 : 3.5);
  ctx.save();
  ctx.translate(L.WEIGHTS_X + 13, (L.weightsPath(0)[0].y + L.weightsPath(0)[2].y) / 2); ctx.rotate(Math.PI / 2);
  text(ctx, "weights", 0, 0, t.weights, 13, 650, "center");
  ctx.restore();
}

// ---- components ---------------------------------------------------------------------------------
function drawActor(ctx: Ctx, sim: Sim, t: Theme, i: number) {
  const a = sim.actors[i], r = L.actorCard(i), searching = a.active >= 0;
  box(ctx, r, searching ? t.surface2 : t.surface, searching ? t.text2 : t.border, 10, searching ? 1.5 : 1);
  text(ctx, `Actor ${i + 1}`, r.x + 12, r.y + 22, t.text, 14, 650);
  text(ctx, `${CFG.games} games`, r.x + 80, r.y + 22, t.muted, 12);
  text(ctx, `core ${Math.round(a.busy.v * 100)}%`, r.x + r.w - 12, r.y + 22, t.muted, 12, 400, "right");
  // one of its games
  const cell = 11.5, n = 6, bx = r.x + 14, by = r.y + 36;
  box(ctx, { x: bx - 2, y: by - 2, w: n * cell + 4, h: n * cell + 4 }, "#2f7d57", "#24603f", 4);
  ctx.strokeStyle = "#24603f"; ctx.lineWidth = 1;
  for (let k = 1; k < n; k++) {
    ctx.beginPath(); ctx.moveTo(bx + k * cell, by); ctx.lineTo(bx + k * cell, by + n * cell);
    ctx.moveTo(bx, by + k * cell); ctx.lineTo(bx + n * cell, by + k * cell); ctx.stroke();
  }
  for (let q = 0; q < n * n; q++) {
    const v = a.board.board[q];
    if (!v) continue;
    const x = bx + (q % n) * cell + cell / 2, y = by + Math.floor(q / n) * cell + cell / 2;
    ctx.beginPath(); ctx.arc(x, y, cell / 2 - 1.3, 0, Math.PI * 2);
    ctx.fillStyle = v === 1 ? "#161616" : "#f4f4f2"; ctx.fill();
    ctx.lineWidth = 0.8; ctx.strokeStyle = "#1c4a31"; ctx.stroke();
  }
  // its groups, each filling the request it will send: one leaf position per game
  const per = CFG.games / CFG.groups, x0 = r.x + 108, pitch = 5.8;
  a.groups.forEach((g, gi) => {
    const y = r.y + 36 + gi * 26, k = sim.leaves(a, gi);
    const color = g.state === "wait" ? t.infer : t.text;
    text(ctx, "ABC"[gi], x0, y + 10, g.state === "search" ? t.text : t.text2, 12, 650);
    for (let j = 0; j < per; j++) {
      const c = { x: x0 + 16 + j * pitch, y, w: pitch - 1.6, h: 12 };
      box(ctx, c, j < k ? color : t.surface2, t.grid, 1, j < k ? 0 : 0.6);
    }
    text(ctx, `${k}/${per}`, r.x + r.w - 12, y + 10, g.state === "wait" ? t.infer : t.text2, 11.5, 600, "right");
  });
}

function drawReplay(ctx: Ctx, sim: Sim, t: Theme) {
  const r = L.REPLAY, rp = sim.replay;
  box(ctx, r, t.surface, t.border, 10);
  text(ctx, "Replay buffer", r.x + 14, r.y + 24, t.games, 14, 650);
  placeTip(ctx, "replay", "Replay buffer", r.x + 14, r.y + 24, 14);
  text(ctx, `${rp.window.length} games`, r.x + 14, r.y + 44, t.text2, 12);
  text(ctx, `${(rp.window.length * CFG.positionsPerGame).toLocaleString("en-US")} positions`, r.x + 14, r.y + 60, t.muted, 11.5);
  const latest = rp.window.reduce((m, c) => Math.max(m, c.version), 0), offset = CFG.windowGames - rp.window.length;
  for (let i = 0; i < CFG.windowGames; i++) {
    const c = L.cellRect(i), cell = rp.window[i - offset];
    if (!cell) { box(ctx, c, t.surface2, t.surface2, 2, 0); continue; }
    // staleness: full colour for the current weights, fading fast for each version behind
    const age = latest - cell.version;
    box(ctx, c, mix(t.games, t.surface2, [0, 0.45, 0.72, 0.88][Math.min(3, age)]), t.games, 2, 0);
  }
  for (const s of rp.sampled) {
    const c = L.cellRect(s.i + offset);
    rr(ctx, { x: c.x - 1, y: c.y - 1, w: c.w + 2, h: c.h + 2 }, 3);
    ctx.lineWidth = 2; ctx.strokeStyle = alpha(t.train, 1 - (sim.now - s.t) / 0.6); ctx.stroke();
  }
}

function weightsBadge(ctx: Ctx, t: Theme, r: Rect, label: string, flash: boolean) {
  ctx.font = `600 12px ${FONT}`;
  const w = ctx.measureText(label).width + 32, x = r.x + r.w - 14 - w, y = r.y + 10;
  box(ctx, { x, y, w, h: 22 }, alpha(t.weights, flash ? 0.35 : 0.12), alpha(t.weights, flash ? 1 : 0.5), 11, flash ? 2 : 1);
  ctx.save(); ctx.translate(x + 13, y + 11); ctx.rotate(Math.PI / 4); ctx.fillStyle = t.weights; ctx.fillRect(-3.5, -3.5, 7, 7); ctx.restore();
  text(ctx, label, x + 23, y + 15.5, t.weights, 12, 600);
}

function drawServer(ctx: Ctx, sim: Sim, t: Theme, s: Server) {
  const r = L.serverCard(s.id), on = s.state === "forward", per = CFG.games / CFG.groups;
  box(ctx, r, t.surface, on ? t.infer : t.border, 10, on ? 1.5 : 1);
  text(ctx, `Inference server ${s.id + 1}`, r.x + 14, r.y + 24, t.infer, 15, 650);
  if (s.id === 0) placeTip(ctx, "server", `Inference server ${s.id + 1}`, r.x + 14, r.y + 24, 15);
  weightsBadge(ctx, t, r, s.state === "reload" ? `loading v${s.published}` : `weights v${s.version}`, s.state === "reload");
  // one chip per actor group: filled = in the batch on the GPU, outlined = waiting for the next batch
  const has = (q: { actor: number; group: number }[], a: number, g: number) => q.some((x) => x.actor === a && x.group === g);
  for (let a = 0; a < CFG.actors; a++) for (let g = 0; g < CFG.groups; g++) {
    const k = (a % 2) * CFG.groups + g;
    const c = { x: r.x + 14 + k * 46 + (a % 2) * 16, y: r.y + 40 + Math.floor(a / 2) * 26, w: 40, h: 21 };
    const inBatch = has(s.batch, a, g), queued = has(s.queue, a, g);
    box(ctx, c, inBatch ? t.infer : queued ? alpha(t.infer, 0.12) : t.surface2, inBatch || queued ? t.infer : t.grid, 5, inBatch ? 0 : queued ? 1.5 : 1);
    text(ctx, `${a + 1}${"ABC"[g]}`, c.x + c.w / 2, c.y + 15, inBatch ? "#ffffff" : queued ? t.infer : t.muted, 11.5, 600, "center");
  }
  const pos = (on ? s.batch.length * per : 0).toLocaleString("en-US");
  text(ctx, pos, r.x + 14, r.y + 114, on ? t.text : t.muted, 22, 650);
  ctx.font = `650 22px ${FONT}`;
  text(ctx, "positions", r.x + 20 + ctx.measureText(pos).width, r.y + 114, t.muted, 12.5);
  gpuShare(ctx, t, `gpu${s.id}`, s.busy.v, r.x + r.w - 14, r.y + 114);
  bar(ctx, t, r.x + 14, r.y + 124, r.w - 28, on ? (sim.now - s.start) / (s.until - s.start) : 0, t.infer);
}

function drawLearner(ctx: Ctx, sim: Sim, t: Theme) {
  const r = L.LEARNER, l = sim.learner, on = l.state === "step";
  box(ctx, r, t.surface, on ? t.train : t.border, 10, on ? 1.5 : 1);
  text(ctx, "Learner", r.x + 14, r.y + 24, t.train, 15, 650);
  placeTip(ctx, "learner", "Learner", r.x + 14, r.y + 24, 15);
  const fresh = sim.tokens.some((k) => k.kind === "weights");
  weightsBadge(ctx, t, r, `published v${l.version}`, fresh);
  const steps = l.step.toLocaleString("en-US");
  text(ctx, steps, r.x + 14, r.y + 72, t.text, 30, 650);
  ctx.font = `650 30px ${FONT}`;
  text(ctx, "steps", r.x + 22 + ctx.measureText(steps).width, r.y + 72, t.muted, 13);
  text(ctx, "next weights", r.x + 200, r.y + 56, t.text2, 11.5);
  bar(ctx, t, r.x + 200, r.y + 64, r.w - 214, (l.step % CFG.publishEvery) / CFG.publishEvery, t.weights);
  gpuShare(ctx, t, "gpuL", l.busy.v, r.x + r.w - 14, r.y + 92);
  // queue: the batch being trained on, then the one fetched in advance
  text(ctx, "queue", r.x + 14, r.y + 112, t.text2, 12, 600);
  placeTip(ctx, "queue", "queue", r.x + 14, r.y + 112, 12);
  const held = l.ready + (on ? 1 : 0);
  for (let k = 0; k < CFG.prefetch; k++) {
    const c = { x: r.x + 14 + k * 128, y: r.y + 120, w: 120, h: 34 };
    const training = k === 0 && on, waiting = k < held && !training;
    if (training) {
      box(ctx, c, t.train, t.train, 6, 0);
      text(ctx, "training", c.x + c.w / 2, c.y + 22, "#ffffff", 12.5, 650, "center");
    } else if (waiting) {
      box(ctx, c, alpha(t.train, 0.1), t.train, 6, 2);
      ctx.save(); ctx.setLineDash([4, 3]); rr(ctx, { x: c.x + 4, y: c.y + 4, w: c.w - 8, h: c.h - 8 }, 4);
      ctx.lineWidth = 1; ctx.strokeStyle = alpha(t.train, 0.5); ctx.stroke(); ctx.restore();
      text(ctx, "waiting", c.x + c.w / 2, c.y + 22, t.train, 12.5, 650, "center");
    } else box(ctx, c, t.surface2, t.grid, 6, 1);
  }
}

// ---- tokens -------------------------------------------------------------------------------------
function drawToken(ctx: Ctx, k: Token, now: number, t: Theme) {
  const u = Math.min(1, Math.max(0, (now - k.t0) / k.dur)), e = u < 0.5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u);
  const p = L.onPath(k.path, k.reverse ? 1 - e : e);
  ctx.save();
  ctx.lineWidth = 2; ctx.strokeStyle = t.surface;
  switch (k.kind) {
    case "request": ctx.beginPath(); ctx.arc(p.x, p.y, 6, 0, Math.PI * 2); ctx.fillStyle = t.infer; ctx.fill(); ctx.stroke(); break;
    case "reply": ctx.beginPath(); ctx.arc(p.x, p.y, 5, 0, Math.PI * 2); ctx.fillStyle = t.surface; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = t.infer; ctx.stroke(); break;
    case "game": rr(ctx, { x: p.x - 5, y: p.y - 5, w: 10, h: 10 }, 2); ctx.fillStyle = t.games; ctx.fill(); ctx.stroke(); break;
    case "batch": rr(ctx, { x: p.x - 7, y: p.y - 7, w: 14, h: 14 }, 3); ctx.fillStyle = t.train; ctx.fill(); ctx.stroke(); break;
    case "weights": ctx.translate(p.x, p.y); ctx.rotate(Math.PI / 4); ctx.fillStyle = t.weights; ctx.fillRect(-7, -7, 14, 14); ctx.strokeRect(-7, -7, 14, 14); break;
  }
  ctx.restore();
}
