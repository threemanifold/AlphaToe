/** Where everything sits on the 1200 x 660 canvas, and the wires between the components. */
export interface Pt { x: number; y: number }
export interface Rect { x: number; y: number; w: number; h: number }
/** A wire is a polyline; it is drawn with rounded corners and tokens travel along it. */
export type Path = Pt[];

export const W = 1200, H = 660;
export const ACTORS = 4, SERVERS = 2;

// ---- hardware -----------------------------------------------------------------------------------
export const CPU: Rect = { x: 16, y: 16, w: 644, h: 628 };
/** One GPU per inference server, one for the learner. */
export const GPUS: Rect[] = [
  { x: 716, y: 16, w: 434, h: 192 },
  { x: 716, y: 220, w: 434, h: 192 },
  { x: 716, y: 424, w: 434, h: 220 },
];

// ---- components ---------------------------------------------------------------------------------
export const REPLAY: Rect = { x: 34, y: 64, w: 180, h: 562 };
export const actorCard = (a: number): Rect => ({ x: 274, y: 64 + a * 132, w: 368, h: 122 });
export const serverCard = (s: number): Rect => ({ x: 732, y: GPUS[s].y + 40, w: 402, h: 140 });
export const LEARNER: Rect = { x: 732, y: GPUS[2].y + 40, w: 402, h: 168 };

const actorMid = (a: number) => actorCard(a).y + 61;
/** The request rail in the gap between CPU and GPUs: every actor can reach every server. */
export const RAIL_X = 688;
export const serverPortY = [actorMid(0), (actorMid(1) + actorMid(2)) / 2];

/** actor a -> server s: out of the actor, along the rail, into the server */
export const requestPath = (a: number, s: number): Path => {
  const r = actorCard(a), y = actorMid(a), ys = serverPortY[s];
  return [{ x: r.x + r.w, y }, { x: RAIL_X, y }, { x: RAIL_X, y: ys }, { x: serverCard(s).x, y: ys }];
};
/** actor -> replay buffer (finished games) */
export const gamePath = (a: number): Path => [{ x: actorCard(a).x, y: actorMid(a) }, { x: REPLAY.x + REPLAY.w, y: actorMid(a) }];
/** replay buffer -> learner (training batches), under the actors */
export const BATCH_Y = LEARNER.y + 137;
export const BATCH_PATH: Path = [{ x: REPLAY.x + REPLAY.w, y: BATCH_Y }, { x: LEARNER.x, y: BATCH_Y }];
/** learner -> each server (new weights), along a rail on the right */
export const WEIGHTS_X = 1176;
const badgeY = (r: Rect) => r.y + 21;
export const weightsPath = (s: number): Path => [
  { x: LEARNER.x + LEARNER.w, y: badgeY(LEARNER) }, { x: WEIGHTS_X, y: badgeY(LEARNER) },
  { x: WEIGHTS_X, y: badgeY(serverCard(s)) }, { x: serverCard(s).x + serverCard(s).w, y: badgeY(serverCard(s)) },
];

export function pathLength(p: Path): number {
  let n = 0;
  for (let i = 1; i < p.length; i++) n += Math.hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
  return n;
}
export function onPath(p: Path, u: number): Pt {
  let d = Math.max(0, Math.min(1, u)) * pathLength(p);
  for (let i = 1; i < p.length; i++) {
    const a = p[i - 1], b = p[i], l = Math.hypot(b.x - a.x, b.y - a.y);
    if (d <= l || i === p.length - 1) { const k = l ? Math.min(1, d / l) : 0; return { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k }; }
    d -= l;
  }
  return p[p.length - 1];
}

export const WINDOW_CELLS = 160;
export function cellRect(i: number): Rect {
  const cols = 8, pitch = (REPLAY.w - 28) / cols;
  return { x: REPLAY.x + 14 + (i % cols) * pitch, y: REPLAY.y + 74 + Math.floor(i / cols) * 22, w: pitch - 3, h: 18 };
}
