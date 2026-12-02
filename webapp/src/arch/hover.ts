/** The "?" icons on the canvas and what they explain. render.ts places the icons; main.ts shows the text on hover. */
import * as L from "./layout";
import type { Pt } from "./layout";

export interface Tip { id: string; at: Pt; title: string; items: string[] }
export const TIP_R = 9;

export const TIPS: Tip[] = [
  {
    id: "actors", title: "Actors", at: { x: L.actorCard(0).x + L.actorCard(0).w - TIP_R - 2, y: L.actorCard(0).y - 18 },
    items: [
      "Play many games at once on one CPU core each, running a Monte Carlo tree search for every move.",
      "Split their games into groups A, B and C. When a group's searches reach positions the network must " +
        "evaluate, they go out together as one request; the bar shows it filling up.",
      "Send each request to the server holding the fewest of their requests, and search another group while it waits.",
      "Resume the searches when the policy and value come back; a game moves once its search is done.",
      "Send each finished game (positions, search policies, result) to the replay buffer.",
    ],
  },
  {
    id: "replay", title: "Replay buffer", at: { x: 0, y: 0 },
    items: [
      "Keeps the most recent games; the oldest drop out as new ones arrive. Paler cells were played with older weights.",
      "Samples positions at random, applies a random board symmetry, and sends ready-made batches to the learner.",
      "Hands out batches only as fast as new games arrive, so the learner never trains far ahead of the data.",
    ],
  },
  {
    id: "server", title: "Inference servers", at: { x: 0, y: 0 },
    items: [
      "Each holds a copy of the network on a GPU of its own and evaluates positions for the actors.",
      "Batches dynamically: it collects the waiting requests and runs them as soon as the batch is full or a short " +
        "wait runs out, whichever comes first.",
      "Returns a policy (how promising each move is) and a value (who is likely to win) for every position.",
      "Loads newly published weights between two batches, so actors' games switch to them mid-game.",
    ],
  },
  {
    id: "learner", title: "Learner", at: { x: 0, y: 0 },
    items: [
      "Trains the network on its own GPU: the policy towards the search's move choices, the value towards the " +
        "game's result.",
      "Keeps one batch waiting while it trains on the current one, so it rarely waits on the buffer.",
      "Publishes new weights at a fixed step interval (the \"next weights\" bar); the servers pick them up from there.",
    ],
  },
  ...[0, 1].map((s) => ({
    id: `gpu${s}`, title: "GPU busy", at: { x: 0, y: 0 },
    items: [
      "Share of the last few seconds this server's GPU spent running batches.",
      "The rest is idle time: waiting for requests or loading new weights.",
    ],
  })),
  {
    id: "gpuL", title: "GPU busy", at: { x: 0, y: 0 },
    items: [
      "Share of the last few seconds the learner's GPU spent on training steps.",
      "The rest is idle time: waiting for the buffer to hand out the next batch.",
    ],
  },
  {
    id: "queue", title: "Queue", at: { x: 0, y: 0 },
    items: [
      "Training: the batch the learner is taking a gradient step on right now.",
      "Waiting: the next batch, already fetched from the buffer, so the next step can start at once.",
      "An empty slot means the buffer has nothing to hand out yet: not enough new games have arrived.",
    ],
  },
];

export function hit(p: Pt): Tip | null {
  return TIPS.find(({ at }) => Math.hypot(p.x - at.x, p.y - at.y) <= TIP_R + 4) ?? null;
}
