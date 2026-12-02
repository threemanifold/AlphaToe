/**
 * Under the Hood: the async AlphaZero training loop of the oth6_2 run, animated over the hardware it
 * ran on. sim.ts runs the protocol, render.ts draws it; this file wires the page.
 */
import "./arch.css";
import * as L from "./layout";
import { hit, TIPS } from "./hover";
import { draw, readTheme } from "./render";
import { Sim } from "./sim";

const canvas = document.getElementById("stage") as HTMLCanvasElement;
const ctx = canvas.getContext("2d")!;
const pauseBtn = document.getElementById("pause") as HTMLButtonElement;
const speedSel = document.getElementById("speed") as HTMLSelectElement;
const budget = document.getElementById("budget")!;
const tipEl = document.createElement("div");
tipEl.className = "tip";
tipEl.hidden = true;
document.body.appendChild(tipEl);

const BASE_SPEED = 0.5;                 // the animation's "1x"
let sim = new Sim(), speed = BASE_SPEED, paused = false, theme = readTheme();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { theme = readTheme(); });

const resize = () => {
  const w = canvas.clientWidth, dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(((w * L.H) / L.W) * dpr);
  ctx.setTransform((w * dpr) / L.W, 0, 0, (w * dpr) / L.W, 0, 0);
};
new ResizeObserver(resize).observe(canvas);
resize();

pauseBtn.addEventListener("click", () => { paused = !paused; pauseBtn.textContent = paused ? "Play" : "Pause"; });
speedSel.addEventListener("change", () => { speed = BASE_SPEED * Number(speedSel.value); });
document.getElementById("restart")!.addEventListener("click", () => { sim = new Sim(); });

// hover: explain the component under the pointer
let hover: string | null = null;
function pointer(e: PointerEvent) {
  const r = canvas.getBoundingClientRect();
  const tip = hit({ x: ((e.clientX - r.left) * L.W) / r.width, y: ((e.clientY - r.top) * L.H) / r.height });
  canvas.style.cursor = tip ? "help" : "default";
  if (!tip) { hideTip(); return; }
  if (tip.id !== hover) {
    hover = tip.id;
    const h = document.createElement("b"), ul = document.createElement("ul");
    h.textContent = tip.title;
    for (const s of tip.items) { const li = document.createElement("li"); li.textContent = s; ul.appendChild(li); }
    tipEl.replaceChildren(h, ul);
    tipEl.hidden = false;
  }
  // next to the pointer, kept inside the window
  const vw = document.documentElement.clientWidth, vh = window.innerHeight, w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  const left = e.clientX + 18 + w > vw - 8 ? e.clientX - 18 - w : e.clientX + 18;
  tipEl.style.left = `${Math.max(8, left)}px`;
  tipEl.style.top = `${Math.max(8, Math.min(e.clientY + 18, vh - 8 - h))}px`;
}
function hideTip() { hover = null; tipEl.hidden = true; }
canvas.addEventListener("pointermove", pointer);
canvas.addEventListener("pointerdown", pointer);
canvas.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hideTip(); });

const fmt = (n: number) => n.toLocaleString("en-US");
const item = (label: string, value: string) => `<div><div class="label">${label}</div><div class="value">${value}</div></div>`;
let last = performance.now(), lastStats = 0;
function frame(now: number) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (!paused) sim.advance(dt * speed);
  draw(ctx, sim, theme, hover);
  if (now - lastStats > 250) {
    lastStats = now;
    budget.innerHTML = [
      item("Games played", fmt(sim.replay.games)),
      item("Positions", fmt(sim.replay.positions)),
      item("Training steps", fmt(sim.learner.step)),
      item("Weights", `v${sim.learner.version}`),
    ].join("");
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
(window as unknown as { arch: object }).arch = { sim: () => sim, tips: () => TIPS };
