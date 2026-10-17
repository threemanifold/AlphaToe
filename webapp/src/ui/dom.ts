export function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string | number | boolean> = {}, children: (Node | string)[] = []): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = String(v);
    else if (k === "text") e.textContent = String(v);
    else if (typeof v === "boolean") { if (v) e.setAttribute(k, ""); }
    else e.setAttribute(k, String(v));
  }
  for (const c of children) e.append(c);
  return e;
}
const SVG_NS = "http://www.w3.org/2000/svg";
export function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}, children: (Node | string)[] = []): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  for (const c of children) e.append(c);
  return e;
}
export function clear(node: Element): void { while (node.firstChild) node.removeChild(node.firstChild); }

/** Diverging colour for a value in [-1, 1]: red (bad for the viewer) .. grey .. green (good). */
export function valueColor(v: number, alpha = 1): string {
  const t = Math.max(-1, Math.min(1, v));
  const r = t < 0 ? 230 : Math.round(230 - 160 * t), g = t > 0 ? 200 : Math.round(200 + 60 * t), b = t < 0 ? Math.round(90 + 60 * t) : 120;
  return `rgba(${r},${g},${b},${alpha})`;
}
/** Sequential heat colour for p in [0, 1]. */
export function heatColor(p: number, alpha = 1): string {
  const t = Math.max(0, Math.min(1, p));
  return `rgba(${Math.round(255)},${Math.round(190 - 130 * t)},${Math.round(60 - 50 * t)},${alpha * (0.15 + 0.85 * t)})`;
}
