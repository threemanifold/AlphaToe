// Visual check: serve dist/, play a few moves, screenshot normal and inspection mode.
//   node tools/screenshot.mjs <outdir>
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";

const out = process.argv[2] ?? "shots";
mkdirSync(out, { recursive: true });
const server = spawn("npx", ["vite", "preview", "--port", "4173", "--strictPort"], { stdio: "ignore" });
await new Promise((r) => setTimeout(r, 2500));
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
await page.goto("http://localhost:4173/");
await page.waitForFunction(() => document.querySelector(".status")?.textContent?.includes("Your move"), null, { timeout: 20000 });
// play two moves as X on Ultimate (center board, center cell; then whatever is legal)
const click = async (a) => { await page.evaluate((a) => window.alphatoe.humanMove(a), a); await page.waitForFunction(() => !window.alphatoe.thinking && window.alphatoe.isHuman(window.alphatoe.state.player), null, { timeout: 60000 }); };
await click(4 * 9 + 4);
await click(await page.evaluate(() => window.alphatoe.game.legalActions(window.alphatoe.state)[0]));
await page.screenshot({ path: `${out}/01_play.png` });
// how-to-play overlay
await page.click("header .controls button:has-text('How to play')");
await page.waitForTimeout(200);
await page.screenshot({ path: `${out}/06_how_to_play.png` });
await page.keyboard.press("Escape");
// inspection mode, slow animation, capture mid-search
await page.evaluate(() => { window.alphatoe.inspect = true; window.alphatoe.rootEl.classList.add("inspect"); window.alphatoe.speed = 0.5; window.alphatoe.sims = 100; });
await page.evaluate(() => window.alphatoe.humanMove(window.alphatoe.game.legalActions(window.alphatoe.state)[0]));
await page.waitForTimeout(2500);
await page.screenshot({ path: `${out}/02_inspect_midsearch.png` });
// full-tree mode while the search animates (speed up so the tree has grown when the shot is taken)
await page.click(".focus-btn");
await page.evaluate(() => { window.alphatoe.speed = 0.12; });
await page.waitForTimeout(5000);
await page.screenshot({ path: `${out}/05_full_tree.png` });
await page.keyboard.press("Escape");
await page.evaluate(() => { window.alphatoe.speed = 0; });
await page.waitForFunction(() => !window.alphatoe.thinking, null, { timeout: 60000 });
await page.waitForTimeout(300);
await page.screenshot({ path: `${out}/03_inspect_after_move.png` });
// (TicTacToe is hidden from the UI for now; its screenshot is skipped.)
console.log("errors:", errors.length ? errors : "none");
await browser.close(); server.kill();
