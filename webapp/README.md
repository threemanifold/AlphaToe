# AlphaToe — play Ultimate TicTacToe and Othello against the trained agents, in the browser

Everything runs client-side: the exported policy-value networks (an MLP for Ultimate, a resnet for
Othello), the PUCT search and the visualisations. No backend.

```bash
cd webapp
npm install
npm run dev        # http://localhost:5173
npm test           # rules / network / search parity with the Python code + a DOM smoke test
npm run build      # static site in dist/ (deploy anywhere, e.g. GitHub Pages)
```

## Features

* **Play** Ultimate TicTacToe as X or O, or 6×6 Othello as Black or White, or watch AlphaToe play
  itself. Simulation budget per move is selectable; undo returns to your previous position. "How to
  play" shows the rules over the board. In Othello, dots mark your legal moves, the last move and the
  discs it flipped are marked, and a Pass button appears when you have no move. (TicTacToe is still
  in the code and tests but hidden from the UI for now.)
* **AlphaToe's instinct** (opt-in checkbox): on your turn the raw policy head (one forward pass,
  no search) is shown as a faint heat-map. After AlphaToe moves, its visit distribution and per-move Q values
  are shown, plus a confidence sparkline over the game.
* **Live Search** mode opens the model's internals:
  * the **search tree** (top children per level; size = visits, colour = value for the side to
    move at the root; hover a node to see its board position and statistics), which is
    re-rooted when either side moves (the subtree is reused, as in training). The animated
    path is always drawn down to its leaf. Wheel zooms (zooming in reveals more depth and more
    children), drag pans, double-click resets. "Full tree" gives the tree the whole
    window and shows as many of the most visited nodes as fit (Esc to leave); the normal view
    keeps tracking the live search with a fixed top-k budget. The corner label shows the max
    depth and the number of visited nodes of the current tree;
  * the **network** (MLP models only, so Ultimate): input planes → hidden layers (units "firing") →
    policy heat-map and value gauge, with the layer currently being computed highlighted. For
    Othello's resnet the search tree takes the panel's room;
  * an **animation** of every search step — selection (with the PUCT score), leaf, each network
    layer, expansion, backup — with a speed slider from instant to slow, pause, and
    "finish search". At instant speed the tree still grows live, once per frame.
* **Architecture** opens `architecture.html`: an animation of the asynchronous training system
  (actors, replay buffer, inference servers, learner) laid out over CPU and GPUs, with a **?** on each
  component that explains it. It is a simulation of the protocol in `async_az/` (`src/arch/`), not a
  replay of a recorded run.

## Model

`public/models/<game>.json` + `.bin` are exported from a training checkpoint:

```bash
# from the repo root
uv run python webapp/tools/export_model.py checkpoints/uttt_9/latest.pt --game ultimate --out webapp/public/models/ultimate
uv run python webapp/tools/export_fixtures.py --game ultimate --model webapp/public/models/ultimate.json --out webapp/tests/fixtures/ultimate.json
uv run python webapp/tools/export_model.py checkpoints/oth6_2/params/v005937.pt --game othello6 --out webapp/public/models/othello6
uv run python webapp/tools/export_fixtures.py --game othello6 --model webapp/public/models/othello6.json --out webapp/tests/fixtures/othello6.json --games 24
```

The second command regenerates the parity fixtures (positions, encodings, priors, values,
seeded searches) that `npm test` checks the TypeScript port against. The Othello model is the
`oth6_2` baseline, version 5937 (resnet 4×64, RMS norm, 304k parameters). Its forward pass is plain
TypeScript (im2col 3×3 convolutions), ~8 ms per evaluation, so about 1–2 s per move at 200
simulations. The Ultimate model is `uttt_10` iteration 200; TicTacToe is the `ttt` run.

## Layout

```
src/games/      TicTacToe, Ultimate, Othello (rules + canonical encoding, mirrors games/*.py)
src/net/        model interface (model.ts), MLP and resnet forward passes exposed stage by stage, loader by manifest arch
src/search/     PUCT MCTS as a generator of events (select / leaf / net / expand / backup)
src/ui/         board, tree view, network view, app (controls, game loop, animation runner)
tools/          Python exporters (model + parity fixtures)
tests/          vitest: parity with the Python fixtures, DOM smoke test (jsdom)
```
