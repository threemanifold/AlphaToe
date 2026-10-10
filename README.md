# AlphaZero playground

Small-scale test bed for MCTS and AlphaZero variants. A multi-armed bandit
package (UCB1 is the rule UCT uses at every tree node) plus three games with one
common API, each with two visualizers (interactive pygame window, matplotlib figures):

| game        | board | actions | reachable states | notes |
|-------------|-------|---------|------------------|-------|
| `connect2`  | 1x4   | 4       | 32 (53 tree nodes) | from [joshvarty.github.io/AlphaZero](https://joshvarty.github.io/AlphaZero/); first player wins with perfect play |
| `tictactoe` | 3x3   | 9       | 5 478            | draw with perfect play |
| `ultimate`  | 9x9   | 81      | ~10^18+          | "recursive" tic-tac-toe, 9 local boards + macro board |

## Setup

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run pytest
```

## Play / watch

```bash
uv run play connect2                                # you (X) vs random (O) in a window
uv run play tictactoe --x minimax --o human          # perfect player goes first
uv run play ultimate --x random --o random --delay 0.2
uv run play tictactoe --x minimax --o minimax --paused   # SPACE to step, see policy/value
uv run play tictactoe --x minimax --o random --ui text
uv run play tictactoe --x minimax --o random --ui mpl --out game.png
```

Window controls: click to move, `SPACE` step the agent, `P` auto-play on/off,
`U`/`LEFT` undo, `RIGHT` redo, `R` reset, `H` overlay on/off, `+`/`-` speed, `ESC` quit.

## Code layout

```

  games/base.py                Game / State contract (read this first)
  games/connect2.py            Connect2
  games/tictactoe.py           TicTacToe (+ the 8 board symmetries)
  games/ultimate_tictactoe.py  UltimateTicTacToe
  agents.py                    Agent protocol, Random, Minimax (exact), Human, play_game()
  viz/geometry.py              action <-> grid-cell mapping per game (one renderer for all)
  viz/mpl.py                   draw_state(), draw_history()   (notebooks / PNGs)
  viz/pygame_ui.py             GameWindow: run(), show(), replay()
viz/tree.py                  draw_tree(): MCTS search-tree figure
scripts/play.py                the `play` CLI
tests/                         rule tests (brute-force state counts, symmetries), headless viz tests
```

## The game API (what MCTS / AlphaZero will use)

```python
from games import make_game
g = make_game("tictactoe")
s = g.initial_state()              # immutable, hashable dataclass; s.player is +1 / -1
g.legal_actions(s)                 # list[int]
g.legal_mask(s)                    # np.bool array of shape (action_size,)
t = g.next_state(s, 4)             # returns a NEW state, never mutates
t.is_terminal, t.outcome           # outcome: None while running, else +1 / -1 / 0 (from X's view)
g.reward(t, player)                # +1 / -1 / 0 / None for a given player
g.reward_for_mover(t)              # for the player whose turn it is in t (negamax convention)
g.encode(s)                        # float32 planes from the mover's perspective, shape observation_shape
g.symmetries(obs, policy)          # list of equivalent (obs, policy) pairs for augmentation
g.to_ascii(s); g.action_to_str(a); g.parse_action("b2")
```

Design choices:

* **Immutable, hashable states.** MCTS holds thousands of states in a tree; copying
  bugs disappear if states are values. Hashability gives transposition tables for free.
* **Rules live on the `Game`, data on the `State`.** The `Game` is stateless and
  trivially shareable across self-play worker processes.
* **Canonical encodings.** `encode()` always shows the player to move as plane 0, so
  one network plays both sides (the AlphaZero convention). Ultimate's encoding has an
  extra plane for the legal region, otherwise the forced-board rule is invisible.
* **Actions are dense ints** so policies are plain vectors and `legal_mask` multiplies in.

## The agent API (what the visualizers display)

```python
class Agent(Protocol):
    name: str
    def act(self, game, state) -> tuple[int, dict]: ...
    def reset(self) -> None: ...
```

Anything an agent puts in the `info` dict is drawn: `"policy"` (array over actions,
heat-map with numbers), `"value"` (bar), `"q"` (per-action values as text), any other
scalar (listed in the side panel). A future MCTS/AlphaZero agent only needs to return
its visit distribution and root value to be fully visualized.

To watch an algorithm from your own loop (e.g. a training run):

```python
from viz.pygame_ui import GameWindow
win = GameWindow(game)
for state, info in self_play():
    if not win.show(state, info):   # False when the window is closed
        break
```

`GameWindow.replay(history, final_state)` scrubs through a recorded game from
`play_game()` with the arrow keys; `draw_history()` renders the same as a figure.

## Ultimate tic-tac-toe rules used

* Action `a = board * 9 + cell`, both row-major.
* A move in cell `c` sends the opponent to local board `c`. If that board is already
  won or full, the opponent may play in any undecided board.
* A won local board claims its macro cell; a full undecided local board is marked
  `FULL` and counts for nobody. No further moves are allowed in decided boards.
* Three macro cells in a row wins. No moves left and no macro winner = draw
  (no "most local boards" tiebreak).

## Analysis scripts

`analysis/<topic>/` holds experiment scripts; each saves its figures and raw
results (JSON) into `analysis/<topic>/plots/`.

```bash
uv run python -m analysis.mcts.sweep_vs_base                      # 16 MCTS configs vs a 450-sim base, tic-tac-toe
uv run python -m analysis.mcts.sweep_vs_base --base-sims 50 --games 20 --metric score
uv run python -m analysis.mcts.sweep_vs_base --game connect2 --base-sims 20 --sims 10 20 40 80
```
