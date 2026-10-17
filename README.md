# AlphaZero playground

Small-scale test bed for MCTS and AlphaZero variants. A multi-armed bandit
package (UCB1 is the rule UCT uses at every tree node), an MCTS agent with pluggable
leaf evaluators, an AlphaZero self-play training loop (PyTorch, CPU), and three games
with one common API, each with two visualizers (interactive pygame window, matplotlib figures):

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

## Train an AlphaZero agent (self-play)

```bash
uv run train connect2                                            # ~5 s, live learning curves
uv run train tictactoe --iters 30 --games 50 --sims 100 --eval-games 10 --run ttt   # ~1 min
uv run train tictactoe --no-plot --run ttt                       # headless
uv run train ultimate --iters 60 --games 100 --sims 400 --temp-moves 6 --hidden 512 --layers 3 --batch 512 --eval-games 20 --eval-every 5 --run uttt_6
uv run play tictactoe --x az --o human --checkpoint checkpoints/ttt/latest.pt --sims 100
uv run play tictactoe --x net --o minimax --checkpoint checkpoints/ttt/latest.pt --ui text  # raw net, no search
```

Each iteration: self-play `--games` games with the newest net (PUCT with network
priors, Dirichlet root noise, temperature 1 for the first `--temp-moves` plies),
append to a sliding-window replay buffer (`--window` iterations, symmetry-augmented),
run `--steps` gradient steps on minibatches of `--batch` sampled from the buffer (policy
cross-entropy on the visit distribution + `--value-weight` x value MSE on the outcome,
AdamW; constant cost per iteration regardless of buffer size), then evaluate. Before the
fresh games enter the buffer the current net is scored on them: the **held-out** losses
in the log and the dotted curves in the figure. The gap to the buffer losses is
overfitting; the log also prints passes per distinct position (symmetric copies count as
one) so repetition can be tuned. `--ckpt-every n` keeps `iter_XXX.pt` every n iterations. No arena gating: the newest weights always play.

Self-play and arena games run in parallel on a process pool (`--workers`, default all
cores; `1` runs in-process). Each game is seeded by (run seed, iteration, game index)
and results are re-ordered by game index, so a run is identical for any worker count.
Workers reload the weights from `latest.pt` once per iteration and run torch
single-threaded.

Checkpoints, `metrics.json`, `config.json`, `curves.png` and a resume bundle `resume.pt`
(weights, optimizer, replay window, RNG states, metrics; written atomically every
iteration) go to `checkpoints/<run>/`. **Re-running the same command resumes** from the
bundle, so a crash or a Modal preemption costs one iteration, and a finished run is
extended by passing a larger `--iters`. A run directory without a bundle is never
overwritten unless `--fresh` is given.

The replay buffer stores each position once, as bytes (all observation planes are 0/1)
with float16 policies, and applies a random board symmetry per sample when a minibatch
is drawn. The full window of an 8000-game Ultimate run is about 300 MB.

On the solved games the loop also reports **exact accuracy**: for every reachable
non-terminal state, is the raw net's argmax move minimax-optimal, and does
`round(value)` match the minimax result. Two flavours are plotted: over *all* states
and over the states self-play has *visited*. Many states are only reachable through a
blunder, so "all states" has a ceiling below 1 by design; "visited" should go to 1.
`--eval-games N` adds a noisier arena score of the search agent against a fixed
opponent, every `--eval-every` iterations and on the last one: minimax on the solved
games, pure rollout MCTS elsewhere
(`--eval-opponent mcts --eval-opp-sims 200 --eval-opp-rollouts 1`), or a random
player (`--eval-opponent random`), which is the most sensitive yardstick while the
agent is still weak. Use `--eval-sims 1`
to arena the near-raw net.

Conventions (see `games/base.py:reward_for_mover` and the `agents/mcts.py` docstring):
every tree node stores the value for the player to move at that node, the evaluators
and the value head return the value for the mover of the evaluated state, and the
training target is `z = outcome * state.player`.

## Code layout

```

  games/base.py                Game / State contract (read this first)
  games/connect2.py            Connect2
  games/tictactoe.py           TicTacToe (+ the 8 board symmetries)
  games/ultimate_tictactoe.py  UltimateTicTacToe
  agents/__init__.py           Agent protocol, Random, Minimax (exact), Human, AlphaZeroAgent, NetAgent, play_game()
  agents/mcts.py               MCTS / MCTSAgent (PUCT or UCT, tree reuse, Dirichlet noise, temperature)
  agents/evaluators.py         leaf evaluators: Uniform, Rollout(n), Network
  agents/network.py            PolicyValueNet (shared MLP trunk, masked policy head, tanh value head)
  training/selfplay.py         one self-play game -> (obs, visit distribution, mask, z) samples
  training/buffer.py           sliding-window replay buffer with symmetry augmentation
  training/trainer.py          AdamW step: policy CE + value MSE
  training/exact_eval.py       solve(game) + exact accuracy of a net vs minimax
  training/loop.py             TrainConfig, train(): the iteration loop, checkpoints, metrics
  training/workers.py          process-pool tasks for self-play / arena games (per-worker net cache)
  training/plot.py             live / saved learning curves
  viz/geometry.py              action <-> grid-cell mapping per game (one renderer for all)
  viz/mpl.py                   draw_state(), draw_history()   (notebooks / PNGs)
  viz/pygame_ui.py             GameWindow: run(), show(), replay()
viz/tree.py                  draw_tree(): MCTS search-tree figure
scripts/play.py                the `play` CLI
scripts/train.py               the `train` CLI
infra/modal_app.py             run any CLI on Modal (CPU container + persistent volume)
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
scalar (listed in the side panel). The MCTS and AlphaZero agents return their visit
distribution, per-action Q and root value, so they are fully visualized.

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

## Running on Modal (CPU containers)

`infra/modal_app.py` is a thin wrapper: it builds an image from `pyproject.toml`, mounts
the source packages, and runs `python -m <module> <args>` in a container with a
persistent volume for outputs. It knows nothing about the code; the only contract is two
environment variables, `AZ_OUT_DIR` (output root, pointed at the volume) and
`AZ_WORKERS` (cores the container was given).

```bash
uv sync --extra dev --extra infra && uv run modal token new          # once
MODAL_CPU=32 MODAL_MEM_GB=16 MODAL_TIMEOUT_H=6 uv run modal run --detach infra/modal_app.py \
    --cmd "scripts.train ultimate --iters 150 --games 100 --sims 400 --hidden 512 --layers 3 --batch 512 --ckpt-every 10 --no-plot --run uttt_8"
uv run modal app logs <app id>                                       # follow a detached run (id printed at launch); --wait blocks instead
uv run modal volume ls alphazero-outputs checkpoints
uv run modal volume get alphazero-outputs checkpoints/uttt_4 ./checkpoints/   # pull results (trailing slash)
uv run modal run infra/modal_app.py --cmd "analysis.alpha_zero.vs_mcts --game ultimate --run uttt_4"  # analysis in the cloud
```

Partial results are committed to the volume every minute, so an interrupted run keeps its
checkpoints. Measured: 100 Ultimate games x 400 sims take ~35 s on 32 cores; CPU is
billed at roughly $0.05 per core-hour.

## Analysis scripts

`analysis/<topic>/` holds experiment scripts; each saves its figures and raw
results (JSON) into `analysis/<topic>/plots/`.

```bash
uv run python -m analysis.mcts.sweep_vs_base                      # 16 MCTS configs vs a 450-sim base, tic-tac-toe
uv run python -m analysis.mcts.sweep_vs_base --base-sims 50 --games 20 --metric score
uv run python -m analysis.mcts.sweep_vs_base --game connect2 --base-sims 20 --sims 10 20 40 80
uv run python -m analysis.mcts.sweep_vs_base --opponent random --sims 5 20 80 320 --rollouts 1 --metric win nonloss --games 50

uv run python -m analysis.alpha_zero.vs_mcts --run ttt                       # latest checkpoint: raw net + az(50) vs MCTS 50/200/800
uv run python -m analysis.alpha_zero.vs_mcts --run ttt --iters 1 5 10 30 --mode az --az-sims 25 100 --games 30
uv run python -m analysis.alpha_zero.vs_mcts --game ultimate --run ult --mcts-sims 200 800 --mcts-rollouts 2
uv run python -m analysis.alpha_zero.vs_mcts --run ttt --iters 1 10 30 --opponent random --az-sims 10 30 100 --metric win nonloss --games 50
```

`vs_mcts` scores trained checkpoints (colour) against pure rollout MCTS of increasing
budget (x axis), either as the raw network (dashed) or as network + MCTS (solid). With
`--opponent random` the x axis becomes the agent's own budget (raw net first, then each
`--az-sims`). Both scripts take `--opponent random` and several `--metric` values
(`win`, `draw`, `loss`, `score`, `nonloss` = win + draw), one panel per metric.
