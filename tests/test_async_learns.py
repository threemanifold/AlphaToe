"""
Correctness of the assembled async system: it must still learn.

The system tests check the machinery (budget, rounds, snapshots, checkpoints); this one checks
the outcome. Train tictactoe through ``train_async`` for a fixed number of gradient steps, then
score the result against ``MinimaxAgent`` (perfect play, a random optimal move each turn):

* from the empty board, as X and as O: minimax never loses, so the only thing the agent can do
  is never lose either (draw rate = no-loss rate);
* from six positions that are a forced win for the mover (X centre + O edge, X corner + O
  adjacent edge; X corner + O centre is a draw and is *not* one of them): win rate, which the
  empty-board score cannot see.

The raw policy head is the informative agent: search masks the net (50 simulations convert
every won position from version 40 on, long before the net can). Calibration on this machine
(2026-10-23, 2 actors, 50 sims, MLP 2x64, batch 64, publish every 20, ~115 steps/s):

    steps   raw net no-loss (40 games)   raw net conversion (30 games)   100-sim search no-loss / conversion
     1600          1.00                        0.67                              -
     4000          0.93                        0.87                              -
     6000          1.00                        1.00                          0.97 / 1.00
    10440          0.97                        1.00                          0.93 / 1.00

The search agent loses a few percent of empty-board games even with a net whose raw policy
does not: minimax sometimes opens on an edge, a line self-play rarely visits, and the net's
policy prior then starves the search of the refutation (seen at 200 sims too). That is the
small-budget AlphaZero weakness, not a system fault, so the search agent gets the same
tolerance as the raw net. The run is timing-dependent (games arrive in wall-clock order), so
the budget is in steps, the thresholds leave room, and 8000 steps gives margin over the 6000
where the raw net first converts everything. Two runs of this test at 8000 steps: raw net
no-loss 0.97 / 0.97, conversion 0.93 / 0.93 (the same two won starts drawn, so the conversion
threshold is 0.85, two misses of margin); search no-loss 0.93 / 0.95, conversion 1.00 / 1.00.

Cost: about 70 s of training plus 5 s of scoring here. Marked ``slow`` and excluded from the
default run; ``uv run pytest -m slow`` runs it. Run it before committing a change to the
system. It is parametrized over the learner count (one learner, and two DDP learners on gloo
sharing the same global batch): the check that N learners learn as one.
"""
import pytest

from agents import AlphaZeroAgent, MinimaxAgent, NetAgent, play_game
from async_az.async_loop import AsyncConfig, train_async
from games import make_game

WON_STARTS = [(4, 1), (4, 3), (4, 5), (4, 7), (0, 1), (0, 3)]   # (X, O) played; X to move and wins by force


def score(game, make_agent, n_games: int, seed0: int = 0) -> tuple[float, float]:
    """``(no-loss rate from the empty board over both colours, win rate from the won starts)``."""
    no_loss = 0
    for i in range(n_games):
        for me in (1, -1):
            outcome, _ = play_game(game, {me: make_agent(seed0 + i), -me: MinimaxAgent(seed=seed0 + i)})
            no_loss += outcome != -me
    wins = played = 0
    for x, o in WON_STARTS:
        start = game.play(game.initial_state(), [x, o])
        for i in range(max(1, n_games // 4)):
            outcome, _ = play_game(game, {1: make_agent(seed0 + i), -1: MinimaxAgent(seed=seed0 + i)}, state=start)
            wins += outcome == 1
            played += 1
    return no_loss / (2 * n_games), wins / played


@pytest.mark.slow
@pytest.mark.parametrize("learners", [1, 2])
def test_async_system_learns_tictactoe(tmp_path, learners):
    cfg = AsyncConfig(game="tictactoe", n_simulations=50, hidden=64, n_layers=2, batch_size=64, window_games=400,
                      replay_ratio=4.0, min_positions=200, publish_every=20, total_steps=8000, temperature_moves=4,
                      actors=2, servers=1, games=8, groups=2, report_every=0.5, learner_threads=2,
                      out_dir=str(tmp_path / "run"), seed=0, learners=learners)
    net, metrics, _ = train_async(cfg, verbose=False)
    assert metrics[-1]["step"] == 8000
    game = make_game("tictactoe")

    no_loss, conversion = score(game, lambda s: NetAgent(net, seed=s), 20)
    print(f"raw net: no-loss {no_loss:.2f} conversion {conversion:.2f}")
    assert no_loss >= 0.9, f"raw net loses to minimax from the empty board: no-loss rate {no_loss:.2f}"
    assert conversion >= 0.85, f"raw net does not convert won positions: {conversion:.2f}"

    no_loss, conversion = score(game, lambda s: AlphaZeroAgent(net, 100, seed=s), 20)
    print(f"100-sim search: no-loss {no_loss:.2f} conversion {conversion:.2f}")
    assert no_loss >= 0.9 and conversion >= 0.95
