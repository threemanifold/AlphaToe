"""
Frozen self-play games: the search must keep producing exactly the games it produced before
the lazy-expansion / fast-encode changes (2026-10-24, eager expansion, loop-based encode).

The evaluator is a deterministic function of the state (no network), so the fixture depends
only on the rules, the encoding and the search. Regenerate (only when the search is *meant*
to change) with ``uv run python -m tests.test_search_regression``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from async_az.selfplay import selfplay_game
from games import make_game

FIXTURE = Path(__file__).parent / "fixtures" / "search_games.json"
CASES = [("tictactoe", 0, 40), ("tictactoe", 1, 40), ("ultimate", 0, 60), ("ultimate", 1, 60), ("ultimate", 2, 60)]


def state_evaluator(game):
    """priors = legal moves weighted by a state-seeded draw; value = a state-seeded number."""
    def evaluate(state):
        key = [state.player + 1] + [int(x) + 1 for x in state.board]
        rng = np.random.default_rng(key)
        mask = game.legal_mask(state)
        w = mask * (1.0 + rng.random(game.action_size))
        return w / w.sum(), float(rng.uniform(-0.9, 0.9))
    return evaluate


def play(game_name: str, seed: int, sims: int) -> dict:
    game = make_game(game_name)
    evaluate = state_evaluator(game)
    gen = selfplay_game(game, sims, seed=seed)
    try:
        req = next(gen)
        while True:
            priors, value = evaluate(req)
            req = gen.send((priors, value, 0))
    except StopIteration as done:
        rec = done.value
    return dict(outcome=rec.outcome, n_requests=rec.n_requests,
                plies=[dict(obs=s.obs.astype(int).reshape(-1).tolist(), mask=s.mask.astype(int).tolist(),
                            policy=s.policy.tolist(), value=s.value) for s in rec.samples])


@pytest.mark.parametrize("game_name,seed,sims", CASES)
def test_selfplay_games_are_unchanged(game_name, seed, sims):
    expected = json.loads(FIXTURE.read_text())[f"{game_name}/{seed}/{sims}"]
    got = play(game_name, seed, sims)
    assert got["outcome"] == expected["outcome"] and got["n_requests"] == expected["n_requests"]
    assert len(got["plies"]) == len(expected["plies"])
    for i, (a, b) in enumerate(zip(got["plies"], expected["plies"])):
        assert a["obs"] == b["obs"], f"ply {i}: encoded observation differs"
        assert a["mask"] == b["mask"], f"ply {i}: legal mask differs"
        assert a["policy"] == b["policy"], f"ply {i}: visit distribution differs"
        assert a["value"] == b["value"]


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps({f"{g}/{s}/{n}": play(g, s, n) for g, s, n in CASES}))
    print("wrote", FIXTURE)
