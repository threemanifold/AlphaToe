"""
Parity fixtures for the TypeScript tests (run from the repo root):

    uv run python webapp/tools/export_fixtures.py --game ultimate --model webapp/public/models/ultimate.json --out webapp/tests/fixtures/ultimate.json
    uv run python webapp/tools/export_fixtures.py --game tictactoe --model webapp/public/models/tictactoe.json --out webapp/tests/fixtures/tictactoe.json
    uv run python webapp/tools/export_fixtures.py --game othello6 --model webapp/public/models/othello6.json --out webapp/tests/fixtures/othello6.json --games 24

Plays random games and records, per position: the move sequence from the start, the player
to move, legal actions, the encoded planes, the outcome if terminal, and the exported
network's priors / value. Also records the MCTS visit distribution (seeded, no noise) for a
few positions so the TS search can be compared approximately.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agents.evaluators import NetworkEvaluator  # noqa: E402
from agents.mcts import MCTS, Node  # noqa: E402
from agents.network import PolicyValueNet  # noqa: E402
from games import make_game  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--model", required=True, help="exported manifest (.json); its source checkpoint is loaded")
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    game = make_game(args.game)
    manifest = json.loads(Path(args.model).read_text())
    net = PolicyValueNet.load(manifest["source"]["checkpoint"])
    rng = np.random.default_rng(args.seed)
    positions, searches = [], []
    for g in range(args.games):
        state, moves = game.initial_state(), []
        while True:
            legal = game.legal_actions(state) if not state.is_terminal else []
            rec = {"moves": list(moves), "player": state.player, "terminal": bool(state.is_terminal),
                   "outcome": None if state.outcome is None else int(state.outcome), "legal": [int(a) for a in legal],
                   "obs": game.encode(state).reshape(-1).astype(int).tolist()}
            if not state.is_terminal:
                pri, v = net.predict(game.encode(state), game.legal_mask(state))
                rec["priors"] = [round(float(x), 6) for x in pri]; rec["value"] = round(float(v), 6)
            positions.append(rec)
            if state.is_terminal:
                break
            if len(moves) in (2, 6) and g < 4:   # a few seeded, noise-free searches
                m = MCTS(game, NetworkEvaluator(net), c=1.4, dirichlet_alpha=None, seed=123)
                root = m.run(Node(state, 1.0), 200)
                info = m.root_info(root)
                searches.append({"moves": list(moves), "sims": 200, "visits": [int(x) for x in info["visits"]],
                                 "value": round(float(info["value"]), 6)})
            a = int(rng.choice(legal)); moves.append(a); state = game.next_state(state, a)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"game": args.game, "model": Path(args.model).name, "positions": positions,
                                          "searches": searches}))
    print(f"{len(positions)} positions, {len(searches)} searches -> {args.out}")


if __name__ == "__main__":
    main()
