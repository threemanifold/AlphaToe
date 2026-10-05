"""
Play or watch a game.

    uv run play connect2                        # human (X) vs random (O), pygame window
    uv run play tictactoe --x minimax --o human
    uv run play ultimate --x random --o random --delay 0.2
    uv run play tictactoe --x minimax --o minimax --ui text
    uv run play tictactoe --x random --o random --ui mpl --out game.png

Agent names: human, random, minimax (minimax only for connect2 / tictactoe).
"""
from __future__ import annotations

import argparse

from alphazero.agents import AGENTS, make_agent, play_game
from alphazero.games import GAMES, make_game


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("game", choices=sorted(GAMES))
    p.add_argument("--x", default="human", choices=sorted(AGENTS), help="agent for X (+1, moves first)")
    p.add_argument("--o", default="random", choices=sorted(AGENTS), help="agent for O (-1)")
    p.add_argument("--ui", default="pygame", choices=["pygame", "text", "mpl"])
    p.add_argument("--delay", type=float, default=0.6, help="seconds between agent moves (pygame)")
    p.add_argument("--paused", action="store_true", help="start paused; SPACE steps agents")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default=None, help="mpl: save the game strip to this file")
    args = p.parse_args(argv)

    game = make_game(args.game)
    agents = {1: make_agent(args.x, args.seed), -1: make_agent(args.o, None if args.seed is None else args.seed + 1)}

    if args.ui == "pygame":
        from alphazero.viz.pygame_ui import GameWindow
        GameWindow(game, agents, move_delay=args.delay, autoplay=not args.paused).run()
    elif args.ui == "text":
        print(game.to_ascii(game.initial_state()), "\n")
        outcome, _ = play_game(game, agents, verbose=True)
        print("result:", "draw" if outcome == 0 else ("X wins" if outcome == 1 else "O wins"))
    else:
        import matplotlib.pyplot as plt
        from alphazero.viz import draw_history
        if "human" in (args.x, args.o):
            p.error("--ui mpl cannot take human input; use --ui pygame or text")
        outcome, hist = play_game(game, agents)
        final = game.play(game.initial_state(), [a for _, a, _ in hist])
        fig = draw_history(game, hist, final_state=final)
        if args.out:
            fig.savefig(args.out, dpi=130)
            print("saved", args.out)
        else:
            plt.show()


if __name__ == "__main__":
    main()
