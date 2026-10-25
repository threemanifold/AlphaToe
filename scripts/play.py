"""
Play or watch a game.

    uv run play connect2                        # human (X) vs random (O), pygame window
    uv run play tictactoe --x minimax --o human
    uv run play ultimate --x random --o random --delay 0.2
    uv run play othello --x human --o human     # two people at one window (othello6: the 6x6 board)
    uv run play othello --x human --o mcts --sims 400
    uv run play tictactoe --x minimax --o minimax --ui text
    uv run play tictactoe --x random --o random --ui mpl --out game.png
    uv run play ultimate --x mcts --o human --sims 500 --rollouts 2
    uv run play tictactoe --x mcts --o minimax --rule uct --c 1.0 --paused
    uv run play connect2 --tree tree.png --sims 300          # draw the search tree from the start position
    uv run play tictactoe --tree tree.png --moves 4,0 --depth 2
    uv run play tictactoe --x az --o human --checkpoint checkpoints/<run>/latest.pt --sims 100
    uv run play tictactoe --x net --o minimax --checkpoint checkpoints/<run>/latest.pt   # raw net, no search

Agent names: human, random, minimax (minimax only for connect2 / tictactoe), mcts,
az (trained net + MCTS) and net (trained net alone); the last two need --checkpoint.
"""
from __future__ import annotations

import argparse

from agents import AGENTS, make_agent, play_game
from games import GAMES, make_game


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
    m = p.add_argument_group("mcts")
    m.add_argument("--sims", type=int, default=200, help="simulations per move")
    m.add_argument("--rollouts", type=int, default=1, help="random playouts per leaf evaluation")
    m.add_argument("--rule", default="puct", choices=["puct", "uct"])
    m.add_argument("--c", type=float, default=1.4, help="exploration constant")
    m.add_argument("--temp", type=float, default=0.0, help="move-selection temperature (0 = argmax visits)")
    m.add_argument("--no-reuse", action="store_true", help="discard the tree between moves")
    m.add_argument("--checkpoint", default=None, help="for az / net agents: path to a trained .pt file")
    m.add_argument("--tree", default=None, help="save a plot of one MCTS search tree to this file and exit")
    m.add_argument("--moves", default=None, help="with --tree: comma-separated moves to play first")
    m.add_argument("--depth", type=int, default=3, help="with --tree: depth to draw")
    m.add_argument("--top", type=int, default=4, help="with --tree: children per node to draw")
    args = p.parse_args(argv)

    game = make_game(args.game)
    mcts_kw = dict(n_simulations=args.sims, n_rollouts=args.rollouts, rule=args.rule, c=args.c,
                   temperature=args.temp, reuse_tree=not args.no_reuse)

    if args.tree:
        import matplotlib
        matplotlib.use("Agg")
        from viz import draw_tree
        state = game.initial_state()
        if args.moves:
            state = game.play(state, [game.parse_action(t) for t in args.moves.split(",")])
        agent = make_agent("mcts", args.seed, **mcts_kw)
        action, info = agent.act(game, state)
        print(game.to_ascii(state))
        print("chosen:", game.action_to_str(action), " value %+.2f" % info["value"])
        print("visits:", info["visits"].astype(int))
        ax = draw_tree(game, agent.last_root, max_depth=args.depth, top_k=args.top)
        ax.figure.tight_layout()
        ax.figure.savefig(args.tree, dpi=130)
        print("saved", args.tree)
        return

    def build(name, seed):
        if name == "mcts":
            return make_agent(name, seed, **mcts_kw)
        if name in ("az", "net"):
            if not args.checkpoint:
                p.error(f"--checkpoint is required for the {name} agent")
            if name == "az":
                return make_agent(name, seed, net=args.checkpoint, n_simulations=args.sims, c=args.c,
                                  temperature=args.temp, reuse_tree=not args.no_reuse)
            return make_agent(name, seed, net=args.checkpoint, temperature=args.temp)
        return make_agent(name, seed)

    agents = {1: build(args.x, args.seed), -1: build(args.o, None if args.seed is None else args.seed + 1)}

    if args.ui == "pygame":
        from viz.pygame_ui import GameWindow
        GameWindow(game, agents, move_delay=args.delay, autoplay=not args.paused).run()
    elif args.ui == "text":
        print(game.to_ascii(game.initial_state()), "\n")
        outcome, _ = play_game(game, agents, verbose=True)
        print("result:", "draw" if outcome == 0 else ("X wins" if outcome == 1 else "O wins"))
    else:
        import matplotlib.pyplot as plt
        from viz import draw_history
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
