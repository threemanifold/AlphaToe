"""
Where does an actor's time go? One actor in-process (G games, K groups) with a fake endpoint
that answers every request immediately with the small net, so there is no transport and no
other process in the picture: the profile is the actor's own search work plus the inline eval.

    uv run python -m analysis.async_az.actor_profile --seconds 30
    uv run python -m analysis.async_az.actor_profile --seconds 30 --no-profile   # calibrate overhead

Prints an unprofiled states/s (the honest number), the profiled one (cProfile slows small
calls), and the profile sorted by total time with the inline eval shown separately.
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np
import torch

from agents.network import make_net
from async_az.actor import Actor, ActorConfig
from async_az.transport import Response
from games import make_game


class InlineEndpoint:
    """ActorEndpoint that evaluates with ``net`` inside ``post`` and hands the answer back in ``wait``."""
    def __init__(self, net, capacity):
        self.actor_id, self.capacity, self.in_flight = 0, capacity, 0
        self.net, self._rid, self._ready = net, 0, []

    def post(self, obs, mask):
        self._rid += 1
        priors, values = self.net.predict_batch(obs, mask)
        self._ready.append(Response(0, self._rid, priors, values, 0))
        return self._rid

    def drain(self):
        out, self._ready = self._ready, []
        return out

    def wait(self, timeout=None):
        return self.drain()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--games", type=int, default=48); ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--arch", default="mlp", choices=["mlp", "conv", "resnet"])
    ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--channels", type=int, default=64); ap.add_argument("--norm", default=None)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    game = make_game(args.game)
    torch.manual_seed(0); net = make_net(game, args.arch, args.hidden, args.layers, args.channels, norm=args.norm)
    cfg = ActorConfig(n_simulations=args.sims, games=args.games, groups=args.groups)
    actor = Actor(game, InlineEndpoint(net, cfg.groups), cfg, seed=1000, sink=lambda rec: None)
    t_end = time.perf_counter() + args.seconds
    stop = lambda: time.perf_counter() >= t_end
    prof = None if args.no_profile else cProfile.Profile()
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    stats = actor.run(stop=stop)
    if prof:
        prof.disable()
    wall = time.perf_counter() - t0
    snap = stats.snapshot()
    print(f"{'profiled' if prof else 'unprofiled'}: {wall:.1f} s  states {snap['states']}  "
          f"{snap['states'] / wall:,.0f} states/s  requests {snap['requests']}  games {snap['games']}  "
          f"positions {snap['positions']}")
    if prof:
        ps = pstats.Stats(prof)
        ps.sort_stats("tottime").print_stats(args.top)
        ps.sort_stats("cumulative").print_stats(r"(predict_batch|_simulate|_expand|_select_action|next_state|encode|legal_mask|legal_actions|winner_3x3|is_terminal|post|_absorb|selfplay_game|search|root_info|choose|board_grid|_moves|_flips|_make)")


if __name__ == "__main__":
    main()
