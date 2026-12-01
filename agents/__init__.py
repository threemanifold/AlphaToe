"""
Agent protocol shared by human players, random/minimax baselines and (later)
MCTS / AlphaZero players.

``Agent.act(game, state) -> (action, info)``. ``info`` is a free-form dict that
the visualizers know how to display:

* ``info["policy"]``: np.ndarray of shape (action_size,) with move probabilities
  (or visit fractions). Rendered as a heat-map over the board.
* ``info["value"]``: float in [-1, 1], estimated value for the player to move.
* ``info["q"]``: optional np.ndarray of per-action values, shown as text.

Agents may be stateful (e.g. reuse an MCTS tree); ``reset()`` is called at the
start of every game.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from games.base import Game, State


class Agent(Protocol):
    name: str

    def act(self, game: Game, state: State) -> tuple[int, dict[str, Any]]: ...

    def reset(self) -> None: ...


class RandomAgent:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, game, state):
        legal = game.legal_actions(state)
        policy = np.zeros(game.action_size)
        policy[legal] = 1.0 / len(legal)
        return int(self.rng.choice(legal)), {"policy": policy}

    def reset(self):
        pass


class MinimaxAgent:
    """Exact full-tree search. Fine for Connect2 / Tic-Tac-Toe (ground truth for
    evaluating learned players); far too slow for Ultimate Tic-Tac-Toe."""

    name = "minimax"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self._value = lru_cache(maxsize=None)(self._value_uncached)
        self._game: Game | None = None

    def _value_uncached(self, state: State) -> float:
        """Value of ``state`` for the player to move in it."""
        game = self._game
        r = game.reward_for_mover(state)
        if r is not None:
            return r
        return max(-self._value(game.next_state(state, a)) for a in game.legal_actions(state))

    def act(self, game, state):
        if self._game is not game:
            self._game, self._value = game, lru_cache(maxsize=None)(self._value_uncached)
        legal = game.legal_actions(state)
        q = np.full(game.action_size, np.nan)
        for a in legal:
            q[a] = -self._value(game.next_state(state, a))
        best = np.nanmax(q)
        best_actions = [a for a in legal if q[a] == best]
        policy = np.zeros(game.action_size)
        policy[best_actions] = 1.0 / len(best_actions)
        return int(self.rng.choice(best_actions)), {"policy": policy, "value": float(best), "q": q}

    def reset(self):
        pass


class HumanAgent:
    """Placeholder the UIs recognise: when it is a HumanAgent's turn the UI
    waits for a click / typed move instead of calling ``act``. Calling ``act``
    directly (e.g. from the text CLI) prompts on stdin."""

    name = "human"

    def act(self, game, state):
        legal = game.legal_actions(state)
        while True:
            raw = input(f"your move ({', '.join(game.action_to_str(a) for a in legal)}): ")
            try:
                a = game.parse_action(raw)
            except (ValueError, IndexError):
                print("could not parse that move")
                continue
            if a in legal:
                return a, {}
            print("illegal move")

    def reset(self):
        pass


from .evaluators import Evaluator, NetworkEvaluator, RolloutEvaluator, UniformEvaluator  # noqa: E402
from .mcts import MCTS, MCTSAgent, Node, drive  # noqa: E402
from .network import ARCHS, ConvPolicyValueNet, PolicyValueNet, ResNetPolicyValueNet, _PolicyValueBase, make_net  # noqa: E402


def _load_net(net):
    """Accept a network object (any architecture) or a checkpoint path."""
    return net if isinstance(net, _PolicyValueBase) else PolicyValueNet.load(net)


class NetAgent:
    """The raw network, no search: plays the argmax of the masked policy head.
    Useful to see what the net has learned on its own and as the exact-eval baseline."""

    def __init__(self, net, seed: int | None = None, temperature: float = 0.0):
        self.net = _load_net(net)
        self.rng = np.random.default_rng(seed)
        self.temperature = temperature
        self.name = "net"

    def act(self, game, state):
        policy, value = self.net.predict(game.encode(state), game.legal_mask(state))
        if self.temperature == 0:
            best = np.flatnonzero(policy == policy.max())
            action = int(self.rng.choice(best))
        else:
            p = policy ** (1 / self.temperature)
            action = int(self.rng.choice(game.action_size, p=p / p.sum()))
        return action, {"policy": policy, "value": float(value), "agent": self.name}

    def reset(self):
        pass


class AlphaZeroAgent(MCTSAgent):
    """MCTS whose leaves are evaluated by a trained policy-value network."""

    def __init__(self, net, n_simulations: int = 100, c: float = 1.4, temperature: float = 0.0,
                 dirichlet_alpha: float | None = None, reuse_tree: bool = True, seed: int | None = None):
        net = _load_net(net)
        super().__init__(n_simulations, evaluator=NetworkEvaluator(net), rule="puct", c=c,
                         temperature=temperature, dirichlet_alpha=dirichlet_alpha,
                         reuse_tree=reuse_tree, seed=seed)
        self.net = net
        self.name = f"az({n_simulations} sims)"


AGENTS: dict[str, type] = {"random": RandomAgent, "minimax": MinimaxAgent, "human": HumanAgent,
                           "mcts": MCTSAgent, "az": AlphaZeroAgent, "net": NetAgent}


def make_agent(name: str, seed: int | None = None, **kwargs):
    """``kwargs`` are forwarded to agents that accept them (mcts, az, net).
    ``az`` and ``net`` need ``net=<PolicyValueNet or checkpoint path>``."""
    if name == "human":
        return HumanAgent()
    if name in ("mcts", "az", "net"):
        return AGENTS[name](seed=seed, **kwargs)
    return AGENTS[name](seed=seed)


def play_game(game: Game, agents: dict[int, Agent], state: State | None = None, verbose=False):
    """Run one game between agents[+1] and agents[-1]; returns (outcome, history).

    ``history`` is a list of (state, action, info) triples, useful as a replay
    for the visualizers and as raw material for training data."""
    state = state or game.initial_state()
    for ag in agents.values():
        ag.reset()
    history = []
    while not state.is_terminal:
        action, info = agents[state.player].act(game, state)
        history.append((state, action, info))
        state = game.next_state(state, action)
        if verbose:
            print(game.to_ascii(state), "\n")
    return state.outcome, history
