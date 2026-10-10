"""
Common game interface used by MCTS / AlphaZero.

Design principles
-----------------
* **States are immutable values** (frozen dataclasses). ``next_state`` returns a
  new state and never mutates the old one. MCTS keeps many states alive in the
  tree at once, so in-place mutation would be a bug magnet.
* **States are hashable** so they can be used as transposition-table / cache keys.
* **Players are +1 and -1.** ``state.player`` is the player to move. Rewards and
  encodings are expressed from a chosen player's perspective, so the network
  never needs to know "who" it is (the classic AlphaZero canonical-board trick).
* **Actions are small ints in ``range(action_size)``** so policies are plain
  numpy vectors and ``legal_mask`` can be multiplied into them directly.
* **Encoding** (``encode``) returns a float32 array of shape ``observation_shape``
  from the perspective of the player to move: plane 0 = my stones, plane 1 =
  opponent stones, plus optional game-specific planes.
* **Symmetries** (``symmetries``) return equivalent (encoding, policy) pairs for
  data augmentation.

Everything a search algorithm needs is on the ``Game`` object (the rules); the
``State`` is pure data. This mirrors OpenSpiel / alpha-zero-general and keeps the
rules stateless and trivially pickleable for multiprocessing self-play.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np

Player = Literal[1, -1]
#: Game result from player +1's point of view: 1 = +1 won, -1 = -1 won, 0 = draw.
Outcome = Literal[1, -1, 0]


@dataclass(frozen=True, slots=True)
class State:
    """Base class for immutable game states. Subclasses add board fields."""

    player: int  #: player to move (+1 or -1)

    # Subclasses must set these two (as dataclass fields or properties).
    @property
    def is_terminal(self) -> bool:  # pragma: no cover - abstract-ish
        raise NotImplementedError

    @property
    def outcome(self) -> Optional[int]:
        """``None`` while the game is running, else an :data:`Outcome`."""
        raise NotImplementedError


class Game(ABC):
    """Stateless rules object. See module docstring for the contract."""

    name: str = "game"
    action_size: int
    observation_shape: tuple[int, ...]

    # ---- core rules ----------------------------------------------------
    @abstractmethod
    def initial_state(self) -> State: ...

    @abstractmethod
    def legal_actions(self, state: State) -> list[int]: ...

    @abstractmethod
    def next_state(self, state: State, action: int) -> State: ...

    # ---- derived helpers (shared) ---------------------------------------
    def legal_mask(self, state: State) -> np.ndarray:
        mask = np.zeros(self.action_size, dtype=bool)
        mask[self.legal_actions(state)] = True
        return mask

    def current_player(self, state: State) -> int:
        return state.player

    def is_terminal(self, state: State) -> bool:
        return state.is_terminal

    def outcome(self, state: State) -> Optional[int]:
        return state.outcome

    def reward(self, state: State, player: int) -> Optional[float]:
        """Terminal reward for ``player``: +1 win, -1 loss, 0 draw, None if running."""
        o = state.outcome
        return None if o is None else float(o * player)

    def reward_for_mover(self, state: State) -> Optional[float]:
        """Terminal reward for the player whose turn it is *in* ``state``.

        This is a property of the state, not of the move that led to it:
        it equals ``reward(state, state.player)``. In a terminal state nobody
        actually moves, but ``state.player`` still records whose turn it would
        be. If the previous move won the game, that player is the opponent of
        ``state.player``, so this returns -1: the position is lost for whoever
        would move here. The reward for *making* the last move is therefore
        ``-reward_for_mover(next_state)``.

        This is the negamax convention shared by ``MinimaxAgent``, MCTS
        back-ups (every node stores the value for its own mover) and the
        evaluators (which return the leaf value for the leaf's mover).
        Returns None while the game is running.
        """
        return self.reward(state, state.player)

    # ---- neural-network interface --------------------------------------
    @abstractmethod
    def encode(self, state: State) -> np.ndarray:
        """Canonical observation from the point of view of the player to move."""

    def symmetries(self, obs: np.ndarray, policy: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Equivalent (observation, policy) pairs. Default: identity only."""
        return [(obs, policy)]

    # ---- human I/O -------------------------------------------------------
    @abstractmethod
    def to_ascii(self, state: State) -> str: ...

    def action_to_str(self, action: int) -> str:
        return str(action)

    def parse_action(self, text: str) -> int:
        return int(text.strip())

    # ---- convenience -----------------------------------------------------
    def play(self, state: State, actions: Sequence[int]) -> State:
        for a in actions:
            state = self.next_state(state, a)
        return state

    def random_playout(self, state: State, rng: np.random.Generator | None = None) -> int:
        """Play uniformly random moves to the end; returns the :data:`Outcome`."""
        rng = rng or np.random.default_rng()
        while not state.is_terminal:
            legal = self.legal_actions(state)
            state = self.next_state(state, int(rng.choice(legal)))
        return state.outcome  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def symbol(v: int, empty: str = ".") -> str:
    return {1: "X", -1: "O"}.get(v, empty)
