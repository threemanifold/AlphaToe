from .base import Game, State, Player, Outcome
from .connect2 import Connect2
from .tictactoe import TicTacToe
from .ultimate_tictactoe import UltimateTicTacToe

GAMES: dict[str, type[Game]] = {
    "connect2": Connect2,
    "tictactoe": TicTacToe,
    "ultimate": UltimateTicTacToe,
}


def make_game(name: str) -> Game:
    try:
        return GAMES[name]()
    except KeyError:
        raise KeyError(f"unknown game {name!r}; choose from {sorted(GAMES)}") from None


__all__ = ["Game", "State", "Player", "Outcome", "Connect2", "TicTacToe",
           "UltimateTicTacToe", "GAMES", "make_game"]
