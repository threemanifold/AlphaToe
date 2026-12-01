from .base import Game, State, Player, Outcome
from .connect2 import Connect2
from .othello import Othello, Othello6
from .tictactoe import TicTacToe
from .ultimate_tictactoe import UltimateTicTacToe

GAMES: dict[str, type[Game]] = {
    "connect2": Connect2,
    "tictactoe": TicTacToe,
    "ultimate": UltimateTicTacToe,
    "othello": Othello,
    "othello6": Othello6,
}


def make_game(name: str) -> Game:
    try:
        return GAMES[name]()
    except KeyError:
        raise KeyError(f"unknown game {name!r}; choose from {sorted(GAMES)}") from None


__all__ = ["Game", "State", "Player", "Outcome", "Connect2", "TicTacToe",
           "UltimateTicTacToe", "Othello", "Othello6", "GAMES", "make_game"]
