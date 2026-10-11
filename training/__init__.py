"""
AlphaZero training loop for the small games.

    iteration = self-play (newest net + MCTS, games in parallel on a process pool)  ->  replay buffer (sliding window)
                ->  a fixed number of minibatch gradient steps  ->  exact evaluation vs minimax

See :mod:`training.loop` for the driver and ``uv run train --help`` for the CLI.
"""
from .buffer import ReplayBuffer, Sample
from .exact_eval import exact_eval, solve
from .loop import TrainConfig, train
from .selfplay import play_selfplay_game
from .trainer import Trainer

__all__ = ["ReplayBuffer", "Sample", "exact_eval", "solve", "TrainConfig", "train",
           "play_selfplay_game", "Trainer"]
