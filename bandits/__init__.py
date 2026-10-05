"""
Multi-armed bandits: the one-state special case of MCTS node selection.

UCB1 here is literally the rule UCT uses to pick a child in the search tree,
so this package is where we build intuition for exploration vs exploitation
before adding the tree.
"""
from .env import Bandit
from .policies import (POLICIES, BanditPolicy, EpsilonGreedy, Gradient, Greedy, RandomPolicy,
                       ThompsonSampling, UCB1, make_policy)
from .run import Result, compare, run

__all__ = ["Bandit", "BanditPolicy", "POLICIES", "make_policy", "RandomPolicy", "Greedy",
           "EpsilonGreedy", "UCB1", "ThompsonSampling", "Gradient", "Result", "run", "compare"]
