"""
Policy-value network for AlphaZero-style agents.

One shared trunk (a small MLP over the flattened canonical observation) and two
heads:

* **policy**: logits over the dense action space. Illegal moves are masked to
  -inf before the softmax, both when predicting and in the training loss.
* **value**: a tanh scalar in [-1, 1], the expected outcome **for the player to
  move** in the encoded state. This matches ``Game.reward_for_mover`` and the
  MCTS back-up convention, so the search never converts perspectives.

The observation is ``game.encode(state)``, already from the mover's point of
view, so the network does not need to know whose turn it is.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from games.base import Game


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log-softmax restricted to ``mask`` (bool, same shape); masked entries get -inf."""
    return F.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


class PolicyValueNet(nn.Module):
    def __init__(self, obs_shape: tuple[int, ...], action_size: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.config: dict[str, Any] = dict(obs_shape=tuple(obs_shape), action_size=action_size,
                                           hidden=hidden, n_layers=n_layers)
        in_dim = int(np.prod(obs_shape))
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers += [nn.Linear(in_dim if i == 0 else hidden, hidden), nn.ReLU()]
        self.trunk = nn.Sequential(nn.Flatten(), *layers)
        self.policy_head = nn.Linear(hidden, action_size)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.policy_head(h), torch.tanh(self.value_head(h)).squeeze(-1)

    # ---- numpy-facing inference -----------------------------------------
    @torch.no_grad()
    def predict_batch(self, obs: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``obs`` (B, *obs_shape), ``masks`` (B, A) bool -> (priors (B, A), values (B,))."""
        was_training = self.training
        self.eval()
        logits, values = self(torch.as_tensor(obs, dtype=torch.float32))
        probs = masked_log_softmax(logits, torch.as_tensor(masks, dtype=torch.bool)).exp()
        if was_training:
            self.train()
        return probs.numpy(), values.numpy()

    def predict(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
        priors, values = self.predict_batch(obs[None], mask[None])
        return priors[0], float(values[0])

    # ---- persistence -------------------------------------------------------
    def save(self, path: str | Path, **meta: Any) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": self.config, "state_dict": self.state_dict(), "meta": meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PolicyValueNet":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        net = cls(**ckpt["config"])
        net.load_state_dict(ckpt["state_dict"])
        net.meta = ckpt.get("meta", {})
        net.eval()
        return net

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def make_net(game: Game, hidden: int = 128, n_layers: int = 2) -> PolicyValueNet:
    obs_shape = game.encode(game.initial_state()).shape
    return PolicyValueNet(obs_shape, game.action_size, hidden=hidden, n_layers=n_layers)
