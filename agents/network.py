"""
Policy-value networks for AlphaZero-style agents.

One shared trunk and two heads. Two trunks are available, selected by ``arch``:

* ``"mlp"`` (:class:`PolicyValueNet`): an MLP over the flattened observation.
* ``"conv"`` (:class:`ConvPolicyValueNet`): 3x3 convolutions over the (planes, rows, cols)
  observation with AlphaZero-style 1x1 heads. Needs a 2-D board (Tic-Tac-Toe, Ultimate).

Both share the heads' semantics:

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


class _PolicyValueBase(nn.Module):
    """Shared inference / persistence; subclasses define ``forward`` and ``self.config``."""

    config: dict[str, Any]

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
    def load(cls, path: str | Path) -> "_PolicyValueBase":
        """Loads any saved architecture (dispatches on ``config["arch"]``; old files are MLPs)."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        config = dict(ckpt["config"])
        arch = config.pop("arch", "mlp")
        net = ARCHS[arch](**config)
        net.load_state_dict(ckpt["state_dict"])
        net.meta = ckpt.get("meta", {})
        net.eval()
        return net

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> str:
        c = self.config
        if c.get("arch", "mlp") == "conv":
            return f"conv {c['n_layers']}x{c['channels']}ch"
        return f"MLP {c['n_layers']}x{c['hidden']}"


class PolicyValueNet(_PolicyValueBase):
    """MLP trunk over the flattened observation."""

    def __init__(self, obs_shape: tuple[int, ...], action_size: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.config = dict(arch="mlp", obs_shape=tuple(obs_shape), action_size=action_size,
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


class ConvPolicyValueNet(_PolicyValueBase):
    """Convolutional trunk: ``n_layers`` 3x3 convs with ``channels`` filters (padding 1, ReLU),
    then AlphaZero-style heads: policy = 1x1 conv to 2 planes -> flatten -> linear to actions;
    value = 1x1 conv to 1 plane -> flatten -> linear(hidden) -> linear(1) -> tanh.
    The final dense layers let the net learn the cell -> action index mapping."""

    def __init__(self, obs_shape: tuple[int, ...], action_size: int, channels: int = 64, n_layers: int = 4,
                 value_hidden: int = 64):
        super().__init__()
        if len(obs_shape) != 3:
            raise ValueError(f"conv trunk needs a (planes, rows, cols) observation, got {obs_shape}")
        self.config = dict(arch="conv", obs_shape=tuple(obs_shape), action_size=action_size,
                           channels=channels, n_layers=n_layers, value_hidden=value_hidden)
        planes, rows, cols = obs_shape
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers += [nn.Conv2d(planes if i == 0 else channels, channels, 3, padding=1), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.policy_head = nn.Sequential(nn.Conv2d(channels, 2, 1), nn.ReLU(), nn.Flatten(),
                                         nn.Linear(2 * rows * cols, action_size))
        self.value_head = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(rows * cols, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.policy_head(h), torch.tanh(self.value_head(h)).squeeze(-1)


ARCHS: dict[str, type[_PolicyValueBase]] = {"mlp": PolicyValueNet, "conv": ConvPolicyValueNet}


def make_net(game: Game, arch: str = "mlp", hidden: int = 128, n_layers: int = 2, channels: int = 64) -> _PolicyValueBase:
    """Build a fresh network for ``game``. MLP: ``hidden`` x ``n_layers``; conv: ``channels`` x ``n_layers``."""
    obs_shape = game.encode(game.initial_state()).shape
    if arch == "mlp":
        return PolicyValueNet(obs_shape, game.action_size, hidden=hidden, n_layers=n_layers)
    if arch == "conv":
        return ConvPolicyValueNet(obs_shape, game.action_size, channels=channels, n_layers=n_layers)
    raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
