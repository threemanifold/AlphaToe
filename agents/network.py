"""
Policy-value networks for AlphaZero-style agents.

One shared trunk and two heads. Three trunks are available, selected by ``arch``:

* ``"mlp"`` (:class:`PolicyValueNet`): an MLP over the flattened observation.
* ``"conv"`` (:class:`ConvPolicyValueNet`): 3x3 convolutions over the (planes, rows, cols)
  observation with AlphaZero-style 1x1 heads. Needs a 2-D board (Tic-Tac-Toe, Ultimate).
* ``"resnet"`` (:class:`ResNetPolicyValueNet`): the AlphaZero residual tower (3x3 conv blocks
  with skip connections and a normalization layer) and the same 1x1 heads. Needs a 2-D board.

All share the heads' semantics:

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

    # ---- inference ---------------------------------------------------------
    @torch.no_grad()
    def forward_masked(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tensor-level inference: ``x`` (B, *obs_shape) float32 and ``mask`` (B, A) bool on the net's
        device -> (priors (B, A), values (B,)) tensors on that device. No host transfer; the caller
        owns the copies (``predict_batch`` for numpy callers, the GPU server's pinned buffers)."""
        was_training = self.training
        self.eval()
        logits, values = self(x)
        probs = masked_log_softmax(logits, mask).exp()
        if was_training:
            self.train()
        return probs, values

    def predict_batch(self, obs: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``obs`` (B, *obs_shape), ``masks`` (B, A) bool -> (priors (B, A), values (B,)) as numpy."""
        p = next(self.parameters())                   # wherever the net lives (a CPU-only caller never notices)
        probs, values = self.forward_masked(torch.as_tensor(obs, dtype=p.dtype, device=p.device),
                                            torch.as_tensor(masks, dtype=torch.bool, device=p.device))
        return probs.float().cpu().numpy(), values.float().cpu().numpy()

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
        if arch == "resnet":
            config.setdefault("head_relu", True)      # saved before the option: trained with the ReLU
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
        if c["arch"] == "resnet":
            return f"resnet {c['n_blocks']}x{c['channels']}ch {c['norm']}"
        tags = []
        if c.get("residual"):
            tags.append("res")
        if c.get("norm"):
            tags.append({"layer": "ln", "rms": "rms"}.get(c["norm"], c["norm"]))
        if c.get("head_layers", 1) > 1:
            tags.append(f"h{c['head_layers']}")
        return f"MLP {c['n_layers']}x{c['hidden']}" + (f"+{'+'.join(tags)}" if tags else "")


def _norm(kind: str | None, dim: int) -> nn.Module:
    if kind in (None, "none"):
        return nn.Identity()
    if kind in ("layer", "ln"):
        return nn.LayerNorm(dim)
    if kind in ("rms",):
        return nn.RMSNorm(dim)
    raise ValueError(f"unknown norm {kind!r}")


class _ResBlock(nn.Module):
    """Pre-norm residual MLP block: h + Linear(ReLU(Linear(norm(h))))... kept to one linear:
    h + ReLU(Linear(norm(h)))."""

    def __init__(self, dim: int, norm: str | None):
        super().__init__()
        self.norm = _norm(norm, dim)
        self.lin = nn.Linear(dim, dim)

    def forward(self, h):
        return h + F.relu(self.lin(self.norm(h)))


def _head(in_dim: int, out_dim: int, layers: int, hidden: int) -> nn.Module:
    """1 layer = a single linear map (AlphaZero-style on an MLP trunk); more = hidden ReLU layers first.
    The 1-layer case stays a bare ``nn.Linear`` so checkpoints saved before this option existed still load."""
    if layers <= 1:
        return nn.Linear(in_dim, out_dim)
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class PolicyValueNet(_PolicyValueBase):
    """MLP trunk over the flattened observation.

    Options: ``norm`` ("layer" | "rms" | None) and ``residual`` turn the trunk into a stack of
    pre-norm residual blocks after an input projection; ``head_layers`` > 1 gives each head
    its own hidden layer(s) of width ``head_hidden`` (default: trunk width) instead of a single
    linear map, decoupling the two heads from the shared representation."""

    def __init__(self, obs_shape: tuple[int, ...], action_size: int, hidden: int = 128, n_layers: int = 2,
                 norm: str | None = None, residual: bool = False, head_layers: int = 1, head_hidden: int | None = None):
        super().__init__()
        head_hidden = head_hidden or hidden
        self.config = dict(arch="mlp", obs_shape=tuple(obs_shape), action_size=action_size, hidden=hidden,
                           n_layers=n_layers, norm=norm, residual=residual, head_layers=head_layers, head_hidden=head_hidden)
        in_dim = int(np.prod(obs_shape))
        layers: list[nn.Module] = [nn.Flatten()]
        if residual:
            layers += [nn.Linear(in_dim, hidden), nn.ReLU()]
            layers += [_ResBlock(hidden, norm) for _ in range(n_layers - 1)]
            layers.append(_norm(norm, hidden))
        else:
            for i in range(n_layers):
                layers.append(nn.Linear(in_dim if i == 0 else hidden, hidden))
                if norm:                      # no placeholder: keeps the module indices of older checkpoints
                    layers.append(_norm(norm, hidden))
                layers.append(nn.ReLU())
        self.trunk = nn.Sequential(*layers)
        self.policy_head = _head(hidden, action_size, head_layers, head_hidden)
        self.value_head = _head(hidden, 1, head_layers, head_hidden)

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


class ChannelNorm(nn.Module):
    """Normalization of a (B, C, H, W) feature map without batch statistics: each square's C channels
    are normalized on their own (``"rms"`` or ``"layer"``, as in ConvNeXt), so training and inference
    compute the same function at any batch size and there are no running buffers to keep in sync
    across learners. ``"batch"`` is plain BatchNorm2d; ``"none"`` the identity."""

    KINDS = ("rms", "layer", "batch", "none")

    def __init__(self, kind: str, channels: int):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"unknown norm {kind!r}; choose from {self.KINDS}")
        self.kind = kind
        self.norm = {"rms": lambda: nn.RMSNorm(channels), "layer": lambda: nn.LayerNorm(channels),
                     "batch": lambda: nn.BatchNorm2d(channels), "none": nn.Identity}[kind]()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind in ("rms", "layer"):
            return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.norm(x)


class _ConvBlock(nn.Module):
    """AlphaZero residual block: x + norm(conv(relu(norm(conv(x))))), then ReLU."""

    def __init__(self, channels: int, norm: str):
        super().__init__()
        bias = norm in ("rms", "none")      # a mean-subtracting norm makes a conv bias redundant
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=bias)
        self.norm1 = ChannelNorm(norm, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=bias)
        self.norm2 = ChannelNorm(norm, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)))
        return F.relu(x + self.norm2(self.conv2(h)))


class ResNetPolicyValueNet(_PolicyValueBase):
    """The AlphaZero network: a 3x3 input conv, ``n_blocks`` residual blocks of ``channels`` filters,
    and 1x1-conv heads. Policy: 1x1 conv to 2 planes -> flatten -> linear to actions (so it covers
    actions with no square, e.g. a pass). Value: 1x1 conv to 1 plane -> flatten -> linear(value_hidden)
    -> linear(1) -> tanh.

    ``norm`` (see :class:`ChannelNorm`) is used in the tower; the heads have none unless it is
    ``"batch"`` (AlphaZero's choice): a per-square norm over the heads' 1-2 channels would erase them.

    ``head_relu``: a ReLU after the heads' 1x1 convs. Without a norm in front of it, the value
    head's single plane can go negative on every square and the ReLU then passes no gradient: the
    value is a constant for good (it died at step ~300 in oth8_1). So it defaults to on only with
    ``"batch"``; nets saved before the option load with it on, as they were trained. The last value
    layer starts at zero, so a new net predicts 0 and the first steps do not shove the head around."""

    def __init__(self, obs_shape: tuple[int, ...], action_size: int, channels: int = 64, n_blocks: int = 6,
                 norm: str = "rms", value_hidden: int = 64, head_relu: bool | None = None):
        super().__init__()
        if len(obs_shape) != 3:
            raise ValueError(f"resnet trunk needs a (planes, rows, cols) observation, got {obs_shape}")
        head_relu = norm == "batch" if head_relu is None else head_relu
        self.config = dict(arch="resnet", obs_shape=tuple(obs_shape), action_size=action_size, channels=channels,
                           n_blocks=n_blocks, norm=norm, value_hidden=value_hidden, head_relu=head_relu)
        planes, rows, cols = obs_shape
        head_norm = norm if norm == "batch" else "none"
        self.trunk = nn.Sequential(nn.Conv2d(planes, channels, 3, padding=1, bias=norm in ("rms", "none")),
                                   ChannelNorm(norm, channels), nn.ReLU(),
                                   *[_ConvBlock(channels, norm) for _ in range(n_blocks)])
        act = nn.ReLU if head_relu else nn.Identity          # same module indices either way (state dicts match)
        self.policy_head = nn.Sequential(nn.Conv2d(channels, 2, 1), ChannelNorm(head_norm, 2), act(), nn.Flatten(),
                                         nn.Linear(2 * rows * cols, action_size))
        self.value_head = nn.Sequential(nn.Conv2d(channels, 1, 1), ChannelNorm(head_norm, 1), act(), nn.Flatten(),
                                        nn.Linear(rows * cols, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 1))
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.policy_head(h), torch.tanh(self.value_head(h)).squeeze(-1)


def default_norm(arch: str, norm: str | None) -> str | None:
    """``norm`` with ``None`` resolved to the architecture's default (resnet: ``"rms"``; the MLP's
    default is no norm, which it spells ``None``)."""
    return "rms" if norm is None and arch == "resnet" else norm


ARCHS: dict[str, type[_PolicyValueBase]] = {"mlp": PolicyValueNet, "conv": ConvPolicyValueNet,
                                            "resnet": ResNetPolicyValueNet}


def make_net(game: Game, arch: str = "mlp", hidden: int = 128, n_layers: int = 2, channels: int = 64,
             norm: str | None = None, **mlp_options) -> _PolicyValueBase:
    """Build a fresh network for ``game``. MLP: ``hidden`` x ``n_layers`` (+ ``norm``, ``residual``,
    ``head_layers``); conv: ``channels`` x ``n_layers``; resnet: ``n_layers`` blocks of ``channels``
    filters with ``norm`` (default ``"rms"``). ``norm=None`` is each architecture's default."""
    obs_shape = game.encode(game.initial_state()).shape
    if arch == "mlp":
        return PolicyValueNet(obs_shape, game.action_size, hidden=hidden, n_layers=n_layers, norm=norm, **mlp_options)
    if arch == "conv":
        if norm is not None:
            raise ValueError("the plain conv trunk has no norm option; use arch='resnet'")
        return ConvPolicyValueNet(obs_shape, game.action_size, channels=channels, n_layers=n_layers)
    if arch == "resnet":
        return ResNetPolicyValueNet(obs_shape, game.action_size, channels=channels, n_blocks=n_layers,
                                    norm=norm or "rms")
    raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
