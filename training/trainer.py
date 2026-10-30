"""
Supervised steps on the replay buffer.

loss = cross-entropy(MCTS visit distribution, masked policy logits)
     + value_weight * MSE(value head, game outcome for the mover)
     + weight decay (via AdamW)

``value_weight`` < 1 is the AlphaGo remedy for value-head overfitting (all positions of
a game share one outcome); default 1 = AlphaZero's equal weighting.

Each iteration runs a fixed number of gradient steps on minibatches sampled
uniformly (with replacement) from the whole buffer, as in AlphaZero. The cost per
iteration is therefore constant, independent of the buffer / window size.
"""
from __future__ import annotations

import numpy as np
import torch

from agents.network import PolicyValueNet, masked_log_softmax


class _ArraySampler:
    """Uniform minibatches (with replacement) from fixed arrays; no augmentation."""

    def __init__(self, obs, policies, masks, values):
        self.data = (np.asarray(obs, np.float32), np.asarray(policies, np.float32), np.asarray(masks, bool),
                     np.asarray(values, np.float32))

    def sample(self, batch_size, rng):
        n = len(self.data[3])
        idx = rng.integers(0, n, size=batch_size)   # with replacement; the batch is never capped by n
        return tuple(a[idx] for a in self.data)


class Trainer:
    def __init__(self, net: PolicyValueNet, lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 256, value_weight: float = 1.0, seed: int | None = None, bf16: bool = False):
        self.net = net
        self.bf16 = bf16          # forward under bf16 autocast; weights, optimizer and losses stay float32
        self.value_weight = value_weight
        self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def train(self, data, steps: int = 200) -> dict[str, float]:
        """Runs ``steps`` minibatch gradient steps on ``data``: a ReplayBuffer (random symmetry per
        sample) or a tuple (obs, policies, masks, values) of arrays. Returns mean losses over the
        steps (an average over the iteration, not an end-point)."""
        sampler = data if hasattr(data, "sample") else _ArraySampler(*data)
        self.net.train()
        tot_p = tot_v = 0.0
        seen = 0
        for _ in range(steps):
            obs, pol, mask, z = sampler.sample(self.batch_size, self.rng)
            X, P, M, Z = (torch.as_tensor(a) for a in (obs, pol, mask, z))
            with torch.autocast(X.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                logits, v = self.net(X)
            logp = masked_log_softmax(logits.float(), M)
            v = v.float()
            loss_p = -(P * logp.masked_fill(~M, 0.0)).sum(-1).mean()
            loss_v = ((v - Z) ** 2).mean()
            loss = loss_p + self.value_weight * loss_v
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot_p += loss_p.item()
            tot_v += loss_v.item()
            seen += len(z)
        self.net.eval()
        return {"loss_policy": tot_p / steps, "loss_value": tot_v / steps, "loss": (tot_p + tot_v) / steps,
                "samples_seen": seen}

    # ---- resume support
    def state_dict(self) -> dict:
        return {"optimizer": self.opt.state_dict(), "rng": self.rng.bit_generator.state}

    def load_state_dict(self, st: dict) -> None:
        self.opt.load_state_dict(st["optimizer"])
        self.rng.bit_generator.state = st["rng"]

    @torch.no_grad()
    def evaluate(self, obs: np.ndarray, policies: np.ndarray, masks: np.ndarray, values: np.ndarray) -> dict[str, float]:
        """Losses of the current net on data it has not been trained on (no gradient)."""
        self.net.eval()
        X, P, M, Z = (torch.as_tensor(a) for a in (obs, policies, masks, values))
        logits, v = self.net(X)
        logp = masked_log_softmax(logits, M)
        loss_p = -(P * logp.masked_fill(~M, 0.0)).sum(-1).mean().item()
        loss_v = ((v - Z) ** 2).mean().item()
        return {"heldout_loss_policy": loss_p, "heldout_loss_value": loss_v, "heldout_loss": loss_p + loss_v}
