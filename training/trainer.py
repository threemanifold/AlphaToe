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


class Trainer:
    def __init__(self, net: PolicyValueNet, lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 256, value_weight: float = 1.0, seed: int | None = None):
        self.net = net
        self.value_weight = value_weight
        self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def train(self, obs: np.ndarray, policies: np.ndarray, masks: np.ndarray, values: np.ndarray,
              steps: int = 200) -> dict[str, float]:
        """Runs ``steps`` minibatch gradient steps sampled from the data; returns mean losses
        over the steps (so the number is an average over the iteration, not an end-point)."""
        X = torch.as_tensor(obs)
        P = torch.as_tensor(policies)
        M = torch.as_tensor(masks)
        Z = torch.as_tensor(values)
        n = len(X)
        self.net.train()
        tot_p = tot_v = 0.0
        for _ in range(steps):
            idx = torch.as_tensor(self.rng.integers(0, n, size=min(self.batch_size, n)))
            logits, v = self.net(X[idx])
            logp = masked_log_softmax(logits, M[idx])
            loss_p = -(P[idx] * logp.masked_fill(~M[idx], 0.0)).sum(-1).mean()
            loss_v = ((v - Z[idx]) ** 2).mean()
            loss = loss_p + self.value_weight * loss_v
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot_p += loss_p.item()
            tot_v += loss_v.item()
        self.net.eval()
        return {"loss_policy": tot_p / steps, "loss_value": tot_v / steps, "loss": (tot_p + tot_v) / steps,
                "samples_seen": steps * min(self.batch_size, n), "epochs_equiv": steps * min(self.batch_size, n) / n}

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
