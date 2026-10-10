"""
Supervised step on the replay buffer.

loss = cross-entropy(MCTS visit distribution, masked policy logits)
     + MSE(value head, game outcome for the mover)
     + weight decay (via AdamW)
"""
from __future__ import annotations

import numpy as np
import torch

from agents.network import PolicyValueNet, masked_log_softmax


class Trainer:
    def __init__(self, net: PolicyValueNet, lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 64, seed: int | None = None):
        self.net = net
        self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def train(self, obs: np.ndarray, policies: np.ndarray, masks: np.ndarray, values: np.ndarray,
              epochs: int = 1) -> dict[str, float]:
        """Runs ``epochs`` passes over the data; returns mean losses of the last epoch."""
        X = torch.as_tensor(obs)
        P = torch.as_tensor(policies)
        M = torch.as_tensor(masks)
        Z = torch.as_tensor(values)
        n = len(X)
        self.net.train()
        stats = {}
        for _ in range(epochs):
            perm = torch.as_tensor(self.rng.permutation(n))
            tot_p = tot_v = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                logits, v = self.net(X[idx])
                logp = masked_log_softmax(logits, M[idx])
                loss_p = -(P[idx] * logp.masked_fill(~M[idx], 0.0)).sum(-1).mean()
                loss_v = ((v - Z[idx]) ** 2).mean()
                loss = loss_p + loss_v
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                tot_p += loss_p.item() * len(idx)
                tot_v += loss_v.item() * len(idx)
            stats = {"loss_policy": tot_p / n, "loss_value": tot_v / n, "loss": (tot_p + tot_v) / n}
        self.net.eval()
        return stats
