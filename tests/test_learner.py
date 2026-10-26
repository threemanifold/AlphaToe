"""Step 7a: the strategy seam and the checkpoint directory."""
import json

import torch

from agents.network import make_net
from async_az.learner import write_checkpoint
from async_az.parallel import Single, make_strategy
from games import make_game
from training.trainer import Trainer


def _trainer(seed: int):
    torch.manual_seed(seed)
    net = make_net(make_game("tictactoe"), arch="mlp", hidden=16, n_layers=1)
    st = make_strategy("single")
    st.setup(0, 1)
    return st, Trainer(st.wrap(net), seed=seed), net


def test_single_strategy_roundtrips_weights_and_optimizer(tmp_path):
    st, tr, net = _trainer(0)
    obs = torch.rand(64, 2, 3, 3).numpy(); pol = torch.softmax(torch.rand(64, 9), -1).numpy()
    mask = torch.ones(64, 9, dtype=torch.bool).numpy(); z = torch.rand(64).numpy()
    tr.train((obs, pol, mask, z), steps=3)
    assert st.is_publisher and st.holds_pipe and st.agree(True) is True
    path = write_checkpoint(tmp_path, st, tr, {"version": 3, "step": 30}, {"x": 1})
    assert path == tmp_path / "checkpoint" and json.loads((path / "run.json").read_text())["step"] == 30
    assert torch.load(path / "buffer.pt", weights_only=False) == {"x": 1}

    st2, tr2, net2 = _trainer(1)                          # different init, then restored
    assert not torch.equal(next(net2.parameters()), next(net.parameters()))
    st2.load(path / "model", tr2)
    for a, b in zip(net.state_dict().values(), net2.state_dict().values()):
        assert torch.equal(a, b)
    assert tr2.opt.state_dict()["state"].keys() == tr.opt.state_dict()["state"].keys()
    assert tr2.rng.bit_generator.state == tr.rng.bit_generator.state

    write_checkpoint(tmp_path, st2, tr2, {"version": 4, "step": 40}, None)   # the old one is swapped out whole
    assert json.loads((path / "run.json").read_text())["version"] == 4
    assert not (path / "buffer.pt").exists()
    assert not (tmp_path / "checkpoint.tmp").exists() and not (tmp_path / "checkpoint.old").exists()


def test_single_strategy_rejects_a_world_of_more_than_one():
    import pytest
    with pytest.raises(ValueError):
        Single().setup(0, 2)
    with pytest.raises(ValueError):
        make_strategy("fsdp")


class _FakeClient:
    """Answers every request at once with a fixed minibatch (numpy, as the replay process sends)."""

    def __init__(self, batch):
        self.batch, self.pending, self.channel = batch, 0, self

    def request(self, bs):
        self.pending += 1

    def receive(self):
        self.pending -= 1
        return self.batch

    def poll(self, timeout=None):
        return True


def test_sampler_hands_back_device_tensors_and_the_trainer_takes_them():
    from async_az.replay_buffer import PrefetchSampler
    import numpy as np
    batch = (np.random.rand(8, 2, 3, 3).astype(np.float32), np.full((8, 9), 1 / 9, np.float32),
             np.ones((8, 9), bool), np.zeros(8, np.float32))
    assert all(isinstance(a, np.ndarray) for a in PrefetchSampler(_FakeClient(batch)).sample(8))
    got = PrefetchSampler(_FakeClient(batch), device="cpu").sample(8)
    assert all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in got)
    assert [t.dtype for t in got] == [torch.float32, torch.float32, torch.bool, torch.float32]
    st, tr, net = _trainer(0)
    losses = tr.train(PrefetchSampler(_FakeClient(batch), device="cpu"), steps=2)   # Trainer's as_tensor is a no-op
    assert losses["loss"] > 0 and losses["samples_seen"] == 16
