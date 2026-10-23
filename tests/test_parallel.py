"""Step 7b: the DDP strategy on gloo, two ranks on CPU, without the rest of the system."""
import multiprocessing as mp

import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.parallel import make_strategy
from games import make_game
from training.trainer import Trainer


def _rank(rank: int, world: int, init: str, out):
    torch.manual_seed(rank)                       # deliberately different initial weights per rank
    torch.set_num_threads(1)
    net = make_net(make_game("tictactoe"), arch="mlp", hidden=16, n_layers=1)
    st = make_strategy("ddp", timeout=60.0)
    st.setup(rank, world, init=init)
    tr = Trainer(st.wrap(net), seed=rank, batch_size=st.local_batch(16))
    arrays = lambda sd: {k: v.numpy().copy() for k, v in sd.items()}   # tensors on an mp queue go through
    after_wrap = arrays(net.state_dict())                              # shared memory and stall the exit
    rng = np.random.default_rng(rank)             # different data per rank
    data = (rng.random((40, 2, 3, 3), np.float32), rng.dirichlet(np.ones(9), 40).astype(np.float32),
            np.ones((40, 9), bool), rng.random(40, np.float32))
    losses = st.mean_over_ranks(tr.train(data, steps=3))
    agreed = st.agree(rank == 0)                  # only rank 0 says stop
    mean = st.mean_over_ranks({"x": float(rank)})
    out.put((rank, st.is_publisher, st.holds_pipe, tr.batch_size, after_wrap, arrays(net.state_dict()), losses, agreed, mean))
    st.teardown()


@pytest.mark.parametrize("world", [2])
def test_ddp_ranks_hold_equal_weights_and_agree(world):
    ctx = mp.get_context("spawn")
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        init = f"tcp://127.0.0.1:{s.getsockname()[1]}"
    out = ctx.Queue()
    procs = [ctx.Process(target=_rank, args=(r, world, init, out)) for r in range(world)]
    for p in procs:
        p.start()
    res = sorted((out.get(timeout=120) for _ in procs), key=lambda r: r[0])
    for p in procs:
        p.join(30)
    assert [p.exitcode for p in procs] == [0] * world
    r0, r1 = res
    assert r0[1] and not r1[1] and r0[2] and r1[2] and r0[3] == r1[3] == 8
    for k in r0[4]:                               # wrap broadcast rank 0's weights ...
        assert np.array_equal(r0[4][k], r1[4][k])
    for k in r0[5]:                               # ... and the averaged gradients kept them equal
        assert np.array_equal(r0[5][k], r1[5][k])
    assert r0[6] == r1[6] and r0[6]["loss"] > 0  # losses averaged over the ranks: identical dicts
    assert r0[7] is True and r1[7] is True        # rank 1 passed False and got rank 0's True
    assert r0[8] == r1[8] == {"x": 0.5}


def test_ddp_needs_a_rendezvous_and_a_divisible_batch():
    st = make_strategy("ddp")
    with pytest.raises(ValueError):
        st.setup(0, 2)
    st.rank, st.world = 0, 3
    with pytest.raises(ValueError):
        st.local_batch(16)
