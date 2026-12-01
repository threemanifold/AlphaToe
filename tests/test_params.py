"""Step 4: parameter store and server pull; the board behind it (Ray plan step 2, seam B)."""
import multiprocessing as mp

import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.inference import InferenceServer
from async_az.params import Board, MPBoard, ParameterStore, version_of
from async_az.transport import LocalTransport
from games import make_game


def test_publish_load_and_version_in_file(tmp_path):
    g = make_game("tictactoe")
    torch.manual_seed(0); net = make_net(g, "mlp", 16, 1)
    store = ParameterStore(tmp_path / "p")
    assert store.version == -1
    with pytest.raises(FileNotFoundError):
        store.load()
    store.publish(net, 0, iteration=0)
    store.publish(net, 3)
    with pytest.raises(ValueError):
        store.publish(net, 2)
    loaded, v = store.load()
    assert v == 3 and version_of(loaded) == 3 and loaded.meta["version"] == 3
    assert store.load(0)[1] == 0 and (tmp_path / "p" / "latest").read_text() == "3"
    again = ParameterStore(tmp_path / "p")             # resume picks the version up from the directory
    assert again.version == 3
    plain = make_net(g, "mlp", 16, 1)
    with pytest.raises(ValueError):
        version_of(plain)


def test_server_pulls_newer_version_between_rounds(tmp_path):
    g = make_game("tictactoe")
    torch.manual_seed(0); net0 = make_net(g, "mlp", 16, 1)
    torch.manual_seed(1); net1 = make_net(g, "mlp", 16, 1)
    store = ParameterStore(tmp_path / "p")
    store.publish(net0, 0)
    slot = store.register_server()
    t = LocalTransport()
    ep = t.actor_endpoint(0)
    net, v = store.load()
    server = InferenceServer(t.server_endpoint(), net, v, max_wait=0.0, store=store, slot=slot)
    assert store.servers_loaded() == [0] and not server.maybe_reload()
    store.publish(net1, 1)
    assert not store.servers_at(1)
    assert server.maybe_reload() and server.version == 1 and store.servers_at(1)
    s = g.initial_state()
    server.step()  # nothing waiting
    ep.post(np.stack([g.encode(s)]), np.stack([g.legal_mask(s)]))
    server.step()
    (r,) = ep.wait()
    assert r.version == 1
    p1, _ = net1.predict(g.encode(s), g.legal_mask(s))
    assert np.allclose(r.priors[0], p1)


def test_server_tracks_how_far_behind_it_serves(tmp_path):
    import time
    g = make_game("tictactoe")
    torch.manual_seed(0); net = make_net(g, "mlp", 16, 1)
    store = ParameterStore(tmp_path / "p")
    store.publish(net, 0)
    t = LocalTransport()
    ep = t.actor_endpoint(0)
    server = InferenceServer(t.server_endpoint(), *store.load(), max_wait=0.0, store=store, slot=store.register_server())
    store.publish(net, 1); store.publish(net, 2)
    assert server.lag == 0                                  # lag is as of the last read: the round's end
    s = g.initial_state()
    with server.stats.run():
        ep.post(np.stack([g.encode(s)] * 3), np.stack([g.legal_mask(s)] * 3))
        server.step()
        assert server.lag == 2 and server.behind() == 2
        server._track_lag()
        time.sleep(0.05)
        assert server.maybe_reload() and server.lag == 0
        server.step()                                       # nothing waiting: no read, no states
        server._track_lag()
    d = server.snapshot()
    assert d["lag_states"] == 3 * 2 and d["lag"] == 0 and d["version"] == 2
    assert d["on_lag2"] >= 0.05 and d["on_lag0"] >= 0 and d["on_lag1"] == d["on_lag3"] == 0


class _DictBoard:
    """An in-process board: what any implementation must provide, nothing more."""

    def __init__(self):
        self.v, self.loaded = -1, []

    def version(self): return self.v
    def set_version(self, version): self.v = version
    def register_server(self): self.loaded.append(-1); return len(self.loaded) - 1
    def report_loaded(self, slot, version): self.loaded[slot] = version
    def servers_loaded(self): return list(self.loaded)


def test_store_delegates_version_and_slots_to_the_board(tmp_path):
    g = make_game("tictactoe")
    torch.manual_seed(0); net = make_net(g, "mlp", 16, 1)
    board = _DictBoard()
    assert isinstance(board, Board) and isinstance(MPBoard(), Board)
    store = ParameterStore(tmp_path / "p", board=board)
    store.publish(net, 0)
    store.publish(net, 1)
    assert board.v == 1 and store.version == 1
    slot = store.register_server()
    store.report_loaded(slot, 1)
    assert board.loaded == [1] and store.servers_at(1)
    assert store.truncate(1) == [tmp_path / "p" / "v000001.pt"] and board.v == 0
    resumed = ParameterStore(tmp_path / "p", board=_DictBoard())   # the directory seeds a fresh board
    assert resumed.version == 0


def _report(board, slot, version):
    board.report_loaded(slot, version)


def test_mp_board_is_shared_with_a_child_process():
    ctx = mp.get_context("spawn")
    board = MPBoard(ctx)
    slot = board.register_server()
    assert board.servers_loaded() == [-1] and board.version() == -1
    p = ctx.Process(target=_report, args=(board, slot, 7))
    p.start(); p.join(10)
    assert p.exitcode == 0 and board.servers_loaded() == [7]
