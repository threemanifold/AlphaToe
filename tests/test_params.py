"""Step 4: parameter store and server pull."""
import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.inference import InferenceServer
from async_az.params import ParameterStore, version_of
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
