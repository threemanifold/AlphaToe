"""Transport step 5: the GPU server's pinned staging (async_az.inference.Staging)."""
import numpy as np
import pytest
import torch

from agents.network import make_net
from async_az.inference import InferenceServer, Staging
from async_az.transport import LocalTransport, Request, gather, serve_once
from games import make_game


def _batches(g, rng, n):
    states = [g.initial_state()]
    for _ in range(n - 1):
        s = states[-1]
        states.append(g.next_state(s, int(rng.choice(g.legal_actions(s)))) if not g.is_terminal(s) else g.initial_state())
    obs = np.stack([g.encode(s) for s in states]).astype(np.uint8)
    mask = np.stack([g.legal_mask(s) for s in states])
    return obs, mask


def test_forward_masked_is_what_predict_batch_computes():
    g = make_game("ultimate"); net = make_net(g, "mlp", 64, 2)
    obs, mask = _batches(g, np.random.default_rng(0), 7)
    p1, v1 = net.predict_batch(obs, mask)
    p2, v2 = net.forward_masked(torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(mask))
    assert np.array_equal(p1, p2.numpy()) and np.array_equal(v1, v2.numpy())


@pytest.mark.parametrize("pin", [False, True])
def test_staging_gathers_and_evaluates_like_predict_batch(pin):
    g = make_game("ultimate"); net = make_net(g, "mlp", 64, 2)
    rng = np.random.default_rng(1)
    reqs = [Request(i, i, *_batches(g, rng, n)) for i, n in enumerate((3, 5, 2))]
    st = Staging("cpu", pin=pin)
    obs, mask = st.gather(reqs)
    ref_obs, ref_mask = gather(reqs)
    assert np.array_equal(obs, ref_obs) and np.array_equal(mask, ref_mask) and obs.dtype == np.uint8
    assert st.capacity >= 10 and (not pin or st._obs.is_pinned())
    priors, values = st.evaluate(net, 10)
    rp, rv = net.predict_batch(ref_obs, ref_mask)
    assert np.array_equal(priors, rp) and np.array_equal(values, rv)
    assert priors.shape == (10, 81) and not priors.flags.owndata          # views into the pinned outputs
    # growth: a bigger round reallocates, a smaller one reuses
    big = [Request(0, 0, *_batches(g, rng, 300))]
    st.gather(big); assert st.capacity >= 300
    cap = st.capacity; st.gather(reqs); assert st.capacity == cap


def test_server_through_staging_matches_the_plain_path():
    """serve_once with the staging gather + evaluate produces the same responses as the default."""
    g = make_game("ultimate"); net = make_net(g, "mlp", 64, 2)
    rng = np.random.default_rng(2)
    posts = [_batches(g, rng, n) for n in (4, 6)]
    out = {}
    for name, use_staging in (("plain", False), ("staging", True)):
        t = LocalTransport(); eps = [t.actor_endpoint(i) for i in range(2)]; server = t.server_endpoint()
        for ep, (o, m) in zip(eps, posts):
            ep.post(o, m)
        srv = InferenceServer(server, net, version=1)
        if use_staging:
            srv.staging = Staging("cpu", pin=False)
        assert srv.step() == 10
        out[name] = [(r.priors, r.values) for ep in eps for r in ep.drain()]
    for (p1, v1), (p2, v2) in zip(out["plain"], out["staging"]):
        assert np.array_equal(p1, p2) and np.array_equal(v1, v2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_staging_on_cuda_matches_predict_batch():
    g = make_game("ultimate"); net = make_net(g, "mlp", 256, 3).to("cuda")
    rng = np.random.default_rng(3)
    reqs = [Request(i, i, *_batches(g, rng, n)) for i, n in enumerate((24, 17, 24))]
    st = Staging("cuda")
    st.gather(reqs)
    priors, values = st.evaluate(net, 65)
    ref_obs, ref_mask = gather(reqs)
    rp, rv = net.predict_batch(ref_obs, ref_mask)
    assert np.allclose(priors, rp, atol=1e-6) and np.allclose(values, rv, atol=1e-6)
    assert st._obs.is_pinned() and st._priors.is_pinned()


def test_bf16_server_predicts_close_to_float32():
    """A bf16 net (``InferenceServer(bf16=True)`` on CPU goes through predict_batch) stays close to float32."""
    g = make_game("othello"); net = make_net(g, "resnet", channels=32, n_layers=2)
    obs, mask = _batches(g, np.random.default_rng(4), 16)
    p32, v32 = net.predict_batch(obs, mask)
    net16 = make_net(g, "resnet", channels=32, n_layers=2); net16.load_state_dict(net.state_dict()); net16.to(torch.bfloat16)
    p16, v16 = net16.predict_batch(obs, mask)
    assert p16.dtype == np.float32 and np.allclose(p16.sum(1), 1, atol=1e-2)
    assert np.abs(p16 - p32).max() < 0.02 and np.abs(v16 - v32).max() < 0.05


def test_bf16_trainer_learns_with_float32_weights():
    from training.trainer import Trainer
    g = make_game("othello"); torch.manual_seed(0)
    net = make_net(g, "resnet", channels=16, n_layers=1)
    obs, mask = _batches(g, np.random.default_rng(5), 64)
    pol = mask / np.maximum(mask.sum(1, keepdims=True), 1)      # a terminal state has no legal move
    z = np.random.default_rng(6).choice([-1.0, 1.0], 64).astype(np.float32)
    tr = Trainer(net, lr=3e-3, batch_size=32, seed=0, bf16=True)
    first = tr.train((obs.astype(np.float32), pol, mask, z), steps=5)
    last = tr.train((obs.astype(np.float32), pol, mask, z), steps=60)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    assert np.isfinite(last["loss"]) and last["loss"] < first["loss"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("bf16", [False, True])
def test_graph_staging_matches_eager_and_follows_in_place_reloads(bf16, tmp_path):
    """CUDA graphs: every round size (bucket edges, a regrowth) gives the eager result, and a reload
    through ``InferenceServer.load`` changes what the captured graphs compute."""
    from async_az.params import ParameterStore
    g = make_game("othello")
    dtype = torch.bfloat16 if bf16 else torch.float32
    tol = 2e-2 if bf16 else 1e-4      # padded batches pick other cuDNN kernels (TF32 on Ampere)
    net = make_net(g, "resnet", channels=32, n_layers=2).to("cuda", dtype).eval()
    rng = np.random.default_rng(7)
    eager, graphed = Staging("cuda", dtype=dtype), Staging("cuda", graphs=True, dtype=dtype)
    for n in (1, 63, 64, 65, 200, 7, 700, 64):
        reqs = [Request(0, 0, *_batches(g, rng, n))]
        eager.gather(reqs); graphed.gather(reqs)
        pe, ve = (a.copy() for a in eager.evaluate(net, n))
        pg, vg = (a.copy() for a in graphed.evaluate(net, n))
        assert pg.shape == pe.shape == (n, 65)
        # a terminal state (no legal move) gives a NaN row on both paths; actors never send one
        assert np.array_equal(np.isnan(pg), np.isnan(pe)), n
        assert np.nanmax(np.abs(pg - pe)) < tol and np.abs(vg - ve).max() < tol, n
    assert set(graphed._graphs) <= {64, 128, 192, 256, 704}

    t = LocalTransport()
    srv = InferenceServer(t.server_endpoint(), net, version=0, device="cuda", graphs=True, bf16=bf16)
    reqs = [Request(0, 0, *_batches(g, rng, 30))]
    srv.staging.gather(reqs); before = srv.staging.evaluate(srv.net, 30)[0].copy()
    other = make_net(g, "resnet", channels=32, n_layers=2)
    store = ParameterStore(tmp_path / "params"); store.publish(other, 1)
    net_id = id(srv.net)
    assert srv.load(str(store.path(1))) == 1 and id(srv.net) == net_id      # same module, new weights
    srv.staging.gather(reqs); after = srv.staging.evaluate(srv.net, 30)[0].copy()
    obs, mask = gather(reqs)
    ref, _ = other.to("cuda", dtype).predict_batch(obs, mask)
    assert not np.allclose(before, after, equal_nan=True) and np.nanmax(np.abs(after - ref)) < tol
