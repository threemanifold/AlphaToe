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
