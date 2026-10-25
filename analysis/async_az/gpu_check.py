"""
CUDA check of the GPU server's pinned staging (transport step 5), for a GPU container where
pytest is not installed (the same assertions as ``tests/test_staging.py::test_staging_on_cuda_matches_predict_batch``):

    MODAL_GPU=T4:1 MODAL_CPU=4 uv run modal run infra/modal_app.py --gpu --wait --cmd "analysis.async_az.gpu_check"
"""
from __future__ import annotations

import time

import numpy as np
import torch

from agents.network import make_net
from async_az.inference import Staging
from async_az.transport import Request, gather
from games import make_game


def main() -> None:
    assert torch.cuda.is_available(), "no CUDA device"
    g = make_game("ultimate")
    net = make_net(g, "mlp", 2048, 4).to("cuda")
    rng = np.random.default_rng(3)

    def batch(n):
        states = [g.initial_state()]
        for _ in range(n - 1):
            s = states[-1]
            states.append(g.next_state(s, int(rng.choice(g.legal_actions(s)))) if not g.is_terminal(s) else g.initial_state())
        return np.stack([g.encode(s) for s in states]).astype(np.uint8), np.stack([g.legal_mask(s) for s in states])

    reqs = [Request(i, i, *batch(n)) for i, n in enumerate((24, 17, 24))]
    st = Staging("cuda")
    st.gather(reqs)
    priors, values = st.evaluate(net, 65)
    ref_obs, ref_mask = gather(reqs)
    rp, rv = net.predict_batch(ref_obs, ref_mask)
    assert np.allclose(priors, rp, atol=1e-6) and np.allclose(values, rv, atol=1e-6), "staging != predict_batch"
    assert st._obs.is_pinned() and st._priors.is_pinned()
    print("staging on CUDA matches predict_batch; buffers pinned")

    # a rough per-round cost comparison at the probe's batch (68), same net, 500 rounds each
    for name in ("predict_batch", "staging"):
        for _ in range(20):
            (st.evaluate(net, 65) if name == "staging" else net.predict_batch(ref_obs, ref_mask))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(500):
            if name == "staging":
                st.gather(reqs); st.evaluate(net, 65)
            else:
                o, m = gather(reqs); net.predict_batch(o, m)
        torch.cuda.synchronize()
        print(f"{name:14s} {1e3 * (time.perf_counter() - t0) / 500:.3f} ms per round of 65 states (gather + eval)")


if __name__ == "__main__":
    main()
