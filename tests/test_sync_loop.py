"""Step 4: the synchronous driver reproduces training.loop bit for bit (local and mp modes)."""
import numpy as np
import pytest
import torch

from async_az.sync_loop import SyncConfig, train_sync
from training.loop import TrainConfig, train as train_serial

TC = TrainConfig(game="tictactoe", iterations=3, games_per_iter=6, n_simulations=20, window=2, hidden=32,
                 n_layers=2, batch_size=32, min_steps=5, workers=1, eval_games=0, seed=1, run_name="parity")


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


def test_local_mode_matches_serial_loop(tmp_path):
    net_ref, m_ref = train_serial(TC, out_dir=tmp_path / "ref", verbose=False)
    ref_buf = torch.load(tmp_path / "ref" / "resume.pt", weights_only=False)["buffer"]
    cfg = SyncConfig.from_train_config(TC, per_row=True, games=4, groups=2, out_dir=str(tmp_path / "sync"))
    net, m, buf = train_sync(cfg, mode="local", verbose=False)
    _same_weights(net, net_ref)
    for k in ("obs", "policy", "mask", "z"):
        assert np.array_equal(buf[k], ref_buf[k]), k
    assert [x["steps"] for x in m] == [x["steps"] for x in m_ref]
    assert [x["loss"] for x in m] == [x["loss"] for x in m_ref]
    assert m[-1]["version"] == 3 and buf["versions"].min() == 1 and buf["versions"].max() == 2
    assert (tmp_path / "sync" / "params" / "v000003.pt").exists()


@pytest.mark.parametrize("transport", ["queue", "socket", "slots"])
def test_mp_mode_matches_local_mode(tmp_path, transport):
    cfg = SyncConfig.from_train_config(TC, per_row=True, games=4, groups=2)
    net_l, m_l, buf_l = train_sync(cfg, mode="local", verbose=False)
    cfg_mp = SyncConfig.from_train_config(TC, per_row=True, games=2, groups=1, actors=2, servers=2, prefetch=3,
                                          out_dir=str(tmp_path / "mp"), transport=transport)
    net_m, m_m, buf_m = train_sync(cfg_mp, mode="mp", verbose=False)
    _same_weights(net_m, net_l)
    for k in ("obs", "policy", "mask", "z", "versions"):
        assert np.array_equal(buf_m[k], buf_l[k]), k
    assert [x["loss"] for x in m_m] == [x["loss"] for x in m_l]
