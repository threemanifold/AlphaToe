import numpy as np
import pytest
import torch

from agents import (AlphaZeroAgent, ConvPolicyValueNet, MinimaxAgent, NetAgent, NetworkEvaluator, PolicyValueNet,
                    ResNetPolicyValueNet, make_net, play_game)
from games import make_game
from training import ReplayBuffer, Sample, TrainConfig, exact_eval, play_selfplay_game, solve, train
from training.trainer import Trainer


def test_network_shapes_and_masking():
    g = make_game("tictactoe")
    net = make_net(g, hidden=32, n_layers=1)
    s = g.play(g.initial_state(), [0, 4])
    priors, v = NetworkEvaluator(net).evaluate(g, s)
    assert priors.shape == (9,) and np.isclose(priors.sum(), 1)
    assert priors[0] == 0 and priors[4] == 0 and (priors[g.legal_actions(s)] > 0).all()
    assert -1 <= v <= 1
    obs = np.stack([g.encode(s), g.encode(g.initial_state())])
    masks = np.stack([g.legal_mask(s), g.legal_mask(g.initial_state())])
    P, V = net.predict_batch(obs, masks)
    assert P.shape == (2, 9) and V.shape == (2,)


def test_network_save_load_roundtrip(tmp_path):
    g = make_game("connect2")
    net = make_net(g, hidden=16)
    net.save(tmp_path / "n.pt", iteration=3)
    net2 = PolicyValueNet.load(tmp_path / "n.pt")
    x = torch.as_tensor(g.encode(g.initial_state())[None])
    for a, b in zip(net(x), net2(x)):
        assert torch.allclose(a, b)
    assert net2.meta["iteration"] == 3


def test_selfplay_samples_have_mover_perspective_targets():
    g = make_game("connect2")
    net = make_net(g, hidden=16)
    samples, outcome, history = play_selfplay_game(g, net, n_simulations=20, seed=0)
    assert len(samples) == len(history) >= 3
    for smp, (state, action, info) in zip(samples, history):
        assert np.isclose(smp.policy.sum(), 1) and smp.policy[~smp.mask].sum() == 0
        assert smp.value == outcome * state.player
        assert np.array_equal(smp.obs, g.encode(state))


def test_buffer_window_and_sampled_symmetries():
    g = make_game("tictactoe")
    buf = ReplayBuffer(g, window=2, augment=True)
    s = g.play(g.initial_state(), [0])                       # X in the top-left corner
    pol = np.zeros(9); pol[4] = 0.5; pol[8] = 0.5
    smp = Sample(g.encode(s), pol, g.legal_mask(s), -1.0)
    buf.add_iteration([smp])
    assert len(buf) == 1 and buf.n_iterations == 1 and buf.n_sym == 8
    obs, P, M, Z = buf.sample(64, np.random.default_rng(0))   # one position, random symmetry each
    assert obs.shape == (64, 2, 3, 3) and obs.dtype == np.float32
    assert (P[:, 4] == 0.5).all()                             # centre is fixed by every symmetry
    assert (M.sum(-1) == 8).all() and (Z == -1).all()
    corners = {0, 2, 6, 8}
    assert set(obs[:, 0].reshape(64, 9).argmax(-1).tolist()) <= corners      # X stays a corner
    assert set(P[:, [0, 2, 6, 8]].argmax(-1).tolist()) == {0, 1, 2, 3}      # ...and all 4 corners occur
    # the sampled copies are exactly the game's symmetries of the stored position
    sym = {tuple(o.reshape(-1)) for o, _ in g.symmetries(g.encode(s), pol)}
    assert {tuple(o.reshape(-1)) for o in obs} <= sym
    buf.add_iteration([smp]); buf.add_iteration([smp])
    assert buf.n_iterations == 2 and len(buf) == 2            # window drops the oldest
    st = buf.state(); buf2 = ReplayBuffer(g, window=2); buf2.load_state(st)
    assert len(buf2) == 2 and buf2.n_iterations == 2 and np.array_equal(buf2.arrays()[0], buf.arrays()[0])


def test_trainer_fits_a_single_target():
    g = make_game("connect2")
    net = make_net(g, hidden=32)
    s = g.initial_state()
    obs = np.repeat(g.encode(s)[None], 8, 0)
    pol = np.zeros((8, 4), dtype=np.float32); pol[:, 1] = 1.0
    masks = np.repeat(g.legal_mask(s)[None], 8, 0)
    vals = np.full(8, 0.7, dtype=np.float32)
    tr = Trainer(net, lr=1e-2, batch_size=8)
    data = (obs, pol, masks, vals)
    first = tr.train(data, steps=1)
    tr.train(data, steps=100)
    last = tr.train(data, steps=5)   # losses are averaged over the steps of a call
    assert last["loss"] < first["loss"] and last["loss_policy"] < 0.05
    p, v = net.predict(g.encode(s), g.legal_mask(s))
    assert p.argmax() == 1 and abs(v - 0.7) < 0.1


def test_solve_matches_minimax_agent():
    g = make_game("tictactoe")
    sol = solve(g)
    assert len(sol) == 4520                                   # non-terminal reachable states
    mm = MinimaxAgent(seed=0)
    for s in sol.states[::97]:
        a, info = mm.act(g, s)
        assert a in sol.optimal[list(sol.states).index(s)]
        assert info["value"] == sol.value(s)


def test_train_connect2_end_to_end(tmp_path):
    cfg = TrainConfig(game="connect2", iterations=8, games_per_iter=20, n_simulations=30, seed=0)
    seen = []
    net, metrics = train(cfg, on_iteration=seen.append, out_dir=tmp_path, verbose=False)
    assert len(metrics) == 8 and seen == metrics
    assert (tmp_path / "latest.pt").exists() and (tmp_path / "metrics.json").exists()
    m = metrics[-1]
    # (near-)perfect on the states self-play reached; states reachable only via blunders may stay unlearned
    assert m["policy_acc_visited"] >= 0.9 and m["value_acc_visited"] >= 0.9
    assert m["policy_acc"] >= 0.85 and m["value_acc"] >= 0.85
    # the trained agent (with search) never loses to minimax as X; Connect2 is an X win
    for i in range(4):
        outcome, _ = play_game(g := make_game("connect2"), {1: AlphaZeroAgent(net, 30, seed=i), -1: MinimaxAgent(seed=i)})
        assert outcome == 1
    # the raw net also wins as X (no search at all)
    outcome, _ = play_game(g, {1: NetAgent(net), -1: MinimaxAgent(seed=0)})
    assert outcome == 1


def test_parallel_selfplay_matches_serial(tmp_path):
    """Games are seeded by (run seed, iteration, game index) and sorted back by index,
    so any number of workers must give the same buffer, losses and metrics."""
    skip = {"t_selfplay", "t_train", "t_eval", "t_elapsed", "t_resume_save"}
    runs = []
    for workers in (1, 2):
        cfg = TrainConfig(game="connect2", iterations=3, games_per_iter=8, n_simulations=20, steps=20,
                          eval_games=2, eval_every=3, workers=workers, seed=5)
        _, metrics = train(cfg, out_dir=tmp_path / f"w{workers}", verbose=False)
        runs.append([{k: v for k, v in m.items() if k not in skip} for m in metrics])
    assert runs[0] == runs[1]


def test_ckpt_every_and_heldout_metrics(tmp_path):
    cfg = TrainConfig(game="connect2", iterations=5, games_per_iter=6, n_simulations=10, steps=5,
                      ckpt_every=2, value_weight=0.5, workers=1, seed=1)
    _, metrics = train(cfg, out_dir=tmp_path, verbose=False)
    files = sorted(f.name for f in tmp_path.glob("iter_*.pt"))
    assert files == ["iter_002.pt", "iter_004.pt", "iter_005.pt"]      # multiples of 2 plus the last
    assert (tmp_path / "latest.pt").exists()
    m = metrics[-1]
    for k in ("heldout_loss_policy", "heldout_loss_value", "heldout_loss", "target_entropy", "passes_per_position"):
        assert k in m
    assert m["buffer_distinct"] == m["buffer_size"]                    # one entry per position


def test_passes_budget_keeps_repetition_constant(tmp_path):
    """With a passes budget the step count grows with the buffer so passes/position stays ~constant."""
    cfg = TrainConfig(game="tictactoe", iterations=4, games_per_iter=20, n_simulations=20, passes=0.5,
                      batch_size=32, min_steps=1, workers=1, seed=3)
    _, metrics = train(cfg, out_dir=tmp_path, verbose=False)
    steps = [m["steps"] for m in metrics]
    assert steps == sorted(steps) and steps[-1] > steps[0]             # more data -> more steps
    for m in metrics:
        assert abs(m["passes_per_position"] - 0.5) < 0.5 / m["steps"] + 1e-6   # within one minibatch of the target


def test_conv_net_shapes_roundtrip_and_agent(tmp_path):
    g = make_game("ultimate")
    net = make_net(g, arch="conv", channels=16, n_layers=2)
    assert isinstance(net, ConvPolicyValueNet) and "conv" in net.describe()
    s = g.initial_state()
    pri, v = NetworkEvaluator(net).evaluate(g, s)
    assert pri.shape == (81,) and np.isclose(pri.sum(), 1) and -1 <= v <= 1
    net.save(tmp_path / "c.pt", iteration=1)
    net2 = PolicyValueNet.load(tmp_path / "c.pt")          # dispatches on the saved arch
    assert isinstance(net2, ConvPolicyValueNet)
    x = torch.as_tensor(g.encode(s)[None])
    for a, b in zip(net(x), net2(x)):
        assert torch.allclose(a, b)
    action, info = AlphaZeroAgent(net2, 20, seed=0).act(g, s)
    assert action in g.legal_actions(s)
    with pytest.raises(ValueError):
        make_net(make_game("connect2"), arch="conv")       # 1-D board has no (planes, rows, cols)


@pytest.mark.parametrize("norm", ["rms", "layer", "batch", "none"])
def test_resnet_shapes_roundtrip_and_modes(norm, tmp_path):
    g = make_game("othello6")
    torch.manual_seed(0)
    net = make_net(g, arch="resnet", channels=16, n_layers=2, norm=norm)
    assert isinstance(net, ResNetPolicyValueNet) and net.describe() == f"resnet 2x16ch {norm}"
    s = g.initial_state()
    pri, v = NetworkEvaluator(net).evaluate(g, s)
    assert pri.shape == (37,) and np.isclose(pri.sum(), 1) and -1 <= v <= 1
    assert np.all(pri[~g.legal_mask(s)] == 0)               # pass included in the mask
    net.save(tmp_path / "r.pt", version=3)
    net2 = PolicyValueNet.load(tmp_path / "r.pt")
    assert isinstance(net2, ResNetPolicyValueNet) and net2.config == net.config
    x = torch.as_tensor(np.stack([g.encode(s)] * 3))
    net.eval()
    for a, b in zip(net(x), net2(x)):
        assert torch.allclose(a, b)
    # train one step so a BatchNorm's running statistics move away from their initial values
    net.train()
    pol, val = net(x)
    (pol.sum() + val.sum()).backward()
    net.eval()
    one, many = net(x[:1]), net(x)
    if norm != "batch":
        # batch-free norms: training and inference compute the same function, at any batch size
        net.train()
        for a, b in zip(net(x), many):
            assert torch.allclose(a, b, atol=1e-6)
    for a, b in zip(one, many):                             # inference never depends on the rest of the batch
        assert torch.allclose(a[0], b[0], atol=1e-6)


def test_resnet_head_relu_only_with_batch_norm_and_old_files_keep_theirs(tmp_path):
    g = make_game("othello6")
    rms, bn = make_net(g, arch="resnet", channels=8, n_layers=1), make_net(g, arch="resnet", channels=8, n_layers=1, norm="batch")
    assert rms.config["head_relu"] is False and isinstance(rms.value_head[2], torch.nn.Identity)
    assert bn.config["head_relu"] is True and isinstance(bn.value_head[2], torch.nn.ReLU)
    s = g.initial_state()
    assert NetworkEvaluator(rms).evaluate(g, s)[1] == 0.0        # zero-initialised value output
    rms.save(tmp_path / "old.pt", version=1)                      # a file from before the option: no head_relu key
    ckpt = torch.load(tmp_path / "old.pt", weights_only=False); del ckpt["config"]["head_relu"]
    torch.save(ckpt, tmp_path / "old.pt")
    old = PolicyValueNet.load(tmp_path / "old.pt")
    assert old.config["head_relu"] is True and isinstance(old.value_head[2], torch.nn.ReLU)


@pytest.mark.parametrize("bf16", [False, True])
def test_resnet_value_head_learns_a_learnable_target(bf16):
    """Regression for oth8_1, whose value head died (constant output) within ~300 steps: on random
    positions labelled with who is ahead in discs, the value loss must fall well below the labels'
    variance and the predictions must vary."""
    g = make_game("othello6")
    rng, torch_seed = np.random.default_rng(0), torch.manual_seed(0)
    obs, masks, z = [], [], []
    while len(z) < 1024:
        s = g.initial_state()
        for _ in range(int(rng.integers(0, 30))):
            if g.is_terminal(s):
                break
            acts = g.legal_actions(s)
            s = g.next_state(s, acts[int(rng.integers(len(acts)))])
        if g.is_terminal(s):
            continue
        mine, theirs = s.discs(s.player).bit_count(), s.discs(-s.player).bit_count()
        if mine == theirs:
            continue
        obs.append(g.encode(s)); masks.append(g.legal_mask(s)); z.append(1.0 if mine > theirs else -1.0)
    obs, masks, z = np.stack(obs), np.stack(masks), np.array(z, np.float32)
    pol = masks / masks.sum(1, keepdims=True)
    net = make_net(g, arch="resnet", channels=16, n_layers=2)
    tr = Trainer(net, lr=1e-3, batch_size=64, seed=0, bf16=bf16)
    tr.train((obs, pol, masks, z), steps=400)
    with torch.no_grad():
        _, v = net(torch.as_tensor(obs))
    assert float(((v - torch.as_tensor(z)) ** 2).mean()) < 0.5 * float(z.var()) and float(v.std()) > 0.2


def test_configs_resolve_the_default_norm():
    from async_az.async_loop import AsyncConfig
    assert TrainConfig(arch="resnet").norm == "rms" == AsyncConfig(arch="resnet").norm
    assert AsyncConfig(arch="resnet", norm="batch").norm == "batch"
    assert TrainConfig().norm is None                        # the MLP's default: no norm


def test_resnet_rejects_flat_boards_and_unknown_norms():
    with pytest.raises(ValueError):
        make_net(make_game("connect2"), arch="resnet")
    with pytest.raises(ValueError):
        make_net(make_game("othello6"), arch="resnet", norm="group")
    with pytest.raises(ValueError):
        make_net(make_game("othello6"), arch="conv", norm="rms")    # the plain conv trunk has no norm


def test_mlp_options_residual_norm_heads(tmp_path):
    g = make_game("ultimate")
    for kw in (dict(norm="layer", residual=True), dict(norm="rms", residual=True, head_layers=2), dict(head_layers=2)):
        net = make_net(g, arch="mlp", hidden=64, n_layers=3, **kw)
        pri, v = NetworkEvaluator(net).evaluate(g, g.initial_state())
        assert pri.shape == (81,) and np.isclose(pri.sum(), 1) and -1 <= v <= 1
        net.save(tmp_path / "m.pt")
        net2 = PolicyValueNet.load(tmp_path / "m.pt")
        assert net2.describe() == net.describe() and net2.config == net.config
    assert "h2" in net.describe()


def test_plain_mlp_state_dict_keys_are_stable():
    """Checkpoints from before the norm/residual/head options must still load: key names unchanged."""
    net = make_net(make_game("tictactoe"), hidden=32, n_layers=2)
    keys = set(net.state_dict())
    assert {"policy_head.weight", "policy_head.bias", "value_head.weight", "value_head.bias",
            "trunk.1.weight", "trunk.3.weight"} <= keys


def test_resume_is_exact(tmp_path):
    """3 iterations + resume for 3 more == 6 iterations straight (weights, optimizer, buffer, RNGs restored)."""
    skip = {"t_selfplay", "t_train", "t_eval", "t_elapsed", "t_resume_save"}
    base = dict(game="connect2", games_per_iter=8, n_simulations=20, passes=0.5, min_steps=5, batch_size=16,
                eval_games=2, eval_every=3, workers=1, seed=11)
    _, straight = train(TrainConfig(iterations=6, **base), out_dir=tmp_path / "a", verbose=False)
    _, first = train(TrainConfig(iterations=3, **base), out_dir=tmp_path / "b", verbose=False)
    assert len(first) == 3 and (tmp_path / "b" / "resume.pt").exists()
    _, resumed = train(TrainConfig(iterations=6, **base), out_dir=tmp_path / "b", verbose=False)
    assert [m["iteration"] for m in resumed] == [1, 2, 3, 4, 5, 6]
    strip = lambda ms: [{k: v for k, v in m.items() if k not in skip} for m in ms]
    assert strip(resumed) == strip(straight)
    assert resumed[-1]["t_elapsed"] > resumed[2]["t_elapsed"]           # elapsed time continues


def test_refuses_to_overwrite_without_bundle_and_rejects_arch_change(tmp_path):
    base = dict(game="connect2", iterations=1, games_per_iter=4, n_simulations=10, min_steps=1, workers=1, seed=1)
    train(TrainConfig(**base), out_dir=tmp_path, verbose=False)
    (tmp_path / "resume.pt").unlink()
    with pytest.raises(FileExistsError):
        train(TrainConfig(**base), out_dir=tmp_path, verbose=False)
    train(TrainConfig(fresh=True, **base), out_dir=tmp_path, verbose=False)      # explicit overwrite is fine
    with pytest.raises(ValueError):
        train(TrainConfig(**{**base, "iterations": 2, "hidden": 7}), out_dir=tmp_path, verbose=False)
