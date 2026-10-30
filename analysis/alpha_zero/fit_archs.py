"""
Offline architecture comparison on a fixed self-play dataset (from ``gen_dataset``).

    uv run python -m analysis.alpha_zero.fit_archs --dataset uttt8_it90_1000g
    uv run python -m analysis.alpha_zero.fit_archs --dataset uttt8_it90_1000g --archs current wider conv64 --epochs 40
    uv run python -m analysis.alpha_zero.fit_archs --dataset uttt8_it90_1000g --archs mlp:256x2 conv:32x6
    uv run python -m analysis.alpha_zero.fit_archs --dataset uttt8_it90_1000g --archs current \
        --lrs 1e-3 3e-4 1e-4 --schedules constant cosine --epochs 20 --name lr_sweep     # learning-rate sweep
    uv run python -m analysis.alpha_zero.fit_archs --dataset uttt8_it90_1000g --archs current --lrs 3e-4 \
        --train-games 100 200 400 800 --name data_curve      # held-out optimum vs amount of training data

Games are split into train / held-out *by game* (positions of one game share an outcome and
symmetric copies share everything). The training side is symmetry-augmented, the held-out
side is not. Every candidate gets the same optimizer (AdamW), batch size and schedule, is
trained with early stopping on the held-out total loss, and is reported at its best epoch:

  held-out value MSE  vs. the constant-per-phase predictor (Var(z) per 10-ply bucket)
  held-out policy CE  vs. the entropy of the held-out search targets  (KL = CE - H)
  parameters, forward time per position (batch 1, 1 thread; what self-play pays per leaf)

Presets: current = mlp:512x3, wider = mlp:1024x3, deeper = mlp:512x6, conv64 = conv:64x4,
conv128 = conv:128x4, resln = mlp:512x3+res+ln (pre-norm residual trunk), resln_h2 = the same
with 2-layer heads.  Custom: ``mlp:<hidden>x<layers>[+res][+ln|+rms][+h<k>]``,
``conv:<channels>x<layers>`` or ``resnet:<channels>x<blocks>[+rms|+ln|+bn|+nonorm]``.  Early stopping waits until *neither* head has improved on the
held-out set for ``--patience`` epochs; each head is reported at its own best epoch.
Candidates are the product of ``--archs`` x ``--lrs`` x ``--schedules``; schedules: ``constant``,
``cosine`` (linear warm-up over ``--warmup`` of the steps, then cosine to 0 over the full
``--epochs``; no early stopping, since the schedule assumes the horizon) and ``step`` (x0.1 at
50% and 75% of the epochs).
Outputs ``plots/fit_<dataset>.png`` and ``.json`` next to the other analysis plots.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from agents.network import make_net, masked_log_softmax
from games import make_game

OUT_ROOT = Path(os.environ["AZ_OUT_DIR"]) if os.environ.get("AZ_OUT_DIR") else Path(__file__).parent
DATASETS = OUT_ROOT / "datasets"
PLOTS = OUT_ROOT / "plots"
PRESETS = {"current": "mlp:512x3", "wider": "mlp:1024x3", "deeper": "mlp:512x6", "conv64": "conv:64x4",
           "conv128": "conv:128x4", "resln": "mlp:512x3+res+ln", "resln_h2": "mlp:512x3+res+ln+h2",
           "heads2": "mlp:512x3+h2"}


def parse_arch(spec: str) -> dict:
    spec = PRESETS.get(spec, spec)
    kind, rest = spec.split(":")
    dims, *opts = rest.split("+")
    width, depth = (int(x) for x in dims.split("x"))
    kw = dict(arch=kind, n_layers=depth, **({"hidden": width} if kind == "mlp" else {"channels": width}))
    for o in opts:
        if o == "res":
            kw["residual"] = True
        elif o in ("ln", "rms", "bn", "nonorm"):
            kw["norm"] = {"ln": "layer", "rms": "rms", "bn": "batch", "nonorm": "none"}[o]
        elif o.startswith("h") and o[1:].isdigit():
            kw["head_layers"] = int(o[1:])
        else:
            raise SystemExit(f"unknown arch option {o!r} in {spec}")
    return kw


def load_dataset(name: str):
    path = Path(name) if Path(name).exists() else DATASETS / f"{name}.npz"
    d = np.load(path)
    return {k: d[k] for k in d.files if k != "meta"}, json.loads(str(d["meta"])), path


def split_by_game(d, test_frac: float, seed: int):
    games = np.unique(d["game"])
    rng = np.random.default_rng(seed)
    test_games = set(rng.choice(games, size=int(round(len(games) * test_frac)), replace=False).tolist())
    test = np.array([g in test_games for g in d["game"]])
    return ~test, test


def augment(game, obs, pol, mask):
    """8-fold (Ultimate / TTT) symmetry expansion, as the replay buffer does it."""
    O, P, M = [], [], []
    for o, p, m in zip(obs, pol, mask):
        for (o2, p2), (_, m2) in zip(game.symmetries(o.astype(np.float32), p.astype(np.float32)),
                                      game.symmetries(o.astype(np.float32), m.astype(np.float32))):
            O.append(o2.astype(np.uint8)); P.append(p2.astype(np.float16)); M.append(m2 > 0.5)
    return np.stack(O), np.stack(P), np.stack(M)


def entropy(pol):
    p = pol.astype(np.float64)
    return float(-(p * np.log(np.where(p > 0, p, 1.0))).sum(-1).mean())


def phase_floor(z, ply):
    """MSE of predicting the mean outcome per 10-ply bucket (a position-blind baseline)."""
    z = z.astype(np.float64); b = np.minimum(ply // 10, 5)
    sq = np.concatenate([(z[b == k] - z[b == k].mean()) ** 2 for k in np.unique(b)])
    return float(sq.mean())


@torch.no_grad()
def evaluate(net, obs, pol, mask, z, value_weight=1.0, batch=4096):
    net.eval(); tot_p = tot_v = 0.0
    for i in range(0, len(obs), batch):
        X = torch.as_tensor(obs[i:i + batch], dtype=torch.float32); M = torch.as_tensor(mask[i:i + batch])
        logits, v = net(X)
        logp = masked_log_softmax(logits, M)
        tot_p += float(-(torch.as_tensor(pol[i:i + batch], dtype=torch.float32) * logp.masked_fill(~M, 0)).sum(-1).sum())
        tot_v += float(((v - torch.as_tensor(z[i:i + batch], dtype=torch.float32)) ** 2).sum())
    n = len(obs)
    return {"policy": tot_p / n, "value": tot_v / n, "total": tot_p / n + value_weight * tot_v / n}


def make_scheduler(opt, schedule, steps_per_epoch, epochs, warmup_frac):
    total = steps_per_epoch * epochs
    warm = int(round(warmup_frac * total))
    if schedule == "constant":
        return None
    if schedule == "cosine":
        def f(step):
            if step < warm:
                return (step + 1) / max(warm, 1)
            t = (step - warm) / max(total - warm, 1)
            return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    elif schedule == "step":
        def f(step):
            return 0.1 ** (int(step >= 0.5 * total) + int(step >= 0.75 * total))
    else:
        raise SystemExit(f"unknown schedule {schedule!r}")
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def fit(net, train, test, epochs, patience, batch, lr, wd, value_weight, seed, log,
        schedule="constant", warmup_frac=0.05):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    obs, pol, mask, z = train
    n = len(obs)
    steps_per_epoch = math.ceil(n / batch)
    sched = make_scheduler(opt, schedule, steps_per_epoch, epochs, warmup_frac)
    best, best_state, bad, curve = None, None, 0, []
    best_v = best_p = float("inf")
    for ep in range(1, epochs + 1):
        net.train(); perm = rng.permutation(n); tp = tv = 0.0; t0 = time.perf_counter()
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            X = torch.as_tensor(obs[idx], dtype=torch.float32); M = torch.as_tensor(mask[idx])
            logits, v = net(X)
            logp = masked_log_softmax(logits, M)
            lp = -(torch.as_tensor(pol[idx], dtype=torch.float32) * logp.masked_fill(~M, 0)).sum(-1).mean()
            lv = ((v - torch.as_tensor(z[idx], dtype=torch.float32)) ** 2).mean()
            loss = lp + value_weight * lv
            opt.zero_grad(); loss.backward(); opt.step()
            if sched is not None:
                sched.step()
            tp += lp.item() * len(idx); tv += lv.item() * len(idx)
        te = evaluate(net, *test, value_weight=value_weight)
        row = {"epoch": ep, "train_policy": tp / n, "train_value": tv / n, **{f"test_{k}": v for k, v in te.items()},
               "lr": opt.param_groups[0]["lr"], "seconds": time.perf_counter() - t0}
        curve.append(row)
        log(f"    ep {ep:2d}  lr {row['lr']:.1e}  train p {row['train_policy']:.3f} v {row['train_value']:.3f} | held-out p {te['policy']:.3f} "
            f"v {te['value']:.3f} total {te['total']:.3f}  ({row['seconds']:.0f}s)")
        if best is None or te["total"] < best["test_total"] - 1e-4:
            best, best_state = row, copy.deepcopy(net.state_dict())
        improved = te["value"] < best_v - 1e-4 or te["policy"] < best_p - 1e-4
        best_v, best_p = min(best_v, te["value"]), min(best_p, te["policy"])
        bad = 0 if improved else bad + 1
        if bad >= patience and schedule == "constant":   # a decaying schedule assumes its full horizon
            break
    net.load_state_dict(best_state)
    return best, curve


def forward_time(net, obs_shape, reps=200):
    torch.set_num_threads(1); net.eval()
    x = torch.zeros((1, *obs_shape))
    with torch.no_grad():
        for _ in range(20): net(x)
        t = time.perf_counter()
        for _ in range(reps): net(x)
    return (time.perf_counter() - t) / reps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="datasets/<name>.npz or a path")
    ap.add_argument("--game", default="ultimate")
    ap.add_argument("--archs", nargs="+", default=["current", "wider", "deeper", "conv64", "conv128"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3], help="learning rates to try (product with archs x schedules)")
    ap.add_argument("--schedules", nargs="+", default=["constant"], choices=["constant", "cosine", "step"])
    ap.add_argument("--warmup", type=float, default=0.05, help="warm-up fraction of the steps (cosine)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--train-games", type=int, nargs="+", default=None,
                    help="subsample the training games to these sizes (same held-out set); plots a learning curve vs data")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--threads", type=int, default=8, help="torch threads for training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    game = make_game(args.game)
    d, meta, path = load_dataset(args.dataset)
    tr_all, te = split_by_game(d, args.test_frac, args.seed)
    print(f"dataset {path.name}: {len(d['z'])} positions from {len(np.unique(d['game']))} games "
          f"(checkpoint {Path(meta['checkpoint_resolved']).parent.name}/{Path(meta['checkpoint_resolved']).name}, {meta['sims']} sims)")
    test = (d["obs"][te], d["policy"][te], d["mask"][te], d["z"][te].astype(np.float32))
    H = entropy(test[1]); floor = phase_floor(d["z"][te], d["ply"][te]); varz = float(np.var(test[3]))
    print(f"held-out {len(test[0])} positions: target entropy H {H:.3f} | Var(z) {varz:.3f} | per-phase constant predictor MSE {floor:.3f}")
    train_games_all = np.unique(d["game"][tr_all])
    sizes = args.train_games or [len(train_games_all)]
    train_sets = {}
    for n_games in sizes:
        t0 = time.perf_counter()
        chosen = set(np.random.default_rng(args.seed).permutation(train_games_all)[:n_games].tolist())
        tr = np.array([g in chosen for g in d["game"]])
        if args.no_augment:
            train = (d["obs"][tr], d["policy"][tr], d["mask"][tr], d["z"][tr].astype(np.float32))
        else:
            O, P, M = augment(game, d["obs"][tr], d["policy"][tr], d["mask"][tr])
            train = (O, P, M, np.repeat(d["z"][tr].astype(np.float32), len(O) // tr.sum()))
        train_sets[n_games] = train
        print(f"train set {n_games} games: {len(train[0])} positions ({'augmented' if not args.no_augment else 'raw'}, "
              f"prepared in {time.perf_counter() - t0:.0f}s)")

    results = []
    sweep = len(args.lrs) > 1 or len(args.schedules) > 1
    for spec in args.archs:
      for lr in args.lrs:
        for schedule in args.schedules:
          for n_games, train in train_sets.items():
            kw = parse_arch(spec)
            torch.manual_seed(args.seed)
            net = make_net(game, **kw)
            fwd = forward_time(net, test[0].shape[1:])
            torch.set_num_threads(args.threads)
            label = net.describe() + (f" lr={lr:.0e} {schedule}" if sweep else "") + (f" {n_games} games" if len(sizes) > 1 else "")
            print(f"\n{spec} = {label}, {net.n_params():,} params, {fwd * 1e6:.0f} us/position")
            best, curve = fit(net, train, test, args.epochs, args.patience, args.batch, lr, args.wd,
                              args.value_weight, args.seed, print, schedule=schedule, warmup_frac=args.warmup)
            bv = min(curve, key=lambda c: c["test_value"]); bp = min(curve, key=lambda c: c["test_policy"])
            results.append({"spec": spec, "lr": lr, "schedule": schedule, "train_games": n_games, "arch": label,
                            "params": net.n_params(), "us_per_position": fwd * 1e6,
                            "best": best, "kl": best["test_policy"] - H, "curve": curve,
                            "best_value": {"epoch": bv["epoch"], "value": bv["test_value"]},
                            "best_policy": {"epoch": bp["epoch"], "policy": bp["test_policy"], "kl": bp["test_policy"] - H}})

    w = max(22, max(len(r["arch"]) for r in results))
    print(f"\n{'candidate':{w}s} {'params':>10s} {'us/pos':>7s} | best value head: {'ep':>3s} {'MSE':>6s} | best policy head: {'ep':>3s} {'CE':>6s} {'KL':>6s}")
    print(f"{'floor / H':{w}s} {'':>10s} {'':>7s} |                  {'':>3s} {floor:6.3f} |                   {'':>3s} {H:6.3f} {0:6.3f}")
    for r in results:
        bv, bp = r["best_value"], r["best_policy"]
        print(f"{r['arch']:{w}s} {r['params']:>10,d} {r['us_per_position']:>7.0f} |                  {bv['epoch']:>3d} {bv['value']:6.3f} "
              f"|                   {bp['epoch']:>3d} {bp['policy']:6.3f} {bp['kl']:6.3f}")

    PLOTS.mkdir(parents=True, exist_ok=True)
    stem = args.name or f"fit_{path.stem}"
    (PLOTS / f"{stem}.json").write_text(json.dumps({"dataset": str(path), "meta": meta, "args": vars(args),
                                                    "H": H, "floor": floor, "var_z": varz, "results": results}, indent=1))
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for r in results:
        ep = [c["epoch"] for c in r["curve"]]
        a1.plot(ep, [c["test_value"] for c in r["curve"]], marker=".", label=f"{r['arch']} ({r['params'] / 1e6:.2f}M)")
        a2.plot(ep, [c["test_policy"] for c in r["curve"]], marker=".", label=r["arch"])
    a1.axhline(floor, color="#999", ls="--", lw=1, label="constant per phase (floor-ish)")
    a2.axhline(H, color="#999", ls="--", lw=1, label="target entropy H (floor)")
    a1.set_title("held-out value MSE"); a2.set_title("held-out policy cross-entropy")
    for ax in (a1, a2):
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"fits on {path.stem}: {len(test[0])} held-out positions", fontsize=10)
    fig.tight_layout(); fig.savefig(PLOTS / f"{stem}.png", dpi=140)
    print("saved", PLOTS / f"{stem}.png", "and .json")
    if len(sizes) > 1:   # learning curve: best held-out metric vs number of training games
        fig2, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for spec in args.archs:
            rows = sorted([r for r in results if r["spec"] == spec], key=lambda r: r["train_games"])
            xs = [r["train_games"] for r in rows]
            name = re.sub(r" \d+ games$", "", rows[0]["arch"].split(" lr=")[0])
            b1.plot(xs, [r["best_value"]["value"] for r in rows], marker="o", label=name)
            b2.plot(xs, [r["best_policy"]["kl"] for r in rows], marker="o", label=name)
        b1.axhline(floor, color="#999", ls="--", lw=1, label="constant per phase")
        b1.set_title("best held-out value MSE vs training games"); b2.set_title("best held-out policy KL (CE - H) vs training games")
        for ax in (b1, b2):
            ax.set_xscale("log", base=2); ax.set_xticks(sizes); ax.set_xticklabels([str(x) for x in sizes])
            ax.set_xlabel("training games"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig2.tight_layout(); fig2.savefig(PLOTS / f"{stem}_curve.png", dpi=140)
        print("saved", PLOTS / f"{stem}_curve.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
