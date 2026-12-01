"""
Export a trained checkpoint for the web app (run from the repo root):

    uv run python webapp/tools/export_model.py checkpoints/uttt_6/iter_060.pt --game ultimate --out webapp/public/models/ultimate
    uv run python webapp/tools/export_model.py checkpoints/ttt/latest.pt --game tictactoe --out webapp/public/models/tictactoe
    uv run python webapp/tools/export_model.py checkpoints/oth6_2/params/v005937.pt --game othello6 --out webapp/public/models/othello6

Writes <out>.json (manifest: game, architecture, tensor shapes, byte offsets, metadata) and
<out>.bin (all weights as little-endian float32, in manifest order). Two architectures:

* plain MLPs (no norm / residual / multi-layer heads), what the Ultimate runs use;
* the resnet (``ResNetPolicyValueNet``) with RMS or no norm, what the Othello runs use. Its
  tensors keep their PyTorch state-dict names; the manifest carries ``channels``, ``n_blocks``,
  ``norm``, ``eps`` (the RMSNorm epsilon) and ``head_relu``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agents.network import PolicyValueNet  # noqa: E402
from games import make_game  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--game", required=True, choices=["ultimate", "tictactoe", "othello6"])
    ap.add_argument("--out", required=True, help="output stem (writes .json and .bin)")
    ap.add_argument("--name", default="AlphaToe")
    args = ap.parse_args()

    net = PolicyValueNet.load(args.checkpoint)
    cfg = net.config
    game = make_game(args.game)
    assert tuple(cfg["obs_shape"]) == game.encode(game.initial_state()).shape, f"checkpoint is not for {args.game}"
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    layers, blob, offset = [], bytearray(), 0

    def put(name, arr):
        nonlocal offset
        b = arr.tobytes(); layers.append({"name": name, "shape": list(arr.shape), "offset": offset, "length": arr.size})
        blob.extend(b); offset += len(b)

    arch = cfg.get("arch", "mlp")
    if arch == "mlp":
        assert not cfg.get("norm") and not cfg.get("residual") and cfg.get("head_layers", 1) == 1, \
            f"unsupported architecture for export: {cfg}"
        # trunk linears are trunk.<i>.weight for i in 1,3,5,... (Flatten at 0, ReLU in between)
        lin_idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("trunk.") and k.endswith(".weight")})
        for i in lin_idx:
            put(f"trunk{i}.W", sd[f"trunk.{i}.weight"]); put(f"trunk{i}.b", sd[f"trunk.{i}.bias"])
        put("policy.W", sd["policy_head.weight"]); put("policy.b", sd["policy_head.bias"])
        put("value.W", sd["value_head.weight"]); put("value.b", sd["value_head.bias"])
        shape = {"hidden": cfg["hidden"], "n_layers": cfg["n_layers"]}
    elif arch == "resnet":
        assert cfg["norm"] in ("rms", "none"), f"unsupported resnet norm for export: {cfg['norm']}"
        for k, v in sd.items():
            put(k, v)
        eps = net.trunk[1].norm.eps if cfg["norm"] == "rms" else None
        shape = {"channels": cfg["channels"], "n_blocks": cfg["n_blocks"],
                 "value_hidden": cfg["value_hidden"], "norm": cfg["norm"], "head_relu": bool(cfg["head_relu"]),
                 # nn.RMSNorm(eps=None) uses the dtype's machine epsilon
                 "eps": float(np.finfo(np.float32).eps) if eps is None else float(eps)}
    else:
        raise SystemExit(f"unsupported architecture for export: {arch}")
    meta = getattr(net, "meta", {}) or {}
    manifest = {
        "name": args.name, "game": args.game, "arch": arch, "obs_shape": list(cfg["obs_shape"]),
        "action_size": cfg["action_size"], **shape,
        "n_params": int(net.n_params()), "dtype": "float32", "endian": "little", "tensors": layers,
        "source": {"checkpoint": str(args.checkpoint), "iteration": meta.get("iteration"), "version": meta.get("version"),
                   "run": _run_name(Path(args.checkpoint))},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1))
    out.with_suffix(".bin").write_bytes(bytes(blob))
    print(f"{args.checkpoint} -> {out}.json/.bin  ({len(blob) / 1e6:.1f} MB, {net.describe()}, {net.n_params():,} params)")


def _run_name(path: Path) -> str:
    """The run directory: the parent, or the grandparent for async runs' ``params/vNNNNNN.pt``."""
    return path.parent.parent.name if path.parent.name == "params" else path.parent.name


if __name__ == "__main__":
    main()
