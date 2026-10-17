"""
Export a trained MLP checkpoint for the web app (run from the repo root):

    uv run python webapp/tools/export_model.py checkpoints/uttt_6/iter_060.pt --game ultimate --out webapp/public/models/ultimate
    uv run python webapp/tools/export_model.py checkpoints/ttt/latest.pt --game tictactoe --out webapp/public/models/tictactoe

Writes <out>.json (manifest: game, layer shapes, byte offsets, metadata) and <out>.bin
(all weights as little-endian float32, in manifest order). Only plain MLPs (no norm /
residual / multi-layer heads) are supported, which is what the training runs use.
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
    ap.add_argument("--game", required=True, choices=["ultimate", "tictactoe"])
    ap.add_argument("--out", required=True, help="output stem (writes .json and .bin)")
    ap.add_argument("--name", default="AlphaToe")
    args = ap.parse_args()

    net = PolicyValueNet.load(args.checkpoint)
    cfg = net.config
    assert cfg.get("arch", "mlp") == "mlp" and not cfg.get("norm") and not cfg.get("residual") \
        and cfg.get("head_layers", 1) == 1, f"unsupported architecture for export: {cfg}"
    game = make_game(args.game)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    # trunk linears are trunk.<i>.weight for i in 1,3,5,... (Flatten at 0, ReLU in between)
    lin_idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("trunk.") and k.endswith(".weight")})
    layers, blob, offset = [], bytearray(), 0

    def put(name, arr):
        nonlocal offset
        b = arr.tobytes(); layers.append({"name": name, "shape": list(arr.shape), "offset": offset, "length": arr.size})
        blob.extend(b); offset += len(b)

    for i in lin_idx:
        put(f"trunk{i}.W", sd[f"trunk.{i}.weight"]); put(f"trunk{i}.b", sd[f"trunk.{i}.bias"])
    put("policy.W", sd["policy_head.weight"]); put("policy.b", sd["policy_head.bias"])
    put("value.W", sd["value_head.weight"]); put("value.b", sd["value_head.bias"])
    meta = getattr(net, "meta", {}) or {}
    manifest = {
        "name": args.name, "game": args.game, "arch": "mlp", "obs_shape": list(cfg["obs_shape"]),
        "action_size": cfg["action_size"], "hidden": cfg["hidden"], "n_layers": cfg["n_layers"],
        "n_params": int(net.n_params()), "dtype": "float32", "endian": "little", "tensors": layers,
        "source": {"checkpoint": str(args.checkpoint), "iteration": meta.get("iteration"),
                   "run": Path(args.checkpoint).parent.name},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=1))
    out.with_suffix(".bin").write_bytes(bytes(blob))
    print(f"{args.checkpoint} -> {out}.json/.bin  ({len(blob) / 1e6:.1f} MB, {net.describe()}, {net.n_params():,} params)")


if __name__ == "__main__":
    main()
