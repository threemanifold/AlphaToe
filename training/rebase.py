"""
Start a new run from an existing run's replay window but with different weights.

    uv run python -m training.rebase checkpoints/uttt_9 --weights checkpoints/uttt_9/iter_080.pt --out checkpoints/uttt_10

Copies the source run's resume bundle (buffer, RNG states, metrics, iteration counter) into
``--out``, replaces the network weights with the given checkpoint and resets the optimizer
state (fresh AdamW moments for the new weights). Training then continues with
``uv run train <game> --run <out name> ...`` exactly as a resume would, from iteration
``<source iteration> + 1``. Use it to continue from the best checkpoint of a run rather than
its last one.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from agents.network import PolicyValueNet
from games import make_game
from training.trainer import Trainer


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="source run directory with resume.pt")
    ap.add_argument("--weights", required=True, help="checkpoint (.pt) whose weights to continue from")
    ap.add_argument("--out", required=True, help="new run directory (must not exist)")
    args = ap.parse_args(argv)
    src, out = Path(args.run_dir), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    bundle = torch.load(src / "resume.pt", map_location="cpu", weights_only=False)
    cfg = bundle["config"]
    net = PolicyValueNet.load(args.weights)
    if dict(net.config) != dict(PolicyValueNet.load(src / "latest.pt").config):
        raise SystemExit("architecture of --weights differs from the source run")
    trainer = Trainer(net, lr=cfg["lr"], weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
                      value_weight=cfg.get("value_weight", 1.0), seed=cfg["seed"])
    trainer.rng.bit_generator.state = bundle["trainer"]["rng"]          # keep the sampling stream
    bundle["net"] = net.state_dict()
    bundle["trainer"] = trainer.state_dict()                             # fresh optimizer moments
    bundle["config"]["run_name"] = out.name
    bundle["metrics"] = bundle["metrics"] + []                           # history kept; next iteration appends
    note = {"rebased_from": str(src), "weights": str(args.weights), "weights_iteration": getattr(net, "meta", {}).get("iteration"),
            "at_iteration": bundle["iteration"]}
    out.mkdir(parents=True)
    torch.save(bundle, out / "resume.pt")
    net.save(out / "latest.pt", **(getattr(net, "meta", {}) or {}))
    shutil.copy(src / "config.json", out / "config.json")
    (out / "metrics.json").write_text(json.dumps(bundle["metrics"], indent=1))
    (out / "rebase.json").write_text(json.dumps(note, indent=1))
    make_game(cfg["game"])  # sanity: game name valid
    print(f"{out}: window of {len(bundle['buffer']['z'])} positions from {src.name} at iteration {bundle['iteration']}, "
          f"weights from {args.weights} (iteration {note['weights_iteration']}), optimizer reset")


if __name__ == "__main__":
    main()
