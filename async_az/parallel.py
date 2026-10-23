"""
Parallel strategy (step 7): how a set of learner ranks collectively hold one model and take
one step.

What varies between single-process, DDP, FSDP and tensor-parallel training is exactly this
object; what does not vary is the learner around it (``learner.py``): receive minibatches,
step, publish one canonical set of weights per version, write one checkpoint. ``Trainer`` is
built on ``wrap(net)`` and never knows the strategy; the optimizer is created from the wrapped
module's parameters, which is also what a sharded strategy needs.

The replay process is kept ignorant of ranks: a strategy says which ranks hold a replay pipe
(``holds_pipe``), every pipe holder is a consumer that gets its own minibatch per round. Data
parallel: every rank. Tensor parallel (later): one rank per model replica, which broadcasts the
batch inside its group.

Only the publisher writes to the parameter store and the checkpoint, and only it decides when
the run stops; ``agree`` carries that decision to every rank so no rank leaves a collective
early. The configured batch size is the global batch: ``local_batch`` is each consumer's share,
so one learner and N learners do the same arithmetic (N averaged sub-batch gradients equal the
full-batch gradient up to summation order) and the replay budget counts the same samples.

``Single`` is the trivial case of every method and the strategy of a world of one. ``DDP`` wraps
the net in ``DistributedDataParallel`` (gloo on CPU, nccl later: a backend string), broadcasts
rank 0's weights at wrap time and averages gradients inside ``backward``; the trainer is not
involved. The all-reduce time is inside ``backward``, invisible to the learner's sections; the
place to measure it without touching the trainer is DDP's communication hook, left as a hook
point in ``wrap``.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from agents.network import PolicyValueNet


class Strategy:
    name = "base"

    def __init__(self):
        self.rank, self.world, self.device = 0, 1, "cpu"
        self.net: PolicyValueNet | None = None     # the raw net (``wrap`` keeps the reference)

    # ---------------------------------------------------------------- lifecycle
    def setup(self, rank: int, world: int, device: str = "cpu", init: str | None = None) -> None:
        """Join the group. ``init`` is the rendezvous (unused by ``Single``)."""
        self.rank, self.world, self.device = rank, world, device

    def wrap(self, net: PolicyValueNet) -> torch.nn.Module:
        """The module ``Trainer`` is built on; the raw ``net`` stays the publisher's canonical copy."""
        self.net = net.to(self.device)
        return self.net

    def teardown(self) -> None:
        pass

    # ---------------------------------------------------------------- roles
    @property
    def holds_pipe(self) -> bool:
        """Whether this rank asks the replay process for its own minibatches."""
        return True

    @property
    def is_publisher(self) -> bool:
        return self.rank == 0

    def local_batch(self, batch_size: int) -> int:
        """This consumer's share of the global batch."""
        return batch_size

    def agree(self, flag: bool) -> bool:
        """The publisher's decision (stop or continue), the same on every rank after the call."""
        return flag

    def mean_over_ranks(self, values: dict[str, float]) -> dict[str, float]:
        """Numbers averaged over the ranks (losses: each rank saw its own sub-batch)."""
        return dict(values)

    # ---------------------------------------------------------------- weights
    def publish(self, store, version: int, **meta) -> None:
        """Write the canonical weights as ``version`` (publisher only)."""
        store.publish(self.net, version, **meta)

    def save(self, path: Path, trainer) -> None:
        """The model part of a checkpoint: weights and optimizer state under ``path``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.net.save(path / "net.pt")
        torch.save(trainer.state_dict(), path / "optimizer.pt")

    def load(self, path: Path, trainer) -> None:
        path = Path(path)
        self.net.load_state_dict(PolicyValueNet.load(path / "net.pt").state_dict())
        trainer.load_state_dict(torch.load(path / "optimizer.pt", weights_only=False))


class Single(Strategy):
    """One process, one model: every method is the trivial case."""
    name = "single"

    def setup(self, rank: int, world: int, device: str = "cpu", init: str | None = None) -> None:
        if world != 1:
            raise ValueError(f"strategy 'single' needs a world of one, got {world}")
        super().setup(rank, world, device, init)


class DDP(Strategy):
    """Data parallel: every rank holds the full model and a replay pipe; gradients are averaged
    in ``backward``. ``init`` is the rendezvous (``tcp://host:port``); ``timeout`` bounds every
    collective so a rank that hangs does not hold the others for gloo's default half hour."""
    name = "ddp"

    def __init__(self, backend: str = "gloo", timeout: float = 300.0):
        super().__init__()
        self.backend, self.timeout = backend, timeout
        self.module: DistributedDataParallel | None = None

    def setup(self, rank: int, world: int, device: str = "cpu", init: str | None = None) -> None:
        if init is None:
            raise ValueError("strategy 'ddp' needs a rendezvous address (init)")
        super().setup(rank, world, device, init)
        if device.startswith("cuda"):
            torch.cuda.set_device(torch.device(device).index or 0)   # nccl: collectives go to the current device
        dist.init_process_group(self.backend, init_method=init, rank=rank, world_size=world,
                                timeout=timedelta(seconds=self.timeout))

    def wrap(self, net: PolicyValueNet) -> torch.nn.Module:
        self.net = net.to(self.device)
        ids = [torch.device(self.device).index or 0] if self.device.startswith("cuda") else None
        self.module = DistributedDataParallel(self.net, device_ids=ids)   # broadcasts rank 0's weights
        # hook point: self.module.register_comm_hook(state, hook) to time and count the all-reduce
        return self.module

    def teardown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()

    def local_batch(self, batch_size: int) -> int:
        if batch_size % self.world:
            raise ValueError(f"batch_size {batch_size} is not divisible by {self.world} ranks")
        return batch_size // self.world

    def agree(self, flag: bool) -> bool:
        t = torch.tensor([int(flag)], device=self.device)     # collectives run on the group's device (nccl: GPU)
        dist.broadcast(t, src=0)
        return bool(t.item())

    def mean_over_ranks(self, values: dict[str, float]) -> dict[str, float]:
        keys = sorted(values)
        t = torch.tensor([float(values[k]) for k in keys], dtype=torch.float64, device=self.device)
        dist.all_reduce(t)
        return {k: v / self.world for k, v in zip(keys, t.tolist())}


STRATEGIES = {"single": Single, "ddp": DDP}


def make_strategy(name: str, **kw) -> Strategy:
    """``kw`` (backend, timeout) go to the strategies that take them."""
    try:
        cls = STRATEGIES[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}") from None
    return cls(**kw) if cls is DDP else cls()
