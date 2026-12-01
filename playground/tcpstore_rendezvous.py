"""
The rendezvous behind ``init_process_group("...", init_method="tcp://ip:port")``, made explicit.

Rank 0 hosts a TCPStore, a tiny key-value server (set / get / wait). The other ranks connect
to the same host:port, every rank leaves its name, and all of them wait until the names are
complete. Then the same store seeds the process group: each rank publishes the address it
listens on, reads the others', and gloo opens direct rank-to-rank connections. From there on
the store sits idle: the all_reduce at the end runs over those connections and has no
coordinator (every rank ends with the same sum; rank 0 did nothing special for it).

In the AlphaZero code this is what the Ray runtime's ``Role.rendezvous()`` provides the
address for: the port is picked on the node where rank 0 will listen (step 6 of
``docs/ray_plan.md``).

    uv run python playground/ray_examples/14_tcpstore_rendezvous.py [world]

Things to try: start the ranks a few seconds apart (``time.sleep(rank * 2)`` at the top of
``rank_main``) and watch the wait; pass ``world=1``; make a rank skip ``store.set`` and see
the timeout fire.
"""
import datetime
import multiprocessing as mp
import socket
import sys

import torch
import torch.distributed as dist


def rank_main(rank: int, world: int, port: int) -> None:
    store = dist.TCPStore("127.0.0.1", port, world, is_master=(rank == 0),
                          timeout=datetime.timedelta(seconds=30))
    store.set(f"rank{rank}", f"hello from rank {rank} (pid {mp.current_process().pid})")
    store.wait([f"rank{r}" for r in range(world)])                 # until everyone has registered
    if rank == 0:
        for r in range(world):
            print("store holds:", store.get(f"rank{r}").decode(), flush=True)

    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    x = torch.ones(1) * (rank + 1)
    dist.all_reduce(x)                                               # 1 + 2 + ... + world, on every rank
    print(f"rank {rank}: all_reduce -> {x.item():.0f}", flush=True)
    dist.destroy_process_group()


def main(world: int = 3) -> None:
    with socket.socket() as s:                                       # a free port, where rank 0 will listen
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    print(f"rendezvous tcp://127.0.0.1:{port}, world {world}")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=rank_main, args=(r, world, port)) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
