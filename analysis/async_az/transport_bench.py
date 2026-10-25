"""
Raw transport ceilings, no game, no network: N producer processes send request-sized (16 Ultimate
states, ~17 KB pickled) or descriptor-sized (~40 B) messages to C consumers.

    --mode queue   one shared ``multiprocessing.Queue`` (what ``async_az.transport.MPTransport`` uses)
    --mode pipes   one ``Pipe`` per (producer, consumer) pair, single writer / single reader, the
                   consumer multiplexes with ``multiprocessing.connection.wait``
    --mode raw     the same pipes, ``send_bytes`` / ``recv_bytes_into`` of slot-sized messages
                   (transport step 3: no pickling, no allocation on the receiver)

    uv run python -m analysis.async_az.transport_bench --mode queue
    uv run python -m analysis.async_az.transport_bench --mode pipes

Finding (2026-10-19, 14-core Mac): the shared queue's write lock serialises the producers; its
rate falls from ~84k msgs/s (1 producer) to ~8k (8 producers) and tiny messages do not help.
Per-pair pipes have no shared lock: ~140-160k msgs/s with 8 producers and 2 consumers.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import time
from multiprocessing.connection import wait

import numpy as np


def q_producer(q, payload, stop):
    while not stop.is_set():
        q.put(payload)
    q.cancel_join_thread()  # exit without flushing the feeder buffer (join would deadlock)


def q_consumer(q, out, stop):
    n = 0
    while not stop.is_set():
        try:
            q.get(timeout=0.01); n += 1
        except Exception:
            pass
    out.put(n)


def p_producer(conns, payload, stop):
    i = 0
    while not stop.is_set():
        conns[i % len(conns)].send(payload); i += 1   # round-robin over consumers
    for c in conns:
        c.close()


def r_producer(conns, payload, stop):
    i = 0
    while not stop.is_set():
        conns[i % len(conns)].send_bytes(payload); i += 1
    for c in conns:
        c.close()


def r_consumer(conns, out, stop):
    buf, n = bytearray(1 << 16), 0
    while not stop.is_set():
        for c in wait(conns, timeout=0.01):
            try:
                c.recv_bytes_into(buf); n += 1
            except EOFError:
                conns.remove(c)
    out.put(n)


def p_consumer(conns, out, stop):
    n = 0
    while not stop.is_set():
        for c in wait(conns, timeout=0.01):
            try:
                c.recv(); n += 1
            except EOFError:
                conns.remove(c)
    out.put(n)


def run(mode, n_prod, n_cons, payload, secs=4.0):
    ctx = mp.get_context("spawn")
    out, stop = ctx.Queue(), ctx.Event()
    if mode == "queue":
        q = ctx.Queue(maxsize=256)
        ps = [ctx.Process(target=q_producer, args=(q, payload, stop)) for _ in range(n_prod)]
        cs = [ctx.Process(target=q_consumer, args=(q, out, stop)) for _ in range(n_cons)]
    else:
        pipes = [[ctx.Pipe(duplex=False) for _ in range(n_cons)] for _ in range(n_prod)]  # [p][c] = (r, w)
        prod, cons = (r_producer, r_consumer) if mode == "raw" else (p_producer, p_consumer)
        ps = [ctx.Process(target=prod, args=([w for _, w in pipes[p]], payload, stop)) for p in range(n_prod)]
        cs = [ctx.Process(target=cons, args=([pipes[p][c][0] for p in range(n_prod)], out, stop))
              for c in range(n_cons)]
    for p in cs + ps:
        p.start()
    time.sleep(1.0)  # warm up
    t0 = time.time()
    time.sleep(secs)
    stop.set()
    total = sum(out.get() for _ in cs)
    for p in ps + cs:
        p.join(5)
    for p in ps + cs:
        p.kill()
    return total / (time.time() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["queue", "pipes", "raw"], default="queue")
    ap.add_argument("--shapes", nargs="+", default=["1x1", "4x1", "8x1", "8x2"], help="producersxconsumers")
    args = ap.parse_args(argv)
    big = dict(obs=np.zeros((24, 5, 9, 9), np.float32), mask=np.zeros((24, 81), bool))   # Ultimate, G48 K2: 24 states
    small = dict(obs=np.zeros((24, 5, 9, 9), np.uint8), mask=np.zeros((24, 81), bool))    # the same as bytes (step 1)
    tiny = dict(slot=3, n=24, rid=12345)
    print(f"24-state request: float32 {len(pickle.dumps(big))} bytes, uint8 {len(pickle.dumps(small))} bytes; "
          f"descriptor: {len(pickle.dumps(tiny))} bytes")
    cases = [("float32 request", big), ("uint8 request", small), ("descriptor", tiny)]
    if args.mode == "raw":
        from async_az.payload import Payload
        p = Payload((5, 9, 9), 81, 24)                      # Ultimate, G48 K2
        cases = [("uint8 slot", bytes(p.request_bytes)), ("header", bytes(16))]
        print(f"raw 24-state request: {p.request_bytes} bytes; header: 16 bytes")
    for name, payload in cases:
        for shape in args.shapes:
            n_prod, n_cons = (int(x) for x in shape.split("x"))
            r = run(args.mode, n_prod, n_cons, payload)
            print(f"{args.mode:5s} {name:17s} producers={n_prod} consumers={n_cons}: {r:8.0f} msgs/s")


if __name__ == "__main__":
    main()
