"""Asynchronous AlphaZero: actors, inference servers, replay buffer, trainer, controller.

Reference design: ``docs/async_architecture.md``. Step 1 (search as a coroutine) lives in
``agents/mcts.py``; this package starts at step 2, the protocol and transport.
"""
