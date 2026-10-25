"""Step 4: controller bookkeeping."""
from async_az.controller import Controller, ControllerConfig


def test_training_budget_follows_generation():
    c = Controller(ControllerConfig(replay_ratio=2.0, batch_size=10))
    assert not c.trainer_may_step()
    c.on_generated(25)                      # owed 50 samples = 5 batches
    assert c.steps_available() == 5
    c.on_consumed(45)
    assert c.steps_available() == 0 and not c.trainer_may_step()
    c.on_generated(5)                       # owed 60 - 45 = 15 -> 1 batch
    assert c.steps_available() == 1


def test_generation_bound():
    c = Controller(ControllerConfig(replay_ratio=1.0, batch_size=1, max_version_lag=1))
    c.on_published(5)
    assert c.actor_may_generate(5) and c.actor_may_generate(4) and not c.actor_may_generate(3)
    free = Controller(ControllerConfig(replay_ratio=1.0, batch_size=1))
    free.on_published(100)
    assert free.actor_may_generate(0)


def test_sync_steps_is_the_serial_formula():
    assert Controller.sync_steps(1000, 0.5, 100, min_steps=2) == 5
    assert Controller.sync_steps(10, 0.5, 100, min_steps=2) == 2
    assert Controller.sync_steps(10, 0.5, 100, min_steps=2, steps=7) == 7
