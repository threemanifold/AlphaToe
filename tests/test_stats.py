"""Stats: declared sections and counters, exclusive nesting, open sections in snapshots."""
import pytest

from async_az.stats import Stats


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_sections_are_exclusive_and_partition_total():
    c = FakeClock()
    st = Stats(sections=("io", "eval"), counters=("rounds",), clock=c)
    with st.run():
        with st.time("io"):
            c.t += 1.0
            with st.time("eval"):
                c.t += 3.0
            c.t += 0.5
        c.t += 2.0                      # untimed remainder
        st.count("rounds")
    assert st.t_io == 1.5 and st.t_eval == 3.0 and st.t_total == 6.5 and st.rounds == 1
    assert st.t_total - st.t_io - st.t_eval == 2.0


def test_snapshot_includes_open_section_and_run():
    c = FakeClock()
    st = Stats(sections=("wait",), counters=("batches",), clock=c)
    with st.run():
        c.t += 1.0
        with st.time("wait"):
            c.t += 4.0
            d = st.snapshot()
            assert d == {"batches": 0, "t_wait": 4.0, "t_total": 5.0}
        c.t += 1.0
    assert st.snapshot() == {"batches": 0, "t_wait": 4.0, "t_total": 6.0}
    assert st.t_wait == 4.0                 # closing the section did not double count


def test_rename_books_under_the_new_name_and_resets():
    c = FakeClock()
    st = Stats(sections=("io", "idle"), clock=c)
    with st.time("io") as sec:
        c.t += 2.0
        sec.rename("idle")
    with st.time("io"):
        c.t += 1.0
    assert st.t_idle == 2.0 and st.t_io == 1.0
    with pytest.raises(KeyError):
        with st.time("io") as sec:
            sec.rename("nope")


def test_declared_columns_always_present_and_run_repeats():
    c = FakeClock()
    st = Stats(sections=("a", "b"), counters=("n",), clock=c)
    assert st.snapshot() == {"n": 0, "t_a": 0.0, "t_b": 0.0, "t_total": 0.0}
    for _ in range(3):
        with st.run():
            c.t += 1.0
    assert st.t_total == 3.0
    with pytest.raises(AttributeError):
        st.t_nope
    with pytest.raises(KeyError):
        st.time("nope")


def test_reentry_is_an_error():
    st = Stats(sections=("a",))
    with pytest.raises(RuntimeError):
        with st.time("a"):
            with st.time("a"):
                pass
    with pytest.raises(RuntimeError):
        with st.run():
            with st.run():
                pass


def test_snapshot_with_nested_open_sections_does_not_double_count():
    c = FakeClock()
    st = Stats(sections=("io", "eval"), clock=c)
    with st.run():
        with st.time("io"):
            c.t += 1.0
            with st.time("eval"):
                c.t += 2.0
                d = st.snapshot()
            c.t += 0.5
    assert d["t_io"] == 1.0 and d["t_eval"] == 2.0 and d["t_total"] == 3.0
    assert st.t_io == 1.5 and st.t_eval == 2.0 and st.t_total == 3.5


def test_state_books_time_only_while_on_and_overlaps_sections():
    c = FakeClock()
    st = Stats(sections=("sample",), states=("braked",), clock=c)
    with st.run():
        st.state("braked", False); c.t += 1.0
        st.state("braked", True); c.t += 1.0
        with st.time("sample"):
            c.t += 2.0                       # inside the state: not subtracted from it
        st.state("braked", True); c.t += 1.0  # no edge: nothing happens
        d = st.snapshot()
        st.state("braked", False); c.t += 1.0
    assert d["on_braked"] == 4.0 and st.on_braked == 4.0
    assert st.t_sample == 2.0 and st.t_total == 6.0
    assert st.snapshot()["on_braked"] == 4.0


def test_shift_moves_booked_seconds_between_sections():
    c = FakeClock()
    st = Stats(sections=("io", "wait"), clock=c)
    with st.time("io"):
        c.t += 3.0
    st.shift("io", "wait", 1.25)
    assert st.t_io == 1.75 and st.t_wait == 1.25 and st.t_total == 0.0
    with pytest.raises(KeyError):
        st.shift("io", "eval", 0.1)
