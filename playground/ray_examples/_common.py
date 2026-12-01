"""Small helpers shared by the lesson files. Nothing Ray-specific lives here.

Every lesson ends with

    run(EXAMPLES, EXERCISES)

which runs the examples, then the exercises, and prints a status line per exercise:

    [ok]    the exercise ran and its checks passed
    [todo]  still contains `raise NotImplementedError` (delete that line when you start)
    [fail]  your code ran but a check failed, or it raised

Command line (same for every lesson):

    python 01_tasks.py                 # examples + exercises
    python 01_tasks.py --examples      # examples only
    python 01_tasks.py --exercises     # exercises only
    python 01_tasks.py --only ex_2     # every function whose name contains "ex_2"

Note: remote functions and actors must not import this module. Ray workers are separate
processes and only see what is importable from their working directory.
"""

import argparse
import time
import traceback


def section(title):
    print(f"\n--- {title} " + "-" * max(0, 70 - len(title)))


def check(condition, message="check failed"):
    if not condition:
        raise AssertionError(message)


class timer:
    """`with timer("label"):` prints the wall time of the block."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
        print(f"  [{self.label}] {self.elapsed:.3f} s")


def run(examples, exercises):
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", action="store_true", help="run the examples only")
    parser.add_argument("--exercises", action="store_true", help="run the exercises only")
    parser.add_argument("--only", default=None, help="substring filter on function names")
    args = parser.parse_args()

    do_examples = not args.exercises or args.examples
    do_exercises = not args.examples or args.exercises

    def wanted(fn):
        return args.only is None or args.only in fn.__name__

    if do_examples:
        for fn in filter(wanted, examples):
            section(f"{fn.__name__}: {first_line(fn)}")
            fn()

    if do_exercises:
        results = []
        for fn in filter(wanted, exercises):
            section(f"{fn.__name__}: {first_line(fn)}")
            try:
                fn()
                results.append(("ok", fn.__name__, ""))
            except NotImplementedError:
                results.append(("todo", fn.__name__, ""))
            except AssertionError as e:
                results.append(("fail", fn.__name__, str(e)))
            except Exception as e:  # noqa: BLE001 - report anything the learner's code raises
                traceback.print_exc()
                results.append(("fail", fn.__name__, f"{type(e).__name__}: {e}"))
        if results:
            section("exercise summary")
            for status, name, detail in results:
                print(f"  [{status:4}] {name}" + (f"  ({detail})" if detail else ""))


def first_line(fn):
    return (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
