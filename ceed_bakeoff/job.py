"""Run one bake-off case with one code and write its row as a file: a job of the Snakefile.

    pixi run --as-is \\
        python ceed_bakeoff/job.py --machine tigerlake \\
        --code jitsem --problem 1 --degree 4 --nodes 1e5 --out row.json

The row is the harness's (`harness.measure`) with three things more, so that a
row read alone says what it is of: for jitsem the JitSEM commit it was built from (another
code's row does not depend on jitsem and is kept across its commits, so it
names none), when it was measured, and how
busy the machine was just before (`busy_before`): the one-at-a-time rule of the
Snakefile holds its own jobs apart, not what else runs on the machine.
Timing runs are the owner's to start (README.md).
"""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402

#: The variables by which numerical libraries take their number of threads: the
#: ones the environment sets to 1 (pixi.toml).
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def one_thread_per_process(environment=os.environ) -> None:
    """Every MPI process of the programs started from here runs on one thread.

    The environment says so already, but Snakemake sets these variables to a
    rule's `threads` in the shell of its job, and a case's threads are the
    machine's MPI processes: without this every process would start as many
    threads as there are processes (found 2026-12-05: on four processes
    jitsem's rate in conjugate gradients was up to half of what it is, and
    libCEED's program on PETSc lost a third; MFEM's did not change).
    """
    for name in THREADS:
        environment[name] = "1"


#: Seconds over which the machine's load is taken before a case.
WATCH = 0.5


def busy(seconds: float = WATCH) -> float:
    """Per cent of the machine's processors in use over the next ``seconds``.

    An idle machine gives 1 or 2. On eight processors, 12.5 is one of them busy.
    """
    import psutil

    return psutil.cpu_percent(interval=seconds)


def row(name: str, case: harness.Case, where: harness.Machine, repeats: int) -> dict:
    """The row of ``case`` with the code ``name``: measured, with the commit and the time."""
    temperature, cooled = harness.cool(where.cool_below)
    before = busy()
    measured = harness.measure(name, case, where, repeats)
    now = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    return {
        **measured,
        "jitsem_commit": harness.commit() if name == "jitsem" else "",
        "measured": now.isoformat(),
        "busy_before": round(before, 1),
        "temperature_before": temperature,
        "cooled_seconds": cooled,
    }


def main(words: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", required=True, help="a file name in machines/")
    parser.add_argument("--code", required=True, choices=list(harness.CODES))
    parser.add_argument("--problem", type=int, required=True, choices=range(1, 7))
    parser.add_argument("--dg", action="store_true", help="on discontinuous functions")
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--nodes", type=float, required=True, help="about this many mesh nodes")
    parser.add_argument("--repeats", type=int, default=3, help="runs; the fastest counts")
    parser.add_argument("--out", type=Path, required=True, help="the file of the row (JSON)")
    arguments = parser.parse_args(words)
    where = harness.machine(arguments.machine)
    case = harness.Case(arguments.problem, arguments.degree, arguments.nodes, arguments.dg)
    one_thread_per_process()
    found = row(arguments.code, case, where, arguments.repeats)
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(found, indent=1) + "\n")


if __name__ == "__main__":
    main()
