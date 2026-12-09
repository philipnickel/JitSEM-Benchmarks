"""Run bake-off cases with several codes and add their rows to the machine's results.

    pixi run --as-is \\
        python ceed_bakeoff/run.py --machine m3pro \\
        --codes mfem mfem-ceed dealii fenicsx dolfinx-ukri \\
        --problem 5 --degree 3 --nodes 3e4

Several degrees and several sizes make a sweep: every size at every degree,
each with every code, the fastest of ``--repeats`` runs.

    ... --degree 1 2 3 4 5 6 --nodes 1e4 3e4 1e5 3e5 1e6 3e6 --repeats 3

Rows are written after each case, so a sweep that is stopped keeps what it has.
Timing runs are the owner's to start (README.md). plot.py draws the rows.
"""

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402


def line(name: str, row: dict) -> str:
    return (
        f"p={row['degree']} {name:10} {row['unknowns']:9d} unknowns  {row['iterations']:3d} steps  "
        f"{row['solve_rate']:.3e} unknowns/s in CG  "
        + (f"{row['apply_rate']:.3e} operator alone" if row["apply_rate"] else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", required=True, help="a file name in machines/")
    parser.add_argument("--codes", nargs="+", required=True, choices=list(harness.CODES))
    parser.add_argument("--problem", type=int, default=5, choices=range(1, 7))
    parser.add_argument(
        "--dg",
        action="store_true",
        help="the problem of that number on discontinuous functions: 1 (mass) or 3 (Laplace)",
    )
    parser.add_argument("--degree", type=int, nargs="+", default=[3])
    parser.add_argument(
        "--nodes",
        type=float,
        nargs="+",
        default=[3e4],
        help="about this many mesh nodes",
    )
    parser.add_argument("--repeats", type=int, default=3, help="runs per case; the fastest counts")
    parser.add_argument(
        "--processes",
        type=int,
        default=None,
        help="MPI processes of the runs, instead of the machine's (a scaling series)",
    )
    parser.add_argument("--dry", action="store_true", help="print the commands, run nothing")
    arguments = parser.parse_args()
    where = harness.machine(arguments.machine, processes=arguments.processes)
    table = harness.HERE / "results" / where.name / "rows.csv"
    for case in harness.cases(arguments.problem, arguments.degree, arguments.nodes, arguments.dg):
        rows = []
        for name in arguments.codes:
            try:
                programs = harness.CODES[name].programs(case, where, Path("<scratch>"))
            except NotImplementedError as reason:
                print(f"p={case.degree} {name:10} left out: {reason}")
                continue
            if arguments.dry:
                for program in programs:
                    print(shlex.join(where.command(program)))
                continue
            row = harness.measure(name, case, where, arguments.repeats)
            rows.append(row)
            print(line(name, row), flush=True)
        if rows:
            harness.append(rows, table)


if __name__ == "__main__":
    main()
