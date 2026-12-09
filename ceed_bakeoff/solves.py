"""Poisson on discontinuous functions, solved with each code's multigrid: one row per code.

    pixi run --as-is \\
        python ceed_bakeoff/solves.py --machine m3pro \\
        --codes dealii jitsem --degree 2 4 --unknowns 3e4 3e5

The bake-off problems time a fixed number of conjugate gradient steps without a
preconditioner. This times a solve: conjugate gradients from zero, preconditioned by one
cycle of the code's own multigrid, until the residual is ``TOLERANCE`` times the first one.
The problem is the one of M. Kronbichler's ``poisson_dg`` (README.md, "A solve with
multigrid"); the measure is unknowns solved per second, the unknowns over the wall time of
one solve.

Rows go to ``results/<machine>/solves.csv``, after each case. ``--dry`` prints the commands
and runs nothing. Timing runs are the owner's to start (README.md).
"""

import argparse
import itertools
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass

# Beside this file: Python finds it when this is run as a script, the tests' conftest.py
# when it is imported.
import harness

#: jitsem's multigrid Poisson program (jitsem/poisson.py beside this file), started as a script.
JITSEM_SCRIPT = harness.HERE / "jitsem" / "poisson.py"

#: The columns of a row, in the order they are written.
COLUMNS = (
    "machine",
    "code",
    "version",
    "space",
    "degree",
    "cells",
    "unknowns",
    "processes",
    "repeats",
    "tolerance",
    "iterations",
    "solve_seconds",
    "solve_rate",
    "distance",
    "differs",
)

#: The reduction of the residual a solve is taken to.
TOLERANCE = 1e-8
#: Cells per direction poisson_dg can be given (its table ``sizes``): a small odd number
#: of cells, halved a few times, so that its multigrid has coarser meshes to go to.
CELLS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    32,
    40,
    48,
    56,
    64,
    80,
    96,
    112,
    128,
)
#: The degrees poisson_dg is compiled for (``minimal_degree``, ``maximal_degree``).
DEALII_DEGREES = range(1, 10)
#: Solves a program times, the fastest counting: poisson_dg takes four at least.
SOLVES = 4


@dataclass(frozen=True)
class Case:
    """The problem of ``degree`` on about ``size`` unknowns.

    The cube has ``cells`` cells per direction, the number poisson_dg can be given that
    comes nearest; every code solves on that mesh.
    """

    degree: int
    size: float

    @property
    def cells(self) -> int:
        wanted = self.size ** (1.0 / 3.0) / (self.degree + 1)
        return min(CELLS, key=lambda n: abs(n - wanted))

    @property
    def unknowns(self) -> int:
        """Each cell's own nodes, degree + 1 a direction."""
        return (self.cells * (self.degree + 1)) ** 3


# A code's two functions, as in harness.py: `programs(case)` gives the program to start as
# a list of words, `row(output, case)` reads what it printed into the columns it decides.


def jitsem_program(case: Case) -> list[str]:
    return [
        sys.executable,
        str(JITSEM_SCRIPT),
        *("--degrees", str(case.degree)),
        *("--cells", str(case.cells)),
        *("--repeats", str(SOLVES)),
        "--rows",
    ]


def jitsem_row(output: str, case: Case) -> dict:
    """The row of jitsem's script, which prints ``ROW`` and its numbers as JSON on one line."""
    lines = [line for line in output.splitlines() if line.startswith("ROW ")]
    if len(lines) != 1:
        raise ValueError(f"expected one ROW line, found {len(lines)}")
    row = json.loads(lines[0][4:])
    if not row["converged"]:
        raise ValueError(f"jitsem did not reach {row['tolerance']} in {row['iterations']} steps")
    names = (
        "cells",
        "unknowns",
        "tolerance",
        "iterations",
        "solve_seconds",
        "solve_rate",
    )
    return {name: row[name] for name in (*names, "distance")}


def dealii_program(case: Case) -> list[str]:
    """poisson_dg on the case's mesh alone.

    Its arguments: degree, the smallest and the largest size in unknowns (it solves on every
    mesh of its table between them: here one), solves to time, smoothing steps before and
    after (3 and 3, its own), ``square`` for the cube, the tolerance.
    """
    if case.degree not in DEALII_DEGREES:
        raise NotImplementedError(
            f"dealii-dg-poisson is compiled for degrees {DEALII_DEGREES[0]} to {DEALII_DEGREES[-1]}"
        )
    size = str(case.unknowns)
    return [
        "dealii-dg-poisson",
        str(case.degree),
        size,
        size,
        str(SOLVES),
        *("3", "3"),
        "square",
        str(TOLERANCE),
    ]


DEALII_TIME = re.compile(r"^Best timings for ndof = (\d+) .* cg-mg (\S+)\s*$", re.MULTILINE)
DEALII_ERROR = re.compile(r"^L2 error with ndof = (\d+)\s+(\S+)\s*$", re.MULTILINE)


def dealii_row(output: str, case: Case) -> dict:
    """The row of poisson_dg: its fastest solve, its distance to the product of sines (which
    it prints as "L2 error"; README.md), and the steps from its table.

    The steps are the program's own figure, the steps the measured reduction per step needs
    for the tolerance: not a whole number.
    """
    times, errors = DEALII_TIME.findall(output), DEALII_ERROR.findall(output)
    if len(times) != 1 or len(errors) != 1:
        raise ValueError(f"expected one mesh in the output, found {len(times)}")
    unknowns, seconds = int(times[0][0]), float(times[0][1])
    return {
        "cells": unknowns // (case.degree + 1) ** 3,
        "unknowns": unknowns,
        "tolerance": TOLERANCE,
        "iterations": dealii_steps(output),
        "solve_seconds": seconds,
        "solve_rate": unknowns / seconds,
        "distance": float(errors[0][1]),
    }


def dealii_steps(output: str) -> float:
    """``cg_its`` of the table poisson_dg ends with (one row: one mesh)."""
    lines = output.splitlines()
    heads = [i for i, line in enumerate(lines) if "cg_its" in line.split()]
    if len(heads) != 1:
        raise ValueError(f"expected one table with cg_its, found {len(heads)}")
    names, values = lines[heads[0]].split(), lines[heads[0] + 1].split()
    # The row has one entry more than the header: a rate beside cg_L2error, `-` with one
    # mesh. cg_its comes after it, so it is counted from the end.
    if len(values) != len(names) + 1:
        raise ValueError("the table's row does not have its header's columns and one rate")
    return float(values[names.index("cg_its") - len(names)])


@dataclass(frozen=True)
class Code:
    #: The conda package whose version and build the row records.
    package: str
    program: object
    row: object
    #: The code's multigrid, and what its program does differently from the problem as stated.
    differs: str


CODES = {
    "dealii": Code(
        "multigrid-dealii",
        dealii_program,
        dealii_row,
        "multigrid in single precision: the discontinuous space, the continuous one of the "
        "same degree, then coarser meshes; a Chebyshev smoother of 3 steps; a Hermite-like "
        "basis; the steps are the program's figure from the reduction per step; its own timing",
    ),
    "jitsem": Code(
        "jitsem",
        jitsem_program,
        jitsem_row,
        "multigrid in single precision: the discontinuous space, the continuous one of the "
        "same degree, then of half the degree down to 1, then algebraic multigrid; the time is "
        "a solve of a PETSc KSP made once",
    ),
}


def cases(degrees: list[int], sizes: list[float]) -> list[Case]:
    """Every size at every degree, small sizes first within a degree."""
    return [
        Case(degree, size) for degree, size in itertools.product(sorted(degrees), sorted(sizes))
    ]


def measure(name: str, case: Case, where: harness.Machine, repeats: int = 1, run=subprocess.run):
    """Run ``case`` with the code ``name`` on the machine ``where``: its row.

    The program is run ``repeats`` times and the row is the run with the fastest solve.
    """
    code = CODES[name]
    runs = []
    for _ in range(repeats):
        done = run(where.command(code.program(case)), capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"{name} stopped with {done.returncode}:\n{done.stderr[-2000:]}")
        runs.append(code.row(done.stdout, case))
    built = harness.version(code.package)
    if name == "jitsem" and harness.commit():
        # Built from JitSEM's source, so the package's version says nothing: the commit does.
        built = f"{built} at {harness.commit()}"
    return {
        "machine": where.name,
        "code": name,
        "version": built,
        "space": "dg",
        "degree": case.degree,
        "processes": where.processes,
        "repeats": repeats,
        "differs": code.differs,
        **min(runs, key=lambda numbers: numbers["solve_seconds"]),
    }


def line(name: str, row: dict) -> str:
    return (
        f"p={row['degree']} {name:8} {row['unknowns']:9d} unknowns  "
        f"{row['iterations']:5.1f} steps  {row['solve_seconds']:.3e} s  "
        f"{row['solve_rate']:.3e} unknowns/s  distance {row['distance']:.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--machine", required=True, help="a file name in machines/")
    parser.add_argument("--codes", nargs="+", required=True, choices=list(CODES))
    parser.add_argument("--degree", type=int, nargs="+", default=[2])
    parser.add_argument(
        "--unknowns",
        type=float,
        nargs="+",
        default=[3e4],
        help="about this many unknowns",
    )
    parser.add_argument("--repeats", type=int, default=1, help="runs per case; the fastest counts")
    parser.add_argument(
        "--processes",
        type=int,
        default=None,
        help="MPI processes of the runs, instead of the machine's (a scaling series)",
    )
    parser.add_argument("--dry", action="store_true", help="print the commands, run nothing")
    arguments = parser.parse_args()
    where = harness.machine(arguments.machine, processes=arguments.processes)
    table = harness.HERE / "results" / where.name / "solves.csv"
    for case in cases(arguments.degree, arguments.unknowns):
        rows = []
        for name in arguments.codes:
            try:
                program = CODES[name].program(case)
            except NotImplementedError as reason:
                print(f"p={case.degree} {name:8} left out: {reason}")
                continue
            if arguments.dry:
                print(shlex.join(where.command(program)))
                continue
            row = measure(name, case, where, arguments.repeats)
            rows.append(row)
            print(line(name, row), flush=True)
        if rows:
            harness.append(rows, table, COLUMNS)


if __name__ == "__main__":
    main()
