"""Time the bake-off problems on jitsem and on MFEM's partial assembly.

    cd ceed_bakeoff/jitsem
    pixi run --as-is python run.py --problems 1 3 --degrees 2 3 --unknowns 3e4
    pixi run --as-is mpiexec -n 4 python run.py ...

For each problem, degree and size it builds the operator, solves once without timing (kernels
are compiled and memory is touched there), then times ``--repeats`` solves of exactly
``--iterations`` conjugate gradient steps and keeps the fastest. The speed is unknowns times
iterations per second (the unknowns on the boundary counted, as MFEM's benchmark does). It
also times the operator alone.

What is printed is one block per run in the layout of libCEED's ``benchmarks`` logs, so that
its ``postprocess_table.py`` and ``postprocess_plot.py`` read it (the code is named in the
backend line); ``--csv`` writes the same numbers as a table.
"""

import argparse
import csv
import gc
import json
import platform
from pathlib import Path

# Beside this file: Python finds it when this is run as a script, the tests' conftest.py
# when it is imported.
import bps
from mpi4py import MPI


def cells_for(unknowns: float, degree: int, dg: bool = False) -> tuple[int, int, int]:
    """Cells per direction of the cube with about ``unknowns`` nodes of ``degree``.

    With ``dg`` the nodes are each cell's own: degree + 1 a direction.
    """
    if dg:
        n = max(1, round(unknowns ** (1.0 / 3.0) / (degree + 1)))
    else:
        n = max(1, round((unknowns ** (1.0 / 3.0) - 1.0) / degree))
    return (n, n, n)


def fastest(comm, repeats: int, action) -> float:
    """The shortest wall time of ``action`` over ``repeats`` runs, the slowest process counting."""
    best = float("inf")
    for _ in range(repeats):
        comm.Barrier()
        start = MPI.Wtime()
        action()
        best = min(best, comm.allreduce(MPI.Wtime() - start, op=MPI.MAX))
    return best


def measure(number, degree, cells, code, iterations, repeats, applications, comm, dg=False) -> dict:
    problem = bps.problem(number, degree, cells, comm=comm, dg=dg)
    side = bps.CODES[code](problem)
    side.solve(1)
    taken = []
    seconds = fastest(comm, repeats, lambda: taken.append(side.solve(iterations)))

    def apply_many():
        for _ in range(applications):
            side.apply()

    side.apply()
    per_application = fastest(comm, repeats, apply_many) / applications
    unknowns = problem.unknowns
    return {
        "problem": number,
        "code": code,
        "degree": degree,
        "points": problem.points,
        "cells": cells[0] * cells[1] * cells[2],
        "unknowns": unknowns,
        "ranks": comm.Get_size(),
        "iterations": taken[-1],
        "solve_seconds": seconds,
        "solve_rate": unknowns * taken[-1] / seconds,
        "apply_seconds": per_application,
        "apply_rate": unknowns / per_application,
    }


def block(row: dict) -> str:
    """One run in the layout of libCEED's logs (benchmarks/postprocess_base.py reads these)."""
    components = 3 if row["problem"] in bps.VECTOR else 1
    nodes = row["unknowns"] // components
    million = row["solve_rate"] / 1e6
    return "\n".join(
        [
            f"-- CEED Benchmark Problem {row['problem']} -- libCEED + PETSc --",
            f"    Hostname                                : {platform.node()}",
            f"    Total ranks                             : {row['ranks']}",
            f"    Ranks per compute node                  : {row['ranks']}",
            f"    libCEED Backend                         : /cpu/{row['code']}",
            "    libCEED Backend MemType                 : host",
            f"    Solution Order (P)                      : {row['degree'] + 1}",
            f"    Quadrature Order (Q)                    : {row['points']}",
            f"    Global nodes                            : {nodes}",
            f"    Local Elements                          : {row['cells'] // row['ranks']}",
            f"    DoF per node                            : {components}",
            f"    Total KSP Iterations                    : {row['iterations']}",
            f"    CG Solve Time                           : {row['solve_seconds']:.6g} sec",
            f"    DoFs/Sec in CG                          : {million:.6g} million",
            f"    Operator alone                          : {row['apply_rate'] / 1e6:.6g} million",
        ]
    )


def line(row: dict) -> str:
    """One run as one line a program can read: ``ROW`` and the numbers as JSON."""
    return "ROW " + json.dumps(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--problems", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--unknowns", type=float, nargs="+", default=[1e4], help="target sizes")
    parser.add_argument("--codes", nargs="+", default=list(bps.CODES), choices=list(bps.CODES))
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--applications", type=int, default=10)
    parser.add_argument(
        "--dg",
        action="store_true",
        help="the problems on discontinuous functions (1: mass, 3: Laplace by interior "
        "penalty), jitsem only",
    )
    parser.add_argument("--csv", type=Path, help="also write the numbers as a table here")
    parser.add_argument(
        "--rows",
        action="store_true",
        help="print each run as a line `ROW` and its numbers as JSON, not as a block: what "
        "ceed_bakeoff reads",
    )
    arguments = parser.parse_args()
    comm = MPI.COMM_WORLD
    rows = []
    for number in arguments.problems:
        for degree in arguments.degrees:
            for unknowns in arguments.unknowns:
                cells = cells_for(unknowns, degree, arguments.dg)
                for code in arguments.codes:
                    row = measure(
                        number,
                        degree,
                        cells,
                        code,
                        arguments.iterations,
                        arguments.repeats,
                        arguments.applications,
                        comm,
                        arguments.dg,
                    )
                    rows.append(row)
                    # The case's mesh, spaces and operators are dropped here; Python frees
                    # them when it next collects cycles, which it schedules by counting
                    # objects, not megabytes: say so now, before the next mesh is made.
                    gc.collect()
                    if comm.Get_rank() == 0:
                        print(line(row) if arguments.rows else block(row), flush=True)
    if arguments.csv and comm.Get_rank() == 0:
        with arguments.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
