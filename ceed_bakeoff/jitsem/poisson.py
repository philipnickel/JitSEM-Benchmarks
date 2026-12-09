"""The Poisson problem on discontinuous functions, solved with jitsem's multigrid.

    cd ceed_bakeoff/jitsem
    pixi run --as-is mpiexec -n 4 python poisson.py --degrees 2 4 --cells 8 16

The problem is the one of M. Kronbichler's ``poisson_dg`` (his ``multigrid`` repository, the
program the comparison in ``ceed_bakeoff`` runs for deal.II), so that
both codes solve the same thing:

- the cube from -0.9 to 1 in each direction, in n x n x n equal hexahedra;
- -laplace(u) = f with f = 3 (3 pi)^2 s, where s = sin(3 pi x) sin(3 pi y) sin(3 pi z), and
  zero held on the whole boundary;
- functions of degree p on each cell, the symmetric interior penalty method, p + 1 Gauss
  points a direction on cells and faces;
- conjugate gradients from zero, preconditioned by one multigrid cycle, until the residual is
  ``TOLERANCE`` times the first one.

s would be the solution if it were held on the boundary, where it is not zero on three of the
six sides. ``poisson_dg`` is written as if it were (it prints the distance to s as "L2 error"),
but its load has no boundary terms, so what it solves is the problem above: its distance to s
does not fall as the mesh is refined (0.10245 on 10^3 cells of degree 2, 0.10082 on 20^3), and
jitsem with zero on the boundary gives the same two numbers to five digits (2026-12-03). That
distance, the L2 norm of u - s over the root of the cube's volume, is in each row as the check
that the codes solved the same thing.

Each code brings its own multigrid. jitsem's is ``linalg.multigrid`` applied in single
precision: the discontinuous space, the continuous functions of the same degree, then of half
the degree down to 1, where an algebraic multigrid solves. deal.II's goes from the continuous
functions to coarser meshes instead.

The measure is unknowns solved per second: the unknowns over the wall time of one solve, the
fastest of ``--repeats`` after one solve that is not timed. What is made once before a solve
(the operator, the multigrid, the load) is not in the time.
"""

import argparse
import gc
import json
from dataclasses import dataclass

import ufl
from jitsem.linalg import petsc
from mpi4py import MPI

import jitsem as jm
from jitsem import fem, linalg

#: The cube's corners, and the waves of the solution across a unit length (poisson_dg's).
LOWER, UPPER, WAVES = -0.9, 1.0, 3.0
#: The reduction of the residual a solve is taken to.
TOLERANCE = 1e-8
#: What the multigrid's smoother on the discontinuous space is built on.
SMOOTHERS = ("diagonal", "fast-diagonalization")


@dataclass
class Problem:
    """The problem on one mesh."""

    degree: int
    mesh: jm.mesh.Mesh
    space: jm.FunctionSpace
    #: The interior penalty form and its load, in UFL.
    form: ufl.Form
    load: ufl.Form
    #: The product of sines the source is made from (not the solution: the docstring above).
    sines: object

    @property
    def unknowns(self) -> int:
        return self.space.numDofs


def problem(degree: int, cells: int, comm=None) -> Problem:
    """The problem of ``degree`` on ``cells`` hexahedra per direction."""
    options = {} if comm is None else {"comm": comm}
    mesh = jm.Mesh.box((cells,) * 3, lower=(LOWER,) * 3, upper=(UPPER,) * 3, **options)
    V = jm.FunctionSpace(mesh, "DG", degree)  # noqa: N806
    u, v = jm.TrialFunction(V), jm.TestFunction(V)
    x = jm.SpatialCoordinate(mesh)
    k = WAVES * ufl.pi
    sines = ufl.sin(k * x[0]) * ufl.sin(k * x[1]) * ufl.sin(k * x[2])
    source = 3 * k**2 * sines
    # Gauss with p + 1 points a direction, on cells and on faces.
    rule = {"degree": 2 * degree + 1}
    dx, dS, ds = fem.dx(mesh, **rule), fem.dS(mesh, **rule), fem.ds(mesh, **rule)  # noqa: N806
    n = jm.FacetNormal(mesh)
    inside, edge = fem.face_penalty(V), fem.boundary_penalty(V)
    # Zero on the boundary: the boundary terms of the form have no counterpart in the load.
    jump, avg, grad, inner = ufl.jump, ufl.avg, ufl.grad, ufl.inner
    a = (
        inner(grad(u), grad(v)) * dx
        - inner(avg(grad(u)), jump(v, n)) * dS
        - inner(jump(u, n), avg(grad(v))) * dS
        + inside * inner(jump(u, n), jump(v, n)) * dS
        - inner(grad(u), n) * v * ds
        - u * inner(grad(v), n) * ds
        + edge * u * v * ds
    )
    return Problem(degree, mesh, V, a, source * v * dx, sines)


class Solver:
    """What is made once for the problem, and the solve that is timed."""

    def __init__(self, p: Problem, smoother: str = "diagonal") -> None:
        if smoother not in SMOOTHERS:
            raise ValueError(f"the smoother is one of {SMOOTHERS}, not {smoother!r}")
        self.problem = p
        self.operator = fem.operator(p.form)
        self.load = fem.assemble(p.load)
        on = linalg.fast_diagonalization(p.form) if smoother == "fast-diagonalization" else None
        self.preconditioner = linalg.single_precision(linalg.multigrid(p.form, smoother=on))
        self.solution = jm.Function(p.space)
        #: PETSc's solver: conjugate gradients on shells of the operator and the multigrid.
        self.ksp = petsc.ksp(
            self.operator,
            self.preconditioner,
            prefix="poisson_",
            options={
                "ksp_rtol": TOLERANCE,
                "ksp_converged_use_initial_residual_norm": None,
            },
        )

    def solve(self) -> int:
        """Conjugate gradients from zero to ``TOLERANCE`` times the first residual, by PETSc
        (the solver ``ksp``; its options are under ``poisson_``). The iterations taken."""
        self.solution.assign(0.0)
        self.ksp.solve(petsc.vec(self.load), petsc.vec(self.solution))
        return self.ksp.getIterationNumber()

    def distance(self) -> float:
        """The L2 norm of the solution less the product of sines, over the root of the cube's
        volume: what poisson_dg prints as its "L2 error"."""
        return fem.norm(self.solution - self.problem.sines) / (UPPER - LOWER) ** 1.5


def fastest(comm, repeats: int, action) -> float:
    """The shortest wall time of ``action`` over ``repeats`` runs, the slowest process counting."""
    best = float("inf")
    for _ in range(repeats):
        comm.Barrier()
        start = MPI.Wtime()
        action()
        best = min(best, comm.allreduce(MPI.Wtime() - start, op=MPI.MAX))
    return best


def measure(degree: int, cells: int, smoother: str, repeats: int, comm) -> dict:
    solver = Solver(problem(degree, cells, comm=comm), smoother)
    solver.solve()
    seconds = fastest(comm, repeats, solver.solve)
    unknowns = solver.problem.unknowns
    return {
        "code": "jitsem",
        "degree": degree,
        "cells": cells**3,
        "unknowns": unknowns,
        "ranks": comm.Get_size(),
        "smoother": smoother,
        "tolerance": TOLERANCE,
        "converged": solver.ksp.getConvergedReason() > 0,
        "iterations": solver.ksp.getIterationNumber(),
        "solve_seconds": seconds,
        "solve_rate": unknowns / seconds,
        "distance": solver.distance(),
    }


def line(row: dict) -> str:
    """One run as one line a program can read: ``ROW`` and the numbers as JSON."""
    return "ROW " + json.dumps(row)


def words(row: dict) -> str:
    return (
        f"p={row['degree']} {row['unknowns']:>9} unknowns  {row['iterations']:>3} steps  "
        f"{row['solve_seconds']:.4g} s  {row['solve_rate']:.4g} unknowns/s  "
        f"distance {row['distance']:.5f}  ({row['smoother']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--degrees", type=int, nargs="+", default=[2])
    parser.add_argument("--cells", type=int, nargs="+", default=[8], help="per direction")
    parser.add_argument("--smoother", choices=SMOOTHERS, default="diagonal")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--rows",
        action="store_true",
        help=("print each run as a line `ROW` and JSON, which ceed_bakeoff reads"),
    )
    arguments = parser.parse_args()
    comm = MPI.COMM_WORLD
    for degree in arguments.degrees:
        for cells in arguments.cells:
            row = measure(degree, cells, arguments.smoother, arguments.repeats, comm)
            # As in run.py: the case's mesh and operators are freed before the next is made.
            gc.collect()
            if comm.Get_rank() == 0:
                print(line(row) if arguments.rows else words(row), flush=True)


if __name__ == "__main__":
    main()
