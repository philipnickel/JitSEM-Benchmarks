"""Poisson on discontinuous functions, solved with each framework's own multigrid: the problem
of M. Kronbichler's ``poisson_dg`` (kronbichler/multigrid, ``dealii-dg-poisson``) on its default
mesh, the doubling one.

A driver here makes the problem once and times its solve: the seconds of the fastest of several
solves, ``iterations`` and ``distance`` saying what that solve did. What is made once before a
solve (the operator, the multigrid, the load) is not in the time.

The problem, as ``poisson_dg`` has it:

- at size ``level`` (``common.ladder``, ``by3``): the cube from -1 to 1 refined ``level // 3``
  times, its first ``level % 3`` directions twice as long (-1 to 3) with twice the cells:
  ``2**level`` equal cubes;
- -laplace(u) = f, f = 3 (3 pi)^2 s, s = sin(3 pi x) sin(3 pi y) sin(3 pi z), zero on the whole
  boundary, imposed by the penalty; s is the solution (it is zero there);
- functions of degree p on each cell on Gauss-Lobatto nodes, the symmetric interior penalty
  method, p + 1 Gauss points per direction on cells and faces, the penalty (p + 1)^2 / h on a
  face between cells and twice that on the boundary;
- conjugate gradients from zero, preconditioned by one V-cycle of the framework's multigrid,
  until the residual is ``tolerance`` times the first.

``distance`` is the L2 norm of u - s over the root of the domain's volume: the check that the
frameworks solved the same problem.
"""

import json
import math
import os
import re
from importlib import metadata
from pathlib import Path

import ufl
from jitsem.forms import evaluator
from jitsem.linalg import petsc

import jitsem as jm
from common import ladder
from drivers.program import start, version
from jitsem import fem, linalg

#: The corners of the cube the mesh starts from, and the waves of s across a unit length.
LOWER, UPPER, WAVES = -1.0, 1.0, 3.0


def domain(level: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """The cells per direction and the upper corner at ``level`` (the lower is ``LOWER``)."""
    shape = ladder(level, "by3")
    upper = tuple(UPPER + (UPPER - LOWER) * (d < level % 3) for d in range(3))
    return shape, upper


class Jitsem:
    """The problem on jitsem: ``linalg.multigrid`` in single precision, the discontinuous space,
    the continuous one of the same degree, then of half the degree down to 1 (on the same mesh),
    where PETSc's algebraic multigrid solves; conjugate gradients by PETSc."""

    differs = (
        "multigrid in single precision: the discontinuous space, the continuous one of the "
        "same degree, then of half the degree down to 1 on the same mesh, then algebraic "
        "multigrid; a Chebyshev smoother on the diagonal"
    )

    def __init__(self, spec, device: str, precision: str, tolerance: float) -> None:
        from drivers.jitsem import DEVICES

        if device not in DEVICES:
            raise SystemExit(f"jitsem has no device {device!r}: there are {', '.join(DEVICES)}")
        evaluator.use(DEVICES[device])
        self.version = metadata.version("jitsem")
        degree = spec.degree
        shape, upper = domain(spec.level)
        self.volume = math.prod(top - LOWER for top in upper)
        mesh = jm.Mesh.box(shape, lower=(LOWER,) * 3, upper=upper)
        space = jm.FunctionSpace(mesh, "DG", degree)
        u, v = jm.TrialFunction(space), jm.TestFunction(space)
        x = jm.SpatialCoordinate(mesh)
        k = WAVES * ufl.pi
        self.sines = ufl.sin(k * x[0]) * ufl.sin(k * x[1]) * ufl.sin(k * x[2])
        rule = {"degree": 2 * degree + 1}
        dx, dS, ds = fem.dx(mesh, **rule), fem.dS(mesh, **rule), fem.ds(mesh, **rule)  # noqa: N806
        normal = jm.FacetNormal(mesh)
        jump, avg, grad, inner = ufl.jump, ufl.avg, ufl.grad, ufl.inner
        a = (
            inner(grad(u), grad(v)) * dx
            - inner(avg(grad(u)), jump(v, normal)) * dS
            - inner(jump(u, normal), avg(grad(v))) * dS
            + fem.face_penalty(space) * inner(jump(u, normal), jump(v, normal)) * dS
            - inner(grad(u), normal) * v * ds
            - u * inner(grad(v), normal) * ds
            + fem.boundary_penalty(space) * u * v * ds
        )
        self.operator = fem.operator(a)
        self.load = fem.assemble(3 * k**2 * self.sines * v * dx)
        self.preconditioner = linalg.single_precision(linalg.multigrid(a))
        self.solution = jm.Function(space)
        self.ksp = petsc.ksp(
            self.operator,
            self.preconditioner,
            prefix="poisson_",
            options={
                "ksp_rtol": tolerance,
                "ksp_converged_use_initial_residual_norm": None,
            },
        )
        self.unknowns = space.numDofs
        self.cells = math.prod(shape)

    def solve(self) -> None:
        """Conjugate gradients from zero to the tolerance."""
        self.solution.assign(0.0)
        self.ksp.solve(petsc.vec(self.load), petsc.vec(self.solution))

    def finish(self) -> None:
        """What the last solve did: ``iterations``, ``distance``."""
        if self.ksp.getConvergedReason() <= 0:
            raise RuntimeError(f"jitsem's solve did not converge: {self.ksp.getConvergedReason()}")
        self.iterations = float(self.ksp.getIterationNumber())
        self.distance = fem.norm(self.solution - self.sines) / math.sqrt(self.volume)


class Dealii:
    """The problem on deal.II: ``poisson_dg`` itself, on ``ranks`` processes."""

    differs = (
        "multigrid in single precision: the discontinuous space, the continuous one of the "
        "same degree, then coarser meshes; Chebyshev smoothers of 3 steps; the steps are the "
        "program's figure from the reduction per step, not a whole number; its own timing, the "
        "fastest of its solves"
    )

    TIME = re.compile(r"^Best timings for ndof = (\d+) .* cg-mg (\S+)\s*$", re.MULTILINE)
    ERROR = re.compile(r"^L2 error with ndof = (\d+)\s+(\S+)\s*$", re.MULTILINE)

    def __init__(self, spec, device: str, precision: str, tolerance: float, ranks: int) -> None:
        if device != "cpu":
            raise SystemExit(f"poisson_dg runs on the cpu, not {device!r}")
        if not 1 <= spec.degree <= 9:
            raise SystemExit("poisson_dg is compiled for degrees 1 to 9")
        self.spec, self.tolerance, self.ranks = spec, tolerance, ranks
        self.cells = 2**spec.level
        self.unknowns = self.cells * (spec.degree + 1) ** 3
        self.version = version("multigrid-dealii") + f", dealii {version('dealii')}"

    def measure(self, repeats: int) -> float:
        """The program once, on its doubling mesh at this size alone: the fastest of its
        ``max(4, repeats)`` solves."""
        size = str(self.unknowns)
        out = start(
            self.ranks,
            [
                "dealii-dg-poisson",
                str(self.spec.degree),
                *(size, size),
                str(repeats),
                *("3", "3"),
                "doubling",
                str(self.tolerance),
            ],
        )
        times, errors = self.TIME.findall(out), self.ERROR.findall(out)
        if len(times) != 1 or len(errors) != 1:
            raise RuntimeError(f"poisson_dg solved on {len(times)} meshes:\n{out[-2000:]}")
        self.unknowns, seconds = int(times[0][0]), float(times[0][1])
        self.distance = float(errors[0][1])
        self.iterations = steps(out)
        return seconds


def steps(output: str) -> float:
    """``cg_its`` of the table ``poisson_dg`` ends with: the steps its measured reduction per
    step needs for the tolerance."""
    lines = output.splitlines()
    heads = [i for i, line in enumerate(lines) if "cg_its" in line.split()]
    if len(heads) != 1:
        raise RuntimeError(f"expected one table with cg_its, found {len(heads)}")
    names, values = lines[heads[0]].split(), lines[heads[0] + 1].split()
    # The row has one entry more than the header (a rate beside cg_L2error): count from the end.
    return float(values[names.index("cg_its") - len(names)])


class Exadg:
    """The problem on ExaDG: its Poisson solver on its "sine" problem, which our patch
    (recipes/exadg/poisson-dg.patch) puts on this mesh with zero on the boundary;
    ``exadg-poisson-sine`` on ``ranks`` processes."""

    differs = (
        "ExaDG's own solver: conjugate gradients with its hybrid multigrid (cphMG: the "
        "discontinuous space, the continuous one, degrees halved, then coarser meshes) in "
        "single precision, Chebyshev smoothers of 5 steps, conjugate gradients with point "
        "Jacobi on the coarsest; its penalty (p + 1)^2 times the cell's surface over its volume "
        "(the larger of two cells), scaled by 1/3 so that it is (p + 1)^2 / h between two "
        "cells away from the boundary (more on the cells at it)"
    )

    #: ``||s|| / sqrt(volume)`` on this mesh (whole waves in every direction): ExaDG prints the
    #: distance relative to ``||s||``.
    NORM = 0.5**1.5
    SOLVE = re.compile(
        r"^Fastest of (\d+) solves: dofs (\d+) iterations (\d+) seconds (\S+)\s*$",
        re.MULTILINE,
    )
    ERROR = re.compile(r"Relative error \(L2-norm\): (\S+)")

    def __init__(self, spec, device: str, precision: str, tolerance: float, ranks: int) -> None:
        if device != "cpu":
            raise SystemExit(f"ExaDG runs on the cpu, not {device!r}")
        self.spec, self.tolerance, self.ranks = spec, tolerance, ranks
        self.cells = 2**spec.level
        self.unknowns = self.cells * (spec.degree + 1) ** 3
        self.version = version("exadg") + f", dealii {version('dealii')}"

    def measure(self, repeats: int) -> float:
        """The program once: the fastest of ``repeats + 1`` solves."""
        level = self.spec.level
        # The coarsest mesh 2 cells a direction at least, as ExaDG wants it: one refinement
        # fewer, twice the cells to start from.
        refinements, start_cells = (level // 3 - 1, 2) if level >= 3 else (0, 1)
        settings = {
            "General": {"Precision": "double", "Dim": "3", "IsTest": "false"},
            "SpatialResolution": {
                "DegreeMin": str(self.spec.degree),
                "DegreeMax": str(self.spec.degree),
                "RefineSpaceMin": str(refinements),
                "RefineSpaceMax": str(refinements),
            },
            "Application": {
                "MeshType": "Cartesian",
                "Lower": str(LOWER),
                "Upper": str(UPPER),
                "Subdivisions": str(start_cells),
                "DoubledDirections": str(level % 3),
                "NeumannBoundary": "false",
                "ZeroOnBoundary": "true",
                "PenaltyFactor": str(1.0 / 3.0),
                "RelativeTolerance": str(self.tolerance),
            },
            "Output": {
                "OutputDirectory": "output/",
                "OutputName": "exadg",
                "WriteOutput": "false",
            },
        }
        path = Path(jm.outputPath("exadg.json"))
        path.write_text(json.dumps(settings, indent=1) + "\n")
        os.environ["EXADG_SOLVES"] = str(repeats + 1)
        out = start(self.ranks, ["exadg-poisson-sine", str(path)])
        solves, errors = self.SOLVE.findall(out), self.ERROR.findall(out)
        if len(solves) != 1 or not errors:
            raise RuntimeError(f"exadg-poisson-sine printed no fastest solve:\n{out[-2000:]}")
        _, unknowns, iterations, seconds = solves[0]
        self.unknowns, self.iterations = int(unknowns), float(iterations)
        self.distance = float(errors[-1]) * self.NORM
        return float(seconds)
