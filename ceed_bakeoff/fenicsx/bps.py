"""The bake-off problems the way FEniCSx is ordinarily used: a UFL form and its generated kernel.

    mpiexec -n 4 python ceed_bakeoff/fenicsx/bps.py \\
        --problem 5 --degree 3 --cells 10 10 10

The same statement as mfem-bps (../mfem/bps.cpp): the unit cube in hexahedra,
continuous functions of degree p on Gauss-Lobatto nodes, the whole boundary at
zero, load 1, conjugate gradients without a preconditioner. The operator is
not assembled: one application is DOLFINx assembling the action of the form on
a function, with the kernel FFCx generates for it, as a user who writes
``assemble_vector(form(action(a, u)))`` gets it. No sum factorisation, no
stored geometry: that is the other program (bench_dolfinx, the `dolfinx-ukri`
code of the harness).

With ``--sum-factorization`` the kernel is the one FFCx generates with its
``sum_factorization`` option: still the form, but applied a direction at a
time. FFCx then wants every element in tensor-product ordering, the mesh's own
coordinate element too, which ``create_unit_cube`` does not give: the mesh is
made here (`tensor_cube`). For integrals over faces FFCx refuses the option
(0.11), so not with ``--dg``. It is not the faster kernel here: on one
process of an M3 Pro the operator was 1.4 to 1.5 times slower with it than
without, for BP1, BP3 and BP5 at degrees 4 and 6 (a glance, 2026-12-02, about
3e4 unknowns). So the harness does not use it.

With ``--dg`` the two problems on discontinuous functions (1: mass, 3: Laplace by
the symmetric interior penalty method; Gauss with p + 1 points on cells and
faces; the penalty (p + 1)^2 / h between cells and twice that on the boundary,
where it imposes zero), as mfem-bps --dg states them.

One solve untimed (it compiles the kernel), then the fastest of ``--repeats``
solves of exactly ``--iterations`` steps; then the operator alone. Prints one
line ``ROW`` with the numbers as JSON, the names mfem-bps prints. With
``--check`` it times nothing: it solves to 1e-10 and prints the solution's norm.
"""

import argparse
import json
import time

import basix.finite_element
import basix.ufl
import numpy as np
import ufl
from dolfinx import fem, la, mesh
from mpi4py import MPI

#: The generated kernels are compiled like every other code here.
JIT = {"cffi_extra_compile_args": ["-O3", "-march=native"]}


def tensor_order(degree: int, discontinuous: bool = False) -> list[int]:
    """The unknowns of a hexahedron of ``degree`` in tensor-product ordering, as FFCx wants them
    for sum factorisation."""
    return basix.finite_element.tp_dof_ordering(
        basix.ElementFamily.P,
        basix.CellType.hexahedron,
        degree,
        basix.LagrangeVariant.gll_warped if degree > 1 else basix.LagrangeVariant.unset,
        basix.DPCVariant.unset,
        discontinuous,
    )


def tensor_cube(comm, cells: tuple[int, int, int]) -> mesh.Mesh:
    """The unit cube in hexahedra whose coordinate element is in tensor-product ordering."""
    order = tensor_order(1)
    element = basix.ufl.element("Q", "hexahedron", 1, shape=(3,), dof_ordering=order)
    if comm.rank != 0:
        return mesh.create_mesh(comm, np.zeros((0, 8), dtype=np.int64), element, np.zeros((0, 3)))
    nx, ny, nz = cells

    def vertex(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    grid = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    x = np.stack([axis.ravel() for axis in grid], axis=1) / np.array([nx, ny, nz])
    i, j, k = (axis.ravel() for axis in np.meshgrid(*map(np.arange, cells), indexing="ij"))
    # DOLFINx's vertices of a hexahedron: x fastest, then y, then z.
    corners = [vertex(i + a, j + b, k + c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]
    standard = np.stack(corners, axis=1)
    return mesh.create_mesh(comm, standard[:, order].astype(np.int64), element, x)


class Problem:
    """Bake-off problem ``number`` of ``degree`` on ``cells`` hexahedra of the unit cube."""

    def __init__(
        self,
        number: int,
        degree: int,
        cells: tuple[int, int, int],
        dg: bool = False,
        sum_factorization: bool = False,
        comm=MPI.COMM_WORLD,
    ):
        if dg and sum_factorization:
            raise NotImplementedError(
                "FFCx has no sum factorisation for integrals over faces: not with --dg"
            )
        if dg and number not in (1, 3):
            raise ValueError(f"the problems on discontinuous functions are 1 and 3, not {number}")
        if dg and len(set(cells)) != 1:
            raise ValueError("on discontinuous functions the cells are cubes: one count thrice")
        mass, vector, lobatto = (
            number <= 2,
            not dg and number % 2 == 0,
            not dg and number >= 5,
        )
        self.comm = comm
        self.points = degree + (1 if lobatto or dg else 2)
        if sum_factorization:
            self.mesh = tensor_cube(comm, cells)
        else:
            self.mesh = mesh.create_unit_cube(
                comm,
                *cells,
                cell_type=mesh.CellType.hexahedron,
                # A face between two processes is integrated by both sides' values.
                ghost_mode=mesh.GhostMode.shared_facet if dg else mesh.GhostMode.none,
            )
        element = basix.ufl.element(
            "DQ" if dg else "Q",
            "hexahedron",
            degree,
            lagrange_variant=basix.LagrangeVariant.gll_warped,
            shape=(3,) if vector else (),
            dof_ordering=tensor_order(degree) if sum_factorization else None,
        )
        self.space = fem.functionspace(self.mesh, element)
        # Gauss with p + 2 points a direction, or Gauss-Lobatto with p + 1.
        # On discontinuous functions Gauss with p + 1, on cells and faces.
        if lobatto:
            rule = {"quadrature_rule": "GLL", "quadrature_degree": 2 * degree - 1}
        else:
            rule = {"quadrature_degree": 2 * degree + (1 if dg else 3)}
        dx = ufl.dx(domain=self.mesh, metadata=rule)
        test = ufl.TestFunction(self.space)
        #: The function the operator is applied to.
        self.argument = fem.Function(self.space)
        if mass:
            action = ufl.inner(self.argument, test) * dx
        else:
            action = ufl.inner(ufl.grad(self.argument), ufl.grad(test)) * dx
        if dg and not mass:
            action += self.faces(self.argument, test, degree, cells[0], rule)
        compiler = {"sum_factorization": True} if sum_factorization else {}
        self.action = fem.form(action, jit_options=JIT, form_compiler_options=compiler)
        direction = ufl.as_vector([3**-0.5] * 3)
        load = ufl.inner(direction if vector else 1.0, test) * ufl.dx(
            domain=self.mesh, metadata={"quadrature_degree": 2 * degree}
        )
        self.load = fem.form(load, jit_options=JIT)

        self.mesh.topology.create_connectivity(2, 3)
        facets = mesh.exterior_facet_indices(self.mesh.topology)
        #: The unknowns on the boundary, whose value is zero. None on discontinuous
        #: functions, where the boundary faces' terms impose it.
        self.held = fem.locate_dofs_topological(self.space, 2, facets)
        if dg:
            self.held = np.zeros(0, dtype=np.int32)
        block = self.space.dofmap.index_map_bs
        if block > 1:
            self.held = (block * self.held[:, None] + np.arange(block)).ravel()
        self.owned = self.space.dofmap.index_map.size_local * block
        self.unknowns = self.space.dofmap.index_map.size_global * block
        self.cells = self.mesh.topology.index_map(3).size_global

    def faces(self, u, v, degree: int, cells: int, rule: dict):
        """The face terms of the symmetric interior penalty method on cubes of side 1 / cells."""
        n = ufl.FacetNormal(self.mesh)
        penalty = (degree + 1) ** 2 * cells
        dS = ufl.dS(domain=self.mesh, metadata=rule)  # noqa: N806 (UFL's name)
        ds = ufl.ds(domain=self.mesh, metadata=rule)
        jump, avg, grad, inner = ufl.jump, ufl.avg, ufl.grad, ufl.inner
        return (
            -inner(avg(grad(u)), jump(v, n)) * dS
            - inner(jump(u, n), avg(grad(v))) * dS
            + penalty * inner(jump(u, n), jump(v, n)) * dS
            - inner(grad(u), n) * v * ds
            - u * inner(grad(v), n) * ds
            + 2 * penalty * u * v * ds
        )

    def vector(self) -> la.Vector:
        return la.vector(self.space.dofmap.index_map, self.space.dofmap.index_map_bs)

    def apply(self, x: la.Vector, y: la.Vector) -> None:
        """``y`` becomes the operator on ``x``; the boundary's unknowns keep their value."""
        self.argument.x.array[:] = x.array
        self.argument.x.array[self.held] = 0.0
        self.argument.x.scatter_forward()
        y.array[:] = 0.0
        fem.assemble_vector(y.array, self.action)
        y.scatter_reverse(la.InsertMode.add)
        y.array[self.held] = x.array[self.held]

    def right_hand_side(self) -> la.Vector:
        b = self.vector()
        fem.assemble_vector(b.array, self.load)
        b.scatter_reverse(la.InsertMode.add)
        b.array[self.held] = 0.0
        return b

    def dot(self, a: la.Vector, b: la.Vector) -> float:
        local = float(np.dot(a.array[: self.owned], b.array[: self.owned]))
        return self.comm.allreduce(local, op=MPI.SUM)

    def solve(self, b: la.Vector, x: la.Vector, steps: int, tolerance: float) -> int:
        """Conjugate gradients from zero: at most ``steps``, to ``tolerance`` of the start."""
        n = self.owned
        r, p, q = self.vector(), self.vector(), self.vector()
        x.array[:] = 0.0
        r.array[:n] = b.array[:n]
        p.array[:n] = r.array[:n]
        old = start = self.dot(r, r)
        taken = 0
        while taken < steps and old > tolerance**2 * start:
            self.apply(p, q)
            alpha = old / self.dot(p, q)
            x.array[:n] += alpha * p.array[:n]
            r.array[:n] -= alpha * q.array[:n]
            new = self.dot(r, r)
            p.array[:n] = r.array[:n] + (new / old) * p.array[:n]
            old = new
            taken += 1
        return taken


def fastest(repeats: int, work) -> float:
    """The shortest of ``repeats`` timings of ``work``, all processes started together."""
    best = float("inf")
    for _ in range(repeats):
        MPI.COMM_WORLD.Barrier()
        start = time.perf_counter()
        work()
        best = min(best, MPI.COMM_WORLD.allreduce(time.perf_counter() - start, op=MPI.MAX))
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-p", "--problem", type=int, default=5, choices=range(1, 7))
    parser.add_argument("-o", "--degree", type=int, default=3)
    parser.add_argument("-c", "--cells", type=int, nargs=3, default=[4, 4, 4])
    parser.add_argument("-i", "--iterations", type=int, default=32)
    parser.add_argument("-r", "--repeats", type=int, default=3)
    parser.add_argument("-a", "--applications", type=int, default=10)
    parser.add_argument("-g", "--dg", action="store_true", help="discontinuous functions")
    parser.add_argument(
        "-s",
        "--sum-factorization",
        action="store_true",
        help="FFCx's sum-factorised kernel, on a mesh in tensor-product ordering",
    )
    parser.add_argument("-k", "--check", action="store_true")
    arguments = parser.parse_args()
    cells = tuple(arguments.cells)
    problem = Problem(
        arguments.problem,
        arguments.degree,
        cells,
        arguments.dg,
        arguments.sum_factorization,
    )
    root = MPI.COMM_WORLD.rank == 0
    b, x = problem.right_hand_side(), problem.vector()

    if arguments.check:
        taken = problem.solve(b, x, 1000, 1e-10)
        norm = problem.dot(x, x) ** 0.5
        if root:
            record = {"problem": arguments.problem, "degree": arguments.degree}
            record |= {"unknowns": problem.unknowns, "iterations": taken, "norm": norm}
            print("CHECK " + json.dumps(record))
        return

    problem.solve(b, x, 1, 0.0)
    taken = 0

    def solve():
        nonlocal taken
        taken = problem.solve(b, x, arguments.iterations, 0.0)

    seconds = fastest(arguments.repeats, solve)

    # Not a constant: the Laplace operators send those to zero.
    given, result = problem.vector(), problem.vector()
    given.array[:] = np.cos(np.arange(given.array.size, dtype=float))

    def applications():
        for _ in range(arguments.applications):
            problem.apply(given, result)

    each = fastest(arguments.repeats, applications) / arguments.applications
    if root:
        row = {
            "problem": arguments.problem,
            "code": "fenicsx",
            "degree": arguments.degree,
            "points": problem.points,
            "cells": problem.cells,
            "unknowns": problem.unknowns,
            "ranks": MPI.COMM_WORLD.size,
            "iterations": taken,
            "solve_seconds": seconds,
            "solve_rate": problem.unknowns * taken / seconds,
            "apply_seconds": each,
            "apply_rate": problem.unknowns / each,
        }
        print("ROW " + json.dumps(row))


if __name__ == "__main__":
    main()
