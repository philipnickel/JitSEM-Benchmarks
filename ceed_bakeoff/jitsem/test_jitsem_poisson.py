"""The multigrid Poisson problem on tiny meshes: it is the problem stated, and it is solved.

No timing here.
"""

import json

import poisson
import pytest

# The solve is the kernels' multigrid.
pytestmark = pytest.mark.kernels


@pytest.fixture(scope="module", params=poisson.SMOOTHERS)
def solved(request):
    solver = poisson.Solver(poisson.problem(2, 8), request.param)
    return solver, solver.solve()


def test_the_unknowns_are_each_cells_own():
    assert poisson.problem(2, 4).unknowns == 4**3 * 3**3


def test_the_solve_reaches_the_tolerance_in_few_steps(solved):
    solver, iterations = solved
    # Stopped on the relative tolerance (PETSc's KSP_CONVERGED_RTOL).
    assert solver.ksp.getConvergedReason() == 2 and solver.ksp.rtol == poisson.TOLERANCE
    # Measured 5 with either smoother (degree 2, 8^3 cells; 6 on 4^3).
    assert iterations <= 8


def test_the_solution_is_the_one_poisson_dg_computes(solved):
    """deal.II's poisson_dg printed 0.10245 on 10^3 cells of degree 2 and 0.10082 on 20^3
    (2026-12-03) for the distance to the product of sines: the same problem gives the same
    numbers. With the sines held on the boundary the distance would be 0.008 on 10^3."""
    solver, _ = solved
    smoother = "fast-diagonalization" if "fast" in solver.preconditioner._name else "diagonal"
    ten = poisson.Solver(poisson.problem(2, 10), smoother)
    ten.solve()
    assert ten.distance() == pytest.approx(0.10245, abs=1e-5)


def test_an_unknown_smoother_is_refused():
    with pytest.raises(ValueError, match="the smoother is one of"):
        poisson.Solver(poisson.problem(1, 2), "gauss-seidel")


def test_a_row_is_one_line_a_program_reads():
    from mpi4py import MPI

    row = poisson.measure(1, 4, "diagonal", 1, MPI.COMM_WORLD)
    assert json.loads(poisson.line(row)[4:]) == row
    assert row["unknowns"] == 4**3 * 2**3 and row["converged"]
    assert row["solve_rate"] == pytest.approx(row["unknowns"] / row["solve_seconds"])
