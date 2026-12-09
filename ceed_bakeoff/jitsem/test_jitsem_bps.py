"""The bake-off problems on tiny meshes: jitsem and MFEM's partial assembly solve the same thing.

No timing here: the unknowns, the steps conjugate gradients take and the solutions agree, and
the log is what libCEED's post-processing reads.
"""

import bps
import numpy as np
import pytest

import jitsem as jm
import run
from jitsem import fem, linalg

# The bake-off problems are timed on the kernels.
pytestmark = pytest.mark.kernels

NUMBERS = [1, 2, 3, 4, 5, 6]


@pytest.fixture(scope="module", params=NUMBERS)
def sides(request):
    problem = bps.problem(request.param, 2, (3, 3, 3))
    return problem, bps.Jitsem(problem), bps.Mfem(problem)


def test_the_unknowns_are_the_nodes_of_the_cube_times_the_components(sides):
    problem, _, _ = sides
    components = 3 if problem.number in bps.VECTOR else 1
    assert problem.unknowns == 7**3 * components
    assert problem.points == (3 if problem.number in bps.LOBATTO else 4)


def test_both_operators_are_the_same(sides):
    _, ours, theirs = sides
    # The same input: ours is a function, with its copies; theirs the owned unknowns of it.
    np.asarray(theirs.system.x)[:] = ours.system.owned(ours.system.x)
    ours.apply()
    theirs.apply()
    mine, other = ours.system.owned(ours.system.y), np.asarray(theirs.system.y)
    size = np.abs(other).max()
    assert size > 1e-6
    assert np.abs(mine - other).max() < 1e-12 * size


def test_an_application_leaves_the_boundary_unknowns_as_they_were(sides):
    problem, ours, _ = sides
    ours.apply()
    held = problem.bc.true_dofs
    y, x = ours.system.owned(ours.system.y), ours.system.owned(ours.system.x)
    assert np.array_equal(y[held], x[held])


def test_the_timed_solve_is_the_solve_of_linalg_cg(sides):
    """The script calls the iteration on a system made once; a user calls ``linalg.cg``."""
    problem, ours, _ = sides
    steps = ours.solve(200, 1e-10)
    asked = jm.Function(problem.space)
    info = linalg.cg(ours.operator, problem.load, asked, tol=1e-10, maxiter=200)
    assert info.iterations == steps
    assert fem.norm(ours.solution - asked) < 1e-12 * fem.norm(asked)


def test_petscs_conjugate_gradients_take_the_same_steps_to_the_same_solution(sides):
    """``bps.Ksp``: a KSP on the space's DM, whose vectors leave out the boundary unknowns."""
    problem, ours, _ = sides
    through = bps.Ksp(problem)
    assert through.solve(200, 1e-10) == ours.solve(200, 1e-10)
    assert fem.norm(through.solution - ours.solution) < 1e-12 * fem.norm(ours.solution)
    assert through.solve(5) == 5 == ours.solve(5)
    assert fem.norm(through.solution - ours.solution) < 1e-12 * fem.norm(ours.solution)
    held = len(problem.bc.true_dofs)
    assert held > 0 and through.x.getLocalSize() == problem.space.GetTrueVSize() - held
    through.apply()
    assert through.y.norm() > 1e-6


def test_both_converge_in_the_same_number_of_steps_to_the_same_solution(sides):
    _, ours, theirs = sides
    steps = ours.solve(200, 1e-10)
    assert 1 < steps < 200
    assert theirs.solve(200, 1e-10) == steps
    size = fem.norm(theirs.solution)
    assert size > 1e-3
    assert fem.norm(ours.solution - theirs.solution) < 1e-9 * size


def test_a_timed_solve_takes_exactly_the_steps_asked_for(sides):
    _, ours, theirs = sides
    assert ours.solve(5) == 5
    assert theirs.solve(5) == 5
    assert fem.norm(ours.solution - theirs.solution) < 1e-10 * fem.norm(theirs.solution)


def test_the_boundary_unknowns_stay_at_zero(sides):
    problem, ours, _ = sides
    ours.solve(5)
    # Among the unknowns the process owns: `bc.true_dofs` numbers those, not the function's.
    assert not ours.system.owned(ours.system.unknowns)[problem.bc.true_dofs].any()


def test_the_mass_problems_project_the_load():
    """Away from the boundary the L2 projection of 1 is 1; here the boundary is held at zero."""
    problem = bps.problem(1, 2, (3, 3, 3))
    ours = bps.Jitsem(problem)
    ours.solve(200, 1e-12)
    assert 0.0 < fem.integrate(ours.solution) < 1.0


def test_cells_for_a_number_of_unknowns():
    assert run.cells_for(7**3, 2) == (3, 3, 3)
    assert run.cells_for(1, 4) == (1, 1, 1)
    n = run.cells_for(1e5, 3)[0]
    assert abs((3 * n + 1) ** 3 - 1e5) / 1e5 < 0.2


def test_the_log_is_what_the_post_processing_of_libceed_reads():
    """Its reader takes the text after the first colon of the lines with these keys."""
    row = {
        "problem": 4,
        "code": "jitsem",
        "degree": 3,
        "points": 5,
        "cells": 64,
        "unknowns": 3 * 2197,
        "ranks": 2,
        "iterations": 32,
        "solve_seconds": 0.5,
        "solve_rate": 3 * 2197 * 32 / 0.5,
        "apply_seconds": 0.01,
        "apply_rate": 3 * 2197 / 0.01,
    }
    lines = run.block(row).splitlines()
    assert lines[0] == "-- CEED Benchmark Problem 4 -- libCEED + PETSc --"

    def value(key):
        (line,) = [text for text in lines if key in text]
        return line.split(":", 1)[1].strip()

    assert int(value("Total ranks")) == 2
    assert value("libCEED Backend  ") == "/cpu/jitsem"
    assert int(value("Solution Order (P)")) - 1 == 3
    assert int(value("Quadrature Order (Q)")) == 5
    assert int(value("Global nodes")) * 3 == row["unknowns"]
    assert int(value("Local Elements").split()[0]) * 2 == 64
    assert int(value("Total KSP Iterations").split()[0]) == 32
    assert float(value("CG Solve Time").split()[0]) == 0.5
    assert float(value("DoFs/Sec in CG").split()[0]) * 1e6 == pytest.approx(row["solve_rate"])


def test_a_row_is_one_line_a_program_can_read():
    import json

    row = {"problem": 1, "code": "jitsem", "solve_rate": 1.5e8}
    text = run.line(row)
    assert "\n" not in text
    assert text.startswith("ROW ")
    assert json.loads(text[4:]) == row


# ---- The problems on discontinuous functions ----


@pytest.fixture(scope="module", params=[1, 3])
def discontinuous(request):
    problem = bps.problem(request.param, 2, (3, 3, 3), dg=True)
    return problem, bps.Jitsem(problem)


def test_a_dg_problem_has_each_cells_own_unknowns_and_holds_none(discontinuous):
    problem, _ = discontinuous
    assert problem.unknowns == 27 * 3**3
    assert problem.points == 3
    assert problem.bc is None


def test_the_timed_dg_solve_is_the_solve_of_linalg_cg(discontinuous):
    problem, ours = discontinuous
    steps = ours.solve(200, 1e-10)
    asked = jm.Function(problem.space)
    info = linalg.cg(ours.operator, problem.load, asked, tol=1e-10, maxiter=200)
    assert info.iterations == steps
    assert fem.norm(ours.solution - asked) < 1e-12 * fem.norm(asked)


def test_the_dg_mass_problem_projects_the_load():
    ours = bps.Jitsem(bps.problem(1, 2, (3, 3, 3), dg=True))
    ours.solve(200, 1e-12)
    assert np.allclose(ours.solution.array, 1.0)


def test_the_interior_penalty_solution_is_zero_at_the_boundary_and_positive_inside():
    """-laplace u = 1 with u = 0 imposed by the penalty: between 0 and the exact maximum."""
    problem = bps.problem(3, 2, (3, 3, 3), dg=True)
    ours = bps.Jitsem(problem)
    ours.solve(500, 1e-12)
    # The exact solution on the unit cube has its maximum, about 0.0562, at the centre.
    assert 0.04 < ours.solution.array.max() < 0.07
    assert 0.0 < fem.integrate(ours.solution) < 0.0562


def test_only_problems_1_and_3_are_there_on_discontinuous_functions():
    with pytest.raises(ValueError, match="1 and 3"):
        bps.problem(5, 2, (3, 3, 3), dg=True)


def test_the_in_process_mfem_side_has_no_dg_problems():
    with pytest.raises(NotImplementedError, match="mfem-bps"):
        bps.Mfem(bps.problem(3, 2, (3, 3, 3), dg=True))


def test_cells_for_a_number_of_dg_unknowns():
    assert run.cells_for(27 * 27, 2, dg=True) == (3, 3, 3)
