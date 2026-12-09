"""The solves' harness without any timing: commands, what is read from the output, the table."""

import json
import types

import pytest

import harness
import solves

WHERE = harness.Machine("m", "a machine", 4, ("mpiexec", "-n", "{processes}"))
CASE = solves.Case(degree=2, size=3e4)

#: What `mpiexec -n 4 dealii-dg-poisson 2 27000 27000 4 3 3 square 1e-08` printed on
#: 2026-12-03 (deal.II 9.7.1, the programs at 2ba8dd28), the lines about setup, the levels
#: and the operator alone left out.
DEALII_OUTPUT = """\
Testing FE_DGQHermite<3>(2)
Number of degrees of freedom  27,000 = (10)^3 x 3^3
Time solve CG                 0.0075895   [p0] 0.00759433  0.00759604  [p1]
Time solve CG                 0.00452175  [p0] 0.00452792  0.00453025  [p1]
Time solve CG                 0.00444529  [p0] 0.004452    0.00445538  [p1]
Time solve CG                 0.00532654  [p0] 0.00533499  0.00533838  [p2]
Best timings for ndof = 27000   mv 8.1052e-05    mv smooth 4.4834e-05   cg-mg 0.0044453
L2 error with ndof = 27000  0.10245
Projected size 46656 higher than max size, terminating.
cells dofs  mv_outer  mv_inner  cg_L2error   cg_time  cg_its cg_reduction
1000  27000 8.105e-05 4.483e-05 1.025e-01 - 4.445e-03 6.7873 6.627e-02
"""
DEALII_SAID = {"seconds": 0.0044453, "steps": 6.7873, "distance": 0.10245}

JITSEM_ROW = {
    "code": "jitsem",
    "degree": 2,
    "cells": 1000,
    "unknowns": 27000,
    "ranks": 4,
    "smoother": "diagonal",
    "tolerance": 1e-8,
    "converged": True,
    "iterations": 5,
    "solve_seconds": 0.02,
    "solve_rate": 1.35e6,
    "distance": 0.10245,
}


def test_the_mesh_is_the_nearest_one_the_deal_ii_program_can_be_given():
    # 3e4 unknowns of degree 2: 31.07 / 3 = 10.4 cells a direction.
    assert CASE.cells == 10 and CASE.unknowns == 27000
    assert solves.Case(4, 3e5).cells == 14 and solves.Case(4, 3e5).unknowns == 70**3
    # 9 is not in the program's table: 8 or 10.
    assert solves.Case(1, (9.2 * 2) ** 3).cells == 10


def test_the_deal_ii_program_is_given_the_one_mesh_and_the_tolerance():
    assert solves.dealii_program(CASE) == [
        "dealii-dg-poisson", "2", "27000", "27000", "4", "3", "3", "square", "1e-08",
    ]  # fmt: skip


def test_the_deal_ii_program_is_left_out_above_its_degrees():
    with pytest.raises(NotImplementedError, match="degrees 1 to 9"):
        solves.dealii_program(solves.Case(10, 3e4))


def test_jitsems_script_is_given_the_same_mesh():
    program = solves.jitsem_program(CASE)
    assert program[1] == str(solves.JITSEM_SCRIPT)
    assert program[2:] == [
        "--degrees",
        "2",
        "--cells",
        "10",
        "--repeats",
        "4",
        "--rows",
    ]


def test_the_row_of_jitsems_script():
    row = solves.jitsem_row("compiling\nROW " + json.dumps(JITSEM_ROW) + "\n", CASE)
    assert row == {
        "cells": 1000,
        "unknowns": 27000,
        "tolerance": 1e-8,
        "iterations": 5,
        "solve_seconds": 0.02,
        "solve_rate": 1.35e6,
        "distance": 0.10245,
    }


def test_a_solve_that_did_not_converge_is_not_a_row():
    stopped = {**JITSEM_ROW, "converged": False, "iterations": 1000}
    with pytest.raises(ValueError, match="did not reach 1e-08 in 1000 steps"):
        solves.jitsem_row("ROW " + json.dumps(stopped), CASE)


def test_the_row_of_the_deal_ii_program():
    row = solves.dealii_row(DEALII_OUTPUT, CASE)
    assert row["unknowns"] == 27000 and row["cells"] == 1000
    assert row["solve_seconds"] == pytest.approx(DEALII_SAID["seconds"])
    assert row["solve_rate"] == pytest.approx(27000 / DEALII_SAID["seconds"])
    assert row["iterations"] == pytest.approx(DEALII_SAID["steps"])
    assert row["distance"] == pytest.approx(DEALII_SAID["distance"])
    assert row["tolerance"] == 1e-8


def test_output_with_another_number_of_meshes_is_refused():
    with pytest.raises(ValueError, match="expected one mesh"):
        solves.dealii_row(DEALII_OUTPUT + DEALII_OUTPUT, CASE)
    with pytest.raises(ValueError, match="expected one mesh"):
        solves.dealii_row("Testing FE_DGQHermite<3>(2)\n", CASE)


def test_a_row_is_the_fastest_of_the_repeats(monkeypatch):
    monkeypatch.setattr(harness, "version", lambda package: "1.0 h0_0")
    monkeypatch.setattr(harness, "commit", lambda: "abc1234")
    seconds = iter([0.03, 0.02, 0.025])
    started = []

    def run(command, capture_output, text):
        started.append(command)
        took = next(seconds)
        numbers = {**JITSEM_ROW, "solve_seconds": took, "solve_rate": 27000 / took}
        return types.SimpleNamespace(returncode=0, stdout="ROW " + json.dumps(numbers), stderr="")

    row = solves.measure("jitsem", CASE, WHERE, repeats=3, run=run)
    assert len(started) == 3 and started[0][:3] == ["mpiexec", "-n", "4"]
    assert row["solve_seconds"] == 0.02 and row["solve_rate"] == pytest.approx(1.35e6)
    assert row["version"] == "1.0 h0_0 at abc1234" and row["space"] == "dg"
    assert set(row) == set(solves.COLUMNS)


def test_a_program_that_stops_is_an_error():
    def run(command, capture_output, text):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="degree 12 not implemented")

    with pytest.raises(RuntimeError, match="dealii stopped with 1"):
        solves.measure("dealii", CASE, WHERE, run=run)


def test_rows_go_to_a_table_of_their_own_columns(tmp_path):
    table = tmp_path / "solves.csv"
    row = dict.fromkeys(solves.COLUMNS, 1)
    harness.append([row], table, solves.COLUMNS)
    harness.append([row], table, solves.COLUMNS)
    lines = table.read_text().splitlines()
    assert lines[0] == ",".join(solves.COLUMNS) and len(lines) == 3
    # The bake-off's rows do not go into it.
    with pytest.raises(ValueError, match="other columns"):
        harness.append([dict.fromkeys(harness.COLUMNS, 1)], table)
