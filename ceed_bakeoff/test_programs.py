"""mfem-bps solves what the in-process MFEM side of jitsem's bake-off script solves.

The program (mfem/bps.cpp) states the six problems a second time, in C++. Here
its solution on a tiny mesh is held to the one of ``bps.Mfem``
(jitsem/bps.py), which the tests there hold to
jitsem's. No timing. Skipped where the program is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import harness

PROGRAM = shutil.which("mfem-bps")
pytestmark = pytest.mark.skipif(PROGRAM is None, reason="mfem-bps is not installed")


def check(problem: int, device: str = "cpu") -> dict:
    """What `mfem-bps --check` prints for ``problem`` of degree 2 on 3 x 3 x 3 cells."""
    done = subprocess.run(
        [
            PROGRAM,
            "-p",
            str(problem),
            "-o",
            "2",
            "-c",
            "3 3 3",
            "-d",
            device,
            "--check",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("CHECK ")]
    return json.loads(line[6:])


@pytest.mark.parametrize("number", [1, 2, 3, 4, 5, 6])
def test_the_program_and_the_in_process_side_agree(number):
    import bps

    side = bps.Mfem(bps.problem(number, 2, (3, 3, 3)))
    steps = side.solve(1000, tol=1e-10)
    printed = check(number)
    assert printed["unknowns"] == side.problem.unknowns
    assert printed["iterations"] == steps
    norm = np.linalg.norm(side.solution.array)
    assert printed["norm"] == pytest.approx(norm, rel=1e-10)


@pytest.mark.parametrize("number", [1, 3, 5, 6])
def test_libceeds_operators_give_the_same_solution(number):
    assert check(number, "ceed-cpu")["norm"] == pytest.approx(check(number)["norm"], rel=1e-9)


# ---- The FEniCSx script states the same problems ----


#: The fenicsx environment's Python, which runs the FEniCSx script (harness.FENICSX).
PYTHON = str(harness.FENICSX / "python")


def needs_fenicsx():
    if not Path(PYTHON).exists():
        pytest.skip("no fenicsx environment: pixi install -e fenicsx")


def fenicsx_check(problem: int, processes: int = 1) -> dict:
    """What fenicsx/bps.py --check prints for ``problem`` of degree 2 on 3 x 3 x 3 cells."""
    script = [PYTHON, str(harness.FENICSX_SCRIPT)]
    start = ["mpiexec", "-n", str(processes)] if processes > 1 else []
    done = subprocess.run(
        [
            *start,
            *script,
            "-p",
            str(problem),
            "-o",
            "2",
            "-c",
            "3",
            "3",
            "3",
            "--check",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("CHECK ")]
    return json.loads(line[6:])


# A mass and a Laplace problem, a scalar and a vector, both quadratures.
@pytest.mark.parametrize("number", [2, 5])
def test_the_fenicsx_script_and_the_mfem_program_agree(number):
    needs_fenicsx()
    ours, theirs = fenicsx_check(number), check(number)
    assert ours["unknowns"] == theirs["unknowns"]
    assert ours["norm"] == pytest.approx(theirs["norm"], rel=1e-10)


def test_the_fenicsx_script_gives_the_same_on_two_processes():
    needs_fenicsx()
    assert fenicsx_check(5, 2)["norm"] == pytest.approx(fenicsx_check(5)["norm"], rel=1e-10)


# ---- The problems on discontinuous functions: three statements of each ----


def dg_check(program: list[str], problem: int, processes: int = 1) -> dict:
    """What ``program --dg --check`` prints for ``problem`` of degree 2 on 3 x 3 x 3 cells."""
    start = ["mpiexec", "-n", str(processes)] if processes > 1 else []
    done = subprocess.run(
        [*start, *program, "-p", str(problem), "-o", "2", "--dg", "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("CHECK ")]
    return json.loads(line[6:])


MFEM_DG = [PROGRAM, "-c", "3 3 3"]
FENICSX_DG = [PYTHON, str(harness.FENICSX_SCRIPT), "-c", "3", "3", "3"]


@pytest.mark.parametrize("number", [1, 3])
def test_mfem_bps_and_jitsem_agree_on_discontinuous_functions(number):
    import bps

    side = bps.Jitsem(bps.problem(number, 2, (3, 3, 3), dg=True))
    steps = side.solve(1000, tol=1e-10)
    printed = dg_check(MFEM_DG, number)
    assert printed["unknowns"] == side.problem.unknowns == 27 * 27
    assert printed["iterations"] == steps
    norm = np.linalg.norm(side.solution.array)
    assert printed["norm"] == pytest.approx(norm, rel=1e-10)


def test_the_fenicsx_script_agrees_on_the_interior_penalty_problem():
    needs_fenicsx()
    ours, theirs = dg_check(FENICSX_DG, 3), dg_check(MFEM_DG, 3)
    assert (ours["unknowns"], ours["iterations"]) == (
        theirs["unknowns"],
        theirs["iterations"],
    )
    assert ours["norm"] == pytest.approx(theirs["norm"], rel=1e-10)


def test_faces_between_processes_change_nothing():
    """The interior penalty problem on two processes: the neighbours' values are fetched."""
    assert dg_check(MFEM_DG, 3, 2)["norm"] == pytest.approx(dg_check(MFEM_DG, 3)["norm"], rel=1e-10)


# ---- FFCx's sum-factorised kernel, on the mesh the script makes for it ----


def test_the_sum_factorised_kernel_solves_the_same_problem():
    """Also a mesh of its own: cells of three different counts, on two processes."""
    needs_fenicsx()
    arguments = ["-p", "5", "-o", "2", "--check"]
    script = [PYTHON, str(harness.FENICSX_SCRIPT), "-c", "2", "3", "4", "-s"]
    done = subprocess.run(
        ["mpiexec", "-n", "2", *script, *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("CHECK ")]
    ours = json.loads(line[6:])
    done = subprocess.run(
        [PROGRAM, "-c", "2 3 4", *arguments], capture_output=True, text=True, check=True
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("CHECK ")]
    theirs = json.loads(line[6:])
    assert (ours["unknowns"], ours["iterations"]) == (
        theirs["unknowns"],
        theirs["iterations"],
    )
    assert ours["norm"] == pytest.approx(theirs["norm"], rel=1e-10)


def test_sum_factorisation_is_refused_on_discontinuous_functions():
    needs_fenicsx()
    script = [PYTHON, str(harness.FENICSX_SCRIPT), "-c", "3", "3", "3"]
    done = subprocess.run(
        [*script, "-p", "3", "--dg", "-s", "--check"], capture_output=True, text=True
    )
    assert done.returncode != 0
    assert "integrals over faces" in done.stderr
