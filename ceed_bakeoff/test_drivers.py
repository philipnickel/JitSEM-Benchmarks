"""The drivers of ``main.py`` without any program: what each reads from its program's output."""

import pytest

from common import Spec
from drivers import dealii, mfem
from test_harness import DEALII_LINES, MFEM_ROW

DG_MATVEC = """\
Best MF face-based  DGQ_GL  n_dof= 13824       7.03737e-05    DoFs/s 1.96437e+08
Best MF cell-based  DGQ_GL  n_dof= 13824       5.08893e-05    DoFs/s 2.71648e+08
Best MF interleaved DGQ_GL  n_dof= 13824       5.02695e-05    DoFs/s 2.74998e+08
"""


def spec(name: str, degree: int, level: int) -> Spec:
    vector = name in ("bp2", "bp4", "bp6")
    return Spec(name, "laplace", 3 if vector else 1, "gauss", degree, 0, level)


@pytest.mark.parametrize("problem", sorted(DEALII_LINES))
def test_a_dealii_step_is_its_solvers_time_per_step(problem, monkeypatch):
    degree, level, line, (cells, unknowns, steps, _) = DEALII_LINES[problem]
    monkeypatch.setattr(dealii, "start", lambda ranks, program: f"header\n{line}\n")
    driver = dealii.Dealii(spec(f"bp{problem}", degree, level), "cpu", "f64", 2)
    seconds = driver.measure(50, 2)
    assert seconds == float(line.split("|")[4])
    assert (driver.cells, driver.unknowns, driver.iterations) == (cells, unknowns, steps)


def test_a_dealii_dg_step_is_its_interleaved_loop(monkeypatch):
    monkeypatch.setattr(dealii, "start", lambda ranks, program: DG_MATVEC)
    driver = dealii.Dealii(Spec("dg-bp3", "laplace", 1, "gauss", 3, 0, 6, "dg"), "cpu", "f64", 2)
    assert driver.measure(50, 1) == 5.02695e-05
    assert driver.unknowns == 13824


def test_an_mfem_step_is_its_solve_over_its_steps(monkeypatch):
    given = []

    def start(ranks, program):
        given.extend(program)
        return MFEM_ROW

    monkeypatch.setattr(mfem, "start", start)
    driver = mfem.Mfem(spec("bp5", 3, 0), "cpu", "f64", 2)
    assert driver.measure(32, 3) == pytest.approx(8.12e-4 / 32)
    assert given[given.index("--iterations") + 1] == "32"
    assert (driver.unknowns, driver.iterations) == (2197, 32)
