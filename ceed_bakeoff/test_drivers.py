"""The drivers of ``main.py`` without any program: what each reads from its program's output."""

import pytest

from common import Spec
from drivers import dealii, jitsem, mfem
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
    degree, level, line, (cells, unknowns, steps, apply_seconds) = DEALII_LINES[problem]
    monkeypatch.setattr(dealii, "start", lambda ranks, program: f"header\n{line}\n")
    driver = dealii.Dealii(spec(f"bp{problem}", degree, level), "cpu", "f64", 2)
    seconds = driver.measure(50, 2)
    assert seconds == float(line.split("|")[4])
    assert (driver.cells, driver.unknowns, driver.iterations) == (cells, unknowns, steps)
    assert driver.apply_seconds == apply_seconds


def test_a_dealii_dg_step_is_its_interleaved_loop(monkeypatch):
    monkeypatch.setattr(dealii, "start", lambda ranks, program: DG_MATVEC)
    driver = dealii.Dealii(Spec("dg-bp3", "laplace", 1, "gauss", 3, 0, 6, "dg"), "cpu", "f64", 2)
    assert driver.measure(50, 1) == 5.02695e-05
    assert driver.unknowns == 13824
    # The operator alone: the faster of the loops over faces and over cells.
    assert driver.apply_seconds == 5.08893e-05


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
    assert driver.apply_seconds == pytest.approx(2.17e-5)
    assert given[given.index("--applications") + 1] == str(mfem.APPLICATIONS)


def test_a_jitsem_step_and_product_are_read_from_its_table(monkeypatch, tmp_path):
    given = []

    def start(ranks, program, launcher):
        given.extend(program)
        results = program[program.index("-results") + 1]
        with open(results, "w") as table:
            table.write("DOFs,CG iterations,CG MDOF/s,MatMult MDOF/s\n4913,50,2.0,10.0\n")
        return ""

    monkeypatch.setattr(jitsem, "SOURCE", tmp_path)
    (tmp_path / jitsem.PROGRAM).parent.mkdir(parents=True)
    (tmp_path / jitsem.PROGRAM).touch()
    monkeypatch.setattr(jitsem.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": ""}))
    monkeypatch.setattr(jitsem, "start", start)
    driver = jitsem.Jitsem(spec("bp3", 4, 7), "occa", "f64", 4)
    assert driver.measure(50, 2) == pytest.approx(4913 / 2e6)
    assert driver.apply_seconds == pytest.approx(4913 / 1e7)
    assert (driver.unknowns, driver.iterations) == (4913, 50)
    assert given[given.index("-cells") + 1] == ",".join(map(str, driver.spec.shape))
    assert given[given.index("-max_it") + 1] == "50"
