"""The harness without any timing: commands, what is read from a program's output, the table."""

import csv
import dataclasses
import json
import types
from pathlib import Path

import pytest

import harness
import plot
import plot_overview
import plot_scaling

CASE = harness.Case(problem=5, degree=3, nodes=3e4)
WHERE = harness.Machine("m", "a machine", 4, ("mpiexec", "-n", "{processes}"))
SCRATCH = Path("scratch")

#: What the deal.II programs printed on 2026-12-02 (deal.II 9.7.1): per problem the
#: degree, the size level, the line, and what the line says (cells, unknowns, steps).
DEALII_LINES = {
    1: (3, 32, " 3 |  5 |       1024 |       30625 | 6.61202e-05 | 4.63172e+08 | 7.22548e-05 "
        "| 6.31138e-05 | 6.28846e-05 | 26  26 | 5.34433e-05", (1024, 30625, 26, 5.34433e-05)),
    2: (2, 14, " 2 |  4 |         48 |        1875 | 8.26438e-06 | 2.26877e+08 | 6.16379e-07 "
        "|     29 | 6.64332e-06", (48, 1875, 29, 6.64332e-06)),
    3: (2, 7, " 2 |  4 |       128 |       1377 | 3.57336e-05 | 4.12709e+07 | 3.33649e-05 "
        "|   33 | 3.47292e-05 | 1.62129e-05 | 3.01812e-05 |  1.8225e-05 | 2.90342e-05",
        (128, 1377, 33, 3.47292e-05)),
    4: (2, 5, " 2 |  4 |        32 |       1215 | 1.70875e-05 | 7.42552e+07 | 1.63625e-05 "
        "|   20 | 1.67508e-05", (32, 1215, 20, 1.67508e-05)),
    5: (2, 14, " 2 |  3 |        48 |        625 | 8.16234e-06 | 9.05308e+07 | 4.20545e-06 "
        "| 6.90372e-06 |   29 | 6.23834e-06 |   3.845e-06 | 5.94958e-06 |    3.09e-06 "
        "| 5.13292e-06", (48, 625, 29, 6.23834e-06)),
    6: (2, 4, " 2 |  3 |        16 |        675 | 6.63068e-06 | 1.17044e+08 | 5.76705e-06 "
        "|   22 | 5.18918e-06", (16, 675, 22, 5.18918e-06)),
}  # fmt: skip
#: What `mpiexec -n 2 mfem-bps -p 5 -o 3 -c '4 4 4'` printed on 2026-12-02.
MFEM_ROW = (
    'ROW {"problem": 5, "code": "mfem", "device": "cpu", "degree": 3, "points": 4, "cells": 64, '
    '"unknowns": 2197, "ranks": 2, "iterations": 32, "solve_seconds": 8.120000000e-04, '
    '"solve_rate": 8.658128079e+07, "apply_seconds": 2.170000000e-05, '
    '"apply_rate": 1.012442396e+08}'
)


def test_the_machine_file_gives_the_launch_command():
    where = harness.machine("m3pro")
    assert where.command(["program", "1"]) == ["mpiexec", "-n", "4", "program", "1"]
    assert where.processes == 4


def test_an_unknown_machine_names_the_known_ones():
    with pytest.raises(SystemExit, match="m3pro"):
        harness.machine("nowhere")


def test_a_vector_problem_has_three_components():
    assert [harness.Case(n, 2, 1e3).components for n in range(1, 7)] == [
        1,
        3,
        1,
        3,
        1,
        3,
    ]


def test_the_cube_for_a_number_of_nodes():
    assert harness.cube(7**3, 2) == 3
    assert harness.cube(3e4, 3) == 10
    assert harness.cube(1, 4) == 1


# ---- deal.II ----


@pytest.mark.parametrize("problem", sorted(DEALII_LINES))
def test_the_size_levels_of_the_dealii_programs(problem):
    degree, level, _, (cells, unknowns, _, _) = DEALII_LINES[problem]
    mesh = harness.DEALII[problem]["mesh"]
    a, b, c = harness.dealii_cells(level, mesh)
    assert a * b * c == cells
    components = harness.Case(problem, degree, 1.0).components
    assert harness.dealii_nodes(level, degree, mesh) * components == unknowns


@pytest.mark.parametrize(("level", "cells", "nodes"), [(10, 24, 931), (15, 56, 2107)])
def test_two_more_levels_run_with_bp1(level, cells, nodes):
    a, b, c = harness.dealii_cells(level)
    assert (a * b * c, harness.dealii_nodes(level, 3)) == (cells, nodes)


@pytest.mark.parametrize("problem", sorted(DEALII_LINES))
def test_the_line_of_each_dealii_program_is_read(problem):
    degree, _, line, (cells, unknowns, steps, apply_seconds) = DEALII_LINES[problem]
    case = harness.Case(problem, degree, 1e3)
    row = harness.dealii_row(["Setup time: 1\n" + line + "\n\n"], case, SCRATCH)
    assert (row["cells"], row["unknowns"], row["iterations"]) == (
        cells,
        unknowns,
        steps,
    )
    assert row["apply_seconds"] == apply_seconds
    assert row["points"] == degree + (1 if problem in (5, 6) else 2)
    assert row["solve_rate"] == pytest.approx(unknowns / row["seconds_per_iteration"])
    assert row["apply_rate"] == pytest.approx(unknowns / apply_seconds)


def test_the_dealii_level_nearest_a_number_of_nodes():
    assert harness.dealii_level(3e4, 3) == 32
    assert harness.dealii_programs(CASE, WHERE, SCRATCH) == [["ceed-dealii-bp5", "3", "32"]]
    by3 = harness.dealii_programs(harness.Case(3, 3, 3e4), WHERE, SCRATCH)
    level = int(by3[0][2])
    assert by3[0][:2] == ["ceed-dealii-bp3", "3"]
    assert 0.5 < harness.dealii_nodes(level, 3, "by3") / 3e4 < 2.0


def test_output_without_the_numbers_is_an_error():
    with pytest.raises(ValueError, match="found 0"):
        harness.dealii_row(["nothing here\n"], CASE, SCRATCH)
    with pytest.raises(ValueError, match="found 0"):
        harness.json_row(["nothing here\n"], CASE, SCRATCH)


# ---- mfem-bps and jitsem's script ----


def test_the_row_of_mfem_bps_is_read():
    row = harness.json_row(["noise\n" + MFEM_ROW + "\n"], CASE, SCRATCH)
    assert (row["unknowns"], row["cells"], row["points"], row["iterations"]) == (
        2197,
        64,
        4,
        32,
    )
    assert row["seconds_per_iteration"] == pytest.approx(8.12e-4 / 32)


def test_mfem_bps_is_started_on_a_cube_and_a_device():
    for name, device in (("mfem", "cpu"), ("mfem-ceed", "ceed-cpu")):
        (program,) = harness.CODES[name].programs(CASE, WHERE, SCRATCH)
        assert program[0] == "mfem-bps"
        assert program[program.index("--cells") + 1] == "10 10 10"
        assert program[program.index("--device") + 1] == device
        assert program[program.index("--problem") + 1] == "5"


def test_jitsems_script_is_started_for_jitsem_alone():
    (program,) = harness.CODES["jitsem"].programs(CASE, WHERE, SCRATCH)
    assert program[1] == str(harness.JITSEM_SCRIPT)
    assert program[program.index("--codes") + 1] == "jitsem"
    assert "--rows" in program


# ---- DOLFINx, tuned ----


def test_bench_dolfinx_runs_the_solve_and_the_operator(tmp_path):
    solve, apply = harness.dolfinx_programs(CASE, WHERE, tmp_path)
    assert "--cg" in solve and "--cg" not in apply
    assert solve[solve.index("--ndofs_global") + 1] == "30000"
    assert solve[solve.index("--nreps") + 1] == "32"
    assert solve[-1] == str(tmp_path / "solve.json")
    assert apply[-1] == str(tmp_path / "apply.json")


def test_bench_dolfinx_has_bp5_only():
    with pytest.raises(NotImplementedError, match="BP3"):
        harness.dolfinx_programs(harness.Case(3, 3, 3e4), WHERE, SCRATCH)


#: The files bench_dolfinx wrote (2026-12-02: --degree 2 --ndofs_global 2000 --nreps 32,
#: 4 processes), with --cg and without.
DOLFINX_SOLVE = (
    '{"input":{"p":2,"mpi_size":4,"ndofs_local_requested":500,"nreps":32,"scalar_size":64,"use_gauss":false,"mat_comp":false,"qmode":0,"cg":true},'
    '"output":{"ncells_global":180,"ndofs_global":1995,"mat_free_time":1.216625E-3,"u_norm":4.09988141053039E0,"y_norm":6.287978151106105E1,"z_norm":0E0,"gdof_per_second":5.247302989828419E-2}}'
)
DOLFINX_APPLY = (
    '{"input":{"p":2,"mpi_size":4,"ndofs_local_requested":500,"nreps":32,"scalar_size":64,"use_gauss":false,"mat_comp":false,"qmode":0,"cg":false},'
    '"output":{"ncells_global":180,"ndofs_global":1995,"mat_free_time":3.2700000000000003E-4,"u_norm":4.09988141053039E0,"y_norm":5.103353218516639E0,"z_norm":0E0,"gdof_per_second":1.952293577981651E-1}}'
)


def test_the_files_of_bench_dolfinx_are_read(tmp_path):
    (tmp_path / "solve.json").write_text(DOLFINX_SOLVE)
    (tmp_path / "apply.json").write_text(DOLFINX_APPLY)
    row = harness.dolfinx_row(["", ""], harness.Case(5, 2, 2000), tmp_path)
    assert (row["unknowns"], row["cells"], row["points"], row["iterations"]) == (
        1995,
        180,
        3,
        32,
    )
    assert row["seconds_per_iteration"] == pytest.approx(1.216625e-3 / 32)
    # The program's own rate, in 1e9 unknowns a second, is the same number.
    assert row["solve_rate"] == pytest.approx(5.247302989828419e-2 * 1e9)
    assert row["apply_seconds"] == pytest.approx(3.27e-4 / 32)
    assert row["apply_rate"] == pytest.approx(1.952293577981651e-1 * 1e9)


# ---- A measurement and the table ----


def test_every_code_has_its_programs_for_bp5():
    for name, code in harness.CODES.items():
        programs = code.programs(CASE, WHERE, SCRATCH)
        assert programs and all(program and isinstance(program[0], str) for program in programs), (
            name
        )


def test_a_measurement_is_a_full_row(monkeypatch):
    seen = []

    def run(command, **options):
        seen.append(command)
        line = DEALII_LINES[5][2]
        return types.SimpleNamespace(returncode=0, stdout=line + "\n", stderr="")

    monkeypatch.setattr(harness, "version", lambda package: "1.0 h0_0")
    row = harness.measure("dealii", CASE, harness.machine("m3pro"), run=run)
    assert seen == [["mpiexec", "-n", "4", "ceed-dealii-bp5", "3", "32"]]
    assert set(row) == set(harness.COLUMNS)
    assert (row["machine"], row["code"], row["version"]) == (
        "m3pro",
        "dealii",
        "1.0 h0_0",
    )
    assert "preconditioner" in row["differs"]


def test_a_code_with_two_programs_runs_both(monkeypatch):
    seen = []

    def run(command, **options):
        seen.append(command)
        path = Path(command[-1])
        record = {
            "input": {"nreps": 32},
            "output": {"ncells_global": 8, "ndofs_global": 343, "mat_free_time": 0.5},
        }
        path.write_text(json.dumps(record))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(harness, "version", lambda package: "1.0 h0_0")
    row = harness.measure("dolfinx-ukri", CASE, WHERE, run=run)
    assert len(seen) == 2
    assert set(row) == set(harness.COLUMNS)
    assert row["unknowns"] == 343


def test_a_program_that_fails_stops_the_run():
    def run(command, **options):
        return types.SimpleNamespace(returncode=3, stdout="", stderr="broken")

    with pytest.raises(RuntimeError, match="broken"):
        harness.measure("dealii", CASE, WHERE, run=run)


def test_rows_are_added_under_one_header(tmp_path):
    row = dict.fromkeys(harness.COLUMNS, 1)
    path = tmp_path / "machine" / "rows.csv"
    harness.append([row], path)
    harness.append([row, row], path)
    with path.open() as file:
        read = list(csv.DictReader(file))
    assert len(read) == 3
    assert tuple(read[0]) == harness.COLUMNS


def test_the_version_of_an_installed_package_is_read(tmp_path):
    meta = tmp_path / "conda-meta"
    meta.mkdir()
    for name in ("ceed", "ceed-benchmarks-dealii"):
        record = {"name": name, "version": "2.0", "build": "h1_0"}
        (meta / f"{name}-2.0-h1_0.json").write_text(json.dumps(record))
    assert harness.version("ceed", tmp_path) == "2.0 h1_0"
    assert harness.version("absent", tmp_path) == "not installed"


# ---- Repeats, the sweep and the plot ----


def numbers(solve, apply):
    return {
        "points": 4,
        "cells": 8,
        "unknowns": 100,
        "iterations": 32,
        "seconds_per_iteration": solve,
        "solve_rate": 100 / solve,
        "apply_seconds": apply,
        "apply_rate": "" if apply == "" else 100 / apply,
    }


def test_the_fastest_of_each_timing_is_kept():
    kept = harness.fastest([numbers(3.0, 1.0), numbers(2.0, 5.0), numbers(4.0, 0.5)])
    assert (kept["seconds_per_iteration"], kept["solve_rate"]) == (2.0, 50.0)
    assert (kept["apply_seconds"], kept["apply_rate"]) == (0.5, 200.0)


def test_runs_without_the_operator_alone_keep_it_empty():
    kept = harness.fastest([numbers(3.0, ""), numbers(2.0, "")])
    assert (
        kept["seconds_per_iteration"],
        kept["apply_seconds"],
        kept["apply_rate"],
    ) == (
        2.0,
        "",
        "",
    )


def test_a_measurement_runs_its_programs_once_per_repeat(monkeypatch):
    seen = []

    def run(command, **options):
        seen.append(command)
        return types.SimpleNamespace(returncode=0, stdout=DEALII_LINES[5][2] + "\n", stderr="")

    monkeypatch.setattr(harness, "version", lambda package: "1.0 h0_0")
    row = harness.measure("dealii", CASE, WHERE, repeats=3, run=run)
    assert len(seen) == 3
    assert row["repeats"] == 3


def test_a_table_with_other_columns_is_not_added_to(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("machine,code\nm,c\n")
    with pytest.raises(ValueError, match="other columns"):
        harness.append([dict.fromkeys(harness.COLUMNS, 1)], path)


def test_a_table_is_read_back_with_numbers(tmp_path):
    row = {**dict.fromkeys(harness.COLUMNS, 2), "code": "mfem", "solve_rate": 1.5e8}
    row["apply_rate"] = ""
    harness.append([row], tmp_path / "rows.csv")
    (read,) = harness.read(tmp_path / "rows.csv")
    assert (read["code"], read["unknowns"], read["solve_rate"], read["apply_rate"]) == (
        "mfem",
        2,
        1.5e8,
        "",
    )


def table(code, degree, unknowns, solve, apply, problem=5, space="cg"):
    return {
        "problem": problem,
        "space": space,
        "degree": degree,
        "code": code,
        "unknowns": unknowns,
        "processes": 4,
        "solve_rate": solve,
        "apply_rate": apply,
    }


ROWS = [
    table("mfem", 3, 4000, 1e8, 2e8),
    table("mfem", 3, 400, 5e7, 6e7),
    table("mfem", 3, 4000, 3e8, 1e8),
    table("mfem", 2, 4000, 1e8, 2e8),
    table("mfem", 3, 4000, 9e9, 9e9, problem=1),
    table("mfem", 3, 4000, 7e9, 7e9, space="dg"),
]


def test_a_sweep_is_every_size_at_every_degree():
    made = harness.cases(5, [3, 1], [1e5, 1e4])
    assert [(case.degree, case.nodes) for case in made] == [
        (1, 1e4),
        (1, 1e5),
        (3, 1e4),
        (3, 1e5),
    ]
    assert {case.problem for case in made} == {5}


def test_curves_are_by_size_with_the_fastest_of_a_size():
    found = plot.curves(ROWS, 5, "solve_rate")
    assert found[3]["mfem"] == [(100.0, 5e7), (1000.0, 3e8)]
    assert set(found) == {2, 3}


def test_the_figure_is_written(tmp_path):
    plot.draw(ROWS, 5, "a title", tmp_path / "out" / "bp5.png")
    assert (tmp_path / "out" / "bp5.png").stat().st_size > 1000


def test_a_figure_of_nothing_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="BP2"):
        plot.draw(ROWS, 2, "a title", tmp_path / "bp2.png")


# ---- FEniCSx, a UFL form ----


def test_the_fenicsx_script_gets_the_cube_of_the_mfem_program():
    (program,) = harness.fenicsx_programs(CASE, WHERE, SCRATCH)
    (mfem,) = harness.CODES["mfem"].programs(CASE, WHERE, SCRATCH)
    assert program[1] == str(harness.FENICSX_SCRIPT) and harness.FENICSX_SCRIPT.exists()
    assert program[program.index("--cells") + 1 :] == mfem[mfem.index("--cells") + 1].split()
    assert program[program.index("--problem") + 1] == "5"


def test_the_two_dolfinx_codes_say_what_each_is():
    assert "generated kernel" in harness.CODES["fenicsx"].differs
    assert "sum factorisation" in harness.CODES["dolfinx-ukri"].differs
    assert harness.CODES["fenicsx"].package == "fenics-dolfinx"


# ---- The problems on discontinuous functions ----

DG = harness.Case(problem=3, degree=3, nodes=3e4, dg=True)

#: What dealii-dg-solver and dealii-dg-matvec printed, with our patch (the unit cube, the
#: basis on Gauss-Lobatto nodes in the solver too; 2026-12-02: degree 2, 8 cells per direction,
#: 4 processes), all but the first of each run of repeated timing lines left out.
DEALII_DG_SOLVER = """Number of MPI processes:        4
Degree of element:              2

Solve with face-based loops: 8.98073e-05
Best MF face-based  DGQ_GL  n_dof= 13824       7.03737e-05    DoFs/s 1.96437e+08    GFlop/s 41.2518    GB/s 26.7154
Solve with cell-based loops: 5.91107e-05
Best MF cell-based  DGQ_GL  n_dof= 13824       5.08893e-05    DoFs/s 2.71648e+08    GFlop/s 57.0461    GB/s 36.9442    ops/dof 210
Verification of result: 5.6275e-12
Solve with interleaved loops: 5.09544e-05
Best MF interleaved DGQ_GL  n_dof= 13824       5.02695e-05    DoFs/s 2.74998e+08    GFlop/s 57.7495    GB/s 37.3997    ops/dof 210
Verification of result: 10517

Solve with face-based loops: 7.022e-05
Best MF face-based  DGQ_G   n_dof= 13824       6.66797e-05    DoFs/s 2.0732e+08    GFlop/s 34.8297    GB/s 28.1955
Solve with cell-based loops: 4.56367e-05
Best MF cell-based  DGQ_G   n_dof= 13824       4.20716e-05    DoFs/s 3.28583e+08    GFlop/s 55.2019    GB/s 44.6872    ops/dof 168
Verification of result: 3.41061e-12
Solve with interleaved loops: 4.60651e-05
Best MF interleaved DGQ_G   n_dof= 13824       4.39388e-05    DoFs/s 3.14619e+08    GFlop/s 52.856    GB/s 42.7882    ops/dof 168
Verification of result: 5410.17
"""  # noqa: E501
DEALII_DG_MATVEC = """Number of MPI processes:        4
Degree of element:              2

Number of DoFs: 13824
Best MF face-based mat-vec Hermite n_dof= 13824       5.9775e-05     DoFs/s 2.31267e+08    GB/s 5.55041
MF mat-vec 4.1167e-05   9.46002e-05  9.97907e-05  0.000105729  0.000231792
Best MF cell-based mat-vec Hermite n_dof= 13824       9.53248e-05    DoFs/s 1.4502e+08    GFlop/s 27.6505    GB/s 3.48048    ops/dof 190.667
Verification of result: 1.11022e-16

Best MF face-based mat-vec DGQ_GL  n_dof= 13824       6.34252e-05    DoFs/s 2.17958e+08    GB/s 5.23098
MF mat-vec 4.8417e-05   0.000104013  0.000110208  0.000115608  0.000139667
Best MF cell-based mat-vec DGQ_GL  n_dof= 13824       4.6025e-05     DoFs/s 3.00359e+08    GFlop/s 63.0753    GB/s 7.2086    ops/dof 210
Verification of result: 3.33067e-16

Best MF face-based mat-vec DGQ_G   n_dof= 13824       0.000118992    DoFs/s 1.16176e+08    GB/s 2.78823
MF mat-vec 3.7291e-05   8.33625e-05  8.76739e-05  9.36418e-05  0.00015375
Best MF cell-based mat-vec DGQ_G   n_dof= 13824       8.99918e-05    DoFs/s 1.53614e+08    GFlop/s 25.8072    GB/s 3.68674    ops/dof 168
Verification of result: 4.44089e-16
"""  # noqa: E501


def test_a_dg_case_counts_each_cells_own_nodes():
    assert (DG.cells, DG.space, DG.name, DG.components) == (8, "dg", "DG-BP3", 1)
    assert (CASE.cells, CASE.space, CASE.name) == (10, "cg", "BP5")


def test_the_dg_problems_are_mass_and_laplace():
    with pytest.raises(ValueError, match="DG-BP5"):
        harness.Case(5, 3, 3e4, dg=True)
    with pytest.raises(ValueError, match="BP7"):
        harness.Case(7, 3, 3e4)


def test_the_programs_of_ours_take_the_dg_flag():
    for name in ("mfem", "fenicsx", "jitsem"):
        (program,) = harness.CODES[name].programs(DG, WHERE, SCRATCH)
        assert "--dg" in program, name
        (program,) = harness.CODES[name].programs(CASE, WHERE, SCRATCH)
        assert "--dg" not in program, name
    (program,) = harness.CODES["mfem"].programs(DG, WHERE, SCRATCH)
    assert program[program.index("--cells") + 1] == "8 8 8"


def test_the_dealii_dg_programs_are_left_out_above_the_degrees_they_are_compiled_for():
    """Found 2026-12-02: a sweep to degree 6 stopped on deal.II's own "degree 6 not
    implemented" instead of leaving the code out."""
    high = dataclasses.replace(DG, degree=harness.DEALII_DG_DEGREES + 1)
    with pytest.raises(NotImplementedError, match="degrees 1 to 4"):
        harness.CODES["dealii"].programs(high, WHERE, SCRATCH)
    assert harness.CODES["dealii"].programs(
        dataclasses.replace(DG, degree=harness.DEALII_DG_DEGREES), WHERE, SCRATCH
    )


@pytest.mark.parametrize("name", ["mfem-ceed", "dolfinx-ukri"])
def test_codes_without_discontinuous_functions_say_so(name):
    with pytest.raises(NotImplementedError, match="DG-BP3"):
        harness.CODES[name].programs(DG, WHERE, SCRATCH)


def test_dealii_is_given_the_cells_per_direction():
    # 3e4 nodes of degree 3: 8 cells of 4 nodes per direction, the mesh of the other codes.
    solver, matvec = harness.CODES["dealii"].programs(DG, WHERE, SCRATCH)
    assert solver == ["dealii-dg-solver", "3", "8", "32"]
    assert matvec == ["dealii-dg-matvec", "3", "8", "10"]


def test_dealii_has_no_dg_mass_program():
    with pytest.raises(NotImplementedError, match="DG-BP1"):
        harness.CODES["dealii"].programs(harness.Case(1, 3, 3e4, dg=True), WHERE, SCRATCH)


def test_the_fastest_checked_loop_of_a_basis_is_read():
    # The solver's interleaved loop is faster (5.02695e-05) but its check fails: not taken.
    assert harness.dealii_dg_best(DEALII_DG_SOLVER, "DGQ_GL") == (
        13824,
        5.08893e-05,
        2.71648e08,
    )
    assert harness.dealii_dg_best(DEALII_DG_SOLVER, "DGQ_G") == (
        13824,
        4.20716e-05,
        3.28583e08,
    )
    assert harness.dealii_dg_best(DEALII_DG_MATVEC, "DGQ_GL") == (
        13824,
        4.6025e-05,
        3.00359e08,
    )
    with pytest.raises(ValueError, match="Hermite"):
        harness.dealii_dg_best(DEALII_DG_SOLVER, "Hermite")


def test_the_row_of_the_dealii_dg_programs():
    case = harness.Case(3, 2, 13824, dg=True)
    row = harness.CODES["dealii"].row([DEALII_DG_SOLVER, DEALII_DG_MATVEC], case, SCRATCH)
    assert (row["unknowns"], row["cells"], row["points"], row["iterations"]) == (
        13824,
        512,
        3,
        32,
    )
    # Both from the basis on Gauss-Lobatto nodes, not the faster one on Gauss nodes.
    assert (row["seconds_per_iteration"], row["solve_rate"]) == (
        5.08893e-05,
        2.71648e08,
    )
    assert (row["apply_seconds"], row["apply_rate"]) == (4.6025e-05, 3.00359e08)


def test_a_dg_row_names_its_space_and_the_dg_package(monkeypatch):
    asked = []

    def run(command, **options):
        text = DEALII_DG_SOLVER if "solver" in command[-4] else DEALII_DG_MATVEC
        return types.SimpleNamespace(returncode=0, stdout=text, stderr="")

    monkeypatch.setattr(harness, "version", lambda package: asked.append(package) or "1.0 h0_0")
    row = harness.measure("dealii", DG, WHERE, run=run)
    assert asked == ["multigrid-dealii"]
    assert (row["space"], row["problem"]) == ("dg", 3)
    assert "diagonal preconditioner" in row["differs"]
    assert "sheared" not in row["differs"] and "Gauss" not in row["differs"]
    assert set(row) == set(harness.COLUMNS)


def test_curves_keep_the_two_spaces_apart():
    assert plot.curves(ROWS, 5, "solve_rate", "dg")[3]["mfem"] == [(1000.0, 7e9)]
    assert plot.curves(ROWS, 5, "solve_rate")[3]["mfem"] == [
        (100.0, 5e7),
        (1000.0, 3e8),
    ]


def test_the_commit_of_jitsem_is_the_one_the_lock_builds_it_from(tmp_path):
    lock = tmp_path / "pixi.lock"
    lock.write_text(
        "- conda_source: jitsem[64c986a5] @ git+https://github.com/philipnickel/jitsem"
        "?subdirectory=packages%2Fjitsem&rev=b95922c4c7885e0de5401435f6f7009e6ea75deb#b95922c\n"
    )
    assert harness.commit(lock) == "b95922c4c"
    lock.write_text(
        "- conda: https://prefix.dev/philipnickel/jitsem/linux-64/jitsem-2.0.0-h0_1.conda\n"
    )
    assert harness.commit(lock) == ""


def test_a_case_waits_for_the_processor_to_cool_but_not_for_ever(tmp_path):
    zone = tmp_path / "thermal_zone3"
    zone.mkdir()
    (zone / "type").write_text("x86_pkg_temp\n")
    (zone / "temp").write_text("71500\n")
    assert harness.temperature(tmp_path) == 71.5
    assert harness.temperature(tmp_path / "none") is None
    readings = iter([80.0, 70.0, 59.0])
    slept = []
    assert harness.cool(60.0, read=lambda: next(readings), sleep=slept.append) == (
        59.0,
        4.0,
    )
    assert slept == [2.0, 2.0]
    # Never cool: a minute, then on. No threshold or no reading: nothing is waited for.
    assert harness.cool(60.0, read=lambda: 90.0, sleep=slept.append) == (90.0, 60.0)
    assert harness.cool(None, read=lambda: 90.0, sleep=slept.append) == (90.0, 0.0)
    assert harness.cool(60.0, read=lambda: None, sleep=slept.append) == (None, 0.0)
    assert harness.machine("tigerlake").cool_below == 60
    assert harness.machine("m3pro").cool_below is None


def test_a_run_can_take_another_number_of_processes_than_the_machine():
    where = harness.machine("m3pro", processes=16)
    assert where.command(["program"]) == ["mpiexec", "-n", "16", "program"]
    assert where.processes == 16


def scaled(code: str, processes: int, unknowns: int, solve: float) -> dict:
    return table(code, 3, unknowns, solve, solve) | {"processes": processes}


SCALING = [
    scaled("mfem", 1, 1000, 1e8),
    scaled("mfem", 2, 2100, 1.8e8),
    scaled("mfem", 2, 2100, 1.9e8),
    scaled("mfem", 4, 3900, 3.6e8),
    scaled("mfem", 4, 1000, 2e8),
]


def test_a_weak_series_is_the_rows_of_one_size_on_each_process():
    found = plot_scaling.series(SCALING, 5, "cg", "solve_rate", 1000, per_process=True)
    assert found[3]["mfem"] == [(1, 1e8), (2, 0.95e8), (4, 0.9e8)]


def test_a_strong_series_is_the_rows_of_one_size_in_all():
    found = plot_scaling.series(SCALING, 5, "cg", "solve_rate", 1000, per_process=False)
    assert found[3]["mfem"] == [(1, 1e8), (4, 0.5e8)]


def test_the_scaling_figure_is_written(tmp_path):
    drawn = {
        rate: plot_scaling.series(SCALING, 5, "cg", rate, 1000, per_process=True)
        for rate in plot.RATES
    }
    plot_scaling.draw(drawn, "a title", tmp_path / "bp5-weak.png")
    assert (tmp_path / "bp5-weak.png").stat().st_size > 1000


def test_the_overview_is_by_degree_with_the_fastest_of_the_large_rows(tmp_path):
    found = plot_overview.by_degree(ROWS, "solve_rate", least=500)
    assert found[("cg", 5)]["mfem"] == [(2, 1e8), (3, 3e8)]
    assert found[("dg", 5)]["mfem"] == [(3, 7e9)]
    plot_overview.draw(ROWS, "a title", tmp_path / "overview.png", least=500)
    assert (tmp_path / "overview.png").stat().st_size > 1000
