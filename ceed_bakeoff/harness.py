"""The bake-off's harness: one case, several codes, one row each.

A case is a bake-off problem, a degree and a size. Each code has a program
that runs the case and prints its numbers; the harness starts that program the
way the machine's file says (``machines/<name>.toml``), reads the numbers and
writes them as one row of ``results/<name>/rows.csv``. Every code is a process
of its own, so none shares memory, a device or a library's state with another.

What a code needs is in ``CODES``: the programs to start for a case, how to read
what they printed, the conda package its version is read from, and what it does
differently from the problem as stated (README.md) - that sentence is in the row.
"""

import csv
import itertools
import json
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
#: jitsem's own bake-off program (jitsem/run.py beside this file), started as a script.
JITSEM_SCRIPT = HERE / "jitsem" / "run.py"

#: The columns of a row, in the order they are written.
COLUMNS = (
    "machine",
    "code",
    "version",
    "problem",
    "space",
    "degree",
    "points",
    "cells",
    "unknowns",
    "processes",
    "repeats",
    "iterations",
    "seconds_per_iteration",
    "solve_rate",
    "apply_seconds",
    "apply_rate",
    "differs",
)
#: The columns of a study's table (the Snakefile's): a row's, then for jitsem's
#: rows the JitSEM commit it was built from, and for every row when it was measured
#: and how busy the machine was just before, in per cent of its processors (job.py).
STUDY_COLUMNS = (
    *COLUMNS,
    "jitsem_commit",
    "measured",
    "busy_before",
    "temperature_before",
    "cooled_seconds",
)


VECTOR = (2, 4, 6)
#: The problems on discontinuous functions: mass, and Laplace by interior penalty.
DG_PROBLEMS = (1, 3)


@dataclass(frozen=True)
class Case:
    """What is solved: problem ``problem`` (1 to 6) of ``degree`` on about ``nodes`` nodes.

    The size is in nodes of the mesh: the unknowns of a scalar problem, a
    third of those of a vector problem. With ``dg`` the problem of that number
    on discontinuous functions (1: mass, 3: Laplace by interior penalty;
    README.md), whose nodes are each cell's own.
    """

    problem: int
    degree: int
    nodes: float
    dg: bool = False

    def __post_init__(self) -> None:
        known = DG_PROBLEMS if self.dg else range(1, 7)
        if self.problem not in known:
            raise ValueError(f"no {self.name}: the problems here are {list(known)}")

    @property
    def components(self) -> int:
        return 3 if not self.dg and self.problem in VECTOR else 1

    @property
    def space(self) -> str:
        """The row's word for the functions: ``cg`` (continuous) or ``dg``."""
        return "dg" if self.dg else "cg"

    @property
    def name(self) -> str:
        return f"DG-BP{self.problem}" if self.dg else f"BP{self.problem}"

    @property
    def cells(self) -> int:
        """Cells per direction of the cube with about ``nodes`` nodes."""
        if self.dg:
            return max(1, round(self.nodes ** (1.0 / 3.0) / (self.degree + 1)))
        return cube(self.nodes, self.degree)


@dataclass(frozen=True)
class Machine:
    name: str
    description: str
    processes: int
    launch: tuple[str, ...]
    #: Degrees Celsius of the processor's package under which a case starts (:func:`cool`);
    #: None where a run does not wait.
    cool_below: float | None = None

    def command(self, program: list[str]) -> list[str]:
        """``program`` started on this machine's processes."""
        start = [part.format(processes=self.processes) for part in self.launch]
        return [*start, *program]


def machine(name: str, folder: Path = HERE / "machines", processes: int | None = None) -> Machine:
    """The machine of ``machines/<name>.toml``; ``processes`` instead of the file's count."""
    path = folder / f"{name}.toml"
    if not path.exists():
        known = ", ".join(sorted(file.stem for file in folder.glob("*.toml")))
        raise SystemExit(f"no machine {name!r} in {folder} (there: {known})")
    data = tomllib.loads(path.read_text())
    count = data["processes"] if processes is None else processes
    return Machine(name, data["description"], count, tuple(data["launch"]), data.get("cool_below"))


def temperature(zones: Path = Path("/sys/class/thermal")) -> float | None:
    """Degrees Celsius of the processor's package, as Linux gives it (the thermal zone
    ``x86_pkg_temp``); None where there is none (another system, a container)."""
    for zone in sorted(zones.glob("thermal_zone*")):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return int((zone / "temp").read_text()) / 1000.0
        except (OSError, ValueError):
            continue
    return None


def cool(
    below: float | None,
    longest: float = 60.0,
    every: float = 2.0,
    read=temperature,
    sleep=time.sleep,
) -> tuple[float | None, float]:
    """Wait until the processor is under ``below`` degrees, ``longest`` seconds at most: the
    temperature then, and the seconds waited. A laptop that has run at full load for half a
    minute is throttled and the next case a quarter slower (tigerlake, 2026-12-05). Without
    ``below`` or without a temperature to read nothing is waited for."""
    waited, now = 0.0, read()
    while below is not None and now is not None and now >= below and waited < longest:
        sleep(every)
        waited += every
        now = read()
    return now, waited


def cube(nodes: float, degree: int) -> int:
    """Cells per direction of the cube with about ``nodes`` nodes of ``degree``."""
    return max(1, round((nodes ** (1.0 / 3.0) - 1.0) / degree))


# A code's two functions. `programs(case, where, scratch)` gives the programs
# to start, one after another, each a list of words; `scratch` is a folder for
# files a program writes. `row(outputs, case, scratch)` reads what they printed
# (one text per program) into the columns of the row that the code decides.

# ---- Programs that print a line `ROW` and the numbers as JSON ----


def json_row(outputs: list[str], case: Case, scratch: Path) -> dict:
    """The row of a program that prints ``ROW`` and its numbers as JSON on one line.

    jitsem's script (``--rows``) and mfem-bps print it, with the same names.
    """
    lines = [line for line in outputs[0].splitlines() if line.startswith("ROW ")]
    if len(lines) != 1:
        raise ValueError(f"expected one ROW line, found {len(lines)}")
    row = json.loads(lines[0][4:])
    return {
        "points": row["points"],
        "cells": row["cells"],
        "unknowns": row["unknowns"],
        "iterations": row["iterations"],
        "seconds_per_iteration": row["solve_seconds"] / row["iterations"],
        "solve_rate": row["solve_rate"],
        "apply_seconds": row["apply_seconds"],
        "apply_rate": row["apply_rate"],
    }


def jitsem_programs(case: Case, where: Machine, scratch: Path) -> list[list[str]]:
    return [
        [
            sys.executable,
            str(JITSEM_SCRIPT),
            *("--problems", str(case.problem)),
            *("--degrees", str(case.degree)),
            *("--unknowns", str(case.nodes)),
            *("--codes", "jitsem"),
            "--rows",
            *(["--dg"] if case.dg else []),
        ]
    ]


def mfem_programs(device: str):
    """mfem-bps (packages/mfem-bps/bps.cpp) on MFEM's ``device``."""

    def programs(case: Case, where: Machine, scratch: Path) -> list[list[str]]:
        if case.dg and device != "cpu":
            raise NotImplementedError(
                f"MFEM's {device} device has no interior penalty operator: no {case.name}"
            )
        n = str(case.cells)
        return [
            [
                "mfem-bps",
                *("--problem", str(case.problem)),
                *("--degree", str(case.degree)),
                *("--cells", f"{n} {n} {n}"),
                *("--device", device),
                *(["--dg"] if case.dg else []),
            ]
        ]

    return programs


# ---- deal.II: M. Kronbichler's programs (recipes/ceed-benchmarks-dealii) ----

#: Per problem: how its program turns a size level into a mesh, and where in
#: its line of numbers (fields between `|`) the steps taken and the time of one
#: operator application are. Every program has p, q, cells, unknowns and the
#: time per step of deal.II's SolverCG in fields 0 to 4.
DEALII = {
    1: {"mesh": "by12", "fields": 11, "iterations": 9, "apply": 10},
    2: {"mesh": "by12", "fields": 9, "iterations": 7, "apply": 8},
    3: {"mesh": "by3", "fields": 13, "iterations": 7, "apply": 8},
    4: {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
    5: {"mesh": "by12", "fields": 14, "iterations": 8, "apply": 9},
    6: {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
}


def dealii_cells(level: int, mesh: str = "by12") -> tuple[int, int, int]:
    """Cells per direction of the programs' mesh at size ``level``.

    ``by12`` (common_code/create_triangulation.h; BP1, BP2, BP5): a box of
    1x1x4 to 2x2x7 cells, chosen by the level's remainder by 12, halved in
    every direction once per 12 levels. ``by3`` (in the programs of BP3, BP4,
    BP6): one cell, doubled in the first directions by the remainder by 3,
    halved once per 3 levels.
    """
    if mesh == "by12":
        refinements, remainder = divmod(level, 12)
        base = (2 if remainder > 7 else 1, 2 if remainder > 3 else 1, 4 + remainder % 4)
    else:
        refinements, remainder = divmod(level, 3)
        base = tuple(2 if direction < remainder else 1 for direction in range(3))
    return tuple(cells * 2**refinements for cells in base)


def dealii_nodes(level: int, degree: int, mesh: str = "by12") -> int:
    """The nodes of the mesh at ``level``."""
    a, b, c = dealii_cells(level, mesh)
    return (a * degree + 1) * (b * degree + 1) * (c * degree + 1)


def dealii_level(nodes: float, degree: int, mesh: str = "by12") -> int:
    """The size level whose nodes are nearest ``nodes`` (by ratio)."""
    return min(
        range(1, 97),
        key=lambda level: abs(dealii_nodes(level, degree, mesh) / nodes - 1.0),
    )


def dealii_programs(case: Case, where: Machine, scratch: Path) -> list[list[str]]:
    if case.dg:
        return dealii_dg_programs(case)
    level = dealii_level(case.nodes, case.degree, DEALII[case.problem]["mesh"])
    return [[f"ceed-dealii-bp{case.problem}", str(case.degree), str(level)]]


#: A result line of the DG programs: which loop, which basis, unknowns, seconds, unknowns a second.
DEALII_DG_LINE = re.compile(
    r"Best MF (face-based|cell-based|interleaved)\s+(?:mat-vec\s+)?(Hermite|DGQ_GL|DGQ_G)\s+"
    r"n_dof=\s*(\d+)\s+(\S+)\s+DoFs/s\s+(\S+)"
)


#: The highest degree `dealii-dg-solver` is compiled for (`max_compiled_degree` in its
#: solver_dg/program.cc; the operator program goes to 16). More is a change to the recipe.
DEALII_DG_DEGREES = 4


def dealii_dg_programs(case: Case) -> list[list[str]]:
    """The two DG programs on the case's mesh: degree, cells per direction, repeats.

    The size is cells per direction of the unit cube by our patch on the programs
    (recipes/multigrid-dealii/unit-cube-and-gauss-lobatto.patch); upstream's are halvings
    of a sheared box.
    """
    if case.problem != 3:
        raise NotImplementedError(
            f"the deal.II programs time the interior penalty Laplace operator only: no {case.name}"
        )
    if not 1 <= case.degree <= DEALII_DG_DEGREES:
        raise NotImplementedError(
            f"the deal.II solver program is compiled for degrees 1 to {DEALII_DG_DEGREES}"
        )
    size = [str(case.degree), str(case.cells)]
    # The last argument: steps of conjugate gradients, and applications of the operator.
    return [["dealii-dg-solver", *size, "32"], ["dealii-dg-matvec", *size, "10"]]


def dealii_dg_best(output: str, basis: str) -> tuple[int, float, float]:
    """The fastest of a program's loops for ``basis``: unknowns, seconds, unknowns a second.

    Of the loops over faces and over cells. The solver's third, interleaved with the vector
    updates, is left out: its own check against the loop over faces fails here. On upstream's
    sheared box it printed ``Verification of result: 985`` where the loop over cells printed
    1e-10. On the unit cube of the patched programs it still fails, for both bases, on 4
    processes with 8 or 16 cells per direction (``10517`` for DGQ_GL at degree 2, 8 cells,
    32 steps, where the loop over cells printed 6e-12; it grows with the steps); it passed
    (1e-12) on one process and on 4 processes with 5 or 6 cells per direction. (deal.II 9.7.1,
    the programs at 2ba8dd28, 2026-12-02.)
    """
    found = [
        (int(n), float(seconds), float(rate))
        for loop, named, n, seconds, rate in DEALII_DG_LINE.findall(output)
        if named == basis and loop != "interleaved"
    ]
    if not found:
        raise ValueError(f"no result line for the basis {basis} in the output")
    return max(found, key=lambda line: line[2])


def dealii_dg_row(outputs: list[str], case: Case) -> dict:
    """The row of the two DG programs (solver_dg, matvec_dg of kronbichler/multigrid).

    Each prints a line per loop and basis it has; the fastest checked one of the
    basis on Gauss-Lobatto nodes (DGQ_GL), the one stated, counts in both
    (`dealii_dg_best`). The solver prints that basis by our patch on the programs.
    """
    unknowns, per_step, solve_rate = dealii_dg_best(outputs[0], "DGQ_GL")
    _, per_application, apply_rate = dealii_dg_best(outputs[1], "DGQ_GL")
    return {
        "points": case.degree + 1,
        "cells": unknowns // (case.degree + 1) ** 3,
        "unknowns": unknowns,
        "iterations": 32,
        "seconds_per_iteration": per_step,
        "solve_rate": solve_rate,
        "apply_seconds": per_application,
        "apply_rate": apply_rate,
    }


def dealii_row(outputs: list[str], case: Case, scratch: Path) -> dict:
    if case.dg:
        return dealii_dg_row(outputs, case)
    """The numbers of the program's one line (the compact output of bp<N>/bench.cc).

    The time per step is deal.II's SolverCG (field 4); the programs' other
    solver variants are not read. The unknowns of a vector problem count its
    components, as the programs print them.
    """
    layout = DEALII[case.problem]
    lines = [line for line in outputs[0].splitlines() if line.count("|") == layout["fields"] - 1]
    if len(lines) != 1:
        raise ValueError(f"expected one line of numbers, found {len(lines)}")
    fields = [field.strip() for field in lines[0].split("|")]
    unknowns, per_iteration = int(fields[3]), float(fields[4])
    apply_seconds = float(fields[layout["apply"]])
    return {
        "points": int(fields[1]),
        "cells": int(fields[2]),
        "unknowns": unknowns,
        "iterations": int(fields[layout["iterations"]].split()[-1]),
        "seconds_per_iteration": per_iteration,
        "solve_rate": unknowns / per_iteration,
        "apply_seconds": apply_seconds,
        "apply_rate": unknowns / apply_seconds,
    }


# ---- FEniCSx as it is ordinarily used: a UFL form (fenicsx/bps.py) ----

FENICSX_SCRIPT = HERE / "fenicsx" / "bps.py"
#: Where the FEniCSx programs are started from: pixi.toml's `fenicsx` environment, DOLFINx on
#: conda-forge's PETSc (`pixi install -e fenicsx`). The bake-off itself runs in `default`.
FENICSX = ROOT / ".pixi" / "envs" / "fenicsx" / "bin"


def fenicsx_programs(case: Case, where: Machine, scratch: Path) -> list[list[str]]:
    n = str(case.cells)
    return [
        [
            str(FENICSX / "python"),
            str(FENICSX_SCRIPT),
            *("--problem", str(case.problem)),
            *("--degree", str(case.degree)),
            *("--cells", n, n, n),
            *(["--dg"] if case.dg else []),
        ]
    ]


# ---- DOLFINx, tuned: the UKRI benchmark (recipes/benchmark-dolfinx) ----


def dolfinx_programs(case: Case, where: Machine, scratch: Path) -> list[list[str]]:
    if case.dg or case.problem != 5:
        raise NotImplementedError(
            f"bench_dolfinx has the Laplace operator at the nodes only: BP5, not {case.name}"
        )
    common = [
        str(FENICSX / "bench_dolfinx"),
        *("--platform", "cpu"),
        *("--degree", str(case.degree)),
        *("--ndofs_global", str(round(case.nodes))),
        *("--qmode", "0"),
        *("--float", "64"),
        *("--nreps", "32"),
    ]
    # Once in conjugate gradients, once the operator alone.
    return [
        [*common, "--cg", "--json", str(scratch / "solve.json")],
        [*common, "--json", str(scratch / "apply.json")],
    ]


def dolfinx_row(outputs: list[str], case: Case, scratch: Path) -> dict:
    """The numbers of the two files bench_dolfinx wrote (its ``--json``).

    Each run is 32 repetitions, timed as one: steps of conjugate gradients in
    the first, operator applications in the second.
    """
    solve = json.loads((scratch / "solve.json").read_text())
    apply = json.loads((scratch / "apply.json").read_text())
    unknowns = solve["output"]["ndofs_global"]
    steps, seconds = solve["input"]["nreps"], solve["output"]["mat_free_time"]
    apply_seconds = apply["output"]["mat_free_time"] / apply["input"]["nreps"]
    return {
        "points": case.degree + 1,
        "cells": solve["output"]["ncells_global"],
        "unknowns": unknowns,
        "iterations": steps,
        "seconds_per_iteration": seconds / steps,
        "solve_rate": unknowns * steps / seconds,
        "apply_seconds": apply_seconds,
        "apply_rate": unknowns / apply_seconds,
    }


@dataclass(frozen=True)
class Code:
    #: The conda package whose version and build the row records.
    package: str
    programs: object
    row: object
    #: What this code's program does differently from the problem as stated.
    differs: str
    #: The same two for the problems on discontinuous functions, where they are others.
    package_dg: str | None = None
    differs_dg: str | None = None

    def of(self, case: Case) -> tuple[str, str]:
        """The package and the sentence for ``case``."""
        if not case.dg:
            return self.package, self.differs
        package = self.package if self.package_dg is None else self.package_dg
        return package, self.differs if self.differs_dg is None else self.differs_dg


CODES = {
    "mfem": Code("mfem", mfem_programs("cpu"), json_row, ""),
    "mfem-ceed": Code(
        "libceed",
        mfem_programs("ceed-cpu"),
        json_row,
        "libCEED's operators inside MFEM (its ceed-cpu device); mesh, solver and the rest "
        "are MFEM's",
    ),
    "dealii": Code(
        "ceed-benchmarks-dealii",
        dealii_programs,
        dealii_row,
        "a deformed box, not the cube; a diagonal preconditioner; solved to 1e-8, not a "
        "fixed 32 steps; no boundary values in BP1 and BP2; a made-up right-hand side",
        package_dg="multigrid-dealii",
        differs_dg="in conjugate gradients a diagonal preconditioner and a random right-hand "
        "side; the fastest of the program's loops over faces and over cells, its own timing",
    ),
    "fenicsx": Code(
        "fenics-dolfinx",
        fenicsx_programs,
        json_row,
        "the operator is DOLFINx assembling the form's action with FFCx's generated kernel: "
        "no sum factorisation, geometry computed at every point each time; conjugate "
        "gradients in NumPy; DOLFINx itself is conda-forge's build, not for this processor",
    ),
    "dolfinx-ukri": Code(
        "benchmark-dolfinx",
        dolfinx_programs,
        dolfinx_row,
        "a hand-written operator, not a form: sum factorisation and stored geometry; "
        "BP5 only; a load of its own; the 32 steps timed once, not the fastest of several; "
        "compiled with -ffast-math (the benchmark's choice); DOLFINx itself is conda-forge's "
        "build, not for this processor",
    ),
    "jitsem": Code(
        "jitsem",
        jitsem_programs,
        json_row,
        "conjugate gradients as a PETSc KSP of type jitsem_cg on the space's DM, made once",
        differs_dg="",
    ),
}


def version(package: str, prefix: Path = Path(sys.prefix)) -> str:
    """Version and build of an installed conda package, as conda-meta records them."""
    for record in sorted((prefix / "conda-meta").glob(f"{package}-*.json")):
        data = json.loads(record.read_text())
        if data["name"] == package:
            return f"{data['version']} {data['build']}"
    return "not installed"


def commit(lock: Path = ROOT / "pixi.lock") -> str:
    """The JitSEM commit jitsem is built from, nine digits, when this workspace builds it from
    JitSEM's source (a git source in ``pixi.lock``); empty when jitsem is a package of the
    channel, whose version and build then say what it is."""
    found = re.search(r"jitsem\[\w+\] @ git\+\S*[?&]rev=([0-9a-f]{9})", lock.read_text())
    return found[1] if found else ""


def cases(problem: int, degrees: list[int], sizes: list[float], dg: bool = False) -> list[Case]:
    """Every size at every degree, small sizes first within a degree."""
    return [
        Case(problem, degree, nodes, dg)
        for degree, nodes in itertools.product(sorted(degrees), sorted(sizes))
    ]


def fastest(runs: list[dict]) -> dict:
    """One set of numbers from several runs of the same case: the fastest of each timing.

    The solve and the operator alone are taken separately, each from the run
    where it was fastest; everything else is the first run's.
    """
    solve = min(runs, key=lambda run: run["seconds_per_iteration"])
    timed = [run for run in runs if run["apply_seconds"] != ""]
    apply = min(timed, key=lambda run: run["apply_seconds"]) if timed else runs[0]
    return {
        **runs[0],
        **{name: solve[name] for name in ("iterations", "seconds_per_iteration", "solve_rate")},
        **{name: apply[name] for name in ("apply_seconds", "apply_rate")},
    }


def once(name: str, case: Case, where: Machine, run=subprocess.run) -> dict:
    """The numbers of one run of the programs of the code ``name``."""
    code = CODES[name]
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        outputs = []
        for program in code.programs(case, where, scratch):
            done = run(where.command(program), capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"{name} stopped with {done.returncode}:\n{done.stderr[-2000:]}")
            outputs.append(done.stdout)
        return code.row(outputs, case, scratch)


def measure(name: str, case: Case, where: Machine, repeats: int = 1, run=subprocess.run) -> dict:
    """Run ``case`` with the code ``name`` on the machine ``where``: its row.

    The programs are run ``repeats`` times and the row has the fastest timings
    (`fastest`): two of the programs time a single solve themselves.
    """
    code = CODES[name]
    numbers = fastest([once(name, case, where, run) for _ in range(repeats)])
    package, differs = code.of(case)
    built = version(package)
    if name == "jitsem" and commit():
        # Built from JitSEM's source, so the package's version says nothing: the commit does.
        built = f"{built} at {commit()}"
    return {
        "machine": where.name,
        "code": name,
        "version": built,
        "problem": case.problem,
        "space": case.space,
        "degree": case.degree,
        "processes": where.processes,
        "repeats": repeats,
        "differs": differs,
        **numbers,
    }


def read(path: Path) -> list[dict]:
    """The rows of the table at ``path``, numbers as numbers; an empty cell stays ``""``."""
    text = (
        "machine",
        "code",
        "version",
        "space",
        "differs",
        "jitsem_commit",
        "measured",
    )
    whole = ("problem", "degree", "points", "cells", "unknowns", "processes", "repeats")
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for name, value in row.items():
            if name not in text and value != "":
                row[name] = int(value) if name in whole or name == "iterations" else float(value)
    return rows


def append(rows: list[dict], path: Path, columns: tuple[str, ...] = COLUMNS) -> None:
    """Add ``rows`` to the table at ``path``, which is started with its header if new.

    ``columns`` are the table's: the bake-off's unless said (solves.py has its own).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open(newline="") as file:
            header = tuple(next(csv.reader(file)))
        if header != columns:
            raise ValueError(f"{path} has other columns than this harness writes: {header}")
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if new:
            writer.writeheader()
        writer.writerows(rows)
