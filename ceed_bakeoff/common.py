"""What every bake-off problem's ``main.py`` shares: the problem as stated, the timing, the row.

A ``main.py`` describes its problem as a :class:`Spec`, hands it to a framework's driver
(``drivers/``), times the driver with :func:`fastest` and writes what it measured with
:func:`record`: one ``row.json`` in the run's folder.
"""

import datetime
import json
import math
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from mpi4py import MPI

import jitsem as jm

HERE = Path(__file__).parent


#: How M. Kronbichler's deal.II programs (``recipes/ceed-benchmarks-dealii``) turn a size
#: level into a mesh, by problem: ``by3`` in those of BP3, BP4 and BP6, ``by12`` in BP1, BP2, BP5.
LADDERS = {
    "bp1": "by12",
    "bp2": "by12",
    "bp3": "by3",
    "bp4": "by3",
    "bp5": "by12",
    "bp6": "by3",
}
#: The DG problems' sizes are those of his DG programs (kronbichler/multigrid, as patched in
#: ``recipes/multigrid-dealii``): the unit cube in ``level`` cells per direction.
LADDERS |= {"dg-bp1": "cube", "dg-bp3": "cube"}
#: The DG Poisson solve's are those of his ``poisson_dg`` on its default mesh, the doubling one:
#: ``2**level`` cells, ``by3``.
LADDERS |= {"dg-poisson": "by3"}


def ladder(level: int, mesh: str) -> tuple[int, int, int]:
    """Cells per direction of Kronbichler's mesh at size ``level``.

    ``cube``: ``level`` cells per direction. ``by3``: one cell, doubled in the first directions
    by the level's remainder by 3, refined (halved in every direction) once per 3 levels:
    ``2**level`` cells. ``by12`` (common_code/create_triangulation.h): a box of 1x1x4 to 2x2x7
    cells, chosen by the level's remainder by 12, refined once per 12 levels.
    """
    if mesh == "cube":
        return (level, level, level)
    if mesh == "by12":
        refinements, remainder = divmod(level, 12)
        base = (2 if remainder > 7 else 1, 2 if remainder > 3 else 1, 4 + remainder % 4)
    else:
        refinements, remainder = divmod(level, 3)
        base = tuple(2 if direction < remainder else 1 for direction in range(3))
    return tuple(count * 2**refinements for count in base)


def nodes(level: int, degree: int, mesh: str) -> int:
    """The mesh nodes of Kronbichler's mesh at ``level``."""
    a, b, c = ladder(level, mesh)
    return (a * degree + 1) * (b * degree + 1) * (c * degree + 1)


#: Per problem, how Kronbichler's program picks its levels when given none (its ``main``): the
#: first, from the degree and processes, and the test a level must pass, from the degree, level
#: and processes. As written in his ``bp<N>/bench.cc``, constants and all.
KRONBICHLER = {
    "bp1": (
        lambda p, n: max(3, int(math.log2(max(1, 1024 // p // p // p)))),
        lambda p, s, n: (2 + (p + 1) ** 3) * 2 ** (s // 4) < 6e6 * n,
    ),
    "bp2": (
        lambda p, n: max(3, int(math.log2(max(1, 1024 // p // p // p)))),
        lambda p, s, n: (2 + (p + 1) ** 3) * 2 ** (s // 4) * 3 < 6e6 * n,
    ),
    "bp3": (
        lambda p, n: max(3, int(math.log2(max(1, 1024 // p // p // p)))),
        lambda p, s, n: (8 + (p + 1) ** 3) * 2**s < 3e6 * n,
    ),
    "bp4": (
        lambda p, n: 1 + int(math.log2(n)),
        lambda p, s, n: (p + 1) ** 3 * 2**s * 3 < 6e6 * n,
    ),
    "bp5": (
        lambda p, n: max(3, int(math.log2(max(1, 1024 // p // p // p)))),
        lambda p, s, n: (10 + (p + 1) ** 3) * (4 << (s // 4)) < 6e6 * n,
    ),
    "bp6": (
        lambda p, n: 1 + int(math.log2(n)),
        lambda p, s, n: (p + 1) ** 3 * 2**s * 3 < 6e6 * n,
    ),
    # His DG programs, given a negative size, run 1 to 40 cells per direction; from 2 here, so
    # that every process has a cell.
    "dg-bp1": (lambda p, n: 2, lambda p, s, n: s <= 40),
    "dg-bp3": (lambda p, n: 2, lambda p, s, n: s <= 40),
}


def unknowns(problem: str, level: int, degree: int) -> int:
    """The unknowns of ``problem`` at ``level`` and ``degree``, the boundary's counted."""
    if problem.startswith("dg-"):
        return math.prod(ladder(level, LADDERS[problem])) * (degree + 1) ** 3
    components = 3 if problem in ("bp2", "bp4", "bp6") else 1
    return nodes(level, degree, LADDERS[problem]) * components


def levels(problem: str, degree: int, ranks: int, largest: float = 1e7) -> list[int]:
    """The levels Kronbichler's program for ``problem`` runs at ``degree`` on ``ranks`` processes
    when it is given none (:data:`KRONBICHLER`), those of at most ``largest`` unknowns."""
    if problem == "dg-poisson":
        # His program, given no size, solves from 1 cell up; from 8 here.
        return [c for c in range(3, 40) if unknowns(problem, c, degree) <= largest]
    first, passes = KRONBICHLER[problem]
    found, level = [], first(degree, ranks)
    while passes(degree, level, ranks):
        if unknowns(problem, level, degree) > largest:
            break
        found.append(level)
        level += 1
    return found


@dataclass(frozen=True)
class Spec:
    """One bake-off problem as stated, whatever framework solves it.

    The unit cube of hexahedra, continuous functions of ``degree`` on Gauss-Lobatto nodes,
    zero held on the whole boundary, load 1 (``(1, 1, 1) / sqrt(3)`` for vectors), conjugate
    gradients without a preconditioner.

    The size is either Kronbichler's ``level`` (the mesh his deal.II program makes at that
    level, :func:`ladder`: a box of ``2**level`` cells for BP3, every framework on the same
    cells) or, without one, about ``nodes`` mesh nodes on a cube of cells: the unknowns of a
    scalar problem, a third of those of a vector problem.
    """

    #: Its name in a row: ``bp1`` to ``bp6``.
    name: str
    #: ``mass`` or ``laplace``.
    operator: str
    #: 1 (scalar) or 3 (vector).
    components: int
    #: ``gauss`` (p + 2 points a direction) or ``lobatto`` (p + 1, the nodes themselves).
    quadrature: str
    degree: int
    #: About this many mesh nodes, where there is no ``level``.
    nodes: float
    #: Kronbichler's size level; 0 for none.
    level: int = 0
    #: ``cg`` (continuous, Gauss-Lobatto nodes, zero held on the boundary) or ``dg``
    #: (discontinuous: degree p on each cell on Gauss-Lobatto nodes, p + 1 Gauss points on cells
    #: and faces, the symmetric interior penalty method, zero imposed weakly on the boundary).
    functions: str = "cg"

    @property
    def points(self) -> int:
        """Quadrature points per direction."""
        return self.degree + (1 if self.quadrature == "lobatto" or self.functions == "dg" else 2)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Cells per direction."""
        if self.level:
            return ladder(self.level, LADDERS[self.name])
        n = max(1, round((self.nodes ** (1.0 / 3.0) - 1.0) / self.degree))
        return (n, n, n)

    @property
    def cells(self) -> int:
        """Cells in all."""
        a, b, c = self.shape
        return a * b * c


def machine() -> str:
    """A name for this machine's processor, for the reference rows: ``apple-m3-pro``."""
    return re.sub(r"[^a-z0-9]+", "-", processor().lower()).strip("-")


#: Where the reference rows are kept: outside the repository (results are never in git), one
#: file per machine and problem, ``<folder>/<machine>/<problem>.csv``.
REFERENCE = Path.home() / ".local" / "share" / "jitsem" / "bakeoff-reference"

#: The columns of a reference row.
REFERENCE_COLUMNS = [
    "problem",
    "code",
    "device",
    "degree",
    "points",
    "level",
    "cells",
    "unknowns",
    "ranks",
    "threads",
    "step_seconds",
    "rate_per_core",
    "apply_seconds",
    "apply_rate_per_core",
    "tolerance",
    "iterations",
    "distance",
    "solve_seconds",
    "solve_rate",
    "version",
    "differs",
    "processor",
    "measured",
]
#: What makes a reference row the same measurement as another.
REFERENCE_KEY = ["code", "device", "degree", "level", "ranks"]


def rows(folder: Path) -> pd.DataFrame:
    """The rows (``row.json``) under ``folder``, their nested columns left out."""
    found = [json.loads(path.read_text()) for path in sorted(Path(folder).rglob("row.json"))]
    table = pd.DataFrame(found)
    return table.drop(columns=[c for c in ("spec",) if c in table])


def reference(problem: str, folder: Path = REFERENCE) -> pd.DataFrame:
    """The reference rows of ``problem`` measured on this machine (none: an empty table)."""
    path = Path(folder) / machine() / f"{problem}.csv"
    if not path.exists():
        return pd.DataFrame(columns=REFERENCE_COLUMNS)
    return pd.read_csv(path)


def keep(rows: pd.DataFrame, folder: Path = REFERENCE) -> Path:
    """Add ``rows`` to their problem's reference rows on this machine, each replacing a row of
    the same code, device, degree, level and ranks. The file written."""
    problem = rows["problem"].iloc[0]
    new = rows.reindex(columns=REFERENCE_COLUMNS)
    old = reference(problem, folder)
    kept = new if old.empty else pd.concat([old, new], ignore_index=True)
    kept = kept.drop_duplicates(REFERENCE_KEY, keep="last").sort_values(
        ["code", "device", "degree", "level"]
    )
    path = Path(folder) / machine() / f"{problem}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(path, index=False)
    return path


def fastest(repeats: int, action, comm=MPI.COMM_WORLD) -> float:
    """The shortest wall time of ``action`` over ``repeats`` runs, the slowest process counting."""
    best = float("inf")
    for _ in range(repeats):
        comm.Barrier()
        start = MPI.Wtime()
        action()
        best = min(best, comm.allreduce(MPI.Wtime() - start, op=MPI.MAX))
    return best


def measure(driver, run) -> float:
    """The fastest time of one step of conjugate gradients by ``driver``, as ``run`` says: the
    program the driver starts solves ``steps`` steps (or to its own tolerance) ``repeats``
    times, after one untimed step where kernels are compiled and memory is first touched.

    A whole step is what is measured, the operator, the exchange between processes and the
    vector work of conjugate gradients: what a user of the framework waits for.
    """
    return driver.measure(run.steps, run.repeats)


def processor() -> str:
    """The processor's model, as the system names it."""
    if platform.system() == "Darwin":
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        return out.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def commit() -> str:
    """The JitSEM commit jitsem is built from, when this workspace builds it from source
    (``pixi.lock``); empty when jitsem comes from the channel and its version says it."""
    found = re.search(
        r"jitsem\[\w+\] @ git\+\S*[?&]rev=([0-9a-f]{9})",
        (HERE.parent / "pixi.lock").read_text(),
    )
    return found[1] if found else ""


def record(spec: Spec, driver, run, *, step: float | None = None, solve: float | None = None):
    """The row of one measurement, written as ``row.json`` into the run's folder.

    ``step`` is the fastest time of one step of conjugate gradients, of the ``iterations`` the
    driver took; ``solve`` (instead) that of one solve, whose steps (``iterations``) and
    ``distance`` the driver has. A driver that also timed one product of the operator alone has
    it in ``apply_seconds``: the operator without the solver, as on a level of multigrid.
    """
    comm = MPI.COMM_WORLD
    unknowns = driver.unknowns
    ranks = getattr(driver, "ranks", comm.size)
    apply = getattr(driver, "apply_seconds", math.inf)
    row = {
        "problem": spec.name,
        "code": run.code,
        "device": run.device,
        "precision": run.precision,
        "version": driver.version,
        "jitsem_commit": getattr(driver, "commit", None) or commit(),
        "degree": spec.degree,
        "points": spec.points,
        "level": spec.level,
        "cells": getattr(driver, "cells", spec.cells),
        "unknowns": unknowns,
        "ranks": ranks,
        "threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
        "repeats": run.repeats,
        **(
            {
                "iterations": driver.iterations,
                "step_seconds": step,
                "rate_per_core": unknowns / step / ranks,
            }
            if step
            else {}
        ),
        **(
            {"apply_seconds": apply, "apply_rate_per_core": unknowns / apply / ranks}
            if math.isfinite(apply)
            else {}
        ),
        **(
            {
                "tolerance": run.tolerance,
                "iterations": driver.iterations,
                "distance": driver.distance,
                "solve_seconds": solve,
                "solve_rate": unknowns / solve,
            }
            if solve
            else {}
        ),
        "differs": driver.differs,
        "host": platform.node(),
        "processor": processor(),
        "measured": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "spec": asdict(spec),
    }
    if comm.rank == 0:
        jm.outputPath("row.json").write_text(json.dumps(row, indent=1) + "\n")
    return row
