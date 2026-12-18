"""The bake-off on deal.II: M. Kronbichler's programs ``ceed-dealii-bp1`` to ``-bp6``
(``recipes/ceed-benchmarks-dealii``).

deal.II has no Python, so this starts the program and reads its one line of numbers. The programs
take a degree and a size level, not a size: the problem's ``level`` where it has one (the others
then run the same cells, ``common.ladder``), else the level whose mesh has the nodes nearest
``nodes``. They differ from the problem as stated in ways ``differs`` says.

What is read is the time of one step of deal.II's ``SolverCG``, which each program prints beside
the steps it took to its own tolerance, and the time of one application of the operator alone
(its ``matvec_time``: the fastest of repeats of 50 products, the slowest process counting).
"""

import re

from common import ladder, nodes
from drivers.program import start, version

#: Per problem: how its program turns a size level into a mesh, how many fields (between ``|``)
#: its line of numbers has, in which the steps taken are, and in which the time of one
#: application of the operator alone is. Every program has p, q, cells,
#: unknowns and the time per step of deal.II's SolverCG in fields 0 to 4.
LAYOUT = {
    "bp1": {"mesh": "by12", "fields": 11, "iterations": 9, "apply": 10},
    "bp2": {"mesh": "by12", "fields": 9, "iterations": 7, "apply": 8},
    "bp3": {"mesh": "by3", "fields": 13, "iterations": 7, "apply": 8},
    "bp4": {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
    "bp5": {"mesh": "by12", "fields": 14, "iterations": 8, "apply": 9},
    "bp6": {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
}
#: The field of the time per step of SolverCG.
STEP = 4

#: A result line of the DG operator program: its loop, the basis, unknowns, seconds, unknowns a
#: second.
DG_LINE = re.compile(
    r"Best MF (face-based|cell-based|interleaved)\s+(?:mat-vec\s+)?(Hermite|DGQ_GL|DGQ_G)\s+"
    r"n_dof=\s*(\d+)\s+(\S+)\s+DoFs/s\s+(\S+)"
)


def level(wanted: float, degree: int, mesh: str) -> int:
    """The size level whose nodes are nearest ``wanted`` (by ratio)."""
    return min(range(1, 97), key=lambda at: abs(nodes(at, degree, mesh) / wanted - 1.0))


class Dealii:
    """The problem ``spec`` run by deal.II's program on ``ranks`` processes."""

    differs = (
        "a deformed box, not the cube; no boundary values in BP1 and BP2; the size snapped to "
        "the program's nearest level where no level is given; conjugate gradients to the "
        "program's own tolerance"
    )

    def __init__(self, spec, device: str, precision: str, ranks: int) -> None:
        if device != "cpu":
            raise SystemExit(f"the deal.II programs run on the cpu, not {device!r}")
        if precision != "f64":
            raise SystemExit(f"the deal.II programs are built for f64, not {precision}")
        if spec.name == "dg-bp3":
            self._discontinuous(spec, ranks)
            return
        if spec.name not in LAYOUT:
            raise SystemExit(f"deal.II has no program for {spec.name}")
        self.spec, self.ranks = spec, ranks
        self.layout = LAYOUT[spec.name]
        self.level = spec.level or level(spec.nodes, spec.degree, self.layout["mesh"])
        a, b, c = ladder(self.level, self.layout["mesh"])
        self.cells = a * b * c
        self.unknowns = nodes(self.level, spec.degree, self.layout["mesh"]) * spec.components
        self.iterations = 0
        self.apply_seconds = float("inf")
        self.version = version("ceed-benchmarks-dealii") + f", dealii {version('dealii')}"

    def _discontinuous(self, spec, ranks: int) -> None:
        """DG-BP3: M. Kronbichler's ``matvec_dg`` (kronbichler/multigrid, patched to the unit cube
        in ``level`` cells per direction: ``recipes/multigrid-dealii``)."""
        self.spec, self.ranks, self.layout = spec, ranks, None
        self.level = spec.level
        self.cells = spec.cells
        self.unknowns = spec.cells * (spec.degree + 1) ** 3
        self.iterations = 0
        self.apply_seconds = float("inf")
        self.version = version("multigrid-dealii") + f", dealii {version('dealii')}"
        self.differs = (
            "no solve: the program's product interleaved with the vector updates of conjugate "
            "gradients (its interleaved loop, no dot products), the basis on Gauss-Lobatto "
            "nodes (DGQ_GL); the operator alone is the faster of its loops over faces and over "
            "cells"
        )

    def _once_discontinuous(self) -> float:
        """One run of ``dealii-dg-matvec``: the seconds of one product interleaved with the
        vector updates of conjugate gradients, on the basis on Gauss-Lobatto nodes. The faster
        of its plain products (the loops over faces and over cells) is the operator alone."""
        program = ["dealii-dg-matvec", str(self.spec.degree), str(self.level), "10"]
        out = start(self.ranks, program)
        found = {
            loop: (int(n), float(seconds))
            for loop, basis, n, seconds, _ in DG_LINE.findall(out)
            if basis == "DGQ_GL"
        }
        if "interleaved" not in found:
            raise RuntimeError(f"dealii-dg-matvec printed no interleaved line:\n{out[-2000:]}")
        self.unknowns, seconds = found.pop("interleaved")
        self.apply_seconds = min([self.apply_seconds, *(seconds for _, seconds in found.values())])
        return seconds

    def once(self) -> float:
        """One run of the program: the seconds of one step of its conjugate gradients."""
        program = f"ceed-dealii-{self.spec.name}"
        out = start(self.ranks, [program, str(self.spec.degree), str(self.level)])
        count = self.layout["fields"] - 1
        lines = [line for line in out.splitlines() if line.count("|") == count]
        if len(lines) != 1:
            raise RuntimeError(f"{program} printed {len(lines)} lines of numbers:\n{out[-2000:]}")
        fields = [field.strip() for field in lines[0].split("|")]
        self.cells, self.unknowns = int(fields[2]), int(fields[3])
        self.iterations = int(fields[self.layout["iterations"]].split()[0])
        self.apply_seconds = min(self.apply_seconds, float(fields[self.layout["apply"]]))
        return float(fields[STEP])

    def measure(self, steps: int, repeats: int) -> float:
        """The program ``repeats`` times: the seconds of one step of conjugate gradients, the
        fastest (and in ``apply_seconds`` those of the operator alone, the fastest). The program
        solves to its own tolerance: ``steps`` is not its."""
        once = self._once_discontinuous if self.layout is None else self.once
        return min(once() for _ in range(repeats))
