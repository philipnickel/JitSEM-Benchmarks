"""The bake-off on deal.II: M. Kronbichler's programs ``ceed-dealii-bp1`` to ``-bp6``
(``recipes/ceed-benchmarks-dealii``).

deal.II has no Python, so this starts the program and reads its one line of numbers. The programs
take a degree and a size level, not a size: the problem's ``level`` where it has one (the others
then run the same cells, ``common.ladder``), else the level whose mesh has the nodes nearest
``nodes``. They differ from the problem as stated in ways ``differs`` says.

The BP3 and BP5 programs time their operator five ways, by how it gets the geometry at the points
(Kronbichler and Kormann 2017; the program's README): the plain Jacobian, the merged coefficient
tensor, and the geometry computed at the points from the vertices (linear), from the points
(q) or quadratically. The row's operator is the fastest of them at that size
(``apply_variant``); all five are in ``apply_variants``.
"""

import re

from common import ladder, nodes
from drivers.program import start, version

#: Per problem: how its program turns a size level into a mesh, and where in its line of numbers
#: (fields between ``|``) the steps taken and the time of one operator application are. Every
#: program has p, q, cells, unknowns and the time per step of deal.II's SolverCG in fields 0 to 4.
LAYOUT = {
    "bp1": {"mesh": "by12", "fields": 11, "iterations": 9, "apply": 10},
    "bp2": {"mesh": "by12", "fields": 9, "iterations": 7, "apply": 8},
    "bp3": {
        "mesh": "by3",
        "fields": 13,
        "iterations": 7,
        "apply": 9,
        "variants": {
            "plain Jacobian": 8,
            "merged coefficient tensor": 9,
            "q-geometry on the fly": 10,
            "linear geometry on the fly": 11,
            "quadratic geometry on the fly": 12,
        },
    },
    "bp4": {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
    "bp5": {
        "mesh": "by12",
        "fields": 14,
        "iterations": 8,
        "apply": 9,
        "variants": {
            "plain Jacobian": 9,
            "merged coefficient tensor": 10,
            "q-geometry on the fly": 11,
            "linear geometry on the fly": 12,
            "quadratic geometry on the fly": 13,
        },
    },
    "bp6": {"mesh": "by3", "fields": 9, "iterations": 7, "apply": 8},
}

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
        "the program's nearest level where no level is given; for BP3 and BP5 the fastest of the "
        "program's five ways to get the geometry at the points (apply_variant)"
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
        self.variants, self.variant = {}, None
        self.version = version("ceed-benchmarks-dealii") + f", dealii {version('dealii')}"

    def _discontinuous(self, spec, ranks: int) -> None:
        """DG-BP3: M. Kronbichler's ``matvec_dg`` (kronbichler/multigrid, patched to the unit cube
        in ``level`` cells per direction: ``recipes/multigrid-dealii``)."""
        self.spec, self.ranks, self.layout = spec, ranks, None
        self.level = spec.level
        self.cells = spec.cells
        self.unknowns = spec.cells * (spec.degree + 1) ** 3
        self.variants, self.variant = {}, None
        self.version = version("multigrid-dealii") + f", dealii {version('dealii')}"
        self.differs = (
            "the fastest of the program's loop over faces and loop over cells "
            "(apply_variant), the basis on Gauss-Lobatto nodes (DGQ_GL)"
        )

    def _once_discontinuous(self, applications: int) -> tuple[float, dict]:
        """One run of ``dealii-dg-matvec``: the seconds of one application by each of its
        loops on the basis on Gauss-Lobatto nodes. The loop interleaved with vector updates is
        the solver's, not the operator's, and is left out."""
        program = [
            "dealii-dg-matvec",
            str(self.spec.degree),
            str(self.level),
            str(applications),
        ]
        out = start(self.ranks, program)
        found = {
            f"{loop} loop": (int(n), float(seconds))
            for loop, basis, n, seconds, _ in DG_LINE.findall(out)
            if basis == "DGQ_GL" and loop != "interleaved"
        }
        if not found:
            raise RuntimeError(f"dealii-dg-matvec printed no DGQ_GL line:\n{out[-2000:]}")
        self.unknowns = next(iter(found.values()))[0]
        variants = {name: seconds for name, (_, seconds) in found.items()}
        return min(variants.values()), variants

    def once(self) -> tuple[float, dict]:
        """One run of the program: the seconds of one application of its operator, and of each
        of its variants of the operator where it has several."""
        program = f"ceed-dealii-{self.spec.name}"
        out = start(self.ranks, [program, str(self.spec.degree), str(self.level)])
        count = self.layout["fields"] - 1
        lines = [line for line in out.splitlines() if line.count("|") == count]
        if len(lines) != 1:
            raise RuntimeError(f"{program} printed {len(lines)} lines of numbers:\n{out[-2000:]}")
        fields = [field.strip() for field in lines[0].split("|")]
        self.cells, self.unknowns = int(fields[2]), int(fields[3])
        variants = {name: float(fields[at]) for name, at in self.layout.get("variants", {}).items()}
        return float(fields[self.layout["apply"]]), variants

    def measure(self, repeats: int, applications: int) -> float:
        """The program ``repeats`` times: the seconds of one application, the fastest.

        Where the program times several variants of the operator, the fastest of them counts
        (``variant`` names it, ``variants`` has them all). The program also solves, to its own
        tolerance; that is not read. ``applications`` is the program's own.
        """
        if self.layout is None:
            runs = [self._once_discontinuous(applications) for _ in range(repeats)]
        else:
            runs = [self.once() for _ in range(repeats)]
        self.variants = {name: min(run[1][name] for run in runs) for name in runs[0][1]}
        if self.variants:
            self.variant = min(self.variants, key=self.variants.get)
            return self.variants[self.variant]
        return min(run[0] for run in runs)
