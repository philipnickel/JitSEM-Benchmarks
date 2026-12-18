"""The bake-off on MFEM's partial assembly: the program ``mfem-bps`` (``packages/mfem-bps``).

``device=cpu`` is MFEM's own partial assembly kernels, ``device=ceed-cpu`` libCEED's operators
inside MFEM (MFEM's ``ceed-cpu`` device); mesh, space, load and conjugate gradients are MFEM's
either way. jitsem's MFEM bindings have no devices, so this is the program and not MFEM in this
process. It builds the problem as stated and times conjugate gradients as ``main.py`` does: one
step untimed, then the fastest of ``repeats`` solves of exactly ``steps`` steps; and the operator
alone, the fastest of ``repeats`` runs of ``APPLICATIONS`` products.
"""

import json

from drivers.program import start, version

#: The ``device`` setting: MFEM's device of that name, and the package whose version it is.
DEVICES = {"cpu": "mfem", "ceed-cpu": "libceed"}
PRECISIONS = ("f64",)
#: Products of the operator alone in one timed run: enough that one is not lost in the clock.
APPLICATIONS = 50


class Mfem:
    """The problem ``spec`` run by ``mfem-bps`` on ``ranks`` processes on MFEM's ``device``."""

    def __init__(self, spec, device: str, precision: str, ranks: int) -> None:
        if device not in DEVICES:
            raise SystemExit(f"mfem has no device {device!r}: there are {', '.join(DEVICES)}")
        if precision not in PRECISIONS:
            raise SystemExit(f"mfem-bps runs in {', '.join(PRECISIONS)}, not {precision}")
        if spec.functions == "dg" and device != "cpu":
            raise SystemExit("libCEED has no interior penalty operator: DG on the cpu only")
        self.spec, self.device, self.ranks = spec, device, ranks
        self.version = version("mfem")
        if device == "ceed-cpu":
            self.version += f", libceed {version('libceed')}"
        self.differs = (
            "libCEED's operators inside MFEM (its ceed-cpu device); mesh, solver and the rest "
            "are MFEM's"
            if device == "ceed-cpu"
            else ""
        )
        self.unknowns = None
        self.iterations = 0
        self.apply_seconds = float("inf")
        self.cells = spec.cells

    def measure(self, steps: int, repeats: int) -> float:
        """Run the program once: the seconds of one step of conjugate gradients, the fastest;
        those of one product of the operator alone, the fastest, in ``apply_seconds``."""
        a, b, c = self.spec.shape
        out = start(
            self.ranks,
            [
                "mfem-bps",
                *("--problem", self.spec.name.removeprefix("dg-").removeprefix("bp")),
                *(["--dg"] if self.spec.functions == "dg" else []),
                *("--degree", str(self.spec.degree)),
                *("--cells", f"{a} {b} {c}"),
                *("--device", self.device),
                *("--iterations", str(steps)),
                *("--repeats", str(repeats)),
                *("--applications", str(APPLICATIONS)),
            ],
        )
        lines = [line for line in out.splitlines() if line.startswith("ROW ")]
        if len(lines) != 1:
            raise RuntimeError(f"mfem-bps printed {len(lines)} ROW lines:\n{out[-2000:]}")
        row = json.loads(lines[0][4:])
        self.unknowns, self.cells = row["unknowns"], row["cells"]
        self.iterations = row["iterations"]
        self.apply_seconds = row["apply_seconds"]
        return row["solve_seconds"] / row["iterations"]
