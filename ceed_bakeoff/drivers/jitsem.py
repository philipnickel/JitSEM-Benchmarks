"""The bake-off on jitsem: JitSEM's own program, ``applications/benchmarks/ceed_bakeoff/main.py``.

jitsem keeps its side of the bake-off beside its code, as libCEED keeps ``examples/petsc/bps.c``
and MFEM ``tests/benchmarks/bench_ceed.cpp``: a change to jitsem that breaks it fails there. This
starts that program from a JitSEM checkout (``$JITSEM_SOURCE``, else ``../JitSEM`` beside this
repository) in that checkout's own environment (``pixi run``), so the row is of jitsem as that
checkout builds it, and reads the ``results.csv`` it writes.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from drivers.program import start

#: The ``device`` setting: jitsem's kernel backend of that name (jitsem.forms.kernels).
DEVICES = ("occa", "ffcx", "numpy")
PRECISIONS = ("f64",)
#: The JitSEM checkout whose program runs.
SOURCE = Path(os.environ.get("JITSEM_SOURCE", Path(__file__).parents[3] / "JitSEM"))
PROGRAM = "applications/benchmarks/ceed_bakeoff/main.py"


class Jitsem:
    """The problem ``spec`` run by JitSEM's program on ``ranks`` processes on ``device``."""

    differs = (
        "conjugate gradients as a PETSc KSP of type jitsem_cg; the load is that of a smooth "
        "exact solution, not 1"
    )

    def __init__(self, spec, device: str, precision: str, ranks: int) -> None:
        if device not in DEVICES:
            raise SystemExit(f"jitsem has no device {device!r}: there are {', '.join(DEVICES)}")
        if precision not in PRECISIONS:
            raise SystemExit(f"jitsem's bake-off runs in {', '.join(PRECISIONS)}, not {precision}")
        if not (SOURCE / PROGRAM).exists():
            raise SystemExit(f"no {PROGRAM} in {SOURCE}: set JITSEM_SOURCE to a JitSEM checkout")
        self.spec, self.device, self.ranks = spec, device, ranks
        self.cells = spec.cells
        self.unknowns = spec.cells  # until the program has said
        self.iterations = 0
        self.commit = subprocess.run(
            ["git", "-C", str(SOURCE), "rev-parse", "--short=9", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.version = f"JitSEM at {self.commit}"

    def once(self, steps: int) -> float:
        """One run of the program: the seconds of one step of conjugate gradients."""
        a, b, c = self.spec.shape
        with tempfile.TemporaryDirectory() as folder:
            settings = [
                f"problems=[{self.spec.name}]",
                f"degree={self.spec.degree}",
                f"cellsX={a}",
                f"cellsY={b}",
                f"cellsZ={c}",
                f"device={self.device}",
                "solver.rtol=0.0",
                f"solver.maxIterations={steps}",
                f"hydra.run.dir={folder}",
            ]
            manifest = ["pixi", "run", "-q", "--manifest-path", str(SOURCE / "pixi.toml")]
            start(self.ranks, ["python", str(SOURCE / PROGRAM), *settings], launcher=manifest)
            row = pd.read_csv(Path(folder) / "results.csv").iloc[0]
        self.unknowns, self.iterations = int(row["unknowns"]), int(row["iterations"])
        return self.unknowns / (row["MDoF/s per core"] * 1e6 * self.ranks)

    def measure(self, steps: int, repeats: int) -> float:
        """The program ``repeats`` times: the seconds of one step of conjugate gradients, the
        fastest."""
        return min(self.once(steps) for _ in range(repeats))
