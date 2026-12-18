"""The bake-off on jitsem: JitSEM's own program, ``applications/benchmarks/ceed.py``.

jitsem keeps its side of the bake-off beside its code, as libCEED keeps ``examples/petsc/bps.c``
and MFEM ``tests/benchmarks/bench_ceed.cpp``: a change to jitsem that breaks it fails there. This
starts that program from a JitSEM checkout (``$JITSEM_SOURCE``, else ``../JitSEM`` beside this
repository) in that checkout's own environment (``pixi run``) on the problem's box of cells, so
the row is of jitsem as that checkout builds it, and reads the table it writes (``-results``).
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from drivers.program import start

#: The ``device`` setting. The program has one, its compiled packet operators on the CPU: the
#: name ``occa`` is kept so that its rows stay beside the earlier ones.
DEVICES = ("occa",)
PRECISIONS = ("f64",)
#: The problems the program has.
PROBLEMS = ("bp1", "bp3", "dg-bp1", "dg-bp3")
#: The JitSEM checkout whose program runs.
SOURCE = Path(os.environ.get("JITSEM_SOURCE", Path(__file__).parents[3] / "JitSEM"))
PROGRAM = "applications/benchmarks/ceed.py"
#: Products of the operator alone in one run: enough that one is not lost in the clock.
PRODUCTS = 50


class Jitsem:
    """The problem ``spec`` run by JitSEM's program on ``ranks`` processes on ``device``."""

    differs = (
        "conjugate gradients with its vector work fused into the operator's pass; the cube "
        "curved by a smooth warp; the load is that of a smooth exact solution, not 1; no "
        "boundary values in BP1"
    )

    def __init__(self, spec, device: str, precision: str, ranks: int) -> None:
        if device not in DEVICES:
            raise SystemExit(f"jitsem has no device {device!r}: there are {', '.join(DEVICES)}")
        if precision not in PRECISIONS:
            raise SystemExit(f"jitsem's bake-off runs in {', '.join(PRECISIONS)}, not {precision}")
        if spec.name not in PROBLEMS:
            raise SystemExit(f"{PROGRAM} has no {spec.name}: it has {', '.join(PROBLEMS)}")
        if not (SOURCE / PROGRAM).exists():
            raise SystemExit(f"no {PROGRAM} in {SOURCE}: set JITSEM_SOURCE to a JitSEM checkout")
        self.spec, self.device, self.ranks = spec, device, ranks
        self.cells = spec.cells
        self.unknowns = spec.cells  # until the program has said
        self.iterations = 0
        self.apply_seconds = float("inf")
        self.commit = subprocess.run(
            ["git", "-C", str(SOURCE), "rev-parse", "--short=9", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.version = f"JitSEM at {self.commit}"

    def once(self, steps: int) -> float:
        """One run of the program: the seconds of one step of conjugate gradients; those of one
        product of the operator alone, if fewer than so far, in ``apply_seconds``."""
        with tempfile.TemporaryDirectory() as folder:
            results = Path(folder) / "results.csv"
            options = [
                *("-only", self.spec.name),
                *("-degrees", str(self.spec.degree)),
                *("-cells", ",".join(map(str, self.spec.shape))),
                *("-max_it", str(steps)),
                *("-rtol", "0"),
                *("-products", str(PRODUCTS)),
                *("-results", str(results)),
            ]
            manifest = ["pixi", "run", "-q", "--manifest-path", str(SOURCE / "pixi.toml")]
            start(self.ranks, ["python", str(SOURCE / PROGRAM), *options], launcher=manifest)
            row = pd.read_csv(results).iloc[0]
        self.unknowns, self.iterations = int(row["DOFs"]), int(row["CG iterations"])
        self.apply_seconds = min(self.apply_seconds, self.unknowns / (row["MatMult MDOF/s"] * 1e6))
        return self.unknowns / (row["CG MDOF/s"] * 1e6)

    def measure(self, steps: int, repeats: int) -> float:
        """The program ``repeats`` times: the seconds of one step of conjugate gradients, the
        fastest."""
        return min(self.once(steps) for _ in range(repeats))
