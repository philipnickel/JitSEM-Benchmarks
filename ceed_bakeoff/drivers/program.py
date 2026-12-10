"""What the drivers that start a program of their own share: starting it on ``ranks`` processes
with ``mpiexec``, and the version of the conda package it came from.

A framework without Python (deal.II) or one whose Python bindings lack what is timed (MFEM's
devices are not among jitsem's bindings) is a compiled program that times the problem itself and
prints its numbers. Its driver starts that program and reads them: ``measure`` in place of
``solve`` and ``apply``. ``main.py`` then runs on one process and the ``ranks`` setting says on
how many the program runs.
"""

import json
import subprocess
import sys
from pathlib import Path


def start(ranks: int, program: list[str], launcher: list[str] | None = None) -> str:
    """Run ``program`` on ``ranks`` processes, inside ``launcher`` if given: what it printed."""
    command = [*(launcher or []), "mpiexec", "-n", str(ranks), *program]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command)} stopped with {done.returncode}:\n"
            f"{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
        )
    return done.stdout


def version(package: str, prefix: Path = Path(sys.prefix)) -> str:
    """Version and build of an installed conda package, as conda-meta records them."""
    for record in sorted((prefix / "conda-meta").glob(f"{package}-*.json")):
        data = json.loads(record.read_text())
        if data["name"] == package:
            return f"{data['version']} {data['build']}"
    return "not installed"
