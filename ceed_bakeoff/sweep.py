r"""A problem at Kronbichler's sizes, for several frameworks
==========================================================

M. Kronbichler's deal.II programs (``recipes/ceed-benchmarks-dealii``), given no size,
run every level of their ladder from a few cells up to a few million unknowns a process
(``common.levels``); here up to ``largest`` unknowns. This runs a problem's ``main.py`` the same
way, for each framework, each degree and each of those levels, so that every framework applies
its operator on the very same cells. It measures only; ``draw.py`` draws.

The other frameworks do not change from one jitsem commit to the next, so they are measured
once and kept as reference rows on this machine, outside the repository (``common.REFERENCE``):

    python sweep.py codes=[mfem/cpu,mfem/ceed-cpu,dealii/cpu] reference=true

A row is kept as soon as it is measured, and a point already among the reference rows is not
measured again: a sweep that is stopped, or widened (more degrees, a larger ``largest``), measures
only what is missing. After that ``python sweep.py`` measures jitsem alone, and
``python draw.py <its folder>`` draws it beside them.

Run it on one process. Each point is a run of ``main.py`` of its own, in a folder of this run's
folder: ``<code>-<device>/p<degree>-s<level>/row.json``. The frameworks that run in
``main.py``'s own processes (jitsem) are started with ``mpiexec -n ranks``; the others
start their own program on ``ranks`` processes. A point that fails is logged and the sweep goes
on. ``degrees=[3,6]`` sweeps other degrees; ``largest`` is the largest size in unknowns
(``largest=3e5`` for a quick look).
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import jitsem as jm  # noqa: E402
from common import keep, levels, reference, rows  # noqa: E402

#: The frameworks that run in ``main.py``'s own processes; the others start a program.
IN_PROCESS = ("jitsem",)

settings = jm.Settings(
    problem="bp3",
    codes=["jitsem/occa"],
    degrees=[6],
    ranks=4,
    repeats=3,
    reference=False,
    largest=1e7,
)
run = jm.start(settings)
main = HERE / run.problem / "main.py"
kept = reference(run.problem)
done_before = {
    (row.code, row.device, row.degree, row.level, row.ranks) for row in kept.itertuples()
}

for degree in run.degrees:
    for level in levels(run.problem, degree, run.ranks, run.largest):
        for named in run.codes:
            code, device = named.split("/")
            if run.reference and (code, device, degree, level, run.ranks) in done_before:
                jm.print(f"{named} p={degree} s={level} kept already")
                continue
            folder = run.folder / f"{code}-{device}" / f"p{degree}-s{level}"
            start = ["mpiexec", "-n", str(run.ranks)] if code in IN_PROCESS else []
            command = [
                *start,
                sys.executable,
                str(main),
                f"code={code}",
                f"device={device}",
                f"degree={degree}",
                f"level={level}",
                f"ranks={run.ranks}",
                f"repeats={run.repeats}",
                f"hydra.run.dir={folder}",
            ]
            done = subprocess.run(command, capture_output=True, text=True)
            if done.returncode:
                jm.print(f"{named} p={degree} s={level} failed:\n{done.stderr[-1500:]}")
                continue
            if run.reference:
                keep(rows(folder))
            jm.print(f"{named} p={degree} s={level} done")

jm.print(f"rows in {run.folder}" + (" and kept as reference rows" if run.reference else ""))
