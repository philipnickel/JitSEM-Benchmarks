r"""BP2: the mass operator, vector, p + 2 Gauss points
==================================================

The second of the CEED bake-off problems: BP1 with three components, the mass operator applied
to each of them alike on continuous functions of degree :math:`p` on hexahedra, :math:`p + 2`
Gauss points per direction. Three components share the geometry, so a framework that applies
them together reads it once for three. The operator is that of

.. math::

    \mathbf{u} = (1, 1, 1) / \sqrt{3} \text{ on the unit cube}, \qquad \mathbf{u} = 0
    \text{ on its boundary},

as MFEM's ``tests/benchmarks/bench_ceed.cpp`` states it. What is measured is the operator alone,
as M. Kronbichler's deal.II programs plot it: unknowns (the boundary's counted) per second of
one application, the exchange between processes included, the fastest of several. The size is
his: ``level`` gives the box his program makes at that level (``common.ladder``).

Run it with ``mpiexec -n 4 python main.py``. Any setting changes from the command line:
``mpiexec -n 4 python main.py degree=6 level=44``. MFEM and deal.II run as programs of their
own, which this script starts on ``ranks`` processes: ``python main.py code=mfem device=ceed-cpu
ranks=4``, ``python main.py code=dealii device=cpu ranks=4``. The row goes into the run's folder,
``outputs/<date>/<time>/row.json``, beside its settings (``.hydra/``) and its log.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # common.py and drivers/, one folder up

import drivers
import jitsem as jm
from common import Spec, measure, record, reference

# %%
# Settings
# --------
# The framework (``code``) and what it runs on (``device``, ``precision``), the degree, the
# size (Kronbichler's ``level``, or without one about ``nodes`` mesh nodes), and how often the
# operator is timed. ``ranks`` is read only by a framework run as a
# program of its own (``mfem``, ``dealii``), which starts it on that many processes; the others
# run on the processes ``mpiexec`` started this script on.

settings = jm.Settings(
    code="jitsem",
    device="occa",
    precision="f64",
    degree=4,
    nodes=3e5,
    level=40,
    repeats=3,
    applications=10,
    ranks=4,
)
run = jm.start(settings)

# %%
# The problem
# -----------
# Mass, three components, :math:`p + 2` Gauss points per direction,
# on the mesh Kronbichler's program makes at ``level``, or on a cube of about ``nodes``
# mesh nodes.

spec = Spec(
    name="bp2",
    operator="mass",
    components=3,
    quadrature="gauss",
    degree=run.degree,
    nodes=run.nodes,
    level=run.level,
)

# %%
# The framework
# -------------
# Its driver builds the mesh, the space, the operator and the load its own way.

driver = drivers.make(run.code, spec, run.device, run.precision, run.ranks)
jm.print(f"{run.code} on {run.device}: {'x'.join(map(str, spec.shape))} cells")

# %%
# Time it
# -------
# The operator alone, the exchange between processes included: one application untimed, where
# kernels are compiled and memory is first touched, then the fastest of ``repeats`` runs of
# ``applications`` applications. A framework run as a program of its own times itself.

apply = measure(driver, run)

# %%
# The row
# -------
# Unknowns per second, written with what it was measured on into ``row.json``; beside it, the
# reference rows of the other frameworks on this machine at the same degree, cells and ranks
# (``common.reference``, kept by ``sweep.py reference=true``).

row = record(spec, driver, run, apply=apply)
jm.print(f"{run.code} on {run.device}: {row['apply_rate'] / 1e6:.1f} million unknowns per second")
others = reference(spec.name)
others = others[
    (others["degree"] == spec.degree)
    & (others["level"] == spec.level)
    & (others["ranks"] == row["ranks"])
    & ((others["code"] != run.code) | (others["device"] != run.device))
]
for other in others.itertuples():
    jm.print(f"{other.code} on {other.device}: {other.apply_rate / 1e6:.1f} (reference)")
