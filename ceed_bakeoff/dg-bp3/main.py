r"""DG-BP3: the Laplace operator on discontinuous functions
=======================================================

BP3 on discontinuous functions, the problem M. Kronbichler's ``matvec_dg`` (kronbichler/multigrid)
times: the Laplace operator of functions of degree :math:`p` on each hexahedron, on its
Gauss-Lobatto nodes, by the symmetric interior penalty method,

.. math::

    a(u, v) = (\nabla u, \nabla v) - \langle \{\nabla u\}, [v] \rangle
    - \langle [u], \{\nabla v\} \rangle + \langle \sigma [u], [v] \rangle,

over cells and faces with :math:`p + 1` Gauss points per direction, the penalty
:math:`\sigma = (p + 1)^2 / h` on a face between cells and twice that on the boundary, which
imposes zero there. libCEED has no interior penalty operator, so this is jitsem, MFEM and
deal.II.

The size is his: ``level`` cells per direction of the unit cube (his program as patched in
``recipes/multigrid-dealii``). What is measured is the operator alone: unknowns per
second of one application, the exchange between processes included, the fastest of several.

Run it with ``mpiexec -n 4 python main.py``. Any setting changes from the command line:
``mpiexec -n 4 python main.py degree=6 level=16``. MFEM and deal.II run as programs of their
own, which this script starts on ``ranks`` processes: ``python main.py code=mfem device=cpu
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
    level=16,
    repeats=3,
    applications=10,
    ranks=4,
)
run = jm.start(settings)

# %%
# The problem
# -----------
# Laplace, one component, on discontinuous functions, ``level`` cells per direction of the
# unit cube.

spec = Spec(
    name="dg-bp3",
    operator="laplace",
    components=1,
    quadrature="gauss",
    degree=run.degree,
    nodes=run.nodes,
    level=run.level,
    functions="dg",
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
