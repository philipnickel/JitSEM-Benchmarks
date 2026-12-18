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
``recipes/multigrid-dealii``). What is measured is a step of conjugate gradients: unknowns times
steps per second and per core, the fastest of several.

Run it with ``python main.py``. Any setting changes from the command line: ``python main.py
degree=6 level=16 ranks=4``. Every framework runs as a program of its own, which this script
starts on ``ranks`` processes (jitsem's is JitSEM's own, ``drivers/jitsem.py``): ``python
main.py code=mfem device=cpu ranks=4``, ``python main.py code=dealii device=cpu ranks=4``. The
row goes into the run's folder, ``outputs/<date>/<time>/row.json``, beside its settings
(``.hydra/``) and its log.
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
# size (Kronbichler's ``level``, or without one about ``nodes`` mesh nodes), and how many
# steps of conjugate gradients are timed. Every framework runs as a program of its own, which
# this script starts on ``ranks`` processes.

settings = jm.Settings(
    code="jitsem",
    device="occa",
    precision="f64",
    degree=4,
    nodes=3e5,
    level=16,
    repeats=3,
    steps=50,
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
# A step of conjugate gradients without a preconditioner: the framework's program solves
# ``steps`` steps (or to its own tolerance) ``repeats`` times after one untimed step, where
# kernels are compiled and memory is first touched, and the fastest counts.

step = measure(driver, run)

# %%
# The row
# -------
# Unknowns times steps per second and per core, written with what it was measured on into
# ``row.json``; beside it, the reference rows of the other frameworks on this machine at the
# same degree, cells and ranks (``common.reference``, kept by ``sweep.py reference=true``).

row = record(spec, driver, run, step=step)
jm.print(f"{run.code} on {run.device}: {row['rate_per_core'] / 1e6:.1f} MDoF/s per core")
if "apply_rate_per_core" in row:
    alone = row["apply_rate_per_core"] / 1e6
    jm.print(f"{run.code} on {run.device}: {alone:.1f} MDoF/s per core, the operator alone")
others = reference(spec.name)
others = others[
    (others["degree"] == spec.degree)
    & (others["level"] == spec.level)
    & (others["ranks"] == row["ranks"])
    & ((others["code"] != run.code) | (others["device"] != run.device))
]
for other in others.itertuples():
    jm.print(f"{other.code} on {other.device}: {other.rate_per_core / 1e6:.1f} (reference)")
