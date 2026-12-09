r"""DG Poisson: a solve with multigrid, M. Kronbichler's ``poisson_dg``
=====================================================================

Not an operator alone, as the bake-off problems are, but a whole solve: how fast a framework
solves the Poisson problem on discontinuous functions with its own multigrid. The problem is
the one of M. Kronbichler's ``poisson_dg`` (kronbichler/multigrid, built as
``dealii-dg-poisson``) on its own mesh, so that jitsem, deal.II and ExaDG (its Poisson solver,
patched onto this problem) solve the same thing:

.. math::

    -\Delta u = 3 (3 \pi)^2 \sin(3 \pi x) \sin(3 \pi y) \sin(3 \pi z)
    \text{ on the box}, \qquad u = 0 \text{ on its boundary},

the box :math:`(-1, 1)^3` with its first ``level % 3`` directions doubled to :math:`(-1, 3)`,
in :math:`2^\text{level}` equal cubes (his doubling mesh), on functions of degree :math:`p` on
each, by the symmetric interior penalty method with :math:`p + 1` Gauss points per direction
(``drivers/poisson.py`` says more). Conjugate gradients from zero, preconditioned by one V-cycle
of the framework's own multigrid, until the residual is ``tolerance`` times the first one. What
is measured is unknowns solved per second: the unknowns over the wall time of one solve, the
fastest of ``repeats`` after one that is not timed; what is made once before (operator,
multigrid, load) is not in it.

Run it with ``mpiexec -n 4 python main.py``; deal.II and ExaDG with ``python main.py
code=dealii device=cpu ranks=4``, ``code=exadg`` (each starts its own program on ``ranks``
processes). The row goes into the run's folder, ``outputs/<date>/<time>/row.json``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # common.py and drivers/, one folder up

import jitsem as jm
from common import Spec, fastest, record, reference
from drivers import poisson

# %%
# Settings
# --------
# The framework (``code``) and what it runs on (``device``), the degree, the size (``level``:
# ``2**level`` cells), the solves timed, and the reduction of the residual a solve is taken to.

settings = jm.Settings(
    code="jitsem",
    device="occa",
    precision="f64",
    degree=6,
    level=12,
    repeats=4,
    tolerance=1e-8,
    ranks=4,
)
run = jm.start(settings)

# %%
# The problem
# -----------

spec = Spec(
    name="dg-poisson",
    operator="laplace",
    components=1,
    quadrature="gauss",
    degree=run.degree,
    nodes=0,
    level=run.level,
    functions="dg",
)

# %%
# The framework
# -------------
# jitsem in these processes; deal.II and ExaDG as programs of their own, on ``ranks``
# processes.

if run.code == "jitsem":
    driver = poisson.Jitsem(spec, run.device, run.precision, run.tolerance)
elif run.code in ("dealii", "exadg"):
    made = poisson.Dealii if run.code == "dealii" else poisson.Exadg
    driver = made(spec, run.device, run.precision, run.tolerance, run.ranks)
else:
    raise SystemExit(f"the DG Poisson solve is for jitsem, dealii and exadg, not {run.code!r}")
jm.print(f"{run.code}: {driver.cells} cells, {driver.unknowns} unknowns")

# %%
# Time it
# -------
# One solve untimed, then the fastest of ``repeats``. deal.II's and ExaDG's programs time
# themselves.

if hasattr(driver, "measure"):
    solve = driver.measure(run.repeats)
else:
    driver.solve()
    solve = fastest(run.repeats, driver.solve)
    driver.finish()

# %%
# The row
# -------

row = record(spec, driver, run, solve=solve)
jm.print(
    f"{run.code}: {row['solve_rate'] / 1e6:.1f} million unknowns solved per second, "
    f"{row['iterations']:.1f} steps, distance {row['distance']:.4e}"
)
others = reference(spec.name)
others = others[
    (others["degree"] == spec.degree)
    & (others["level"] == spec.level)
    & (others["ranks"] == row["ranks"])
    & (others["code"] != run.code)
]
for other in others.itertuples():
    jm.print(f"{other.code}: {other.solve_rate / 1e6:.1f} (reference)")
