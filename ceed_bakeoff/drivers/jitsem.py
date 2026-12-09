"""The bake-off on jitsem: the form's kernels on the continuous space (or the discontinuous one of
the DG problems), and conjugate gradients as a PETSc KSP made once (``jitsem.linalg.petsc.ksp``,
of type ``jitsem_cg``: the vector work of a step in the operator's pass where it can be).

On a continuous space the KSP is on the space's DM: its vectors hold each unknown once and leave
out the boundary unknowns. PETSc's options under ``bp_`` act on it (``-bp_ksp_type cg`` for
PETSc's own KSPCG, ``-bp_ksp_view``).
"""

from importlib import metadata

import numpy as np
import ufl
from jitsem.forms import kernels
from jitsem.linalg import petsc

import jitsem as jm
from jitsem import fem

#: The ``device`` setting: the kernel backend of that name (jitsem.forms.kernels), until jitsem
#: has devices of its own: each one named, none chosen for you. ``occa``: the compiled kernels
#: alone (a form they cannot do is refused); ``ffcx``: FFCx's kernels on MFEM's spaces;
#: ``numpy``: the plain NumPy backend, one process only.
DEVICES = ("occa", "ffcx", "numpy")
PRECISIONS = ("f64",)


class Jitsem:
    """The problem ``spec`` on jitsem's ``device`` in ``precision``."""

    differs = "conjugate gradients as a PETSc KSP of type jitsem_cg, made once"

    def __init__(self, spec, device: str, precision: str) -> None:
        if device not in DEVICES:
            raise SystemExit(f"jitsem has no device {device!r}: there are {', '.join(DEVICES)}")
        if precision not in PRECISIONS:
            raise SystemExit(f"jitsem's bake-off runs in {', '.join(PRECISIONS)}, not {precision}")
        kernels.use(device)
        self.version = metadata.version("jitsem")

        mesh = jm.Mesh.box(spec.shape)
        self.comm = mesh.GetComm()
        if spec.functions == "dg":
            self._discontinuous(spec, mesh)
            return
        shape = (spec.components,)
        space = jm.FunctionSpace(mesh, "CG", spec.degree, shape=shape)
        u, v = jm.TrialFunction(space), jm.TestFunction(space)
        if spec.quadrature == "lobatto":
            dx = fem.dx(mesh, quadrature="lumped")
        else:
            dx = fem.dx(mesh, degree=2 * spec.degree + 3)
        if spec.operator == "mass":
            a = ufl.inner(u, v) * dx
        else:
            a = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
        if spec.components == 1:
            f, zero = 1.0, 0.0
        else:
            f = ufl.as_vector([1.0 / np.sqrt(3.0)] * 3)
            zero = ufl.as_vector([0.0] * 3)
        load = fem.linearForm(ufl.inner(f, v) * fem.dx(mesh, degree=2 * spec.degree)).assemble()
        bc = fem.DirichletBC(space, zero)

        self.space = space
        self.unknowns = space.numDofs
        self._made(fem.operator(a, bcs=[bc]), load)

    def _discontinuous(self, spec, mesh) -> None:
        """The DG problem: degree p on each cell on Gauss-Lobatto nodes, p + 1 Gauss points on
        cells and faces; for Laplace the symmetric interior penalty method, the penalty of a
        face between cells (p + 1)^2 / h and of a boundary face twice that, which imposes zero
        there (``fem.face_penalty``, ``fem.boundary_penalty``)."""
        space = jm.FunctionSpace(mesh, "DG", spec.degree)
        u, v = jm.TrialFunction(space), jm.TestFunction(space)
        rule = {"degree": 2 * spec.degree + 1}
        dx, dS, ds = fem.dx(mesh, **rule), fem.dS(mesh, **rule), fem.ds(mesh, **rule)  # noqa: N806
        if spec.operator == "mass":
            a = ufl.inner(u, v) * dx
        else:
            n = jm.FacetNormal(mesh)
            jump, avg, grad, inner = ufl.jump, ufl.avg, ufl.grad, ufl.inner
            a = (
                inner(grad(u), grad(v)) * dx
                - inner(avg(grad(u)), jump(v, n)) * dS
                - inner(jump(u, n), avg(grad(v))) * dS
                + fem.face_penalty(space) * inner(jump(u, n), jump(v, n)) * dS
                - inner(grad(u), n) * v * ds
                - u * inner(grad(v), n) * ds
                + fem.boundary_penalty(space) * u * v * ds
            )
        load = fem.linearForm(v * fem.dx(mesh, degree=2 * spec.degree)).assemble()

        self.space = space
        self.unknowns = space.numDofs
        self._made(fem.operator(a), load)

    def _made(self, operator, load) -> None:
        """The KSP of ``operator``, made once, and the vectors a timed application works on."""
        self.operator, self.load = operator, load
        self.solution = jm.Function(self.space)
        self.ksp = petsc.ksp(operator, prefix="bp_", options={"ksp_type": "jitsem_cg"})
        self.matrix = self.ksp.getOperators()[0]
        self.x, self.y = self.matrix.createVecs()
        # What apply() applies the operator to: not a constant, which Laplace sends to zero.
        self.x.array[:] = np.cos(np.arange(self.x.getLocalSize()))

    def solve(self, iterations: int) -> int:
        """Conjugate gradients from zero, exactly ``iterations`` steps. The steps taken."""
        self.ksp.setTolerances(rtol=0.0, atol=0.0, max_it=iterations)
        self.solution.array[:] = 0.0
        return petsc.solve(self.ksp, self.load, self.solution)

    def apply(self) -> None:
        """The KSP's matrix once, as a step of the solver applies it: the exchange included."""
        self.matrix.mult(self.x, self.y)
