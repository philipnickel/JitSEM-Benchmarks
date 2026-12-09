"""The bake-off on jitsem: the form's kernels on the continuous space (or the discontinuous one of
the DG problems), and the conjugate gradient
iteration of ``linalg.cg`` on the system made once.

``linalg.cg`` makes its system at every call; the other frameworks time their solver's steps
only, so the iteration is called here on a system made once.
"""

from importlib import metadata

import numpy as np
import ufl
from jitsem.forms import evaluator

import jitsem as jm
from jitsem import fem, mfem

#: The ``device`` setting and the evaluator that is it, until jitsem has devices of its own:
#: each one named, none chosen for you. ``occa``: the compiled kernels alone (a form they
#: cannot do is refused); ``ffcx``: FFCx's kernels on MFEM's spaces; ``numpy``: the plain NumPy
#: evaluator, one process only.
DEVICES = {"occa": "kernels", "ffcx": "ffcx", "numpy": "reference"}
PRECISIONS = ("f64",)


class Jitsem:
    """The problem ``spec`` on jitsem's ``device`` in ``precision``."""

    differs = (
        "the iteration of linalg.cg on a system made once; linalg.cg itself makes that "
        "system at every call"
    )

    def __init__(self, spec, device: str, precision: str) -> None:
        if device not in DEVICES:
            raise SystemExit(f"jitsem has no device {device!r}: there are {', '.join(DEVICES)}")
        if precision not in PRECISIONS:
            raise SystemExit(f"jitsem's bake-off runs in {', '.join(PRECISIONS)}, not {precision}")
        evaluator.use(DEVICES[device])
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
        self.operator = fem.operator(a, bcs=[bc])
        self.solution = jm.Function(space)

        # The solver works on functions of the space, whose copies of an unknown shared with
        # other processes are equal: the form's kernels, then the sum over the processes put
        # on every copy (mfem.SharedUnknowns), with the boundary unknowns held at zero.
        size = space.GetVSize()
        self.rhs, self.x = mfem.Vector(size), mfem.Vector(size)
        self.ax, self.y = mfem.Vector(size), mfem.Vector(size)
        held = [int(i) for i in bc.true_dofs]
        self.system = mfem.SharedUnknowns(space, self.operator.native, held)
        np.asarray(self.rhs)[:] = load.array
        self.system.Sum(self.rhs)
        np.asarray(self.rhs)[self.system.Held()] = 0.0
        # What apply() applies the operator to: not a constant, which Laplace sends to zero.
        np.asarray(self.ax)[:] = np.cos(np.arange(size))
        self.system.Copy(self.ax)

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
        self.operator = fem.operator(a)
        self.solution = jm.Function(space)
        # A function of a discontinuous space holds the unknowns its process owns and no
        # others: the form's operator is the system, the neighbours' values fetched in it.
        size = space.GetVSize()
        self.rhs, self.x = mfem.Vector(size), mfem.Vector(size)
        self.ax, self.y = mfem.Vector(size), mfem.Vector(size)
        self.system = self.operator.native
        np.asarray(self.rhs)[:] = load.array
        np.asarray(self.ax)[:] = np.cos(np.arange(size))

    def solve(self, iterations: int) -> int:
        """Conjugate gradients from zero, exactly ``iterations`` steps. The steps taken."""
        np.asarray(self.x)[:] = 0.0
        taken, _, _, _, _ = mfem.conjugate_gradient(
            self.comm, self.system, None, self.rhs, self.x, 0.0, 0.0, iterations, False
        )
        self.solution.array[:] = np.asarray(self.x)
        return taken

    def apply(self) -> None:
        """The operator once, as a step of the solver applies it: the exchange included."""
        self.system.Mult(self.ax, self.y)
