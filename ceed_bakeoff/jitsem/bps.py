"""The CEED bake-off problems BP1 to BP6 on jitsem, and the same on MFEM's partial assembly.

Each is a solve by conjugate gradients without a preconditioner, on the unit cube divided into
hexahedra, with continuous functions of degree p:

====  =========  ==========  =====================================
 BP   operator   components  quadrature points per direction
====  =========  ==========  =====================================
 1    mass       1           p + 2, Gauss
 2    mass       3           p + 2, Gauss
 3    Laplace    1           p + 2, Gauss
 4    Laplace    3           p + 2, Gauss
 5    Laplace    1           p + 1, Gauss-Lobatto (the nodes)
 6    Laplace    3           p + 1, Gauss-Lobatto (the nodes)
====  =========  ==========  =====================================

The variant is the one of MFEM's ``tests/benchmarks/bench_ceed.cpp``: the unknowns on the whole
boundary are held at zero in every problem (the mass problems too), the load is the constant 1
(for vectors (1, 1, 1) / sqrt(3)), and the measure of speed is unknowns times iterations per
second with the boundary unknowns counted. libCEED's and deal.II's variants differ in the
boundary values of BP1 and BP2, in the load and in the preconditioner (README.md).

The same on discontinuous functions (``dg=True``), which the bake-off does not have; the two
that M. Kronbichler's deal.II programs time (``matvec_dg``, ``solver_dg`` of his ``multigrid``
repository):

=====  =========================================  ================================
 DG    operator                                   quadrature points per direction
=====  =========================================  ================================
 1     mass                                       p + 1, Gauss
 3     Laplace, symmetric interior penalty        p + 1, Gauss, cells and faces
=====  =========================================  ================================

Functions of degree p on each cell, on Gauss-Lobatto nodes; no unknown is held. The penalty
of a face between cells is (p + 1)^2 / h, of a boundary face twice that, which imposes zero
there (``fem.face_penalty``, ``fem.boundary_penalty``; on this mesh what his programs take).
"""

from dataclasses import dataclass

import numpy as np
import ufl
from jitsem.linalg import petsc

import jitsem as jm
from jitsem import fem, mfem

MASS = (1, 2)
VECTOR = (2, 4, 6)
LOBATTO = (5, 6)


@dataclass
class Problem:
    """One bake-off problem on one mesh: what both codes solve."""

    number: int
    degree: int
    mesh: jm.mesh.Mesh
    space: jm.FunctionSpace
    #: The form, in UFL.
    form: ufl.Form
    #: The load, assembled.
    load: jm.Function
    #: The boundary values: zero on the whole boundary. None on discontinuous functions,
    #: where the form's boundary terms impose them.
    bc: fem.DirichletBC | None
    #: On discontinuous functions.
    dg: bool = False

    @property
    def unknowns(self) -> int:
        """The unknowns over all processes, those on the boundary included."""
        return self.space.numDofs

    @property
    def points(self) -> int:
        """Quadrature points per direction."""
        return self.degree + (1 if self.dg or self.number in LOBATTO else 2)


def problem(number: int, degree: int, cells, comm=None, dg: bool = False) -> Problem:
    """Problem ``number`` (1 to 6) of ``degree`` on ``cells`` hexahedra per direction.

    With ``dg`` the problem of that number on discontinuous functions: 1 or 3.
    """
    options = {} if comm is None else {"comm": comm}
    if dg:
        return _discontinuous(number, degree, jm.Mesh.box(tuple(cells), **options))
    if number not in range(1, 7):
        raise ValueError(f"the bake-off problems are numbered 1 to 6, not {number}")
    mesh = jm.Mesh.box(tuple(cells), **options)
    components = 3 if number in VECTOR else 1
    V = jm.FunctionSpace(mesh, "CG", degree, shape=(components,))  # noqa: N806
    u, v = jm.TrialFunction(V), jm.TestFunction(V)
    if number in LOBATTO:
        dx = fem.dx(mesh, quadrature="lumped")
    else:
        dx = fem.dx(mesh, degree=2 * degree + 3)
    if number in MASS:
        a = ufl.inner(u, v) * dx
    else:
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
    if components == 1:
        f, zero = 1.0, 0.0
    else:
        f = ufl.as_vector([1.0 / np.sqrt(3.0)] * 3)
        zero = ufl.as_vector([0.0] * 3)
    load = fem.linearForm(ufl.inner(f, v) * fem.dx(mesh, degree=2 * degree)).assemble()
    return Problem(number, degree, mesh, V, a, load, fem.DirichletBC(V, zero))


def _discontinuous(number: int, degree: int, mesh: jm.mesh.Mesh) -> Problem:
    if number not in (1, 3):
        raise ValueError(f"the problems on discontinuous functions are 1 and 3, not {number}")
    V = jm.FunctionSpace(mesh, "DG", degree)  # noqa: N806
    u, v = jm.TrialFunction(V), jm.TestFunction(V)
    # Gauss with p + 1 points a direction, on cells and on faces.
    rule = {"degree": 2 * degree + 1}
    dx, dS, ds = fem.dx(mesh, **rule), fem.dS(mesh, **rule), fem.ds(mesh, **rule)  # noqa: N806
    if number == 1:
        a = ufl.inner(u, v) * dx
    else:
        n = jm.FacetNormal(mesh)
        jump, avg, grad, inner = ufl.jump, ufl.avg, ufl.grad, ufl.inner
        a = (
            inner(grad(u), grad(v)) * dx
            - inner(avg(grad(u)), jump(v, n)) * dS
            - inner(jump(u, n), avg(grad(v))) * dS
            + fem.face_penalty(V) * inner(jump(u, n), jump(v, n)) * dS
            - inner(grad(u), n) * v * ds
            - u * inner(grad(v), n) * ds
            + fem.boundary_penalty(V) * u * v * ds
        )
    load = fem.linearForm(v * fem.dx(mesh, degree=2 * degree)).assemble()
    return Problem(number, degree, mesh, V, a, load, None, dg=True)


class System:
    """The system conjugate gradients solve, made once: what a timed solve and a timed
    application work on.

    A function of a continuous space holds copies of the unknowns its process shares with
    others. There are two ways to solve on that, and the right-hand side is in both the load
    summed over the processes that share an unknown:

    - ``on_functions`` (jitsem): the solver works on such functions, every copy equal, and
      counts each unknown once. The operator is the form's on them (``mfem.SharedUnknowns``:
      the kernels, then the sum over the processes put on every copy) with the boundary
      unknowns held. This is what ``linalg.cg`` puts together at every call.
    - otherwise (MFEM): the solver works on one copy of each unknown, and the operator is the
      form's between those (P^T A P, with the exchange between processes inside it) with the
      boundary unknowns held: what MFEM's ``FormLinearSystem`` makes of a partially assembled
      form. (Through the bindings FormLinearSystem leaves its operator referring to a list
      that is gone after the call, so it is put together here.)
    """

    def __init__(self, p: Problem, native: mfem.Operator, on_functions: bool) -> None:
        space = p.space
        self.comm = space.mesh.GetComm()
        self._native = native
        self._space = space
        # A function of a discontinuous space holds the unknowns its process owns and no
        # others: the form's operator is the system, the neighbours' values fetched in it.
        self.on_functions = on_functions or p.dg
        size = space.GetVSize() if self.on_functions else space.GetTrueVSize()
        self.rhs, self.unknowns = mfem.Vector(size), mfem.Vector(size)
        self.x, self.y = mfem.Vector(size), mfem.Vector(size)
        np.asarray(self.unknowns)[:] = 0.0
        # Not a constant: the Laplace operators send those to zero.
        np.asarray(self.x)[:] = np.cos(np.arange(size))
        if p.dg:
            self.operator = native
            np.asarray(self.rhs)[:] = p.load.array
            return
        held = [int(i) for i in p.bc.true_dofs]
        # The held values are zero: nothing of them moves to the right-hand side.
        if on_functions:
            self.operator = mfem.SharedUnknowns(space, native, held)
            np.asarray(self.rhs)[:] = p.load.array
            self.operator.Sum(self.rhs)
            self.operator.Copy(self.x)
            np.asarray(self.rhs)[self.operator.Held()] = 0.0
        else:
            self._shared = space.GetProlongationMatrix()
            self._owned = mfem.RAPOperator(self._shared, native, self._shared)
            self.operator = mfem.ConstrainedOperator(self._owned, held)
            p.load.mfem.ParallelAssemble(self.rhs)
            np.asarray(self.rhs)[held] = 0.0

    def owned(self, vector: mfem.Vector) -> np.ndarray:
        """One of the system's vectors on the unknowns this process owns."""
        if not self.on_functions or self.operator is self._native:
            return np.array(vector)
        f = jm.Function(self._space)
        f.array[:] = np.asarray(vector)
        out = mfem.Vector(self._space.GetTrueVSize())
        f.mfem.GetTrueDofs(out)
        return np.array(out)

    def apply(self) -> None:
        """The operator once, as a step of the solver applies it: the exchange included."""
        self.operator.Mult(self.x, self.y)


class Jitsem:
    """The problem on jitsem: the form's kernels on the continuous space, and the conjugate
    gradient iteration of ``linalg.cg``.

    The iteration is called on the system made once (`System`), not through ``linalg.cg``,
    which makes that system at every call: the other codes' programs time their solver's
    steps only. ``test_bps.py`` holds the two to the same solution.
    """

    name = "jitsem"

    def __init__(self, p: Problem) -> None:
        self.problem = p
        self.operator = fem.operator(p.form, bcs=[] if p.bc is None else [p.bc])
        self.solution = jm.Function(p.space)
        self.system = System(p, self.operator.native, on_functions=True)

    def solve(self, iterations: int, tol: float = 0.0) -> int:
        """Conjugate gradients from zero: ``iterations`` steps at most. The steps taken."""
        system = self.system
        np.asarray(system.unknowns)[:] = 0.0
        taken, _, _, _, _ = mfem.conjugate_gradient(
            system.comm,
            system.operator,
            None,
            system.rhs,
            system.unknowns,
            tol,
            0.0,
            iterations,
            False,
        )
        self.solution.array[:] = np.asarray(system.unknowns)
        return taken

    def apply(self) -> None:
        self.system.apply()


class Ksp:
    """The problem on jitsem with PETSc's conjugate gradients (``jitsem.linalg.petsc.ksp``).

    The KSP is on the space's DM: its vectors hold each unknown once and leave out the boundary
    unknowns, which PETSc keeps at their values (constrained in the DM's sections), and its
    matrix applies the form's kernels between the rest. PETSc's options under ``bp_`` decide
    the solve (``-bp_ksp_type``, ``-bp_ksp_monitor``, ``-bp_ksp_view``).
    """

    name = "jitsem-ksp"

    def __init__(self, p: Problem) -> None:
        self.problem = p
        self.operator = fem.operator(p.form, bcs=[] if p.bc is None else [p.bc])
        self.solution = jm.Function(p.space)
        self.ksp = petsc.ksp(self.operator, prefix="bp_")
        self.matrix = self.ksp.getOperators()[0]
        self.x, self.y = self.matrix.createVecs()
        # Not a constant: the Laplace operators send those to zero.
        self.x.array[:] = np.cos(np.arange(self.x.getLocalSize()))

    def solve(self, iterations: int, tol: float = 0.0) -> int:
        """Conjugate gradients from zero: ``iterations`` steps at most. The steps taken."""
        self.ksp.setTolerances(rtol=tol, atol=0.0, max_it=iterations)
        self.solution.array[:] = 0.0
        return petsc.solve(self.ksp, self.problem.load, self.solution)

    def apply(self) -> None:
        """The KSP's matrix once, as a step of the solver applies it."""
        self.matrix.mult(self.x, self.y)


#: MFEM's tables of rules, kept: the rules they hand out live in them.
_GAUSS = mfem.IntegrationRules(0, 0)
_LOBATTO = mfem.IntegrationRules(0, 1)


class Mfem:
    """The same problem on MFEM's partial assembly and its own CGSolver, in this process.

    It shares the mesh, the space and the assembled load with the jitsem side; the operator
    and the solver are MFEM's.
    """

    name = "mfem"

    def __init__(self, p: Problem) -> None:
        if p.dg:
            raise NotImplementedError(
                "the in-process MFEM side has the continuous problems only: MFEM's interior "
                "penalty integrator is not among jitsem's bindings. mfem-bps "
                "(packages/mfem-bps) has the discontinuous ones"
            )
        self.problem = p
        space, degree = p.space, p.degree
        cube = mfem.GeometryType.CUBE.value
        if p.number in LOBATTO:
            self._rule = _LOBATTO.Get(cube, 2 * degree - 1)
        else:
            self._rule = _GAUSS.Get(cube, 2 * degree + 3)
        if p.number in MASS:
            integrator = (
                mfem.VectorMassIntegrator() if p.number in VECTOR else mfem.MassIntegrator()
            )
        elif p.number in VECTOR:
            integrator = mfem.VectorDiffusionIntegrator()
        else:
            integrator = mfem.DiffusionIntegrator()
        integrator.SetIntRule(self._rule)
        self.form = mfem.ParBilinearForm(space)
        self.form.SetAssemblyLevel(mfem.AssemblyLevel.PARTIAL)
        self.form.AddDomainIntegrator(integrator)
        self.form.Assemble()
        self.solution = jm.Function(space)
        self.system = System(p, self.form, on_functions=False)
        self._solver = mfem.CGSolver(space.mesh.GetComm())
        self._solver.SetOperator(self.system.operator)
        self._solver.SetPrintLevel(-1)

    def solve(self, iterations: int, tol: float = 0.0) -> int:
        system = self.system
        self._solver.SetRelTol(tol)
        self._solver.SetAbsTol(0.0)
        self._solver.SetMaxIter(iterations)
        np.asarray(system.unknowns)[:] = 0.0
        self._solver.Mult(system.rhs, system.unknowns)
        self.solution.mfem.SetFromTrueDofs(system.unknowns)
        return self._solver.GetNumIterations()

    def apply(self) -> None:
        self.system.apply()


CODES = {"jitsem": Jitsem, "jitsem-ksp": Ksp, "mfem": Mfem}
