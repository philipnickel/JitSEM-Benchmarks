"""A driver per framework: each starts a program of its own that builds a bake-off problem
(``common.Spec``) its own way and times its conjugate gradients, on ``ranks`` processes. Its
``measure(steps, repeats)`` is the seconds of one step, the fastest.

Each also says what it is: ``unknowns`` (all of them, the boundary's counted), ``iterations``
(the steps the timed solve took), ``version`` and ``differs``, what it does differently from the
problem as stated (empty if nothing).
"""

import importlib

#: The drivers there are: a setting ``code=<name>`` and the module and class that is it.
DRIVERS = {
    "jitsem": ("drivers.jitsem", "Jitsem"),
    "mfem": ("drivers.mfem", "Mfem"),
    "dealii": ("drivers.dealii", "Dealii"),
}


def get(code: str):
    """The driver class of ``code``."""
    if code not in DRIVERS:
        raise SystemExit(f"no driver {code!r}: there are {', '.join(DRIVERS)}")
    module, name = DRIVERS[code]
    return getattr(importlib.import_module(module), name)


def make(code: str, spec, device: str, precision: str, ranks: int):
    """The driver of ``code`` for ``spec``, whose program runs on ``ranks`` processes."""
    from mpi4py import MPI

    if MPI.COMM_WORLD.size > 1:
        raise SystemExit(
            f"{code} starts its own program on ranks={ranks} processes: run this script on "
            "one process, without mpiexec"
        )
    return get(code)(spec, device=device, precision=precision, ranks=ranks)
