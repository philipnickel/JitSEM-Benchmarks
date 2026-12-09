"""A driver per framework: each builds a bake-off problem (``common.Spec``) its own way and then
solves it (``solve(iterations)``, the steps taken) and applies its operator once (``apply()``).

A driver that starts a compiled program of its own (``drivers/program.py``) times in that
program instead: it has ``measure(iterations, repeats, applications)`` and no ``solve`` or
``apply``, and it is given the ``ranks`` the program runs on.

Each also says what it is: ``unknowns`` (all of them, the boundary's counted), ``version`` and
``differs``, what it does differently from the problem as stated (empty if nothing).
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
    """The driver of ``code`` for ``spec``; ``ranks`` goes to those that start a program."""
    driver = get(code)
    if hasattr(driver, "measure"):
        from mpi4py import MPI

        if MPI.COMM_WORLD.size > 1:
            raise SystemExit(
                f"{code} starts its own program on ranks={ranks} processes: run this script on "
                "one process, without mpiexec"
            )
        return driver(spec, device=device, precision=precision, ranks=ranks)
    return driver(spec, device=device, precision=precision)
