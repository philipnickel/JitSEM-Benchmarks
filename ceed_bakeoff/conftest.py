"""The harness and jitsem's bake-off programs (jitsem/) are files beside their tests: make them
importable. jitsem's programs are timed on the compiled kernels, so their tests (marked
``kernels``) run on the OCCA kernels, as jitsem's own tests do."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "jitsem"))

_KERNELS = pytest.StashKey[object]()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "kernels: the test is about the compiled kernels and runs on them alone",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if item.get_closest_marker("kernels"):
        from jitsem.forms import kernels

        item.stash[_KERNELS] = kernels.current()
        kernels.use("occa")


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    if _KERNELS in item.stash:
        from jitsem.forms import kernels

        kernels.use(item.stash[_KERNELS])
