# The recipes: what jitsem is compared with

Every folder here is the build definition of somebody else's code: a `pixi.toml` holding
`[package]`, and a `recipe.yaml` or a build backend. They are packages of the workspace
(`../pixi.toml`), which builds each from its source on the machine that measures. None is
published. Our own bake-off program on MFEM, `mfem-bps`, is in `../packages/mfem-bps`.

What jitsem stands on (MFEM, OCCA, gslib, Caliper, libCEED, PETSc, petsc4py, SLEPc) is built and
published by github.com/philipnickel/JitSEM-Packaging to prefix.dev/philipnickel/jitsem-stack, and
jitsem itself by github.com/philipnickel/JitSEM.

| Folder | Package | Built with | What |
|---|---|---|---|
| `p4est/` | `p4est` 2.8.7 | recipe | Forests of octrees in parallel, with libsc, for deal.II's distributed meshes. An autotools project |
| `dealii/` | `dealii` 9.8.0 | CMake backend | Upstream deal.II, tag `v9.8.0`, no patches. Compared with, not built on: MPI, p4est, its bundled Kokkos and Boost, nothing else |
| `ceed-benchmarks-dealii/` | `ceed-benchmarks-dealii` 2025.9.3 | recipe | M. Kronbichler's deal.II programs for the bake-off problems, at one commit (no releases, no stated licence: fetched, not copied). Installs `ceed-dealii-bp1` to `-bp6` and the variants |
| `multigrid-dealii/` | `multigrid-dealii` 2025.12.11 | recipe | Three programs of M. Kronbichler's deal.II multigrid experiments, at one commit (LGPL-2.1): the DG Laplace operator alone and in conjugate gradients, and the Poisson problem on DG solved with his multigrid. The first two are patched to the bake-off's DG problem (`unit-cube-and-gauss-lobatto.patch`): the unit cube in n x n x n cells, not a sheared box, and the basis on Gauss-Lobatto nodes in the solver as well; the third is upstream's. Installs `dealii-dg-matvec`, `dealii-dg-solver` and `dealii-dg-poisson` |
| `benchmark-dolfinx/` | `benchmark-dolfinx` 2026.11.27 | recipe | The UKRI matrix-free Laplace benchmark on conda-forge's DOLFINx 0.11, at one commit of its main branch. Installs `bench_dolfinx` |
| `exadg/` | `exadg` 2026.11.12 | recipe | Programs of ExaDG, the discontinuous Galerkin solvers of Fehn, Kronbichler, Wall and others on deal.II, at one commit of its master, which needs deal.II 9.8 (GPL-3.0): the Taylor-Green vortex with the dual splitting scheme, which jitsem's DG Navier-Stokes is compared with, and the throughput programs of the Poisson and the Navier-Stokes operators. The first is patched (`steps-and-equal-order.patch`) to read a limit on the number of steps and a pressure of the velocity's degree from its input file; left out, it is upstream's. A second patch (`no-trilinos-and-libcxx.patch`) makes ExaDG compile against a deal.II without Trilinos and PETSc and with libc++ |

```
p4est ─────> dealii ─────> ceed-benchmarks-dealii          benchmark-dolfinx
                      ├────> multigrid-dealii
                      └────> exadg
```

## Compiler flags

**What is published is portable; what is measured is native** (decided 2026-12-07).

The stack in the channel is built with conda-forge's flags and nothing that names a processor:
a package there has to run on the machine of whoever installs it. jitsem's speed does not come
from those libraries anyway: OCCA compiles the kernels when they first run, with
`OCCA_CXXFLAGS = "-O3 -march=native"` (`../pixi.toml`), for the machine they run on.

Everything here is the opposite: never published, measured on one machine, and built with
`-march=native` for it: deal.II and the codes on it, `mfem-bps`, and MFEM itself. MFEM is the one
package that has to be both, so it is built twice from one recipe: the build variant `arch`
(`generic` or `native`) decides the flag, and each build records its choice as a repodata v3
flag (CEP-45), `mfem[flags=[arch:native]]`. Only the portable build is published; this workspace
builds the native one and asks for it by that flag. A native artifact is a fact about the
machine that made it, so it never travels.
