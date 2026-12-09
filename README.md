# JitSEM-Benchmarks

[jitsem](https://github.com/philipnickel/JitSEM) measured beside the codes it is compared with:
MFEM (with and without libCEED), deal.II (M. Kronbichler's bake-off and multigrid programs,
ExaDG) and FEniCSx/DOLFINx.

| Place | Holds |
|---|---|
| `ceed_bakeoff/` | the CEED bake-off problems (BP1 to BP6, the DG variants, Poisson with multigrid): one `main.py` per problem, the drivers of each code, the older harness and Snakemake study (`ceed_bakeoff/README.md`) |
| `packages/mfem-bps/` | our bake-off program on MFEM's partial assembly |
| `recipes/` | the comparison codes, built from source here with `-march=native` (`recipes/README.md`) |
| `pixi.toml` | the one workspace: `default`, which everything runs in, and `fenicsx`, which the FEniCSx programs are started from (DOLFINx on conda-forge's PETSc) |

jitsem and the stack it stands on (MFEM, OCCA, PETSc, ...) come from the conda channels
`prefix.dev/philipnickel/jitsem` and `prefix.dev/philipnickel/jitsem-stack`, published by
JitSEM and [JitSEM-Packaging](https://github.com/philipnickel/JitSEM-Packaging). The comparison codes and
the native MFEM they are measured beside are built here on first install, which takes a while
(deal.II above all).

```sh
pixi install --all                                       # default, and fenicsx for the FEniCSx programs
pixi run --as-is mpiexec -n 4 python ceed_bakeoff/bp3/main.py   # one bake-off problem (row in outputs/)
pixi run --as-is pytest -q ceed_bakeoff                     # the harness's tests
```

Results never go in git: `results/` and pictures are ignored. Timing runs are the owner's to
start.
