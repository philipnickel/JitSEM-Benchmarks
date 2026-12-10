# The CEED bake-off

jitsem beside other finite element codes on the CEED bake-off problems BP1 to
BP6. The plan and its checkpoints are the milestone "CEED bake-off
benchmarking". This folder holds the harness that runs them.
Results are not kept in git: a run writes them under `results/` (ignored). The rows measured
before 2026-12-08 are in the project's files, `benchmark-results/`.

## jitsem's program

jitsem's side of the per-problem pages (`bp1/main.py` to `dg-bp3/main.py`) is JitSEM's own
program, `applications/benchmarks/ceed_bakeoff/main.py`, kept beside jitsem's code as libCEED
keeps `examples/petsc/bps.c`. `drivers/jitsem.py` starts it from a JitSEM checkout
(`$JITSEM_SOURCE`, else `../JitSEM` beside this repository) in that checkout's environment, and
the row records the checkout's commit.

The per-problem pages measure a step of conjugate gradients, not the operator alone (decided
2026-12-10): unknowns times steps per second and per core (`rate_per_core`), read from each
framework's own timed solve. deal.II's DG program has no solve: its product interleaved with the
vector updates of conjugate gradients stands in for a step. The older `run.py` harness below
still measures the operator alone.

## The codes

Decided 2026-12-02: jitsem beside MFEM, deal.II and FEniCSx. Every
code is a program of its own; the names are the ones `run.py --codes` takes.

| Name | Program | Problems | From |
|---|---|---|---|
| `mfem` | `mfem-bps` | BP1 to BP6 | `../packages/mfem-bps/bps.cpp`, ours: MFEM 4.10 has no parallel bake-off program (its `bench_ceed.cpp` is serial and part of its build). The problems as that file states them |
| `mfem-ceed` | `mfem-bps --device ceed-cpu` | BP1 to BP6 | the same program with libCEED's operators inside MFEM (its `ceed-cpu` device) |
| `dealii` | `ceed-dealii-bp1` to `-bp6` | BP1 to BP6 | M. Kronbichler's programs (`../recipes/ceed-benchmarks-dealii/`) |
| `fenicsx` | `fenicsx/bps.py` | BP1 to BP6 | FEniCSx as ordinarily used: a UFL form, its action assembled with FFCx's generated kernel. Our script, the twin of `mfem-bps` |
| `dolfinx-ukri` | `bench_dolfinx` | BP5 only | the UKRI benchmark on DOLFINx (`../recipes/benchmark-dolfinx/`): a hand-written operator with sum factorisation, not a form |
| `jitsem` | `jitsem/run.py` | BP1 to BP6 | jitsem's own script |

BP5 is the one problem all of them have, so it is the first shared case.

What each program does differently from the problem as stated below is one
sentence in `CODES` (`harness.py`) and in every row. In short: `mfem-bps` and
jitsem solve it as stated. deal.II's programs deform the mesh,
use a diagonal preconditioner, solve to 1e-8 and take sizes in fixed steps.
`bench_dolfinx` times its 32 steps once and is compiled with `-ffast-math`.

## Where things are

| Place | Holds |
|---|---|
| `harness.py` | what a case is, how each code is started and its output read, the row |
| `../packages/mfem-bps/` | the source of `mfem-bps`, built by the workspace (`../pixi.toml`) |
| `fenicsx/bps.py` | the FEniCSx script, run as it is |
| `test_harness.py`, `test_programs.py` | the harness on captured output; `mfem-bps` against the in-process MFEM side of jitsem's script |
| `run.py` | runs a case, or a sweep of sizes and degrees, with several codes and adds their rows to the machine's table |
| `plot.py` | draws a machine's rows: `results/<name>/bp<N>.png` |
| `solves.py`, `test_solves.py` | the solve with multigrid (below): its cases, codes, runner and table, `results/<name>/solves.csv` |
| `machines/<name>.toml` | a machine: how a program is started on it, on how many processes |
| `Snakefile`, `job.py`, `sweeps/`, `profiles/` | a study as a workflow (below): its cases one at a time, its table and its picture |
| `results/<name>/rows.csv` | that machine's rows (not in git) |
| `../recipes/<code>/` | the source and the recipe of each comparison code: the workspace builds it from there, and never publishes it |
| `../pixi.toml` | the workspace, in which everything here runs: jitsem and the stack from the channels, native MFEM and the comparison codes built here |

```sh
pixi run --as-is python ceed_bakeoff/run.py --machine m3pro \
    --codes mfem mfem-ceed dealii fenicsx dolfinx-ukri --problem 5 --degree 3 --nodes 3e4
```

Several degrees and several sizes make a sweep, every size at every degree;
`plot.py` then draws throughput against unknowns per process, a panel per
degree, once inside conjugate gradients and once for the operator alone:

```sh
pixi run --as-is python ceed_bakeoff/run.py --machine m3pro \
    --codes mfem mfem-ceed dealii fenicsx dolfinx-ukri --problem 5 \
    --degree 1 2 3 4 5 6 --nodes 1e4 3e4 1e5 3e5 1e6 3e6 --repeats 3
pixi run --as-is python ceed_bakeoff/plot.py --machine m3pro --problem 5
```

Each case is run `--repeats` times (3 unless said) and the row has the fastest
solve and the fastest operator of them: two of the programs time a single
solve themselves. Rows are written after each case, so a sweep that is stopped
keeps what it has. A code that does not have the problem is left out with a
line saying so. The sizes are what is asked for; each program picks its own
cell counts near them, so the codes' points do not sit at the same sizes.

`--dry` prints the commands and runs nothing. Every code runs as a process of
its own, started the way the machine's file says. A row holds the machine, the
code and its package's version and build (for jitsem also the commit), the
case, the steps taken, the time per step, unknowns per second in the solve and
for the operator alone, and one sentence on what that code's program does
differently from the problem as stated.

A new code is an entry in `CODES` (`harness.py`): its programs for a case, the
function that reads their output, its conda package, and that sentence.
The size of a case is in mesh nodes (`--nodes`): the unknowns of a scalar
problem, a third of those of a vector problem.

## A study as a workflow

A study is a sweep that is kept: a file in `sweeps/` (a problem, degrees,
sizes, codes, repeats), run by Snakemake on a machine. `sweeps/bp1.yaml` is
the first, and the template for the others.

```sh
pixi run --as-is snakemake -s ceed_bakeoff/Snakefile \
    --profile ceed_bakeoff/profiles/tigerlake          # the study bp1
pixi run --as-is snakemake -s ceed_bakeoff/Snakefile \
    --profile ceed_bakeoff/profiles/tigerlake \
    --configfile ceed_bakeoff/sweeps/<another>.yaml
```

| It writes | Holding |
|---|---|
| `results/<machine>/<study>/rows/<code>@<built>/p<degree>-n<nodes>-r<processes>.json` | a case's row (`job.py`): the harness's, with the time of the measurement, the machine's load just before it and, for jitsem built from JitSEM's source, its commit |
| `results/<machine>/<study>/rows.csv` | the rows of what is installed now, by degree, size and code |
| `results/<machine>/<study>/bp<N>.png` | `plot.py`'s picture of that table |

None is committed: `results/` is ignored by git (`../.gitignore`). `-n` shows what would run and runs nothing.

- **A profile is a machine** (`profiles/<name>/config.yaml`, one per file in
  `machines/`): it names the machine and says how jobs run there. `tigerlake`
  (the Linux laptop, omarchy) and `m3pro` run them on the machine itself;
  `lumi` submits each case to SLURM and is a stub that has never run (the file
  says what is missing).
- **A case's rule declares the machine's MPI processes** (`threads` and
  `tasks`), and the machine's launch line starts the programs on them, as
  `run.py` does.
- **One thread per MPI process.** Snakemake sets `OMP_NUM_THREADS` and its
  like to a rule's `threads`, which here are the MPI processes; `job.py` sets
  them back to 1 before it starts a program.
- **One timed run at a time**: a case takes one `timing`, and the profile of a
  machine that runs its own jobs has one.
- **Only its own jobs.** What else runs on the machine (another session's
  tests, a build) is not held back. A row's `busy_before` is the per cent of
  the machine's processors in use in the half second before the case: 1 or 2
  on an idle machine, and a study with larger ones was disturbed.
- **A row's file is named by everything it is of**: the machine, the code and
  what it was built from (`built`: for jitsem built from JitSEM's source the
  commit in `../pixi.lock`, for jitsem from the channel and every other code its
  package's version and build), the degree, the size, the processes.
  A case that has its row is not run again. So after `pixi update jitsem` only
  jitsem's cases run; MFEM's and deal.II's rows stay until their own
  packages change; and a study that was stopped, or has got a size or a code
  more, runs what is missing. Rows of earlier builds stay in their folders, out
  of the table. To measure again what has a row: `--forcerun case`, or delete
  the rows concerned.
- `--config` on the command line takes the place of the profile's, so with it
  the machine is named again (`--config machine=tigerlake ...`).

`run.py` remains for a single case or a sweep that is not kept; its rows go to
`results/<machine>/rows.csv`.

## Rules

- **Every comparison code is built from its source here** (`../recipes/`),
  at the commit its recipe or manifest names, by the workspace (`../pixi.toml`).
  jitsem and the stack come from the channels; while jitsem is still built from
  JitSEM's source at the commit `../pixi.toml` names, a row records that commit.
- **Every code measured here is compiled with `-march=native`** on the machine that
  measures (decided 2026-12-02), and the row says so. The published stack is
  portable instead, so a row must not be taken from the channel's builds: MFEM is
  built for the measuring machine too (`../recipes/README.md`, "Compiler
  flags"). This environment links the native one (`mfem[flags=[arch:native]]`,
  `../pixi.toml`), not the portable build the channel publishes.
- **A change to a published package's recipe raises its build number**
  (in JitSEM-Packaging), and `pixi update <package>` then takes the new build; the
  comparison codes have no number, and the workspace rebuilds one when its
  folder changes.
- **Timing runs are the owner's to start.**

## The problem as stated

The variant of MFEM's `tests/benchmarks/bench_ceed.cpp`: the unit cube of
hexahedra, continuous functions of degree p on Gauss-Lobatto nodes, the
unknowns on the whole boundary held at zero in all six problems, the load 1,
conjugate gradients without a preconditioner, exactly 32 steps, the fastest of
3 solves after one untimed solve. Speed is unknowns times steps per second,
the boundary unknowns counted. The operator alone is the constrained operator
applied once, the exchange between processes included.

## The same on discontinuous functions

The bake-off has no problems on discontinuous functions, where a code spends
much of its time on the faces between cells and on fetching the neighbours'
values. Two are added here (`--dg`), the ones M. Kronbichler's deal.II
programs time (`matvec_dg` and `solver_dg` of `kronbichler/multigrid`):

| Problem | Operator | Quadrature points per direction |
|---|---|---|
| DG-BP1 | mass | p + 1, Gauss |
| DG-BP3 | Laplace by the symmetric interior penalty method | p + 1, Gauss, on cells and faces |

Functions of degree p on each cell of the unit cube, on Gauss-Lobatto nodes;
no unknown is held. The penalty of a face between cells is (p + 1)^2 / h, of a
boundary face twice that, which imposes zero there. Load 1, conjugate
gradients without a preconditioner, exactly 32 steps; the size is in unknowns,
cells times (p + 1)^3, all of them counted.

| Code | Program | DG-BP1 | DG-BP3 |
|---|---|---|---|
| `mfem` | `mfem-bps --dg` | yes | yes, MFEM's interior penalty integrator under partial assembly |
| `dealii` | `dealii-dg-solver`, `dealii-dg-matvec` (`../recipes/multigrid-dealii/`) | no program | yes, patched to the unit cube and, in the solve, the basis on Gauss-Lobatto nodes (`unit-cube-and-gauss-lobatto.patch` there); a diagonal preconditioner and a random right-hand side in the solve |
| `fenicsx` | `fenicsx/bps.py --dg` | yes | yes |
| `jitsem` | its script, `--dg` | yes | yes |
| `mfem-ceed`, `dolfinx-ukri` | | no | no |

`test_programs.py` holds `mfem-bps`, the FEniCSx script and jitsem to the same
solution and the same number of steps on a tiny mesh. A row says which
functions it is of in its `space` column (`cg` or `dg`); `plot.py --dg` draws
them.

```sh
pixi run --as-is python ceed_bakeoff/run.py --machine m3pro \
    --codes mfem dealii fenicsx jitsem --problem 3 --dg --degree 4 --nodes 3e5
```

## A solve with multigrid

The problems above time a fixed number of conjugate gradient steps without a
preconditioner: the operator, in effect. `solves.py` times a solve, each code
with its own multigrid, on discontinuous functions (a row's measure is
unknowns solved per second: the unknowns over the wall time of one solve).
There is no community standard for this; the nearest is M. Kronbichler and
W. Wall's comparison of continuous and discontinuous Galerkin methods with
multigrid (2018), whose programs are the `kronbichler/multigrid` repository.
So the problem is the one its `poisson_dg` solves:

- the cube from -0.9 to 1 in each direction, in n x n x n equal hexahedra, n a
  number of that program's table (a small odd number halved a few times);
- -laplace(u) = 3 (3 pi)^2 s with s = sin(3 pi x) sin(3 pi y) sin(3 pi z), and
  zero held on the whole boundary;
- functions of degree p on each cell, the symmetric interior penalty method;
- conjugate gradients from zero, preconditioned by one multigrid cycle, until
  the residual is 1e-8 times the first; the fastest of 4 solves.

`poisson_dg` is written as if s were the solution and prints the distance to
it as "L2 error", but its load has no boundary terms and s is not zero on
three sides of that cube: what it solves is the problem above, and that
distance does not fall under refinement. It is in every row (`distance`: the
L2 norm of u - s over the root of the volume) as the check that the codes
solved the same thing. jitsem and deal.II agree on it to the five digits
deal.II prints, at degrees 2 and 4 on about 3e4 and 3e5 unknowns (2026-12-03).

| Code | Program | Its multigrid |
|---|---|---|
| `dealii` | `dealii-dg-poisson` (`poisson_dg`, upstream's, unpatched) | the discontinuous space, the continuous one of the same degree, then coarser meshes; single precision |
| `jitsem` | `jitsem/poisson.py` | the discontinuous space, the continuous one of the same degree, then of half the degree down to 1, then algebraic multigrid; single precision |

The continuous counterpart (`poisson_cube` there, libCEED's `multigrid`,
MFEM's p-multigrid) is not here: jitsem has no multigrid for continuous
spaces yet.

```sh
pixi run --as-is python ceed_bakeoff/solves.py --machine m3pro \
    --codes dealii jitsem --degree 2 4 --unknowns 3e4 3e5 3e6 --repeats 3
```

## The first shared case

BP5 (Laplace, p + 1 Gauss-Lobatto points), degree 3, about 3e4 nodes, 4 MPI
processes. A check that every code runs the problem and writes its row, not
yet a measurement to compare codes by.

## All six problems on 4 processes (cloud container, 2026-12-05)

The first run of every problem with every code: BP1 to BP6 at degrees 2, 4 and 6 on about
1e4 to 1e6 nodes, the two problems on discontinuous functions, and the solve with
multigrid, on the machine `cloud-xeon` (4 cores of a shared Sapphire Rapids container),
JitSEM at 7d2ab09. Rows in `results/cloud-xeon/`, a figure per problem (`bp1.png` to
`bp6.png`, `dg-bp1.png`, `dg-bp3.png`) and all of them against degree in `overview.png`
(`plot_overview.py`). FEniCSx was run at degrees 2 and 4 up to 1e5 nodes only, once.

The container is not a machine to compare codes by: repetitions of one case differ by
up to 25 %, each row is the fastest of 2 runs, and the packages were compiled for another
processor (`-march=native` on the machine that published them). What the rows show is
that every code runs every problem on 4 processes, and roughly where each stands.

Million unknowns times steps per second, in conjugate gradients / the operator alone, the
fastest row with 5e4 to 4e5 unknowns on each process:

| Problem | Degree | jitsem | mfem | mfem-ceed | dealii |
|---|---|---|---|---|---|
| BP1 (mass) | 2 | 210 / 349 | 78 / 84 | 74 / 81 | 370 / 470 |
| | 4 | 240 / 467 | 108 / 135 | 109 / 144 | 531 / 736 |
| | 6 | 265 / 538 | 159 / 188 | 152 / 186 | 573 / 840 |
| BP2 (vector mass) | 2 | 199 / 357 | 20 / 21 | 70 / 81 | 370 / 487 |
| | 4 | 235 / 465 | 35 / 39 | 124 / 146 | 453 / 691 |
| | 6 | 253 / 515 | 66 / 72 | 144 / 174 | 449 / 639 |
| BP3 (Laplace) | 2 | 137 / 179 | 25 / 27 | 30 / 35 | 67 / 73 |
| | 4 | 184 / 287 | 41 / 44 | 57 / 67 | 154 / 176 |
| | 6 | 199 / 323 | 56 / 56 | 79 / 93 | 188 / 205 |
| BP4 (vector Laplace) | 2 | 94 / 110 | 20 / 22 | 32 / 37 | 93 / 116 |
| | 4 | 182 / 273 | 9 / 11 | 61 / 65 | 161 / 207 |
| | 6 | 156 / 286 | 64 / 56 | 47 / 66 | 158 / 198 |
| BP5 (Laplace, Gauss-Lobatto points) | 2 | 196 / 317 | 43 / 45 | 64 / 82 | 147 / 153 |
| | 4 | 208 / 406 | 55 / 61 | 106 / 147 | 281 / 349 |
| | 6 | 226 / 454 | 58 / 63 | 139 / 168 | 334 / 411 |
| BP6 (vector, Gauss-Lobatto points) | 2 | 190 / 323 | 10 / 10 | 68 / 71 | 184 / 241 |
| | 4 | 181 / 314 | 14 / 16 | 135 / 164 | 278 / 367 |
| | 6 | 182 / 368 | 13 / 16 | 99 / 123 | 294 / 364 |
| DG-BP1 (mass) | 2 | 559 / 1489 | 218 / 296 | | |
| | 4 | 654 / 1340 | 199 / 280 | | |
| | 6 | 531 / 1133 | 247 / 282 | | |
| DG-BP3 (Laplace, interior penalty) | 2 | 154 / 173 | 13 / 17 | | 277 / 413 |
| | 4 | 156 / 295 | 19 / 22 | | 269 / 285 |
| | 6 | 179 / 206 | 19 / 21 | | no row that large |

What stands out, to be confirmed on a machine of ours:

- jitsem's operator is the fastest or level with deal.II's on the Laplace problems (BP3 to
  BP6), 2 to 6 times MFEM's partial assembly and its ceed device. On the mass problems deal.II's
  is 1.2 to 1.6 times jitsem's.
- jitsem loses up to half of its operator's rate inside conjugate gradients (BP1: 349 to
  210, BP5 at degree 6: 454 to 226), where the others lose 10 to 30 %: on these problems
  the iteration's own vector work costs jitsem as much as the operator. That, not the
  operator, is what puts deal.II ahead in the solve of BP5 and BP6 at degrees 4 and 6.
- On DG-BP3, deal.II is 1.7 to 1.8 times jitsem in the solve at degrees 2 and 4.
- mfem at BP4, degree 4 (9 / 11) is one case far below its neighbours, in both of its
  runs. Not looked into.

The solve with multigrid (`results/cloud-xeon/solves.csv`, the fastest of 2 runs of 4
solves): jitsem takes 5 iterations where deal.II takes 6.6 to 6.8, the two agree on the
check number to its five digits, and deal.II solves 1.6 to 2.6 times as many unknowns per
second (at 1e6 unknowns, degree 4: 4.3 against 2.2 million). `dealii-dg-poisson` asks for
the locale `en_US.UTF-8` and stops without it ("locale name not valid"); the container had
none until `localedef -i en_US -f UTF-8 en_US.UTF-8`.

## A scaling series

`run.py --processes N` (and `solves.py`) runs on N processes instead of the machine's
count; `plot_scaling.py --per-process 3e5` draws the rows with about that many unknowns on
each process against the processes (weak), `--unknowns 4e7` those of one size in all
(strong). The jobs for LUMI are not yet written.
