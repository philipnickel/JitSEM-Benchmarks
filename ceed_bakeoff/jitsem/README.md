# jitsem's own bake-off programs: the CEED bake-off problems and a multigrid Poisson solve

jitsem's side of the comparison in this folder, as `fenicsx/` is FEniCSx's. They used to be a
module of jitsem (`jitsem.benchmarks`) and moved here (Philip, 2026-12-08): they measure the
framework but are not part of it, and they need jitsem's environment only. The harness
(`../harness.py`, `../solves.py`) runs them as scripts. The tests are `test_jitsem_*.py` beside
them (`pixi run --as-is pytest -q ceed_bakeoff/jitsem`).

`bps.py` states the six bake-off problems (BP1 to BP6: mass and Laplace, scalar and vector,
Gauss and Gauss-Lobatto points) once, and solves them two ways in one process: on jitsem
(`fem.operator` on the continuous space, `linalg.cg`) and on MFEM's partial assembly with
MFEM's own `CGSolver`, on the same mesh, space and load. `run.py` times both. `test_jitsem_bps.py`
checks, on tiny meshes and without timing, that the two solve the same thing.

`poisson.py` is a different measurement: the Poisson problem on discontinuous functions that
M. Kronbichler's deal.II program `poisson_dg` solves, solved with `linalg.multigrid`, timed as
a whole solve. Its docstring states the problem; `test_jitsem_poisson.py` holds it to deal.II's own
check number; `../solves.py` runs it beside deal.II.

## Commands

```sh
pixi run --as-is pytest -q ceed_bakeoff/jitsem
pixi run --as-is python ceed_bakeoff/jitsem/run.py \
    --problems 1 2 3 4 5 6 --degrees 1 2 3 4 5 6 --unknowns 1e4 3e4 1e5 3e5 1e6 \
    --csv bakeoff.csv | tee bakeoff.log
pixi run --as-is mpiexec -n 4 python ceed_bakeoff/jitsem/run.py ...
pixi run --as-is mpiexec -n 4 python ceed_bakeoff/jitsem/poisson.py --degrees 2 4 --cells 8 16 
```

The log is in the layout of libCEED's `benchmarks` logs: its `postprocess_table.py` and
`postprocess_plot.py` read `bakeoff.log` as they are. The code (`jitsem`, `jitsem-ksp`, `mfem`) is in the
backend line, which is what those scripts group by.

## What is measured

- The variant of MFEM's `tests/benchmarks/bench_ceed.cpp`: the unit cube, the unknowns on the
  whole boundary held at zero in all six problems, the load 1, no preconditioner.
- One solve without timing first: kernels are compiled and memory is touched there. Then
  `--repeats` solves of exactly `--iterations` (32) conjugate gradient steps; the fastest
  counts. The time is wall time around the call, the slowest process counting.
- Speed: unknowns times iterations per second, boundary unknowns counted.
- `Operator alone`: the operator as a step of the solver applies it, without the solver: on
  the unknowns each process owns, the exchange between processes and the held boundary
  unknowns included.

## What to say next to a number

- Both times are the solver's steps alone, on a system made once before timing (`System` in
  `bps.py`): jitsem's is the iteration of `linalg.cg`, MFEM's is `CGSolver.Mult`. A call of
  `linalg.cg` itself also makes that system (the load summed over the processes, the boundary
  values imposed), once per solve; that is not in the time.
- `jitsem-ksp` (`--codes jitsem-ksp`, `bps.Ksp`) is the same problem through PETSc:
  `jitsem.linalg.petsc.ksp` on the space's DM, whose vectors hold each unknown once and leave out the
  boundary unknowns (PETSc keeps them: constrained in the DM's sections), KSPCG under the
  options prefix `bp_`. Same steps, same solution. Its matrix spreads those vectors into the
  functions and gathers the result, two passes over a vector more than `jitsem`'s, which works
  on the functions; its vectors are shorter and each unknown is in them once, so the
  iteration's own sums cost less. On 4 processes of a linux-64 container, degree 3, 3e5
  unknowns, two runs (2026-12-04), in million unknowns times iterations per second, solve:
  BP1 322 to 342 against 265 to 314, BP3 225 to 241 against 205 to 214, BP4 179 to 202
  against 185 to 197; operator alone: BP1 480 to 499 against 540 to 611, BP3 294 to 308
  against 304 to 317, BP4 242 to 272 against 284 to 296.
- jitsem's conjugate gradient takes its own inner products (three per step with a
  preconditioner, two without); MFEM's takes two.
- Kernels run one thread per process (OCCA's serial mode), with the variants the machine's
  tuning file chooses, or the defaults without one.
- MFEM here is the build of this workspace (no `-march=native`; its kernels are the generic
  partial-assembly ones). MFEM's own benchmark divides by processor time of one thread and
  runs on one process; on one process the two measures agree.
- Vector spaces are ordered by component here and by node in `bench_ceed.cpp`.

## The other references

libCEED's `benchmarks/` (BP1 and BP2 without boundary values, 5 or 20 steps, PETSc) and
`kronbichler/ceed_benchmarks_dealii` (a deformed mesh, a diagonal preconditioner, solves to
1e-8) define the problems differently; their numbers go next to these with that said. They
are built and run outside this workspace.

## On discontinuous functions

`--dg` runs the problem of that number on discontinuous functions, jitsem only: 1 (mass) and 3
(Laplace by the symmetric interior penalty method, Gauss with p + 1 points on cells and faces,
`fem.face_penalty` and `fem.boundary_penalty`). The bake-off has no such problems; these are
the ones stated in `ceed_bakeoff/README.md`, where `mfem-bps --dg` is the MFEM side
(MFEM's interior penalty integrator is not among jitsem's bindings, so there is no in-process
one) and `test_programs.py` holds the two to the same solution.
