// mfem-bps: the CEED bake-off problems BP1 to BP6 on MFEM's partial assembly.
//
// The problems as MFEM's own tests/benchmarks/bench_ceed.cpp states them, but
// on a parallel mesh and with the size given: the unit cube of hexahedra,
// continuous functions of degree p on Gauss-Lobatto nodes, the unknowns on the
// whole boundary held at zero (the mass problems too), the load 1 (for
// vectors (1, 1, 1) / sqrt(3)), conjugate gradients without a preconditioner.
// jitsem.benchmarks.bps holds the same on
// MFEM through jitsem's bindings; ../test_programs.py holds the two equal.
//
//   BP  operator  components  quadrature points per direction
//   1   mass      1           p + 2, Gauss
//   2   mass      3           p + 2, Gauss
//   3   Laplace   1           p + 2, Gauss
//   4   Laplace   3           p + 2, Gauss
//   5   Laplace   1           p + 1, Gauss-Lobatto
//   6   Laplace   3           p + 1, Gauss-Lobatto
//
// With --dg the same on discontinuous functions (degree p on each cell,
// Gauss-Lobatto nodes, no unknown held), the two problems M. Kronbichler's
// deal.II programs time (matvec_dg, solver_dg):
//
//   DG  operator                              quadrature points per direction
//   1   mass                                  p + 1, Gauss
//   3   Laplace, symmetric interior penalty   p + 1, Gauss, cells and faces
//
// The penalty of a face between cells is (p + 1)^2 / h, of a boundary face
// twice that, which imposes zero there.
//
// Timed: after one solve without timing, the fastest of --repeats solves of
// exactly --iterations steps, and the fastest of --repeats applications of the
// constrained operator between the unknowns of all processes (the exchange
// between processes included), averaged over --applications. Wall time, the
// slowest process counting. With --device ceed-cpu the operator is libCEED's.
//
// It prints one line, `ROW` and the numbers as JSON, with the names
// jitsem's script prints (python -m jitsem.benchmarks.run --rows). With --check it
// times nothing: it solves to 1e-10 and prints the norm of the solution.

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>

using namespace mfem;

namespace
{

// The shortest wall time of `action` over `repeats` runs, the slowest process counting.
double fastest(int repeats, const std::function<void()> &action)
{
   double best = std::numeric_limits<double>::infinity();
   for (int i = 0; i < repeats; i++)
   {
      MPI_Barrier(MPI_COMM_WORLD);
      const double start = MPI_Wtime();
      action();
      double mine = MPI_Wtime() - start, slowest = 0.0;
      MPI_Allreduce(&mine, &slowest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      best = std::min(best, slowest);
   }
   return best;
}

} // namespace

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   int problem = 1, degree = 3, iterations = 32, repeats = 3, applications = 10;
   Array<int> cells(3);
   cells = 4;
   const char *device_name = "cpu";
   bool check = false, dg = false;
   OptionsParser args(argc, argv);
   args.AddOption(&problem, "-p", "--problem", "The bake-off problem, 1 to 6.");
   args.AddOption(&degree, "-o", "--degree", "The polynomial degree.");
   args.AddOption(&cells, "-c", "--cells", "Cells per direction: three numbers.");
   args.AddOption(&device_name, "-d", "--device", "MFEM's device, e.g. cpu or ceed-cpu.");
   args.AddOption(&iterations, "-i", "--iterations", "Steps of a timed solve.");
   args.AddOption(&repeats, "-r", "--repeats", "Timed runs; the fastest counts.");
   args.AddOption(&applications, "-a", "--applications", "Operator applications per timed run.");
   args.AddOption(&dg, "-g", "--dg", "-h1", "--continuous",
                  "Discontinuous functions (problems 1 and 3), or continuous.");
   args.AddOption(&check, "-k", "--check", "-t", "--time",
                  "Solve to 1e-10 and print the solution's norm, or time.");
   args.Parse();
   const bool known = dg ? (problem == 1 || problem == 3) : (problem >= 1 && problem <= 6);
   if (!args.Good() || !known || degree < 1 || cells.Size() != 3)
   {
      if (Mpi::Root()) { args.PrintUsage(mfem::out); }
      return 1;
   }
   const bool mass = problem <= 2;
   const bool vector = problem % 2 == 0;
   const bool lobatto = !dg && problem >= 5;
   const int components = vector ? 3 : 1;

   Device device(device_name);

   Mesh serial = Mesh::MakeCartesian3D(cells[0], cells[1], cells[2], Element::HEXAHEDRON);
   ParMesh mesh(MPI_COMM_WORLD, serial);
   serial.Clear();
   std::unique_ptr<FiniteElementCollection> collection;
   if (dg) { collection.reset(new L2_FECollection(degree, 3, BasisType::GaussLobatto)); }
   else { collection.reset(new H1_FECollection(degree, 3, BasisType::GaussLobatto)); }
   ParFiniteElementSpace space(&mesh, collection.get(), components, Ordering::byVDIM);

   // MFEM's tables of rules own the rules they hand out.
   IntegrationRules lobatto_rules(0, Quadrature1D::GaussLobatto);
   // Gauss rules by the degree they are exact for: 2 n - 1 with n points a direction.
   const IntegrationRule &rule = lobatto ? lobatto_rules.Get(Geometry::CUBE, 2 * degree - 1)
                                 : IntRules.Get(Geometry::CUBE, 2 * degree + (dg ? 1 : 3));
   const IntegrationRule &face_rule = IntRules.Get(Geometry::SQUARE, 2 * degree + 1);
   const IntegrationRule &load_rule = IntRules.Get(Geometry::CUBE, 2 * degree);

   ParBilinearForm form(&space);
   form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   BilinearFormIntegrator *integrator = nullptr;
   if (mass && vector) { integrator = new VectorMassIntegrator; }
   else if (mass) { integrator = new MassIntegrator; }
   else if (vector) { integrator = new VectorDiffusionIntegrator; }
   else { integrator = new DiffusionIntegrator; }
   integrator->SetIntRule(&rule);
   form.AddDomainIntegrator(integrator);
   if (dg && !mass)
   {
      // The symmetric method (sigma = -1). MFEM's penalty of a face is kappa
      // over the cell's size across it, the mean of the two sides.
      const double kappa = (degree + 1.0) * (degree + 1.0);
      auto *between = new DGDiffusionIntegrator(-1.0, kappa);
      auto *outside = new DGDiffusionIntegrator(-1.0, 2.0 * kappa);
      between->SetIntRule(&face_rule);
      outside->SetIntRule(&face_rule);
      form.AddInteriorFaceIntegrator(between);
      form.AddBdrFaceIntegrator(outside);
   }
   form.Assemble();

   ConstantCoefficient one(1.0);
   Vector direction(3);
   direction = 1.0 / std::sqrt(3.0);
   VectorConstantCoefficient unit(direction);
   ParLinearForm load(&space);
   LinearFormIntegrator *load_integrator = nullptr;
   if (vector) { load_integrator = new VectorDomainLFIntegrator(unit); }
   else { load_integrator = new DomainLFIntegrator(one); }
   load_integrator->SetIntRule(&load_rule);
   load.AddDomainIntegrator(load_integrator);
   load.Assemble();

   // On discontinuous functions nothing is held: the boundary faces' terms impose zero.
   Array<int> on_boundary(mesh.bdr_attributes.Max()), held;
   on_boundary = 1;
   if (!dg) { space.GetEssentialTrueDofs(on_boundary, held); }

   ParGridFunction solution(&space);
   solution = 0.0;
   OperatorPtr system;
   Vector unknowns, rhs;
   form.FormLinearSystem(held, solution, load, system, unknowns, rhs);

   CGSolver cg(MPI_COMM_WORLD);
   cg.SetOperator(*system);
   cg.SetPrintLevel(-1);
   cg.iterative_mode = false;
   auto solve = [&](int steps, double tolerance)
   {
      cg.SetRelTol(tolerance);
      cg.SetAbsTol(0.0);
      cg.SetMaxIter(steps);
      cg.Mult(rhs, unknowns);
      return cg.GetNumIterations();
   };

   const long long size = space.GlobalTrueVSize();
   const long long cell_count = mesh.GetGlobalNE();
   const int points = degree + (lobatto || dg ? 1 : 2);

   if (check)
   {
      const int taken = solve(1000, 1e-10);
      const double norm = std::sqrt(InnerProduct(MPI_COMM_WORLD, unknowns, unknowns));
      if (Mpi::Root())
      {
         std::printf("CHECK {\"problem\": %d, \"degree\": %d, \"unknowns\": %lld, "
                     "\"iterations\": %d, \"norm\": %.15e}\n",
                     problem, degree, size, taken, norm);
      }
      return 0;
   }

   solve(1, 0.0);
   int taken = 0;
   const double seconds = fastest(repeats, [&]() { taken = solve(iterations, 0.0); });

   // Not a constant: the Laplace operators send those to zero.
   Vector in(system->Width()), out(system->Height());
   in.UseDevice(true);
   out.UseDevice(true);
   {
      double *values = in.HostWrite();
      for (int i = 0; i < in.Size(); i++) { values[i] = std::cos(double(i)); }
   }
   system->Mult(in, out);
   const double per_application = fastest(repeats, [&]()
   {
      for (int i = 0; i < applications; i++) { system->Mult(in, out); }
   }) / applications;

   if (Mpi::Root())
   {
      std::printf("ROW {\"problem\": %d, \"code\": \"mfem\", \"device\": \"%s\", \"degree\": %d, "
                  "\"points\": %d, \"cells\": %lld, \"unknowns\": %lld, \"ranks\": %d, "
                  "\"iterations\": %d, \"solve_seconds\": %.9e, \"solve_rate\": %.9e, "
                  "\"apply_seconds\": %.9e, \"apply_rate\": %.9e}\n",
                  problem, device_name, degree, points, cell_count, size, Mpi::WorldSize(),
                  taken, seconds, double(size) * taken / seconds, per_application,
                  double(size) / per_application);
   }
   return 0;
}
