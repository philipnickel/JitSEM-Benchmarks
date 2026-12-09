cmake_minimum_required(VERSION 3.24)
project(mfem_bps LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MFEM 4.10 REQUIRED CONFIG)
find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(mfem-bps bps.cpp)
target_link_libraries(mfem-bps PRIVATE mfem MPI::MPI_CXX)
# As every compiled package of the bake-off: -O3 and the processor of the
# building machine (../../recipes/README.md, "Compiler flags"). They follow
# the environment's CXXFLAGS on the command line, so they are the ones in force.
target_compile_options(mfem-bps PRIVATE -O3 -march=native)

install(TARGETS mfem-bps RUNTIME DESTINATION bin)
