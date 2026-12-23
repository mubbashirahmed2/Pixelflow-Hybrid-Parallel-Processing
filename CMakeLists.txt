cmake_minimum_required(VERSION 3.16)

project(PixelFlow
    VERSION 1.0.0
    DESCRIPTION "Hybrid Parallel and Distributed Image Processing System (OpenMP + MPI)"
    LANGUAGES C)   # the engine is written in C11 and uses the MPI C API

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PIXELFLOW_USE_MPI "Enable MPI distributed / hybrid modes" ON)

# ----------------------------------------------------------------- OpenMP
find_package(OpenMP REQUIRED COMPONENTS C)

# -------------------------------------------------------------------- MPI
set(PIXELFLOW_HAVE_MPI OFF)
if(PIXELFLOW_USE_MPI)
    find_package(MPI COMPONENTS C)
    if(MPI_C_FOUND)
        set(PIXELFLOW_HAVE_MPI ON)
    else()
        message(WARNING "MPI not found - building without the mpi/hybrid modes. "
                        "Install MS-MPI (runtime + SDK) or OpenMPI to enable them.")
    endif()
endif()

# ------------------------------------------------------------ core library
add_library(pixelflow_core STATIC
    src/image.c
    src/parallel.c
    src/filters.c
    src/stats.c
    src/image_io.c
    src/engine.c
    src/report.c)

target_include_directories(pixelflow_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(pixelflow_core PUBLIC PIXELFLOW_VERSION="${PROJECT_VERSION}")
target_link_libraries(pixelflow_core PUBLIC OpenMP::OpenMP_C)

if(PIXELFLOW_HAVE_MPI)
    target_compile_definitions(pixelflow_core PUBLIC PIXELFLOW_HAVE_MPI)
    target_link_libraries(pixelflow_core PUBLIC MPI::MPI_C)
endif()

if(MSVC)
    target_compile_options(pixelflow_core PUBLIC /W4 /utf-8
        $<$<CONFIG:Release>:/O2 /Ob2 /fp:precise>)
    target_compile_definitions(pixelflow_core PUBLIC _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(pixelflow_core PUBLIC -Wall -Wextra $<$<CONFIG:Release>:-O3>)
    target_link_libraries(pixelflow_core PUBLIC m)   # libm: sqrt, exp, sin
endif()

# -------------------------------------------------------------- executable
add_executable(pixelflow src/main.c)
target_link_libraries(pixelflow PRIVATE pixelflow_core)

# ------------------------------------------------------------------ tests
enable_testing()
set(PF_TEST_ARGS -g 640x480 -f grayscale,blur,sharpen,edge --verify -q)
add_test(NAME sequential COMMAND pixelflow ${PF_TEST_ARGS} -m seq)
add_test(NAME openmp_static  COMMAND pixelflow ${PF_TEST_ARGS} -m omp -t 4 -s static)
add_test(NAME openmp_dynamic COMMAND pixelflow ${PF_TEST_ARGS} -m omp -t 3 -s dynamic)
add_test(NAME openmp_color   COMMAND pixelflow -g 501x333 -f blur,sharpen,emboss,invert -k 7 --verify -q -m omp -t 4)
if(PIXELFLOW_HAVE_MPI)
    foreach(np 2 3 4)
        add_test(NAME mpi_np${np} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                 $<TARGET_FILE:pixelflow> ${PF_TEST_ARGS} -m mpi)
    endforeach()
    add_test(NAME hybrid_np2_t2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
             $<TARGET_FILE:pixelflow> ${PF_TEST_ARGS} -m hybrid -t 2)
    add_test(NAME hybrid_color_np3 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3
             $<TARGET_FILE:pixelflow> -g 333x251 -f blur,sharpen,emboss -k 9 --verify -q -m hybrid -t 2)
endif()

# ----------------------------------------------------------------- summary
message(STATUS "")
message(STATUS "PixelFlow ${PROJECT_VERSION} configuration (C11)")
message(STATUS "  OpenMP : ${OpenMP_C_FOUND} (${OpenMP_C_VERSION})")
message(STATUS "  MPI    : ${PIXELFLOW_HAVE_MPI}")
message(STATUS "")
