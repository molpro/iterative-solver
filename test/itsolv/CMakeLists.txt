# Each of these factories instantiates every solver, which takes several GB of compiler memory under the sanitizers.
# Compiled once here and declared extern in SolverFactory_value_types.h for the tests that use them.
add_library(test-${PROJECT_NAME}-itsolv-factories OBJECT
        SolverFactory_double.cpp SolverFactory_complex.cpp SolverFactory_long_double.cpp)
target_link_libraries(test-${PROJECT_NAME}-itsolv-factories PUBLIC molpro::${PROJECT_NAME})

add_executable(test-${PROJECT_NAME}-itsolv.exe
    SolverFactory_implementation.cpp
    testDSpaceResetter.cpp
    test_Interpolate.cpp
    test_MetricChecker.cpp
    test_Options.cpp
    test_RSPT.cpp
    test_SolverFactory.cpp
    test_SuggestP.cpp
    test_helper-implementation.cpp
    test_helper-complex.cpp
    test_complex_e2e.cpp
    test_helper-precision.cpp
    test_precision_e2e.cpp
    test_options_map.cpp
    test_profiler.cpp
    test_Logger.cpp
    test_propose_rspace.cpp
    test_rayleigh_quotient.cpp
    test_simplified.cpp
    test_util.cpp
    test_wrap.cpp
)
target_link_libraries(test-${PROJECT_NAME}-itsolv.exe PUBLIC molpro::${PROJECT_NAME} gmock_main
        test-${PROJECT_NAME}-itsolv-factories)
gtest_discover_tests(test-${PROJECT_NAME}-itsolv.exe)

foreach (example bh hf phenol he)
    foreach (suffix h0 hamiltonian)
        get_filename_component(_file ../../examples/${example}.${suffix} REALPATH)
        if (EXISTS ${_file})
            message(DEBUG "Copying ${_file}")
            file(COPY ${_file} DESTINATION .)
        else ()
            message(DEBUG "Not copying ${_file}")
        endif ()
    endforeach ()
endforeach ()
if (NOT TARGET Eigen3::Eigen)
    message(VERBOSE "Eigen3::Eigen is not yet a target")
    # Note: no version arg to find_package - Eigen's ConfigVersion file uses
    # strict-major-version compatibility, so a request for 3.x rejects an
    # installed 5.x.  The minimum version is validated in src/molpro/linalg.
    find_package(Eigen3 QUIET)
    if (Eigen3_FOUND OR EIGEN3_FOUND)
        message(STATUS "Eigen3 (${Eigen3_VERSION}) found on system")
    else ()
        message(STATUS "Eigen3::Eigen not found on system, and will be downloaded")
        include(FetchContent)
        FetchContent_Declare(eigen3
                GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
                GIT_TAG 3.4.0
                )
        FetchContent_MakeAvailable(eigen3)
        if (NOT TARGET Eigen3::Eigen)
            add_library(Eigen3::Eigen ALIAS eigen)
        endif ()
    endif ()
else ()
    message(STATUS "iterative-solver: Eigen3::Eigen target already defined")
endif ()

foreach (t test_LinearEigensystem test_LinearEquations test_Optimize test_NonLinearEquations test_svd_system test_LinearEigensystem_e2e test_FortranInterface)
    add_executable(${t}.exe ${t}.cpp test.h SolverFactory_implementation.cpp)
	if (FORTRAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${t}F.f90")
        target_sources(${t}.exe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/${t}F.f90)
    else ()
        target_compile_definitions(${t}.exe PRIVATE -DNOFORTRAN)
    endif ()
    target_link_libraries(${t}.exe PUBLIC molpro::${PROJECT_NAME} gmock_main)# ${MPI_CXX_LIBRARIES})
    target_link_libraries(${t}.exe PUBLIC Eigen3::Eigen)
    if (t STREQUAL "test_LinearEquations" OR t STREQUAL "test_LinearEigensystem_e2e")
        target_link_libraries(${t}.exe PUBLIC test-${PROJECT_NAME}-itsolv-factories)
    endif ()
    gtest_discover_tests(${t}.exe)
    if (MPI)
        # in principle this should be configured at runtime but it seems cmake/ctest support is not yet there to do it simply
        if (NOT DEFINED ENV{MPIPROCS})
            set(ENV{MPIPROCS} 1)
        endif ()
        message(DEBUG "add_test(${t} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} $ENV{MPIPROCS} ${MPIEXEC_PREFLAGS} ${CMAKE_CURRENT_BINARY_DIR}/${t}.exe ${MPIEXEC_POSTFLAGS})")
        add_test(${t} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} $ENV{MPIPROCS} ${MPIEXEC_PREFLAGS} "${CMAKE_CURRENT_BINARY_DIR}/${t}.exe" ${MPIEXEC_POSTFLAGS})
    else ()
        add_test(${t} ${t}.exe)
    endif ()
endforeach ()

if (MPI AND FORTRAN)
    # The Fortran interface distributes vectors over the processes, so also run the Fortran-backed tests on three
    # processes, which gives an uneven default distribution
    foreach (t test_LinearEigensystem test_LinearEquations test_Optimize test_NonLinearEquations test_FortranInterface)
        if (TARGET ${t}.exe AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${t}F.f90")
            add_test(NAME ${t}_3procs
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${t}.exe>
                    ${MPIEXEC_POSTFLAGS})
        endif ()
    endforeach ()
endif ()

if (MPI AND FORTRAN AND TARGET test_LinearEigensystem.exe)
    # a requested range only differs from the default distribution when there is more than one process
    add_test(NAME LinearEigensystemFortran.supplied_range_2procs
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test_LinearEigensystem.exe> --gtest_filter=LinearEigensystemFortran.supplied_range
            ${MPIEXEC_POSTFLAGS})
endif ()

add_subdirectory(subspace)
