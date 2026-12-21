if (FORTRAN
        AND NOT CMAKE_Fortran_COMPILER_ID STREQUAL "Intel"  # avoid the challenge of linking C++ and Fortran with Intel
        )
    set(ITERATIVESOLVER_FORTRAN_EXAMPLES
            LinearEigensystemExampleF.F90
            LinearEigensystemDistributedExampleF.F90
            LinearEquationsExampleF.F90
            LinearEquationsDistributedExampleF.F90
            LinearEquationsQBufferExampleF.F90
            LinearEquationsExampleF-matrix.F90
            NonLinearExampleF.F90
    )
endif ()
set(EXAMPLES
        CustomizedLoggingExample.cpp
        LinearEigensystemExample.cpp
		LinearEigensystemSpanExample.cpp
        LinearEigensystemDistrArrayExample.cpp
        LinearEigensystemMultirootExample.cpp
        GeneralizedEigensystemExample.cpp
        LinearEquationsExample.cpp
        NonLinearEquationsExample.cpp
        OptimizeExample.cpp
        OptimizeDistrArrayExample.cpp
        ${ITERATIVESOLVER_FORTRAN_EXAMPLES}
        )

if (FORTRAN AND MPI AND MPIFORTRAN)
    find_package(MPI COMPONENTS Fortran)
    message("MPI_Fortran_LIBRARIES=${MPI_Fortran_LIBRARIES}")
endif ()
foreach (fil ${EXAMPLES})
    get_filename_component(nam ${fil} NAME_WE)
    set(test_name ${PROJECT_NAME}-${nam})
    add_executable(${test_name} ${fil})
    set_target_properties(${test_name}
            PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}
            )
    if (fil MATCHES "\\.F90$")
        # The main program is Fortran, so link with the Fortran compiler: Intel ifx, unlike gfortran, provides main()
        # only through its own driver. CMake adds the C++ runtime for the C++ library.
        set_target_properties(${test_name} PROPERTIES LINKER_LANGUAGE Fortran)
    endif ()
    target_link_libraries(${test_name} PUBLIC molpro::${PROJECT_NAME} ${MPI_CXX_LIBRARIES} ${MPI_Fortran_LIBRARIES})
    if (FORTRAN AND CMAKE_Fortran_COMPILER_ID STREQUAL "Intel")
        target_link_libraries(${test_name} PUBLIC ifcore)
    endif ()


    if (MPI)
        # in principle this should be configured at runtime but it seems cmake/ctest support is not yet there to do it simply
        if (NOT DEFINED ENV{MPIPROCS})
            set(ENV{MPIPROCS} 1)
        endif ()
        message(DEBUG "add_test(${nam} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} $ENV{MPIPROCS} ${MPIEXEC_PREFLAGS} ${PROJECT_BINARY_DIR}/${test_name} ${MPIEXEC_POSTFLAGS})")
        add_test(${nam} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} $ENV{MPIPROCS} ${MPIEXEC_PREFLAGS} ${PROJECT_BINARY_DIR}/${test_name} ${MPIEXEC_POSTFLAGS})
        if (fil MATCHES "\\.F90$")
            # the Fortran examples check their results, so also run them distributed over three processes
            add_test(${nam}_3procs ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS} ${PROJECT_BINARY_DIR}/${test_name} ${MPIEXEC_POSTFLAGS})
            if (nam STREQUAL "LinearEquationsQBufferExampleF")
                # with six processes, the fewest for which it happens, the distribution of the example leaves the first
                # one without any of the 30 elements of the vectors
                add_test(${nam}_6procs ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 6 ${MPIEXEC_PREFLAGS} ${PROJECT_BINARY_DIR}/${test_name} ${MPIEXEC_POSTFLAGS})
            endif ()
        endif ()
    else ()
        add_test(${nam} ${PROJECT_BINARY_DIR}/${test_name})
    endif ()
    if (VALGRIND)
        add_test(valgrind-${nam} valgrind --error-exitcode=1 --leak-check=full ${PROJECT_BINARY_DIR}/${test_name})
    endif ()
endforeach ()

if (BENCHMARK AND FORTRAN)
    add_executable(LinearEigensystemBenchmarkF LinearEigensystemBenchmarkF.F90)
    set_target_properties(LinearEigensystemBenchmarkF
            PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}
            )
    if (MPI_CXX_FOUND)
        target_link_libraries(LinearEigensystemBenchmarkF PUBLIC molpro::${PROJECT_NAME})# Profiler::mpi)
    else ()
        target_link_libraries(LinearEigensystemBenchmarkF PUBLIC molpro::${PROJECT_NAME})# Profiler::serial)
    endif ()
endif ()

file(COPY bh.hamiltonian DESTINATION .)
file(COPY hf.hamiltonian DESTINATION .)

add_subdirectory(foreign-container)
