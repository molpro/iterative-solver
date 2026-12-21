# Documentation has to come last to make sure all dependencies have been added
include(DependencyManagerDocs)

foreach (f DoxygenLayout.xml)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${f} ${DEPENDENCYMANAGERDOCS_BASE_DIR}/${PROJECT_NAME}/${f} @ONLY)
endforeach ()

foreach (f images/solvers.png images/dependency_inversion.png images/options.png images/solver_factory.png)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${f} ${DEPENDENCYMANAGERDOCS_BASE_DIR}/${PROJECT_NAME}/html/${f} COPYONLY)
endforeach ()

# The Fortran examples document themselves with @example
set(ITERATIVESOLVER_FORTRAN_EXAMPLE_FILES)
foreach (f LinearEigensystemExampleF LinearEigensystemDistributedExampleF LinearEquationsExampleF
        LinearEquationsDistributedExampleF LinearEquationsQBufferExampleF LinearEquationsExampleF-matrix NonLinearExampleF)
    list(APPEND ITERATIVESOLVER_FORTRAN_EXAMPLE_FILES ../examples/${f}.F90)
endforeach ()

DependencyManagerDocs_Add(${PROJECT_NAME}
        FILES ../README.md LibraryDesign.md contributing/ConsistencyAudit.md IterativeSolver.dox Spaces.dox Arrays.dox ArrayHandlers.dox FortranDistributed.dox FortranQBuffer.dox VecRef.dox
        ${ITERATIVESOLVER_FORTRAN_EXAMPLE_FILES}
        DOC_URL "https://molpro.github.io/iterative-solver/${CMAKE_PROJECT_NAME}"
        DEPENDS profiler utilities # projects whose documentation has to be built before current project.
        )
