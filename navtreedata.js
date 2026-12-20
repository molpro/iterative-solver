/*
 @licstart  The following is the entire license notice for the JavaScript code in this file.

 The MIT License (MIT)

 Copyright (C) 1997-2020 by Dimitri van Heesch

 Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 and associated documentation files (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge, publish, distribute,
 sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 furnished to do so, subject to the following conditions:

 The above copyright notice and this permission notice shall be included in all copies or
 substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
 BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
 DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

 @licend  The above is the entire license notice for the JavaScript code in this file
*/
var NAVTREE =
[
  [ "iterative-solver", "index.html", [
    [ "Overview", "index.html#autotoc_md8", null ],
    [ "Installation", "index.html#autotoc_md9", null ],
    [ "Usage", "index.html#autotoc_md10", [
      [ "Interfaces", "index.html#autotoc_md11", null ],
      [ "Example", "index.html#autotoc_md12", null ],
      [ "Containers and array handlers", "index.html#autotoc_md13", null ],
      [ "Arbitrary precision", "index.html#autotoc_md14", null ],
      [ "Complex arithmetic", "index.html#autotoc_md15", null ]
    ] ],
    [ "Contributing", "index.html#autotoc_md16", null ],
    [ "Citing", "index.html#autotoc_md17", null ],
    [ "List of Contributors", "index.html#autotoc_md18", null ],
    [ "Library Design", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html", [
      [ "Iterative solvers", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md19", [
        [ "Solver interfaces and implementations", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md20", null ],
        [ "Dependency inversion mechanism", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md21", null ],
        [ "Setting solver Options", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md22", null ],
        [ "Solver Factory", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md23", null ]
      ] ],
      [ "Distributed Arrays", "md__2____w_2iterative-solver_2iterative-solver_2doc_2LibraryDesign.html#autotoc_md24", null ]
    ] ],
    [ "Consistency audit playbook", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html", [
      [ "Setup", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md25", null ],
      [ "The shape of a pass", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md26", null ],
      [ "How to drive a single pass", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md27", null ],
      [ "Lessons from the first round", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md28", null ],
      [ "Lessons from later rounds", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md29", null ],
      [ "Suggested PR shape", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md30", null ],
      [ "What to expect from the LLM", "md__2____w_2iterative-solver_2iterative-solver_2doc_2contributing_2ConsistencyAudit.html#autotoc_md31", null ]
    ] ],
    [ "Iterative solvers", "TopicIterativeSolver.html", [
      [ "Generalised eigenproblems", "TopicIterativeSolver.html#TopicGeneralisedEigenproblems", [
        [ "The problem", "TopicIterativeSolver.html#TopicGeneralisedProblem", null ],
        [ "Solving", "TopicIterativeSolver.html#TopicGeneralisedSolve", null ],
        [ "The stepwise interface", "TopicIterativeSolver.html#TopicGeneralisedStepwise", null ]
      ] ]
    ] ],
    [ "Spaces", "TopicSpaces.html", [
      [ "The container types R, Q and P", "TopicSpaces.html#SpacesContainers", null ],
      [ "R space (working set)", "TopicSpaces.html#SpacesR", null ],
      [ "P space", "TopicSpaces.html#SpacesP", null ],
      [ "Q space", "TopicSpaces.html#SpacesQ", null ],
      [ "D space", "TopicSpaces.html#SpacesD", null ],
      [ "X space (full subspace)", "TopicSpaces.html#SpacesX", null ],
      [ "Overview of an iteration", "TopicSpaces.html#SpacesIteration", null ]
    ] ],
    [ "Distributed arrays", "TopicDistrArrays.html", null ],
    [ "Array handlers", "TopicArrayHandlers.html", [
      [ "Contiguous arrays and disk arrays", "TopicArrayHandlers.html#ArrayHandlersContiguousDisk", [
        [ "Choosing the R array type", "TopicArrayHandlers.html#ArrayHandlersChoosingR", null ]
      ] ],
      [ "Files of new disk arrays", "TopicArrayHandlers.html#ArrayHandlersTempFiles", null ],
      [ "Q vectors in a buffer of the caller", "TopicArrayHandlers.html#ArrayHandlersTempMemory", null ]
    ] ],
    [ "Distributed vectors in the Fortran interface", "TopicFortranDistributed.html", [
      [ "Layout of the buffers", "TopicFortranDistributed.html#TopicFortranDistributedLayout", null ],
      [ "Using it", "TopicFortranDistributed.html#TopicFortranDistributedUse", null ],
      [ "Choosing the distribution", "TopicFortranDistributed.html#TopicFortranDistributedChoosing", null ],
      [ "Checks on the buffers", "TopicFortranDistributed.html#TopicFortranDistributedChecks", null ],
      [ "The Q vectors", "TopicFortranDistributed.html#TopicFortranDistributedQ", null ],
      [ "Examples", "TopicFortranDistributed.html#TopicFortranDistributedExamples", null ]
    ] ],
    [ "Keeping the Q vectors in memory in the Fortran interface", "TopicFortranQBuffer.html", [
      [ "Using it", "TopicFortranQBuffer.html#TopicFortranQBufferUse", null ],
      [ "How many slots", "TopicFortranQBuffer.html#TopicFortranQBufferSlots", null ],
      [ "Example", "TopicFortranQBuffer.html#TopicFortranQBufferExample", null ],
      [ "C interface", "TopicFortranQBuffer.html#TopicFortranQBufferC", null ]
    ] ],
    [ "Wrappers: VecRef and CVecRef", "TopicVecRef.html", null ],
    [ "Class List", "annotated.html", "annotated" ],
    [ "Namespaces", "namespaces.html", [
      [ "Namespace List", "namespaces.html", "namespaces_dup" ],
      [ "Namespace Members", "namespacemembers.html", [
        [ "All", "namespacemembers.html", "namespacemembers_dup" ],
        [ "Functions", "namespacemembers_func.html", "namespacemembers_func" ],
        [ "Variables", "namespacemembers_vars.html", null ],
        [ "Typedefs", "namespacemembers_type.html", null ],
        [ "Enumerations", "namespacemembers_enum.html", null ],
        [ "Enumerator", "namespacemembers_eval.html", null ]
      ] ]
    ] ],
    [ "Examples", "examples.html", "examples" ]
  ] ]
];

var NAVTREEINDEX =
[
"ExampleProblemDistrArray_8h-example.html",
"classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html#ab68a3f85e09928e1e49268cc37cef9d2",
"classmolpro_1_1linalg_1_1array_1_1DistrArray.html#a13953b59c18f19d9b2afaf024f0363d9",
"classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html#a55d88a467e07e596ee0c6ccf14df169e",
"classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html#a3b07639f83164a1d7879314fd179ec82",
"classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html#a358e561aa75b337399aa09a08ff8f48e",
"classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html#aa762971e8bcb33a447a2154c5c905579",
"classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html#a29bf98a5481f1c462b4533c70c12dd91",
"classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html#a364903f7d2778386f00377457bba6a7d",
"classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html#a06006188007b3f5240f089a813019b39",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html#a7f5f883d26c6f6049ab7c066fc8f9378",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html#aa79849c9fd557a4d1cda0f8972f9c886",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html#a99ccb72188ce9c164ab5acedeff7b561",
"namespaceiterative__solver.html#a8989bb32e2090205846aec3c74c99f81",
"namespacemolpro_1_1linalg_1_1itsolv.html#ae37643fbaca3b182e357855888611778",
"structmolpro_1_1linalg_1_1array_1_1DistrArrayMPI3_1_1LocalBufferMPI3.html",
"structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemOptions.html#a53f3e69592b027beede7245d484ecfc9",
"structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration_1_1Payload.html#a741bfbe74746dc0de3210e626762c71a"
];

var SYNCONMSG = 'click to disable panel synchronisation';
var SYNCOFFMSG = 'click to enable panel synchronisation';