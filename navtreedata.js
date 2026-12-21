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
    [ "Overview", "index.html#overview", null ],
    [ "Installation", "index.html#installation", null ],
    [ "Usage", "index.html#usage", [
      [ "Interfaces", "index.html#interfaces", null ],
      [ "Example", "index.html#example", null ],
      [ "Containers and array handlers", "index.html#containers-and-array-handlers", null ],
      [ "Arbitrary precision", "index.html#arbitrary-precision", null ],
      [ "Complex arithmetic", "index.html#complex-arithmetic", null ]
    ] ],
    [ "Contributing", "index.html#contributing", null ],
    [ "Citing", "index.html#citing", null ],
    [ "List of Contributors", "index.html#list-of-contributors", null ],
    [ "Library Design", "library-design.html", [
      [ "Iterative solvers", "library-design.html#iterative-solvers", [
        [ "Solver interfaces and implementations", "library-design.html#solver-interfaces-and-implementations", null ],
        [ "Dependency inversion mechanism", "library-design.html#dependency-inversion-mechanism", null ],
        [ "Setting solver Options", "library-design.html#setting-solver-options", null ],
        [ "Solver Factory", "library-design.html#solver-factory", null ]
      ] ],
      [ "Distributed Arrays", "library-design.html#distributed-arrays", null ]
    ] ],
    [ "Consistency audit playbook", "consistency-audit-playbook.html", [
      [ "Setup", "consistency-audit-playbook.html#setup", null ],
      [ "The shape of a pass", "consistency-audit-playbook.html#the-shape-of-a-pass", null ],
      [ "How to drive a single pass", "consistency-audit-playbook.html#how-to-drive-a-single-pass", null ],
      [ "Lessons from the first round", "consistency-audit-playbook.html#lessons-from-the-first-round", null ],
      [ "Lessons from later rounds", "consistency-audit-playbook.html#lessons-from-later-rounds", null ],
      [ "Suggested PR shape", "consistency-audit-playbook.html#suggested-pr-shape", null ],
      [ "What to expect from the LLM", "consistency-audit-playbook.html#what-to-expect-from-the-llm", null ]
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
"classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html#a5adb92bb4c737f4d870cd45972b7ea76",
"classmolpro_1_1linalg_1_1array_1_1DistrArray.html#a0e5fc760719f8af338fc47c2d5cc5352",
"classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html#a488bfdce763604fa19334cf819607b8e",
"classmolpro_1_1linalg_1_1array_1_1DistrArrayTemp.html#aec78172ff5e0d76b1d07e0ddc47a13e6",
"classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html#a0de5d27bd6d413ffaa144a3f8c26c655",
"classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html#a955e5cee6c60d466824fd88a9df84843",
"classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html#a289ff256b61bc1746f7dd0fddd0b8166",
"classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html#a09b375365e8920e1e053f0e31b821158",
"classmolpro_1_1linalg_1_1itsolv_1_1NonLinearEquationsDIIS.html#af82daf87496a92fc451955e46862ee72",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html#a68d96f1cec52cab3d2bd31be123480a5",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html#a5776c692fb930d06a6375fd2c500e4ba",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html#a81d56ef8bf19c9bb355ed7d75069485e",
"namespaceiterative__solver.html#a43175fea7adfbbb9c1a10de1e8d32841",
"namespacemolpro_1_1linalg_1_1itsolv.html#abc3987fd981eb1daed7856053a392fcb",
"structiterative__solver__problem_1_1problem.html#ab67fb42da4384dc576c8049ce038b695",
"structmolpro_1_1linalg_1_1array_1_1util_1_1OperationRegister.html",
"structmolpro_1_1linalg_1_1itsolv_1_1detail_1_1MetricSolutions.html#a1f6280a4a2707052eaf7b028a1fcde13",
"structmolpro_1_1linalg_1_1real__type.html#a9a5b61e0c546677e9c21a51288e6a8c6"
];

var SYNCONMSG = 'click to disable panel synchronisation';
var SYNCOFFMSG = 'click to enable panel synchronisation';