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
"classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html#a9f8d6eb8d0538129a3e28700bed3a17f",
"classmolpro_1_1linalg_1_1array_1_1DistrArray.html#a134005a9cacb96ab592211c9c5e75d77",
"classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html#a4e0a346daa4e3965ad514529143fba58",
"classmolpro_1_1linalg_1_1array_1_1DistrArray_1_1LocalBuffer.html#a0b4b81e98471147d50a68c6001a73fe4",
"classmolpro_1_1linalg_1_1array_1_1util_1_1DistrFlags.html#a13fccab663f22b7db084437533404099",
"classmolpro_1_1linalg_1_1itsolv_1_1DavidsonCommon.html#a9a7d75a750fa1b55a93f7166008da333",
"classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html#a299dcb9375077a5dffdda06b83a7ea22",
"classmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemRSPT.html#a340cd13fa9e2d978e896595086001e52",
"classmolpro_1_1linalg_1_1itsolv_1_1OptimizeBFGS.html",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1DSpace.html#a71ea048ac9313c9a8c6501bbe5aaaebd",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1PSpace.html#aa34744b4a0522bd2d428fd01bd735057",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1XSpace.html#a8d1bf0139d948557efd047df432c81cc",
"namespaceiterative__solver.html#a8771b451fe4f3381b22d6a64d96f23bd",
"namespacemolpro_1_1linalg_1_1itsolv.html#ae20486ad3a90d99c4b5d2d24beaac100",
"structmolpro_1_1linalg_1_1array_1_1DistrArrayGA_1_1LocalBufferGA.html#a7863496278549fd06b432e5b2b435d54",
"structmolpro_1_1linalg_1_1itsolv_1_1LinearEigensystemOptions.html",
"structmolpro_1_1linalg_1_1itsolv_1_1log_1_1NewIteration_1_1Payload.html"
];

var SYNCONMSG = 'click to disable panel synchronisation';
var SYNCOFFMSG = 'click to enable panel synchronisation';