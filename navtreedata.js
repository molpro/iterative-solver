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
      [ "Files of new disk arrays", "TopicArrayHandlers.html#ArrayHandlersTempFiles", null ]
    ] ],
    [ "Distributed vectors in the Fortran interface", "TopicFortranDistributed.html", [
      [ "Layout of the buffers", "TopicFortranDistributed.html#TopicFortranDistributedLayout", null ],
      [ "Using it", "TopicFortranDistributed.html#TopicFortranDistributedUse", null ],
      [ "Choosing the distribution", "TopicFortranDistributed.html#TopicFortranDistributedChoosing", null ],
      [ "Checks on the buffers", "TopicFortranDistributed.html#TopicFortranDistributedChecks", null ],
      [ "Examples", "TopicFortranDistributed.html#TopicFortranDistributedExamples", null ]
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
"classmolpro_1_1linalg_1_1array_1_1ArrayHandlerDistr.html#aee239aa422ee5263315a0d54a1fdec8a",
"classmolpro_1_1linalg_1_1array_1_1DistrArray.html#a1b46632636f9f92c9f25bebcc4c71230",
"classmolpro_1_1linalg_1_1array_1_1DistrArrayGA.html#a821113079671dbff05909d95a358e35a",
"classmolpro_1_1linalg_1_1array_1_1span_1_1Span.html#a7bf89af3ae743e5310748f1dceea5a21",
"classmolpro_1_1linalg_1_1array_1_1util_1_1LockMPI3.html#aaa8e7a1f50ca9eb6d2ce83237fcaff02",
"classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolver.html#a597a254411508028bc9638b59ab9b639",
"classmolpro_1_1linalg_1_1itsolv_1_1IterativeSolverTemplate.html#a97c813a5516113c4fdc5dc9abd44fa87",
"classmolpro_1_1linalg_1_1itsolv_1_1LinearEquationsPCG.html#a6683d29295cb544c3bc29fa9f4f518d7",
"classmolpro_1_1linalg_1_1itsolv_1_1Problem.html#a5bf522d4b55091290e5d5a28bb7b4e9c",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1Matrix.html#a17a61a1afe2eea41c68b135597914f09",
"classmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1SubspaceSolverLinEig.html#ae3e779ff0db09d996d79546c3e1f6148",
"classmolpro_1_1profiler_1_1Node.html#a9fd8e958e669ccaf3fff71a4e24c8baa",
"namespacemolpro_1_1linalg_1_1array.html#afb96652d1382fddf201ce3e630d70c1b",
"namespacemolpro_1_1linalg_1_1itsolv_1_1util.html#a4c3019057e313770b3fb9ffe4dfc9b11",
"structmolpro_1_1linalg_1_1array_1_1mapped__or__value__type.html#ac3af683434ca222a5e43ddc484bf1aa4",
"structmolpro_1_1linalg_1_1itsolv_1_1Options.html#adf4361108ecfcb3699596d68b348af59",
"structmolpro_1_1linalg_1_1itsolv_1_1subspace_1_1QSpace.html#a50ac834a2564d9e52258235b0d556e67"
];

var SYNCONMSG = 'click to disable panel synchronisation';
var SYNCOFFMSG = 'click to enable panel synchronisation';