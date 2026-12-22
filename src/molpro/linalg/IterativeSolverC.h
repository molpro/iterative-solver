#ifndef LINEARALGEBRA_SRC_MOLPRO_LINALG_ITERATIVESOLVER_ITERATIVESOLVERC_H_
#define LINEARALGEBRA_SRC_MOLPRO_LINALG_ITERATIVESOLVER_ITERATIVESOLVERC_H_
#include <cstdint>
#include <stddef.h>


extern "C" void IterativeSolverLinearEigensystemInitialize(size_t nQ, size_t nroot, size_t* range_begin,
                                                           size_t* range_end, double thresh, double thresh_value,
                                                           int hermitian, int verbosity, const char* fname,
                                                           int64_t fcomm, const char* algorithm, const char* options);

//! rhs may be nullptr, in which case the right-hand sides must be added afterwards with IterativeSolverAddEquation
extern "C" void IterativeSolverLinearEquationsInitialize(size_t n, size_t nroot, size_t* range_begin, size_t* range_end,
                                                         const double* rhs, double aughes, double thresh,
                                                         double thresh_value, int hermitian, int verbosity,
                                                         const char* fname, int64_t fcomm, const char* algorithm,
                                                         const char* options);

extern "C" void IterativeSolverNonLinearEquationsInitialize(size_t n, size_t* range_begin, size_t* range_end,
                                                            double thresh, int verbosity, const char* fname,
                                                            int64_t fcomm, const char* algorithm, const char* options);

extern "C" void IterativeSolverOptimizeInitialize(size_t n, size_t* range_begin, size_t* range_end, double thresh,
                                                  double thresh_value, int verbosity, int minimize, const char* fname,
                                                  int64_t fcomm, const char* algorithm, const char* options);

//! Remove the current solver instance. The most recently created remaining instance becomes current.
extern "C" void IterativeSolverFinalize();

//! Remove all solver instances
extern "C" void IterativeSolverFinalizeAll();

//! Handle of the current solver instance, or -1 if there is none. Call immediately after an Initialize function to
//! obtain the handle of the new instance.
extern "C" int64_t IterativeSolverCurrentHandle();

//! Make the instance with the given handle current, so that subsequent calls act on it. @return 0 on success, nonzero
//! if there is no instance with this handle
extern "C" int IterativeSolverSelect(int64_t handle);

//! Remove the instance with the given handle, whether or not it is current. Does nothing for an unknown handle.
extern "C" void IterativeSolverFinalizeHandle(int64_t handle);

//! Number of roots (solutions) of the current instance
extern "C" size_t IterativeSolverNRoots();

//! Dimension of the parameter space of the current instance
extern "C" size_t IterativeSolverDimension();

//! Local range [range_begin, range_end) on this process of the default distribution of a space of dimension n over
//! the communicator fcomm, which is the one used by an Initialize function that is not given a range. Needs no
//! instance.
extern "C" void IterativeSolverDefaultRange(size_t n, int64_t fcomm, size_t* range_begin, size_t* range_end);

//! Borders of the default distribution of a space of dimension n over the communicator fcomm, as for
//! IterativeSolverBorders(). @return the number of borders, the number of processes plus one. borders is written only if
//! capacity is at least that. Needs no instance.
extern "C" size_t IterativeSolverDefaultBorders(size_t n, int64_t fcomm, size_t* borders, size_t capacity);

//! Local range [range_begin, range_end) on this process of the current instance
extern "C" void IterativeSolverRange(size_t* range_begin, size_t* range_end);

//! Borders of the distribution of the current instance: process r owns [borders[r], borders[r+1]). @return the number
//! of borders, which is the number of processes plus one. borders is written only if capacity is at least that.
extern "C" size_t IterativeSolverBorders(size_t* borders, size_t capacity);

//! Fortran handle of the communicator of the current instance
extern "C" int64_t IterativeSolverComm();

//! Global index of the smallest of the values held by all the processes of the current instance, each of which supplies
//! the n values at global indices offset, offset+1, ... Ties go to the lowest index. Collective.
extern "C" size_t IterativeSolverMinloc(const double* values, size_t n, size_t offset);

//! Assemble full vectors from the sections held by the processes of the current instance. Collective. local holds this
//! process's range of each of the nvec vectors, contiguously; on exit, full holds all of each vector, one after the
//! other.
extern "C" void IterativeSolverGather(size_t nvec, const double* local, double* full);

//! Rank of this process in the communicator with the given Fortran handle
extern "C" int64_t IterativeSolver_mpi_rank(int64_t fcomm);

//! Declare that the parameter and action buffers passed to the current instance hold only this process's range of each
//! vector (range_end - range_begin elements per vector, contiguous) instead of the full vectors, and that nothing is
//! to be gathered on synchronisation. Must be called before any buffer is passed, so for linear equations the
//! right-hand sides have to be passed as nullptr to the Initialize function and added with IterativeSolverAddEquation.
extern "C" void IterativeSolverSetDistributedBuffers(int distributed);

//! Whether the current instance has distributed buffers
extern "C" int IterativeSolverDistributedBuffers();

/*!
 * @brief Keep the Q vectors of the current instance in memory, in the buffer given, instead of in files
 *
 * The buffer holds nslots slots, each the size of this process's range of a vector, contiguously, so it has
 * nslots*(range_end - range_begin) elements. It has to stay allocated until the instance is finalized. Must be called
 * after Initialize and before any vector or right-hand side is passed.
 *
 * The solver fits itself to the slots when it is first given vectors, which is when the number of roots is known. The
 * Q space of the Davidson, BFGS and DIIS solvers is limited to what the slots allow, if that is less than its maximum
 * size, and an exception is thrown if there are too few slots for the algorithm. These are the slots in use at any
 * time:
 * - two for each vector of the Q space, of which there must be at least one for BFGS and DIIS
 * - Davidson eigensystem: six for each root; Davidson linear equations: seven for each right-hand side
 * - PCG: three for each equation, and nothing else, or two if IterativeSolverPreserveParameters() was called
 *
 * The use by other algorithms, e.g. RSPT, is not bounded, and it is an exception when the slots run out.
 */
extern "C" void IterativeSolverSetQBuffer(double* buffer, size_t nslots);

/*!
 * @brief Keep the Q vectors of the current instance in temporary files that are mapped into memory, instead of in
 * ordinary files. The files are created in the current directory.
 *
 * Mapped files are much faster than ordinary ones when there is room for them in the memory that the operating system
 * uses for its file cache, which is not part of the memory of the program. Must be called before any vector is passed,
 * and not together with IterativeSolverSetQBuffer(). Does nothing on Windows, where the files are ordinary files.
 * @param mapped non-zero to use mapped files
 */
extern "C" void IterativeSolverSetQMapped(int mapped);

/*!
 * @brief Promise that the parameters buffers are neither used as scratch space nor otherwise changed by the caller
 * from IterativeSolverAddVector() until the next IterativeSolverAddVector(), i.e. through EndIteration().
 *
 * The PCG algorithm then keeps its search directions in the parameters buffers, instead of in Q vectors, which needs
 * two rather than three slots of the buffer for the Q vectors for each equation. Must be called before any vector is
 * passed. Other algorithms ignore it. The default is not to preserve them.
 */
extern "C" void IterativeSolverPreserveParameters(int preserve);

//! The largest number of slots of the buffer for the Q vectors that the current instance has had in use at any time, or
//! zero if it has no such buffer
extern "C" size_t IterativeSolverQSlotsHighWater();

//! Add the right-hand side of one more set of linear equations to the current instance
extern "C" void IterativeSolverAddEquation(double* rhs);

extern "C" size_t IterativeSolverAddVector(size_t buffer_size, double* parameters, double* action, int sync);

extern "C" void IterativeSolverSolution(int nroot, int* roots, double* parameters, double* action, int sync);

extern "C" size_t IterativeSolverAddValue(double value, double* parameters, double* action, int sync);

extern "C" size_t IterativeSolverEndIteration(size_t buffer_size, double* solution, double* residual, int sync);

extern "C" int IterativeSolverEndIterationNeeded();

typedef void (*cheesefunc)(char *name, void *user_data);
extern "C" void find_cheeses(cheesefunc user_func, void *user_data);

typedef void (*apply_on_p_t)(const double*, double*, const size_t, const size_t*);
extern "C" size_t IterativeSolverAddP(size_t buffer_size, size_t nP, const size_t* offsets, const size_t* indices,
                                      const double* coefficients, const double* pp, double* parameters, double* action,
                                      int sync, apply_on_p_t func);

extern "C" void IterativeSolverErrors(double* errors);

extern "C" int IterativeSolverConverged();

extern "C" void IterativeSolverEigenvalues(double* eigenvalues);

extern "C" void IterativeSolverWorkingSetEigenvalues(double* eigenvalues);

extern "C" size_t IterativeSolverSuggestP(const double* solution, const double* residual, size_t maximumNumber,
                                          double threshold, size_t* indices);

extern "C" void IterativeSolverPrintStatistics();

extern "C" int IterativeSolverNonLinear();

extern "C" int IterativeSolverHasValues();
extern "C" int IterativeSolverHasEigenvalues();

extern "C" void IterativeSolverSetDiagonals(const double* diagonals);

extern "C" void IterativeSolverDiagonals(double* diagonals);

extern "C" double IterativeSolverValue();

extern "C" int IterativeSolverVerbosity();

extern "C" int IterativeSolverMaxIter();
extern "C" void IterativeSolverSetMaxIter(int max_iter);

extern "C" int64_t mpicomm_self();

extern "C" int64_t mpicomm_global();

extern "C" int64_t IterativeSolver_mpicomm_global();
extern "C" int64_t IterativeSolver_mpicomm_self();
#endif // LINEARALGEBRA_SRC_MOLPRO_LINALG_ITERATIVESOLVER_ITERATIVESOLVERC_H_
