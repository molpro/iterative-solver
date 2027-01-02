!> @brief IterativeSolver Fortran binding
MODULE Iterative_Solver
  USE, INTRINSIC :: iso_c_binding
  USE Iterative_Solver_Problem, only : problem_class => Problem
  IMPLICIT NONE
  PUBLIC :: Solve_Linear_Eigensystem
  PUBLIC :: Solve_Linear_Equations
  PUBLIC :: Solve_Nonlinear_Equations
  PUBLIC :: Solve_Optimization
  PUBLIC :: Iterative_Solver_Linear_Eigensystem_Initialize, Iterative_Solver_Finalize, Iterative_Solver_Finalize_All
  PUBLIC :: Iterative_Solver_DIIS_Initialize, Iterative_Solver_Linear_Equations_Initialize
  PUBLIC :: Iterative_Solver_Optimize_Initialize
  PRIVATE :: Iterative_Solver_Add_Value
  PUBLIC :: Iterative_Solver_End_Iteration
  PUBLIC :: Iterative_Solver_End_Iteration_Needed
  PUBLIC :: Iterative_Solver_Add_Vector
  PUBLIC :: Iterative_Solver_Solution
  PUBLIC :: Iterative_Solver_Add_P, Iterative_Solver_Suggest_P
  PUBLIC :: Iterative_Solver_Errors, Iterative_Solver_Converged
  PUBLIC :: Iterative_Solver_Eigenvalues, Iterative_Solver_Working_Set_Eigenvalues
  PUBLIC :: Iterative_Solver_Print_Statistics
  PUBLIC :: Iterative_Solver_Solve
  PUBLIC :: Iterative_Solver_Default_Range, Iterative_Solver_Gather, Iterative_Solver_Q_Slots_Used
  PUBLIC :: Iterative_Solver_Value
  PUBLIC :: Iterative_Solver_Verbosity
  INTEGER, PUBLIC, PARAMETER :: mpicomm_kind = c_int64_t
  PUBLIC :: mpicomm_global, mpicomm_self, mpicomm_compute, mpi_init, mpi_finalize, mpi_rank_global, mpi_size_global
  PUBLIC :: set_mpicomm_compute
  INTEGER, PUBLIC :: Iterative_Solver_Iterations
  PRIVATE
  INTEGER(kind = mpicomm_kind), SAVE :: s_mpicomm_compute = -9999999
  INTEGER, DIMENSION(2), PARAMETER :: ranges_unspecified = [-1, -1]
  INTEGER(c_size_t) :: m_nroot
  INTEGER(c_size_t) :: m_nq
  INTEGER(c_int), parameter :: hermitian_default = 0
  CLASS(problem_class), pointer, public :: current_problem ! temporary public
  INTERFACE
    SUBROUTINE Iterative_Solver_Print_Statistics() BIND (C, name = 'IterativeSolverPrintStatistics')
    END SUBROUTINE Iterative_Solver_Print_Statistics

    FUNCTION mpicomm_self() BIND(C, name = 'IterativeSolver_mpicomm_self')
      USE iso_c_binding, only : c_int64_t
      INTEGER, PARAMETER :: mpicomm_kind = c_int64_t
      INTEGER(KIND = mpicomm_kind) :: mpicomm_self
    END FUNCTION mpicomm_self
    FUNCTION mpicomm_global() BIND(C, name = 'IterativeSolver_mpicomm_global')
      USE iso_c_binding, only : c_int64_t
      INTEGER, PARAMETER :: mpicomm_kind = c_int64_t
      INTEGER(KIND = mpicomm_kind) :: mpicomm_global
    END FUNCTION mpicomm_global
    DOUBLE PRECISION FUNCTION Iterative_Solver_Value() BIND(C, name = 'IterativeSolverValue')
    END FUNCTION Iterative_Solver_Value
    FUNCTION Iterative_Solver_Verbosity() BIND(C, name = 'IterativeSolverVerbosity')
      USE iso_c_binding, only : c_int
      INTEGER(c_int) :: Iterative_Solver_Verbosity
    END FUNCTION Iterative_Solver_Verbosity
    function c_mpi_init() BIND (C, name = 'IterativeSolver_mpi_init')
      use iso_c_binding, only : c_int
      integer(c_int) :: c_mpi_init
    end function c_mpi_init
    function c_mpi_finalize() BIND (C, name = 'IterativeSolver_mpi_finalize')
      use iso_c_binding, only : c_int
      integer(c_int) :: c_mpi_finalize
    end function c_mpi_finalize
    function mpi_size_global() BIND (C, name = 'IterativeSolver_mpi_size_global')
      use iso_c_binding, only : c_int64_t
      integer(c_int64_t) mpi_size_global
    end function mpi_size_global
    function mpi_rank_global() BIND (C, name = 'IterativeSolver_mpi_rank_global')
      use iso_c_binding, only : c_int64_t
      integer(c_int64_t) mpi_rank_global
    end function mpi_rank_global
    FUNCTION IterativeSolverDistributedBuffers() BIND(C, name = 'IterativeSolverDistributedBuffers')
      USE iso_c_binding
      INTEGER(c_int) :: IterativeSolverDistributedBuffers
    END FUNCTION IterativeSolverDistributedBuffers
    SUBROUTINE IterativeSolverSetDistributedBuffers(distributed) BIND(C, name = 'IterativeSolverSetDistributedBuffers')
      USE iso_c_binding
      INTEGER(c_int), INTENT(in), VALUE :: distributed
    END SUBROUTINE IterativeSolverSetDistributedBuffers
    SUBROUTINE IterativeSolverDefaultRange(n, fcomm, range_begin, range_end) &
        BIND(C, name = 'IterativeSolverDefaultRange')
      USE iso_c_binding
      INTEGER(c_size_t), INTENT(in), VALUE :: n
      INTEGER(c_int64_t), INTENT(in), VALUE :: fcomm
      INTEGER(c_size_t), INTENT(out) :: range_begin, range_end
    END SUBROUTINE IterativeSolverDefaultRange
    SUBROUTINE IterativeSolverSetQBuffer(buffer, nslots) BIND(C, name = 'IterativeSolverSetQBuffer')
      USE iso_c_binding
      TYPE(c_ptr), INTENT(in), VALUE :: buffer
      INTEGER(c_size_t), INTENT(in), VALUE :: nslots
    END SUBROUTINE IterativeSolverSetQBuffer
    SUBROUTINE IterativeSolverSetQMapped(mapped) BIND(C, name = 'IterativeSolverSetQMapped')
      USE iso_c_binding
      INTEGER(c_int), INTENT(in), VALUE :: mapped
    END SUBROUTINE IterativeSolverSetQMapped
    SUBROUTINE IterativeSolverPreserveParameters(preserve) BIND(C, name = 'IterativeSolverPreserveParameters')
      USE iso_c_binding
      INTEGER(c_int), INTENT(in), VALUE :: preserve
    END SUBROUTINE IterativeSolverPreserveParameters
    FUNCTION IterativeSolverQSlotsHighWater() BIND(C, name = 'IterativeSolverQSlotsHighWater')
      USE iso_c_binding
      INTEGER(c_size_t) :: IterativeSolverQSlotsHighWater
    END FUNCTION IterativeSolverQSlotsHighWater
    FUNCTION IterativeSolverBorders(borders, capacity) BIND(C, name = 'IterativeSolverBorders')
      USE iso_c_binding
      INTEGER(c_size_t) :: IterativeSolverBorders
      INTEGER(c_size_t), DIMENSION(*), INTENT(inout) :: borders
      INTEGER(c_size_t), INTENT(in), VALUE :: capacity
    END FUNCTION IterativeSolverBorders
    FUNCTION IterativeSolverComm() BIND(C, name = 'IterativeSolverComm')
      USE iso_c_binding
      INTEGER(c_int64_t) :: IterativeSolverComm
    END FUNCTION IterativeSolverComm
    FUNCTION IterativeSolverMinloc(values, n, offset) BIND(C, name = 'IterativeSolverMinloc')
      USE iso_c_binding
      INTEGER(c_size_t) :: IterativeSolverMinloc
      REAL(c_double), DIMENSION(*), INTENT(in) :: values
      INTEGER(c_size_t), INTENT(in), VALUE :: n, offset
    END FUNCTION IterativeSolverMinloc
  END INTERFACE

CONTAINS
  !> @private
  !> @brief Whether an optional logical argument is present and true
  PURE FUNCTION flag(argument)
    LOGICAL, INTENT(in), OPTIONAL :: argument
    LOGICAL :: flag
    flag = .FALSE.
    IF (PRESENT(argument)) flag = argument
  END FUNCTION flag

  !> @private
  !> @brief Number of vectors held in a parameter or action buffer: the extent of its second dimension, or one
  FUNCTION number_of_vectors(buffer)
    DOUBLE PRECISION, DIMENSION(..), INTENT(in) :: buffer
    INTEGER(c_size_t) :: number_of_vectors
    number_of_vectors = 1
    SELECT RANK (buffer)
    RANK (2)
      number_of_vectors = INT(SIZE(buffer, 2), c_size_t)
    END SELECT
  END FUNCTION number_of_vectors

  !> @private
  !> @brief Number of elements of each vector that the caller's buffers hold, for the current solver: the dimension of
  !> the space, or, if the buffers are distributed, the size of this process's range
  FUNCTION local_size()
    INTEGER(c_size_t) :: local_size
    INTEGER, DIMENSION(2) :: r
    IF (IterativeSolverDistributedBuffers() .NE. 0) THEN
      r = Iterative_Solver_Range()
      local_size = INT(r(2) - r(1), c_size_t)
    ELSE
      local_size = m_nq
    END IF
  END FUNCTION local_size

  !> @private
  !> @brief Stop with a message unless buffer can hold nvec vectors of nlocal elements each. A two-dimensional
  !> buffer must also have nlocal as its first extent, since that is the stride between the vectors.
  !> Nothing has been modified when this is called.
  SUBROUTINE check_buffer(caller, name, buffer, nlocal, nvec, distributed)
    CHARACTER(len = *), INTENT(in) :: caller, name
    DOUBLE PRECISION, DIMENSION(..), INTENT(in) :: buffer
    INTEGER(c_size_t), INTENT(in) :: nlocal, nvec
    LOGICAL, INTENT(in) :: distributed
    CHARACTER(len = 300) :: message
    CHARACTER(len = 80) :: suffix
    INTEGER(c_size_t) :: n1, available
    n1 = 0
    available = INT(SIZE(buffer), c_size_t)
    SELECT RANK (buffer)
    RANK (0)
      n1 = 1
    RANK (1)
      n1 = INT(SIZE(buffer), c_size_t)
    RANK (2)
      n1 = INT(SIZE(buffer, 1), c_size_t)
    RANK DEFAULT
      ERROR STOP 'Iterative_Solver: a parameter or action buffer must have one or two dimensions'
    END SELECT
    IF (available .LT. nlocal * nvec .OR. (RANK(buffer) .EQ. 2 .AND. nvec .GT. 0 .AND. n1 .NE. nlocal)) THEN
      IF (distributed) THEN
        suffix = ' elements (this process''s range of each vector) are needed'
      ELSE
        suffix = ' elements are needed'
      END IF
      WRITE (message, '(A,": ",A," holds ",I0," elements with first dimension ",I0,", but ",I0," vector(s) of ",I0,A)') &
          caller, name, available, n1, nvec, nlocal, TRIM(suffix)
      ERROR STOP TRIM(message)
    END IF
  END SUBROUTINE check_buffer

  !> @private
  !> @brief Range of each vector that this process holds, for the Initialize functions, from the range requested.
  !> If the caller's buffers are to be distributed, the range has to be known before the solver exists, since the
  !> buffers have to match it, so then the default distribution is looked up if none was requested.
  SUBROUTINE initial_range(nq, mpicomm, range, distributed, range_begin, range_end)
    INTEGER, INTENT(in) :: nq
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm
    INTEGER, DIMENSION(2), INTENT(in), OPTIONAL :: range
    LOGICAL, INTENT(in) :: distributed
    INTEGER(c_size_t), INTENT(out) :: range_begin, range_end
    IF (PRESENT(range)) THEN
      range_begin = INT(range(1), kind = c_size_t)
      range_end = INT(range(2), kind = c_size_t)
    ELSE
      ! no range requested: let the library choose the distribution
      range_begin = -1_c_size_t
      range_end = -1_c_size_t
    END IF
    IF (distributed .AND. range_begin .EQ. -1_c_size_t) THEN
      IF (PRESENT(mpicomm)) THEN
        CALL IterativeSolverDefaultRange(INT(nq, c_size_t), INT(mpicomm, c_int64_t), range_begin, range_end)
      ELSE
        CALL IterativeSolverDefaultRange(INT(nq, c_size_t), INT(mpicomm_compute(), c_int64_t), range_begin, range_end)
      END IF
    END IF
  END SUBROUTINE initial_range

  !> @private
  !> @brief To be called at the end of an Initialize function: records whether the caller's buffers are distributed, and
  !> hands the solver the buffer in which to keep its Q vectors, or tells it to keep them in mapped files
  SUBROUTINE finish_initialize(caller, distributed, q_buffer, q_mapped)
    CHARACTER(len = *), INTENT(in) :: caller
    LOGICAL, INTENT(in) :: distributed
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    IF (distributed) CALL IterativeSolverSetDistributedBuffers(1_c_int)
    IF (PRESENT(q_buffer) .AND. flag(q_mapped)) &
        ERROR STOP caller // ': q_buffer and q_mapped cannot be given together'
    IF (PRESENT(q_buffer)) CALL set_q_buffer(caller, q_buffer)
    IF (flag(q_mapped)) CALL IterativeSolverSetQMapped(1_c_int)
  END SUBROUTINE finish_initialize

  !> @private
  !> @brief Gives the solver the buffer q_buffer, of (size of this process's range, number of slots), to keep its Q
  !> vectors in instead of files. The buffer is checked, and the solver stops if it is too small for the algorithm.
  SUBROUTINE set_q_buffer(caller, q_buffer)
    CHARACTER(len = *), INTENT(in) :: caller
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET :: q_buffer
    INTEGER, DIMENSION(2) :: r
    INTEGER(c_size_t) :: nlocal
    r = Iterative_Solver_Range()
    nlocal = INT(r(2) - r(1), c_size_t)
    IF (RANK(q_buffer) .NE. 2) &
        ERROR STOP caller // ': q_buffer must have two dimensions, the size of this process''s range of a vector ' &
            // 'and the number of slots'
    IF (.NOT. IS_CONTIGUOUS(q_buffer)) &
        ERROR STOP caller // ': q_buffer must be contiguous, since the solver keeps using it until it is finalized'
    SELECT RANK (q_buffer)
    RANK (2)
      CALL check_buffer(caller, 'q_buffer', q_buffer, nlocal, INT(SIZE(q_buffer, 2), c_size_t), .TRUE.)
      CALL IterativeSolverSetQBuffer(C_LOC(q_buffer), INT(SIZE(q_buffer, 2), c_size_t))
    END SELECT
  END SUBROUTINE set_q_buffer

  !> @brief The largest number of slots of the buffer q_buffer that the current solver has had in use at any time,
  !> which shows how large the buffer needs to be. Zero if the solver is not using a buffer.
  FUNCTION Iterative_Solver_Q_Slots_Used()
    INTEGER :: Iterative_Solver_Q_Slots_Used
    Iterative_Solver_Q_Slots_Used = INT(IterativeSolverQSlotsHighWater())
  END FUNCTION Iterative_Solver_Q_Slots_Used

  !> @private
  !> @brief Dimension of the whole space for the Solve_* functions: given, or else the one that the problem was given
  !> with its distribution, or else the first dimension of the buffers, which are then not distributed
  FUNCTION full_dimension(caller, problem, parameters, nq, distributed_buffers)
    CHARACTER(len = *), INTENT(in) :: caller
    CLASS(problem_class), INTENT(in) :: problem
    DOUBLE PRECISION, DIMENSION(..), INTENT(in) :: parameters
    INTEGER, INTENT(in), OPTIONAL :: nq
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    INTEGER :: full_dimension
    IF (PRESENT(nq)) THEN
      IF (problem%nq .GE. 0 .AND. problem%nq .NE. nq) ERROR STOP caller // ': nq differs from the dimension of the ' // &
          'whole space that the problem was given with its distribution (Problem%set_distribution)'
      full_dimension = nq
    ELSE IF (problem%nq .GE. 0 .AND. flag(distributed_buffers)) THEN
      full_dimension = problem%nq
    ELSE IF (flag(distributed_buffers)) THEN
      ERROR STOP caller // ': nq, the dimension of the whole space, is needed with distributed_buffers, unless the ' // &
          'problem was given its distribution with Problem%set_distribution'
    ELSE
      full_dimension = INT(UBOUND(parameters, 1) - LBOUND(parameters, 1) + 1)
    END IF
  END FUNCTION full_dimension

  !> @private
  !> @brief Range to request for the Solve_* functions: the one given, or else the one that the problem was given
  FUNCTION requested_range(problem, range)
    CLASS(problem_class), INTENT(in) :: problem
    INTEGER, DIMENSION(2), INTENT(in), OPTIONAL :: range
    INTEGER, DIMENSION(2) :: requested_range
    requested_range = ranges_unspecified
    IF (PRESENT(range)) THEN
      requested_range = range
    ELSE IF (problem%local_range(1) .GE. 0) THEN
      requested_range = problem%local_range
    END IF
  END FUNCTION requested_range

  !> @private
  !> @brief Give the problem the distribution that the solver is using, after checking that it is what the problem expects
  SUBROUTINE attach_distribution(problem, distributed)
    CLASS(problem_class), INTENT(inout) :: problem
    LOGICAL, INTENT(in) :: distributed
    INTEGER(c_size_t), DIMENSION(:), ALLOCATABLE :: borders
    INTEGER(c_size_t) :: n_borders
    INTEGER, DIMENSION(2) :: r
    IF (problem%distributed .NEQV. distributed) THEN
      IF (distributed) ERROR STOP 'Iterative_Solver_Solve: the solver has distributed buffers, but the problem does ' // &
          'not declare that (Problem%distributed)'
      ERROR STOP 'Iterative_Solver_Solve: the problem declares distributed buffers (Problem%distributed), but the ' // &
          'solver does not have them (argument distributed_buffers of the Initialize function)'
    END IF
    r = Iterative_Solver_Range()
    IF (problem%local_range(1) .GE. 0 .AND. ANY(problem%local_range .NE. r)) ERROR STOP &
        'Iterative_Solver_Solve: the distribution of the vectors that was given to the problem differs from the ' // &
        'range that the solver is using on this process'
    ALLOCATE(borders(1))
    n_borders = IterativeSolverBorders(borders, 0_c_size_t)
    DEALLOCATE(borders)
    ALLOCATE(borders(n_borders))
    n_borders = IterativeSolverBorders(borders, n_borders)
    CALL problem%set_distribution(INT(borders), IterativeSolverComm(), distributed)
  END SUBROUTINE attach_distribution

  !> @private
  !> @brief Position in the caller's buffer of the element at 1-based index loc of the full space, or 0 if this
  !> process's buffer does not hold it, which is when the buffer is distributed and loc is outside the range r
  PURE FUNCTION local_position(loc, r, distributed)
    INTEGER, INTENT(in) :: loc
    INTEGER, DIMENSION(2), INTENT(in) :: r
    LOGICAL, INTENT(in) :: distributed
    INTEGER :: local_position
    IF (.NOT. distributed) THEN
      local_position = loc
    ELSE IF (loc .GT. r(1) .AND. loc .LE. r(2)) THEN
      local_position = loc - r(1)
    ELSE
      local_position = 0
    END IF
  END FUNCTION local_position

  !> @private
  !> @brief The 1-based index in the full space of the smallest element of values, whether or not the vector is
  !> distributed. If it is, this is collective, and values holds the range r of the full vector.
  FUNCTION global_minloc(values, r, distributed)
    DOUBLE PRECISION, DIMENSION(:), INTENT(in) :: values
    INTEGER, DIMENSION(2), INTENT(in) :: r
    LOGICAL, INTENT(in) :: distributed
    INTEGER :: global_minloc
    INTEGER, DIMENSION(1) :: loc
    IF (distributed) THEN
      global_minloc = INT(IterativeSolverMinloc(values, INT(SIZE(values), c_size_t), INT(r(1), c_size_t))) + 1
    ELSE
      loc = MINLOC(values)
      global_minloc = loc(1)
    END IF
  END FUNCTION global_minloc

  !> \brief Assemble full vectors from the pieces held by the processes. Collective: every process of the solver's
  !> communicator must call it. Needed by a distributed Problem whose methods need the whole of the parameters, for
  !> example to multiply by a matrix.
  !> \param local This process's range of each vector, as passed to a method of Problem when it is distributed
  !> \param full On exit, the whole of each vector, as many as in local
  SUBROUTINE Iterative_Solver_Gather(local, full)
    DOUBLE PRECISION, DIMENSION(:, :), INTENT(in), CONTIGUOUS :: local
    DOUBLE PRECISION, DIMENSION(:, :), INTENT(inout), CONTIGUOUS :: full
    INTERFACE
      SUBROUTINE IterativeSolverGather(nvec, local, full) BIND(C, name = 'IterativeSolverGather')
        USE iso_c_binding
        INTEGER(c_size_t), INTENT(in), VALUE :: nvec
        REAL(c_double), DIMENSION(*), INTENT(in) :: local
        REAL(c_double), DIMENSION(*), INTENT(inout) :: full
      END SUBROUTINE IterativeSolverGather
    END INTERFACE
    IF (INT(SIZE(local, 1), c_size_t) .NE. local_size()) ERROR STOP &
        'Iterative_Solver_Gather: the first dimension of local must be the size of this process''s range'
    IF (INT(SIZE(full, 1), c_size_t) .NE. m_nq .OR. SIZE(full, 2) .NE. SIZE(local, 2)) ERROR STOP &
        'Iterative_Solver_Gather: full must have the dimension of the whole space, and as many vectors as local'
    CALL IterativeSolverGather(INT(SIZE(local, 2), c_size_t), local, full)
  END SUBROUTINE Iterative_Solver_Gather

  !> \brief The range [begin, end), 0-based, of the default distribution of the vectors of a space over the processes
  !> of a communicator, which is used by the Initialize functions unless a range is requested. It does not need a
  !> solver, so can be used to dimension the buffers needed for distributed_buffers before the solver is initialised.
  !> \param nq The dimension of the whole space
  !> \param mpicomm The MPI communicator. The default is the one used by the Initialize functions.
  FUNCTION Iterative_Solver_Default_Range(nq, mpicomm)
    INTEGER, INTENT(in) :: nq
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm
    INTEGER, DIMENSION(2) :: Iterative_Solver_Default_Range
    INTEGER(c_size_t) :: range_begin, range_end
    CALL initial_range(nq, mpicomm, ranges_unspecified, .TRUE., range_begin, range_end)
    Iterative_Solver_Default_Range = [INT(range_begin), INT(range_end)]
  END FUNCTION Iterative_Solver_Default_Range

  !> @brief Initialise MPI if it is not yet initialised; mimics the MPI Fortran binding
  !> @param ierr the MPI error code
  SUBROUTINE mpi_init(ierr)
    INTEGER, OPTIONAL, INTENT(OUT) :: ierr
    INTEGER :: ierr_
    ierr_ = c_mpi_init()
    IF (PRESENT(ierr)) ierr = ierr_
  END SUBROUTINE mpi_init

  !> @brief Finalise MPI; mimics the MPI Fortran binding
  !> @param ierr the MPI error code
  SUBROUTINE mpi_finalize(ierr)
    INTEGER, OPTIONAL, INTENT(OUT) :: ierr
    INTEGER :: ierr_
    ierr_ = c_mpi_finalize()
    IF (PRESENT(ierr)) ierr = ierr_
  END SUBROUTINE mpi_finalize

  FUNCTION mpicomm_compute()
    INTEGER(KIND = mpicomm_kind) :: mpicomm_compute
    if (s_mpicomm_compute .EQ. -9999999) s_mpicomm_compute = mpicomm_global()
    mpicomm_compute = s_mpicomm_compute
  END FUNCTION mpicomm_compute

  SUBROUTINE set_mpicomm_compute(comm)
    INTEGER(KIND = mpicomm_kind), intent(IN) :: comm
    s_mpicomm_compute = comm
  END SUBROUTINE set_mpicomm_compute
  SUBROUTINE Solve_Linear_Eigensystem(parameters, actions, problem, nroot, generate_initial_guess, max_iter, max_p, &
      thresh, thresh_value, &
      hermitian, verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer, q_mapped)
    USE Iterative_Solver_Problem, only : problem_class => Problem
    IMPLICIT NONE
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: parameters !< the vectors of the solution, on exit the solution, and on entry the initial guess if generate_initial_guess is false
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: actions !< work space for the actions of the kernel and residuals, of the same shape as parameters
    CLASS(problem_class), INTENT(inout), TARGET :: problem !< the problem, which provides the kernel action, preconditioner and so on
    INTEGER, INTENT(in), OPTIONAL :: nroot !< number of eigensolutions desired
    LOGICAL, OPTIONAL :: generate_initial_guess !< whether to generate an initial guess (default) or use what is passed in parameters
    INTEGER, OPTIONAL :: max_iter !< maximum number of iterations
    INTEGER, OPTIONAL :: max_p !< maximum dimension of generated P space
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< value convergence threshold
    LOGICAL, INTENT(in), OPTIONAL :: hermitian !< whether the underlying kernel is hermitian
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a summary at the end; two gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< name of the algorithm to use
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    INTEGER, INTENT(in), OPTIONAL :: nq !< dimension of the whole space. Needed only if distributed_buffers, since then
    !< the first dimension of parameters and actions is only the size of this process's range, and unless
    !< problem%set_distribution() has been called, which stores it in problem%nq. It must agree with that.
    !> If true, parameters and actions hold only this process's range of each vector, as given by range (or by
    !> problem%local_range if it was set, or else the default distribution, see Iterative_Solver_Default_Range), and
    !> problem must have been declared distributed (Problem%distributed), so that its methods get ranges too. Their
    !> sizes are checked. Every process must make the same choice.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    logical :: guess
    integer :: i
    integer, dimension(2) :: range_
    range_ = requested_range(problem, range)
    call Iterative_Solver_Linear_Eigensystem_Initialize( &
        full_dimension('Solve_Linear_Eigensystem', problem, parameters, nq, distributed_buffers), nroot, thresh, thresh_value, &
        hermitian, verbosity, pname, mpicomm, algorithm, range_, options, distributed_buffers, q_buffer, q_mapped)
    if (present(range)) range = range_
    if (m_nroot.le.0) return
    guess = .true.
    if (present(generate_initial_guess)) then
      guess = generate_initial_guess
    end if
    call Iterative_Solver_Solve(parameters, actions, problem, guess, max_iter, max_p)
    select rank(parameters)
    rank(1)
    call Iterative_Solver_Solution([1], parameters, actions, .true.)
    rank(2)
    call Iterative_Solver_Solution([(i, i = 1, min(ubound(parameters, 2) - lbound(parameters, 2) + 1, int(m_nroot)))], &
        parameters, actions, .true.)
end select
  END SUBROUTINE Solve_Linear_Eigensystem

  SUBROUTINE Solve_Linear_Equations(parameters, actions, problem, generate_initial_guess, max_iter, max_p, &
      augmented_hessian, thresh, thresh_value, &
      hermitian, verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer, q_mapped)
    USE Iterative_Solver_Problem, only : problem_class => Problem
    IMPLICIT NONE
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: parameters !< the vectors of the solution, on exit the solution, and on entry the initial guess if generate_initial_guess is false
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: actions !< work space for the actions of the kernel and residuals, of the same shape as parameters
    CLASS(problem_class), INTENT(inout) :: problem !< the problem, which provides the kernel action, preconditioner and so on
    LOGICAL, OPTIONAL :: generate_initial_guess !< whether to generate an initial guess (default) or use what is passed in parameters
    INTEGER, OPTIONAL :: max_iter !< maximum number of iterations
    INTEGER, OPTIONAL :: max_p !< maximum dimension of generated P space
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: augmented_hessian
    !< If zero, solve the inhomogeneous equations unmodified. If 1, solve instead
    !< the augmented hessian problem. Other values scale the augmented hessian damping.
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< value convergence threshold
    LOGICAL, INTENT(in), OPTIONAL :: hermitian !< whether the underlying kernel is hermitian
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a summary at the end; two gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< algorithm: Davidson (default), or PCG
    !< (preconditioned conjugate gradients; needs hermitian = .true. and a positive-definite matrix)
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    INTEGER, INTENT(in), OPTIONAL :: nq !< dimension of the whole space. Needed only if distributed_buffers, since then
    !< the first dimension of parameters and actions is only the size of this process's range, and unless
    !< problem%set_distribution() has been called, which stores it in problem%nq. It must agree with that.
    !> If true, parameters and actions hold only this process's range of each vector, as given by range (or by
    !> problem%local_range if it was set, or else the default distribution, see Iterative_Solver_Default_Range), and
    !> problem must have been declared distributed (Problem%distributed), so that its methods get ranges too. Their
    !> sizes are checked. Every process must make the same choice.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    DOUBLE PRECISION, DIMENSION(1) :: rhs
    DOUBLE PRECISION, POINTER, DIMENSION(:) :: buffer_1
    logical :: guess
    integer :: i
    integer, dimension(2) :: range_
    range_ = requested_range(problem, range)
    m_nroot = 0
    call Iterative_Solver_Linear_Equations_Initialize( &
        full_dimension('Solve_Linear_Equations', problem, parameters, nq, distributed_buffers), int(m_nroot), rhs, &
        augmented_hessian, thresh, thresh_value, &
        hermitian, verbosity, pname, mpicomm, algorithm, range_, options, distributed_buffers, q_buffer, q_mapped)
    if (present(range)) range = range_
    ! the first dimension of the buffers is the whole space, or only this process's range if they are distributed
    call c_f_pointer(c_loc(actions), buffer_1, [ubound(actions, 1) - lbound(actions, 1) + 1]) ! not parameters, which may hold the initial guess
    do while (problem%RHS(buffer_1, int(m_nroot) + 1, range = Iterative_Solver_Range()))
      m_nroot = m_nroot + 1
      call Iterative_Solver_Add_Equations(buffer_1)
    end do
    if (m_nroot.le.0) return
    guess = .true.
    if (present(generate_initial_guess)) then
      guess = generate_initial_guess
    end if
    call Iterative_Solver_Solve(parameters, actions, problem, guess, max_iter, max_p)
    select rank(parameters)
    rank(1)
    call Iterative_Solver_Solution([1], parameters, actions, .true.)
    rank(2)
    call Iterative_Solver_Solution([(i, i = 1, min(ubound(parameters, 2) - lbound(parameters, 2) + 1, int(m_nroot)))], &
        parameters, actions, .true.)
    end select
  END SUBROUTINE Solve_Linear_Equations

  SUBROUTINE Solve_Nonlinear_Equations(parameters, actions, problem, generate_initial_guess, max_iter, &
      thresh, &
      verbosity, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer, q_mapped)
    USE Iterative_Solver_Problem, only : problem_class => Problem
    IMPLICIT NONE
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: parameters !< the vectors of the solution, on exit the solution, and on entry the initial guess if generate_initial_guess is false
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: actions !< work space for the actions of the kernel and residuals, of the same shape as parameters
    CLASS(problem_class), INTENT(inout), TARGET :: problem !< the problem, which provides the kernel action, preconditioner and so on
    LOGICAL, OPTIONAL :: generate_initial_guess !< whether to generate an initial guess (default) or use what is passed in parameters
    INTEGER, OPTIONAL :: max_iter !< maximum number of iterations
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a summary at the end; two gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< name of the algorithm to use
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    INTEGER, INTENT(in), OPTIONAL :: nq !< dimension of the whole space. Needed only if distributed_buffers, since then
    !< the first dimension of parameters and actions is only the size of this process's range, and unless
    !< problem%set_distribution() has been called, which stores it in problem%nq. It must agree with that.
    !> If true, parameters and actions hold only this process's range of each vector, as given by range (or by
    !> problem%local_range if it was set, or else the default distribution, see Iterative_Solver_Default_Range), and
    !> problem must have been declared distributed (Problem%distributed), so that its methods get ranges too. Their
    !> sizes are checked. Every process must make the same choice.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    logical :: guess
    integer, dimension(2) :: range_
    range_ = requested_range(problem, range)
    call Iterative_Solver_DIIS_Initialize( &
        full_dimension('Solve_Nonlinear_Equations', problem, parameters, nq, distributed_buffers), thresh, &
        verbosity, pname, mpicomm, algorithm, range_, options, distributed_buffers, q_buffer, q_mapped)
    if (present(range)) range = range_
    m_nroot = 1
    guess = .true.
    if (present(generate_initial_guess)) then
      guess = generate_initial_guess
    end if
    call Iterative_Solver_Solve(parameters, actions, problem, guess, max_iter)
    call Iterative_Solver_Solution([1], parameters, actions, .true.)
  END SUBROUTINE Solve_Nonlinear_Equations

  SUBROUTINE Solve_Optimization(parameters, actions, problem, generate_initial_guess, max_iter, &
      thresh, thresh_value, &
      verbosity, minimize, pname, mpicomm, algorithm, range, options, nq, distributed_buffers, q_buffer, q_mapped)
    USE Iterative_Solver_Problem, only : problem_class => Problem
    IMPLICIT NONE
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: parameters !< the vectors of the solution, on exit the solution, and on entry the initial guess if generate_initial_guess is false
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: actions !< work space for the actions of the kernel and residuals, of the same shape as parameters
    CLASS(problem_class), INTENT(inout), TARGET :: problem !< the problem, which provides the kernel action, preconditioner and so on
    LOGICAL, OPTIONAL :: generate_initial_guess !< whether to generate an initial guess (default) or use what is passed in parameters
    INTEGER, OPTIONAL :: max_iter !< maximum number of iterations
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< value convergence threshold
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a summary at the end; two gives a single progress-report line each iteration.
    LOGICAL, INTENT(in), OPTIONAL :: minimize !< whether to minimize (default) or maximize. When maximizing, the
    !< value, gradient and preconditioner are still those of the function being maximized.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< name of the algorithm to use
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    INTEGER, INTENT(in), OPTIONAL :: nq !< dimension of the whole space. Needed only if distributed_buffers, since then
    !< the first dimension of parameters and actions is only the size of this process's range, and unless
    !< problem%set_distribution() has been called, which stores it in problem%nq. It must agree with that.
    !> If true, parameters and actions hold only this process's range of each vector, as given by range (or by
    !> problem%local_range if it was set, or else the default distribution, see Iterative_Solver_Default_Range), and
    !> problem must have been declared distributed (Problem%distributed), so that its methods get ranges too. Their
    !> sizes are checked. Every process must make the same choice.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    logical :: guess
    integer, dimension(2) :: range_
    range_ = requested_range(problem, range)
    call Iterative_Solver_Optimize_Initialize( &
        full_dimension('Solve_Optimization', problem, parameters, nq, distributed_buffers), thresh, &
        verbosity, minimize, pname, mpicomm, algorithm, range_, thresh_value, options, distributed_buffers, q_buffer, q_mapped)
    if (present(range)) range = range_
    m_nroot = 1
    guess = .true.
    if (present(generate_initial_guess)) then
      guess = generate_initial_guess
    end if
    call Iterative_Solver_Solve(parameters, actions, problem, guess, max_iter)
    call Iterative_Solver_Solution([1], parameters, actions, .true.)
  END SUBROUTINE Solve_Optimization

  !> \brief Finds the lowest eigensolutions of a matrix. The default algorithm is Davidson's method, i.e. preconditioned Lanczos.
  !> Example of simplest use: @include LinearEigensystemExampleF.F90
  SUBROUTINE Iterative_Solver_Linear_Eigensystem_Initialize(nq, nroot, thresh, thresh_value, hermitian, &
      verbosity, pname, mpicomm, algorithm, range, options, distributed_buffers, q_buffer, q_mapped)
    INTEGER, INTENT(in) :: nq !< dimension of matrix
    INTEGER, INTENT(in) :: nroot !< number of eigensolutions desired
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< Convergence threshold
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< Value convergence threshold
    LOGICAL, INTENT(in), OPTIONAL :: hermitian !< Whether the underlying kernel is hermitian
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< Print level
    !< One gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< algorithm, eg Davidson
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    !> If true, the parameter and action buffers that are passed to the solver hold only this process's range of each
    !> vector, as 0-based [begin, end) given by range (or the default distribution, see Iterative_Solver_Default_Range),
    !> contiguously, instead of the full vectors, and nothing is gathered by synchronize. Their size is checked.
    !> Every process must make the same choice. A Problem that is passed to Iterative_Solver_Solve must declare the same.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    INTERFACE
      SUBROUTINE Iterative_Solver_Linear_Eigensystem_InitializeC(nq, nroot, range_begin, range_end, thresh, thresh_value, &
          hermitian, verbosity, pname, mpicomm, algorithm, options &
          ) BIND(C, name = 'IterativeSolverLinearEigensystemInitialize')
        USE iso_c_binding
        INTEGER(C_size_t), INTENT(in), VALUE :: nq
        INTEGER(C_size_t), INTENT(in), VALUE :: nroot
        INTEGER(C_size_t), INTENT(inout) :: range_begin, range_end
        REAL(c_double), INTENT(in), VALUE :: thresh
        REAL(c_double), INTENT(in), VALUE :: thresh_value
        INTEGER(C_int), INTENT(in), VALUE :: hermitian, verbosity
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: pname
        INTEGER(C_int64_t), INTENT(in), VALUE :: mpicomm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: algorithm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: options
      END SUBROUTINE Iterative_Solver_Linear_Eigensystem_InitializeC
    END INTERFACE
    INTEGER(c_size_t) :: m_range_begin, m_range_end
    LOGICAL :: distributed
    INTEGER(c_int) :: hermitianC
    INTEGER(c_int) :: verbosityC
    REAL(c_double) :: threshC
    REAL(c_double) :: thresh_valueC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: pnameC
    INTEGER(c_int64_t) :: mpicommC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: algorithmC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: optionsC
    verbosityC = 0
    threshC = 1d-10
    thresh_valueC = 1d50
    hermitianC = hermitian_default
    distributed = flag(distributed_buffers)
    CALL initial_range(nq, mpicomm, range, distributed, m_range_begin, m_range_end)
    IF (PRESENT(pname)) THEN
      ALLOCATE(pnameC(LEN(pname) + 1))
      CALL c_string_from_f(pname, pnameC)
    ELSE
      ALLOCATE(pnameC(1))
      pnameC(1) = c_null_char
    ENDIF
    IF (PRESENT(algorithm)) THEN
      ALLOCATE(algorithmC(LEN(algorithm) + 1))
      CALL c_string_from_f(algorithm, algorithmC)
    ELSE
      ALLOCATE(algorithmC(1))
      algorithmC(1) = c_null_char
    ENDIF
    m_nq = INT(nq, kind = c_size_t)
    m_nroot = INT(nroot, kind = c_size_t)
    IF (PRESENT(thresh_value)) THEN
      thresh_valueC = thresh_value
    END IF
    IF (PRESENT(thresh)) THEN
      threshC = thresh
    END IF
    IF (PRESENT(hermitian)) THEN
      IF (hermitian) hermitianC = 1
      IF (.NOT. hermitian) hermitianC = 0
    END IF
    IF (PRESENT(verbosity)) THEN
      verbosityC = INT(verbosity, kind = c_int)
    END IF
    IF (PRESENT(mpicomm)) THEN
      mpicommC = INT(mpicomm, kind = c_int64_t)
    ELSE
      mpicommC = mpicomm_compute()
    ENDIF
    IF (PRESENT(options)) THEN
      ALLOCATE(optionsC(LEN(options) + 1))
      CALL c_string_from_f(options, optionsC)
    ELSE
      ALLOCATE(optionsC(1))
      optionsC(1) = c_null_char
    ENDIF
    CALL Iterative_Solver_Linear_Eigensystem_InitializeC(m_nq, m_nroot, m_range_begin, m_range_end, &
        threshC, thresh_valueC, &
        hermitianC, verbosityC, pnameC, mpicommC, algorithmC, optionsC)
    CALL finish_initialize('Iterative_Solver_Linear_Eigensystem_Initialize', distributed, q_buffer, q_mapped)
    IF (PRESENT(range)) THEN
      range(1) = int(m_range_begin)
      range(2) = int(m_range_end)
    END IF
  END SUBROUTINE Iterative_Solver_Linear_Eigensystem_Initialize
  !
  !> \brief Finds the solutions of linear equation systems using a generalisation of Davidson's method, i.e. preconditioned Lanczos
  !> Example of simplest use: @include LinearEquationsExampleF.F90
  !! Example including use of P space: include LinearEquationsExampleF-Pspace.F90
  SUBROUTINE Iterative_Solver_Linear_Equations_Initialize(nq, nroot, rhs, augmented_hessian, thresh, thresh_value, &
      hermitian, verbosity, pname, mpicomm, algorithm, range, options, distributed_buffers, q_buffer, q_mapped)
    INTEGER, INTENT(in) :: nq !< dimension of matrix
    INTEGER, INTENT(in) :: nroot !< number of eigensolutions desired
    !> the constant right-hand-side of each equation system, as nq elements for each of the nroot systems, or, if
    !> distributed_buffers, only the range of this process (see range) of each.
    DOUBLE PRECISION, INTENT(in), DIMENSION(..), TARGET, CONTIGUOUS :: rhs
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: augmented_hessian
    !< If zero, solve the inhomogeneous equations unmodified. If 1, solve instead
    !< the augmented hessian problem. Other values scale the augmented hessian damping.
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< value convergence threshold
    LOGICAL, INTENT(in), OPTIONAL :: hermitian !< whether the underlying kernel is hermitian
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< algorithm: Davidson (default), or PCG
    !< (preconditioned conjugate gradients; needs hermitian = .true. and a positive-definite matrix)
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    !> If true, the parameter and action buffers that are passed to the solver hold only this process's range of each
    !> vector, as 0-based [begin, end) given by range (or the default distribution, see Iterative_Solver_Default_Range),
    !> contiguously, instead of the full vectors, and nothing is gathered by synchronize. Their size is checked.
    !> Every process must make the same choice. A Problem that is passed to Iterative_Solver_Solve must declare the same.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    INTERFACE
      SUBROUTINE Iterative_Solver_Linear_Equations_InitializeC(nq, nroot, range_begin, range_end, rhs, &
          augmented_hessian, thresh, thresh_value, hermitian, verbosity, pname, mpicomm, algorithm, options) &
          BIND(C, name = 'IterativeSolverLinearEquationsInitialize')
        USE iso_c_binding
        INTEGER(C_size_t), INTENT(in), VALUE :: nq
        INTEGER(C_size_t), INTENT(in), VALUE :: nroot
        INTEGER(C_size_t), INTENT(inout) :: range_begin, range_end
        TYPE(c_ptr), INTENT(in), VALUE :: rhs
        REAL(c_double), INTENT(in), VALUE :: augmented_hessian
        REAL(c_double), INTENT(in), VALUE :: thresh
        REAL(c_double), INTENT(in), VALUE :: thresh_value
        INTEGER(C_int), INTENT(in), VALUE :: hermitian
        INTEGER(C_int), INTENT(in), VALUE :: verbosity
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: pname
        INTEGER(C_int64_t), INTENT(in), VALUE :: mpicomm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: algorithm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: options
      END SUBROUTINE Iterative_Solver_Linear_Equations_InitializeC
    END INTERFACE
    INTEGER(c_size_t) :: m_range_begin, m_range_end
    LOGICAL :: distributed
    INTEGER(c_int) :: hermitianC
    INTEGER(c_int) :: verbosityC = 0
    REAL(c_double) :: threshC, thresh_valueC, augmented_hessianC = 0d0
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: pnameC
    INTEGER(c_int64_t) :: mpicommC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: algorithmC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: optionsC
    threshC = 1d-10
    thresh_valueC = 1d50
    augmented_hessianC = 0d0
    hermitianC = hermitian_default
    distributed = flag(distributed_buffers)
    CALL initial_range(nq, mpicomm, range, distributed, m_range_begin, m_range_end)
    IF (PRESENT(pname)) THEN
      ALLOCATE(pnameC(LEN(pname) + 1))
      CALL c_string_from_f(pname, pnameC)
    ELSE
      ALLOCATE(pnameC(1))
      pnameC(1) = c_null_char
    ENDIF
    IF (PRESENT(algorithm)) THEN
      ALLOCATE(algorithmC(LEN(algorithm) + 1))
      CALL c_string_from_f(algorithm, algorithmC)
    ELSE
      ALLOCATE(algorithmC(1))
      algorithmC(1) = c_null_char
    ENDIF
    m_nq = INT(nq, kind = c_size_t)
    m_nroot = INT(nroot, kind = c_size_t)
    IF (PRESENT(augmented_hessian)) THEN
      augmented_hessianC = augmented_hessian
    END IF
    IF (PRESENT(thresh)) THEN
      threshC = thresh
    END IF
    IF (PRESENT(thresh_value)) THEN
      thresh_valueC = thresh_value
    END IF
    IF (PRESENT(hermitian)) THEN
      IF (hermitian) hermitianC = 1
      IF (.NOT. hermitian) hermitianC = 0
    END IF
    IF (PRESENT(verbosity)) THEN
      verbosityC = INT(verbosity, kind = c_int)
    END IF
    IF (PRESENT(mpicomm)) THEN
      mpicommC = INT(mpicomm, kind = c_int64_t)
    ELSE
      mpicommC = mpicomm_compute()
    ENDIF
    IF (PRESENT(options)) THEN
      ALLOCATE(optionsC(LEN(options) + 1))
      CALL c_string_from_f(options, optionsC)
    ELSE
      ALLOCATE(optionsC(1))
      optionsC(1) = c_null_char
    ENDIF
    CALL check_buffer('Iterative_Solver_Linear_Equations_Initialize', 'rhs', rhs, &
        MERGE(m_range_end - m_range_begin, m_nq, distributed), m_nroot, distributed)
    ! distributed right-hand sides can be read only once the solver knows that they are, and the solver copies them into
    ! Q vectors, which are to be in the buffer if there is one
    IF (distributed .OR. PRESENT(q_buffer) .OR. flag(q_mapped)) THEN
      CALL Iterative_Solver_Linear_Equations_InitializeC(m_nq, m_nroot, m_range_begin, m_range_end, &
          c_null_ptr, augmented_hessianC, threshC, thresh_valueC, hermitianC, verbosityC, pnameC, mpicommC, &
          algorithmC, optionsC)
      CALL finish_initialize('Iterative_Solver_Linear_Equations_Initialize', distributed, q_buffer, q_mapped)
      IF (m_nroot .GT. 0) CALL Iterative_Solver_Add_Equations(rhs)
    ELSE
      CALL Iterative_Solver_Linear_Equations_InitializeC(m_nq, m_nroot, m_range_begin, m_range_end, &
          c_loc(rhs), augmented_hessianC, threshC, thresh_valueC, hermitianC, verbosityC, pnameC, mpicommC, &
          algorithmC, optionsC)
    END IF
    IF (PRESENT(range)) THEN
      range(1) = int(m_range_begin)
      range(2) = int(m_range_end)
    END IF
  END SUBROUTINE Iterative_Solver_Linear_Equations_Initialize

  !> \brief Optimization
  !> through the L-BFGS or related methods.
  !> Example of simplest use: @include NonLinearExampleF.F90
  SUBROUTINE Iterative_Solver_Optimize_Initialize(nq, thresh, verbosity, minimize, pname, mpicomm, algorithm, range, &
      thresh_value, options, distributed_buffers, q_buffer, q_mapped)
    INTEGER, INTENT(in) :: nq !< dimension of parameter space
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a single progress-report line each iteration.
    LOGICAL, INTENT(in), OPTIONAL :: minimize !< whether to minimize (default) or maximize. When maximizing, the
    !< value, gradient and preconditioner are still those of the function being maximized.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< MPI communicator
    CHARACTER(*), INTENT(in), OPTIONAL :: algorithm !< keyword specifying optimization algorithm
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh_value !< convergence threshold for function value
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    !> If true, the parameter and action buffers that are passed to the solver hold only this process's range of each
    !> vector, as 0-based [begin, end) given by range (or the default distribution, see Iterative_Solver_Default_Range),
    !> contiguously, instead of the full vectors, and nothing is gathered by synchronize. Their size is checked.
    !> Every process must make the same choice. A Problem that is passed to Iterative_Solver_Solve must declare the same.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    INTERFACE
      !            extern "C" void IterativeSolverOptimizeInitialize(size_t n, size_t* range_begin, size_t* range_end, double thresh,
      !                double thresh_value, int verbosity, int minimize, const char* fname,
      !                    int64_t fcomm, const char* algorithm);
      SUBROUTINE Iterative_Solver_Optimize_InitializeC(nq, range_begin, range_end, thresh, thresh_value, verbosity, &
          minimize, pname, mpicomm, algorithm, options) BIND(C, name = 'IterativeSolverOptimizeInitialize')
        USE iso_c_binding
        INTEGER(C_size_t), INTENT(in), VALUE :: nq
        INTEGER(C_size_t), INTENT(inout) :: range_begin, range_end
        REAL(c_double), INTENT(in), VALUE :: thresh, thresh_value
        INTEGER(C_int), INTENT(in), VALUE :: verbosity
        INTEGER(C_int), INTENT(in), VALUE :: minimize
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: algorithm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: pname
        INTEGER(C_int64_t), INTENT(in), VALUE :: mpicomm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: options
      END SUBROUTINE Iterative_Solver_Optimize_InitializeC
    END INTERFACE
    INTEGER(c_size_t) :: m_range_begin, m_range_end
    LOGICAL :: distributed
    INTEGER(c_int) :: verbosityC, minimizeC
    REAL(c_double) :: threshC, thresh_valueC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: pnameC
    INTEGER(c_int64_t) :: mpicommC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: algorithmC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: optionsC
    distributed = flag(distributed_buffers)
    CALL initial_range(nq, mpicomm, range, distributed, m_range_begin, m_range_end)
    IF (PRESENT(pname)) THEN
      ALLOCATE(pnameC(LEN(pname) + 1))
      CALL c_string_from_f(pname, pnameC)
    ELSE
      ALLOCATE(pnameC(1))
      pnameC(1) = c_null_char
    ENDIF
    m_nq = INT(nq, kind = c_size_t)
    m_nroot = 1
    IF (PRESENT(thresh)) THEN
      threshC = thresh
    ELSE
      threshC = 1d-10
    END IF
    IF (PRESENT(thresh_value)) THEN
      thresh_valueC = thresh_value
    ELSE
      thresh_valueC = 1d50
    END IF
    IF (PRESENT(verbosity)) THEN
      verbosityC = INT(verbosity, kind = c_int)
    ELSE
      verbosityC = 0
    END IF
    IF (PRESENT(algorithm)) THEN
      ALLOCATE(algorithmC(LEN(algorithm) + 1))
      CALL c_string_from_f(algorithm, algorithmC)
    ELSE
      ALLOCATE(algorithmC(1))
      algorithmC(1) = c_null_char
    ENDIF
    minimizeC = 1
    IF (PRESENT(minimize)) THEN
      IF (.NOT. minimize) minimizeC = 0
    END IF
    IF (PRESENT(mpicomm)) THEN
      mpicommC = INT(mpicomm, kind = c_int64_t)
    ELSE
      mpicommC = mpicomm_compute()
    ENDIF
    IF (PRESENT(options)) THEN
      ALLOCATE(optionsC(LEN(options) + 1))
      CALL c_string_from_f(options, optionsC)
    ELSE
      ALLOCATE(optionsC(1))
      optionsC(1) = c_null_char
    ENDIF
    CALL Iterative_Solver_Optimize_InitializeC(m_nq, m_range_begin, m_range_end, threshC, thresh_valueC, verbosityC, &
        minimizeC, pnameC, mpicommC, algorithmC, optionsC)
    CALL finish_initialize('Iterative_Solver_Optimize_Initialize', distributed, q_buffer, q_mapped)
    IF (PRESENT(range)) THEN
      range(1) = int(m_range_begin)
      range(2) = int(m_range_end)
    END IF
  END SUBROUTINE Iterative_Solver_Optimize_Initialize

  !> \brief Accelerated convergence of non-linear equations
  !> through the DIIS or related methods.
  !> Example of simplest use: @include NonLinearExampleF.F90
  SUBROUTINE Iterative_Solver_DIIS_Initialize(nq, thresh, verbosity, pname, mpicomm, algorithm, range, options, &
      distributed_buffers, q_buffer, q_mapped)
    INTEGER, INTENT(in) :: nq !< dimension of parameter space
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: thresh !< convergence threshold
    INTEGER, INTENT(in), OPTIONAL :: verbosity !< how much to print. Default is zero, which prints nothing except errors.
    !< One gives a single progress-report line each iteration.
    CHARACTER(len = *), INTENT(in), OPTIONAL :: pname !< Profiler object name
    INTEGER(KIND = mpicomm_kind), INTENT(in), OPTIONAL :: mpicomm !< Profiler communicator
    CHARACTER(len = *), INTENT(in), OPTIONAL :: algorithm !< algorithm, eg DIIS
    !> Local range of the distributed vectors on this process, as 0-based [begin, end). If present on entry, requests
    !> that distribution: then every process must supply one, the ranges covering the whole space contiguously in
    !> rank order. To obtain the range in use without requesting one, pass range = -1. On exit, the range in use.
    INTEGER, DIMENSION(2), INTENT(inout), OPTIONAL :: range
    CHARACTER(*), INTENT(in), OPTIONAL :: options !< key1=value1, key2=value1,... to specify arbitrary options
    !> If true, the parameter and action buffers that are passed to the solver hold only this process's range of each
    !> vector, as 0-based [begin, end) given by range (or the default distribution, see Iterative_Solver_Default_Range),
    !> contiguously, instead of the full vectors, and nothing is gathered by synchronize. Their size is checked.
    !> Every process must make the same choice. A Problem that is passed to Iterative_Solver_Solve must declare the same.
    LOGICAL, INTENT(in), OPTIONAL :: distributed_buffers
    !> A buffer for the solver to keep its Q vectors in, instead of in files: (size of this process's range of a
    !> vector, number of slots), contiguous, which has to stay allocated until Iterative_Solver_Finalize. The solver
    !> limits the size of its Q space to what the slots allow, and stops if there are too few for the algorithm.
    !> Iterative_Solver_Q_Slots_Used() reports how many were used.
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET, OPTIONAL :: q_buffer
    !> Keep the solver's Q vectors in temporary files that are mapped into memory, which are much faster than ordinary
    !> files if the operating system's file cache has room for them, and are not part of the memory of the program. The
    !> files are in the current directory. Not together with q_buffer. See IterativeSolverSetQMapped().
    LOGICAL, INTENT(in), OPTIONAL :: q_mapped
    INTERFACE
      SUBROUTINE Iterative_Solver_DIIS_InitializeC(nq, range_begin, range_end, thresh, verbosity, &
          pname, mpicomm, algorithm, options) BIND(C, name = 'IterativeSolverNonLinearEquationsInitialize')
        USE iso_c_binding
        INTEGER(C_size_t), INTENT(in), VALUE :: nq
        INTEGER(C_size_t), INTENT(inout) :: range_begin, range_end
        REAL(c_double), INTENT(in), VALUE :: thresh
        INTEGER(C_int), INTENT(in), VALUE :: verbosity
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: pname
        INTEGER(C_int64_t), INTENT(in), VALUE :: mpicomm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: algorithm
        CHARACTER(kind = c_char), DIMENSION(*), INTENT(in) :: options
      END SUBROUTINE Iterative_Solver_DIIS_InitializeC
    END INTERFACE
    INTEGER(c_size_t) :: m_range_begin, m_range_end
    LOGICAL :: distributed
    INTEGER(c_int) :: verbosityC
    REAL(c_double) :: threshC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: pnameC
    INTEGER(c_int64_t) :: mpicommC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: algorithmC
    CHARACTER(kind = c_char), DIMENSION(:), ALLOCATABLE :: optionsC
    distributed = flag(distributed_buffers)
    CALL initial_range(nq, mpicomm, range, distributed, m_range_begin, m_range_end)
    IF (PRESENT(pname)) THEN
      ALLOCATE(pnameC(LEN(pname) + 1))
      CALL c_string_from_f(pname, pnameC)
    ELSE
      ALLOCATE(pnameC(1))
      pnameC(1) = c_null_char
    ENDIF
    IF (PRESENT(algorithm)) THEN
      ALLOCATE(algorithmC(LEN(algorithm) + 1))
      CALL c_string_from_f(algorithm, algorithmC)
    ELSE
      ALLOCATE(algorithmC(1))
      algorithmC(1) = c_null_char
    ENDIF
    m_nq = INT(nq, kind = c_size_t)
    m_nroot = 1
    IF (PRESENT(thresh)) THEN
      threshC = thresh
    ELSE
      threshC = 1d-10
    END IF
    IF (PRESENT(verbosity)) THEN
      verbosityC = INT(verbosity, kind = c_int)
    ELSE
      verbosityC = 0
    END IF
    IF (PRESENT(mpicomm)) THEN
      mpicommC = INT(mpicomm, kind = c_int64_t)
    ELSE
      mpicommC = mpicomm_compute()
    ENDIF
    IF (PRESENT(options)) THEN
      ALLOCATE(optionsC(LEN(options) + 1))
      CALL c_string_from_f(options, optionsC)
    ELSE
      ALLOCATE(optionsC(1))
      optionsC(1) = c_null_char
    ENDIF
    CALL Iterative_Solver_DIIS_InitializeC(m_nq, m_range_begin, m_range_end, threshC, verbosityC, &
        pnameC, mpicommC, algorithmC, optionsC)
    CALL finish_initialize('Iterative_Solver_DIIS_Initialize', distributed, q_buffer, q_mapped)
    IF (PRESENT(range)) THEN
      range(1) = int(m_range_begin)
      range(2) = int(m_range_end)
    END IF
  END SUBROUTINE Iterative_Solver_DIIS_Initialize

  !> \brief Terminate the iterative solver
  SUBROUTINE Iterative_Solver_Finalize
    INTERFACE
      SUBROUTINE IterativeSolverFinalize() BIND(C, name = 'IterativeSolverFinalize')
        USE iso_c_binding
      END SUBROUTINE IterativeSolverFinalize
      FUNCTION IterativeSolverCurrentHandle() BIND(C, name = 'IterativeSolverCurrentHandle')
        USE iso_c_binding
        INTEGER(c_int64_t) :: IterativeSolverCurrentHandle
      END FUNCTION IterativeSolverCurrentHandle
      FUNCTION IterativeSolverNRoots() BIND(C, name = 'IterativeSolverNRoots')
        USE iso_c_binding
        INTEGER(c_size_t) :: IterativeSolverNRoots
      END FUNCTION IterativeSolverNRoots
      FUNCTION IterativeSolverDimension() BIND(C, name = 'IterativeSolverDimension')
        USE iso_c_binding
        INTEGER(c_size_t) :: IterativeSolverDimension
      END FUNCTION IterativeSolverDimension
    END INTERFACE
    CALL IterativeSolverFinalize
    ! Restore the cached sizes of the enclosing solver, if any, which is now current
    IF (IterativeSolverCurrentHandle() .GE. 0) THEN
      m_nroot = IterativeSolverNRoots()
      m_nq = IterativeSolverDimension()
    ELSE
      m_nroot = 0
      m_nq = 0
    END IF
  END SUBROUTINE Iterative_Solver_Finalize

  !> \brief Terminate all instances of the iterative solver
  SUBROUTINE Iterative_Solver_Finalize_All
    INTERFACE
      SUBROUTINE IterativeSolverFinalizeAll() BIND(C, name = 'IterativeSolverFinalizeAll')
        USE iso_c_binding
      END SUBROUTINE IterativeSolverFinalizeAll
    END INTERFACE
    CALL IterativeSolverFinalizeAll
    m_nroot = 0
    m_nq = 0
  END SUBROUTINE Iterative_Solver_Finalize_All

  FUNCTION Iterative_Solver_Range()
    INTERFACE
      SUBROUTINE IterativeSolverRange(range_begin, range_end) BIND(C, name = 'IterativeSolverRange')
        USE iso_c_binding
        INTEGER(c_size_t), INTENT(out) :: range_begin, range_end
      END SUBROUTINE IterativeSolverRange
    END INTERFACE
    INTEGER, DIMENSION(2) :: Iterative_Solver_Range
    INTEGER(c_size_t) :: range_beginC, range_endC
    CALL IterativeSolverRange(range_beginC, range_endC)
    Iterative_Solver_Range(1) = INT(range_beginC)
    Iterative_Solver_Range(2) = INT(range_endC)
  END FUNCTION Iterative_Solver_Range

  !> \private ! obsolescent
  !> \brief Take a current solution, value and residual, add it to the expansion set, and return working-set residual.
  !> \param value On input, the current objective function value.
  !> \param parameters On input, the current solution or expansion vector. On exit, undefined.
  !> \param action On input, the residual for parameters.
  !> On exit, the expected residual of the new working set.
  !> \param synchronize Whether to synchronize any distributed storage of parameters and action before return.
  !>        Unnecessary if the client preconditioner is diagonal, but otherwise should be done.
  !>        The default is the safe .TRUE. but can be .FALSE. if appropriate.
  !> \return whether it is expected that the client should precondition the returned residual, before
  !> the subsequent call to Iterative_Solver_End_Iteration(). .FALSE. is returned when the solver
  !> has decided to line-search rather than take a quasi-Newton step.
  FUNCTION Iterative_Solver_Add_Value(value, parameters, action, synchronize)
    USE iso_c_binding
    LOGICAL :: Iterative_Solver_Add_Value
    DOUBLE PRECISION, INTENT(in) :: value
    DOUBLE PRECISION, DIMENSION(*), INTENT(inout) :: parameters
    DOUBLE PRECISION, DIMENSION(*), INTENT(inout) :: action
    LOGICAL, INTENT(in), OPTIONAL :: synchronize
    INTERFACE
      FUNCTION Iterative_Solver_Add_Value_C(value, parameters, action, lsync) &
          BIND(C, name = 'IterativeSolverAddValue')
        USE iso_c_binding
        INTEGER(c_size_t) Iterative_Solver_Add_Value_C
        REAL(c_double), VALUE, INTENT(in) :: value
        REAL(c_double), DIMENSION(*), INTENT(inout) :: parameters
        REAL(c_double), DIMENSION(*), INTENT(inout) :: action
        INTEGER(c_int), INTENT(in), VALUE :: lsync
      END FUNCTION Iterative_Solver_Add_Value_C
    END INTERFACE
    INTEGER(c_int) :: lsyncC
    lsyncC = 1
    IF (PRESENT(synchronize)) THEN
      IF (.NOT. synchronize) lsyncC = 0
    END IF
    Iterative_Solver_Add_Value = Iterative_Solver_Add_Value_C(value, parameters, action, lsyncC).NE.0
  END FUNCTION Iterative_Solver_Add_Value
  !
  !
  !> \brief Take, typically, a current solution and residual, add it to the expansion set, and return new solution.
  !> In the context of Lanczos-like linear methods, the input will be a current expansion vector and the result of
  !> acting on it with the matrix, and the output will be a new expansion vector.
  !> \param parameters On input, the current solution or expansion vector. On exit, the interpolated solution vector.
  !> \param action On input, the residual for parameters (non-linear), or action of matrix on parameters (linear).
  !> On exit, the expected (non-linear) or actual (linear) residual of the interpolated parameters.
  !> \param synchronize Whether to synchronize any distributed storage of parameters and action before return. Unnecessary if the
  !> client preconditioner is diagonal, but otherwise should be done. The default is the safe .TRUE. but can be .FALSE. if
  !> appropriate.
  !> \param value The value of the objective function for parameters. Used only in non-linear optimization.
  !> \return the size of the working set for the next iteration. The client is expected to apply any preconditioner to this
  !> number of vectors in @p action before
  !> the subsequent call to Iterative_Solver_End_Iteration().
  !> In non-linear optimisation, the special value -1 can also be returned, indicating that preconditioning should not be carried out on action.

  FUNCTION Iterative_Solver_Add_Vector(parameters, action, synchronize, value)
    USE iso_c_binding
    INTEGER :: Iterative_Solver_Add_Vector
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: parameters
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), target :: action
    LOGICAL, INTENT(in), OPTIONAL :: synchronize
    DOUBLE PRECISION, OPTIONAL :: value
    INTERFACE
      FUNCTION Add_Vector_C(buffer_size, parameters, action, lsync) &
          BIND(C, name = 'IterativeSolverAddVector')
        USE, INTRINSIC :: iso_c_binding
        INTEGER(c_size_t) Add_Vector_C
        INTEGER(c_size_t), INTENT(in), VALUE :: buffer_size
        REAL(c_double), DIMENSION(*), INTENT(inout) :: parameters
        REAL(c_double), DIMENSION(*), INTENT(inout) :: action
        INTEGER(c_int), INTENT(in), VALUE :: lsync
      END FUNCTION Add_Vector_C
    END INTERFACE
    INTERFACE
      FUNCTION Iterative_Solver_Add_Value_C(value, parameters, action, lsync) &
          BIND(C, name = 'IterativeSolverAddValue')
        USE iso_c_binding
        INTEGER(c_size_t) Iterative_Solver_Add_Value_C
        REAL(c_double), VALUE, INTENT(in) :: value
        REAL(c_double), DIMENSION(*), INTENT(inout) :: parameters
        REAL(c_double), DIMENSION(*), INTENT(inout) :: action
        INTEGER(c_int), INTENT(in), VALUE :: lsync
      END FUNCTION Iterative_Solver_Add_Value_C
    END INTERFACE
    double precision, dimension(:), pointer :: pp, pa
    INTEGER(c_int) :: lsyncC
    INTEGER(c_size_t) :: nvec
    nvec = 1
    IF (.NOT. PRESENT(value)) nvec = number_of_vectors(parameters)
    CALL check_buffer('Iterative_Solver_Add_Vector', 'parameters', parameters, local_size(), nvec, &
        IterativeSolverDistributedBuffers() .NE. 0)
    CALL check_buffer('Iterative_Solver_Add_Vector', 'action', action, local_size(), nvec, &
        IterativeSolverDistributedBuffers() .NE. 0)
    lsyncC = 1
    IF (PRESENT(synchronize)) THEN
      IF (.NOT. synchronize) lsyncC = 0
    END IF
    call c_f_pointer(c_loc(parameters), pp, [1])
    call c_f_pointer(c_loc(action), pa, [1])
    if (PRESENT(value)) THEN
      Iterative_Solver_Add_Vector = Iterative_Solver_Add_Value_C(value, pp, pa, lsyncC)
    ELSE
      Iterative_Solver_Add_Vector = int(Add_Vector_C(nvec, pp, pa, lsyncC))
    END IF
  END FUNCTION Iterative_Solver_Add_Vector
  !
  !> \brief Add a right hand side to augment the set of linear equations to be solved.
  !> \param rhs On input, the desired RHS

  SUBROUTINE Iterative_Solver_Add_Equations(rhs)
    USE iso_c_binding
    DOUBLE PRECISION, DIMENSION(..), INTENT(in), target, CONTIGUOUS :: rhs
    INTERFACE
      SUBROUTINE Add_Equation_C(rhs) &
          BIND(C, name = 'IterativeSolverAddEquation')
        USE, INTRINSIC :: iso_c_binding
        REAL(c_double), DIMENSION(*), INTENT(in) :: rhs
      END SUBROUTINE Add_Equation_C
    END INTERFACE
    double precision, dimension(:), pointer :: pr
    INTEGER :: i
    CALL check_buffer('Iterative_Solver_Add_Equations', 'rhs', rhs, local_size(), number_of_vectors(rhs), &
        IterativeSolverDistributedBuffers() .NE. 0)
#ifndef thing
! because incomplete Fortran support in CLion - switch to ifdef for editing
    select rank(rhs)
      rank(1)
        call c_f_pointer(c_loc(rhs), pr, [1])
        call Add_Equation_C(pr)
      rank(2)
        do i = lbound(rhs, 2), ubound(rhs, 2)
          call c_f_pointer(c_loc(rhs(:, i)), pr, [1])
          call Add_Equation_C(pr)
        end do
    end select
#endif
  END SUBROUTINE Iterative_Solver_Add_Equations
  !
  !> Calculate the current solution
  SUBROUTINE Iterative_Solver_Solution(roots, parameters, action, synchronize)
    USE iso_c_binding
    INTEGER, INTENT(in), DIMENSION(:) :: roots  !< Array containing root indices
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET :: parameters !< On exit, the solutions corresponding to @p roots. The second dimension must be at least as large as size(roots).
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET :: action !< On exit, the residuals corresponding to @p roots. The second dimension must be at least as large as size(roots).
    LOGICAL, INTENT(in), OPTIONAL :: synchronize
    !< \param synchronize Whether to synchronize any distributed storage of parameters and action before return.
    !<        Unnecessary if the client preconditioner is diagonal, but otherwise should be done.
    !<        The default is the safe .TRUE. but can be .FALSE. if appropriate.
    INTERFACE
      SUBROUTINE Solution_C(nroot, roots, parameters, action, lsync) &
          BIND(C, name = 'IterativeSolverSolution')
        USE iso_c_binding
        INTEGER(c_int), VALUE :: nroot
        INTEGER(c_int), INTENT(in), DIMENSION(nroot) :: roots
        REAL(c_double), DIMENSION(*), INTENT(inout) :: parameters
        REAL(c_double), DIMENSION(*), INTENT(inout) :: action
        INTEGER(c_int), INTENT(in), VALUE :: lsync
      END SUBROUTINE
    END INTERFACE
    INTEGER(c_int), DIMENSION(SIZE(roots)) :: rootsC
    INTEGER(c_int) :: nroot
    INTEGER(c_int) :: lsyncC
    double precision, dimension(:), pointer :: pp, pa
    INTEGER :: i
    CALL check_buffer('Iterative_Solver_Solution', 'parameters', parameters, local_size(), &
        INT(SIZE(roots), c_size_t), IterativeSolverDistributedBuffers() .NE. 0)
    CALL check_buffer('Iterative_Solver_Solution', 'action', action, local_size(), &
        INT(SIZE(roots), c_size_t), IterativeSolverDistributedBuffers() .NE. 0)
    lsyncC = 1
    IF (PRESENT(synchronize)) THEN
      IF (.NOT. synchronize) lsyncC = 0
    END IF
    nroot = INT(size(roots), c_int)
    DO i = 1, size(roots)
      rootsC(i) = INT(roots(i) - 1, kind = c_int)
    ENDDO
    call c_f_pointer(c_loc(parameters), pp, [1])
    call c_f_pointer(c_loc(action), pa, [1])
    call Solution_C(nroot, rootsC, pp, pa, lsyncC)
  END SUBROUTINE
  !
  !>@brief For most methods, does nothing; for Optimize it is required.
  !> Also write progress to standard output
  !> \param solution On exit, the new vectors targeting roots in the working set.
  !> \param residual On entry, the preconditioned residual. On exit, undefined.
  !> \param synchronize Whether to synchronize any distributed storage of parameters before return.
  !>        The default is the safe .TRUE. but can be .FALSE. if appropriate.
  !> \return The size of the working set
  FUNCTION Iterative_Solver_End_Iteration(solution, residual, synchronize)
    USE iso_c_binding
    INTEGER :: Iterative_Solver_End_Iteration
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET :: solution
    DOUBLE PRECISION, DIMENSION(..), INTENT(inout), TARGET :: residual
    LOGICAL, INTENT(in), OPTIONAL :: synchronize
    INTERFACE
      FUNCTION Iterative_Solver_End_Iteration_C(buffer_size, solution, residual, lsync) &
          BIND(C, name = 'IterativeSolverEndIteration')
        USE iso_c_binding
        INTEGER(c_size_t) Iterative_Solver_End_Iteration_C
        INTEGER(c_size_t), INTENT(in), VALUE :: buffer_size
        REAL(c_double), DIMENSION(*), INTENT(inout) :: solution
        REAL(c_double), DIMENSION(*), INTENT(inout) :: residual
        INTEGER(c_int), INTENT(in), VALUE :: lsync
      END FUNCTION Iterative_Solver_End_Iteration_C
    END INTERFACE
    INTEGER(c_int) :: lsyncC
    INTEGER(c_size_t) :: buffer_sizeC
    double precision, dimension(:), pointer :: pp, pa
    buffer_sizeC = number_of_vectors(solution)
    CALL check_buffer('Iterative_Solver_End_Iteration', 'solution', solution, local_size(), buffer_sizeC, &
        IterativeSolverDistributedBuffers() .NE. 0)
    CALL check_buffer('Iterative_Solver_End_Iteration', 'residual', residual, local_size(), buffer_sizeC, &
        IterativeSolverDistributedBuffers() .NE. 0)
    call c_f_pointer(c_loc(solution), pp, [1])
    call c_f_pointer(c_loc(residual), pa, [1])
    lsyncC = 1
    IF (PRESENT(synchronize)) THEN
      IF (.NOT. synchronize) lsyncC = 0
    END IF
    Iterative_Solver_End_Iteration = int(Iterative_Solver_End_Iteration_C(&
        buffer_sizeC, &
        pp, pa, lsyncC))
  END FUNCTION Iterative_Solver_End_Iteration

  FUNCTION Iterative_Solver_End_Iteration_Needed()
    LOGICAL :: Iterative_Solver_End_Iteration_Needed
    INTERFACE
      FUNCTION Iterative_Solver_End_Iteration_Needed_C() &
          BIND(C, name = 'IterativeSolverEndIterationNeeded')
        USE iso_c_binding
        INTEGER(c_int) Iterative_Solver_End_Iteration_Needed_C
      END FUNCTION Iterative_Solver_End_Iteration_Needed_C
    END INTERFACE
    Iterative_Solver_End_Iteration_Needed = Iterative_Solver_End_Iteration_Needed_C() .NE. 0_c_int
  END FUNCTION Iterative_Solver_End_Iteration_Needed

  !> \brief add P-space vectors to the expansion set, and return new solution.
  !> \param nP the number of P-space vectors to add
  !> \param offsets specifies the start point in indices and coefficients that defines each vector.
  !> \param indices Index in the full space of a contribution to a new P vector
  !> \param coefficients Value of a contribution to a new P vector
  !> \param pp The P-P block of the matrix, dimensioned (number of existing P + nP, nP)
  !> \param parameters On input, the current solution or expansion vector. On exit, the interpolated solution vector.
  !> \param action On input, the residual for parameters (non-linear), or action of matrix on parameters (linear).
  !> \param fproc
  !> \param synchronize Whether to synchronize any distributed storage of parameters and action before return.
  !>        Unnecessary if the client preconditioner is diagonal, but otherwise should be done.
  !>        The default is the safe .TRUE. but can be .FALSE. if appropriate.
  !> On exit, the expected (non-linear) or actual (linear) residual of the interpolated parameters.
  FUNCTION Iterative_Solver_Add_P(nP, offsets, indices, coefficients, pp, parameters, action, fproc, synchronize)
    USE iso_c_binding
    INTEGER :: Iterative_Solver_Add_P
    INTEGER, INTENT(in) :: nP
    INTEGER, INTENT(in), DIMENSION(0:nP) :: offsets
    INTEGER, INTENT(in), DIMENSION(offsets(nP)) :: indices
    DOUBLE PRECISION, DIMENSION(offsets(nP)), INTENT(in) :: coefficients
    DOUBLE PRECISION, DIMENSION(*), INTENT(in) :: pp
    DOUBLE PRECISION, DIMENSION(:, :), INTENT(inout) :: parameters
    DOUBLE PRECISION, DIMENSION(:, :), INTENT(inout) :: action
    LOGICAL, INTENT(in), OPTIONAL :: synchronize
    EXTERNAL fproc
    INTERFACE
      FUNCTION IterativeSolverAddPC(buffer_size, nP, offsets, indices, coefficients, pp, parameters, action, &
          lsync, func) BIND(C, name = 'IterativeSolverAddP')
        USE, INTRINSIC :: iso_c_binding
        INTEGER(c_size_t) IterativeSolverAddPC
        INTEGER(c_size_t), INTENT(in), VALUE :: buffer_size
        INTEGER(c_size_t), INTENT(in), VALUE :: nP
        INTEGER(c_size_t), INTENT(in), DIMENSION(0:nP) :: offsets
        INTEGER(c_size_t), INTENT(in), DIMENSION(offsets(nP)) :: indices
        REAL(c_double), DIMENSION(offsets(nP)), INTENT(in) :: coefficients
        REAL(c_double), DIMENSION(*), INTENT(in) :: pp
        REAL(c_double), DIMENSION(*), INTENT(inout) :: parameters
        REAL(c_double), DIMENSION(*), INTENT(inout) :: action
        INTEGER(c_int), INTENT(in), VALUE :: lsync
        TYPE(C_FUNPTR), INTENT(IN), VALUE :: func
      END FUNCTION IterativeSolverAddPC
    END INTERFACE
    INTEGER(c_size_t), DIMENSION(0:nP) :: offsetsC
    INTEGER(c_size_t), DIMENSION(SIZE(indices)) :: indicesC
    INTEGER(c_int) :: lsyncC
    TYPE(C_FUNPTR) :: cproc
    INTEGER :: i
    CALL check_buffer('Iterative_Solver_Add_P', 'parameters', parameters, local_size(), &
        INT(SIZE(parameters, 2), c_size_t), IterativeSolverDistributedBuffers() .NE. 0)
    CALL check_buffer('Iterative_Solver_Add_P', 'action', action, local_size(), &
        INT(SIZE(parameters, 2), c_size_t), IterativeSolverDistributedBuffers() .NE. 0)
    cproc = C_FUNLOC(fproc)
    lsyncC = 1
    IF (PRESENT(synchronize)) THEN
      IF (.NOT. synchronize) lsyncC = 0
    END IF
    offsetsC = INT(offsets, c_size_t)
    do i = 1, offsets(nP)
      indicesC(i) = INT(indices(i) - 1, c_size_t) ! 1-base to 0-base
    end do
    Iterative_Solver_Add_P = int(IterativeSolverAddPC(&
        INT(ubound(parameters, 2) - lbound(parameters, 2) + 1, c_size_t), &
        INT(nP, c_size_t), offsetsC, indicesC, coefficients, &
        pp, parameters, action, lsyncC, cproc))
  END FUNCTION Iterative_Solver_Add_P

  !> \brief Take an existing solution and its residual, and suggest P vectors
  !> \param solution On input, the current solution.
  !> \param residual On input, the residual for solution.
  !> \param indices On exit, the most important base vectors
  !> \param threshold Axes whose squared residual, the estimate this implementation ranks by,
  !> is less than this are not considered. It stands in for the energy improvement a
  !> curvature-aware estimate would use, as the interface has no operator.
  FUNCTION Iterative_Solver_Suggest_P(solution, residual, indices, threshold)
    INTEGER :: Iterative_Solver_Suggest_P
    DOUBLE PRECISION, DIMENSION(..), INTENT(in), TARGET :: solution
    DOUBLE PRECISION, DIMENSION(..), INTENT(in), TARGET :: residual
    INTEGER, INTENT(inout), DIMENSION(:) :: indices
    DOUBLE PRECISION, INTENT(in), OPTIONAL :: threshold
    INTERFACE
      FUNCTION IterativeSolverSuggestP(solution, residual, maximumNumber, threshold, indices) &
          BIND(C, name = 'IterativeSolverSuggestP')
        USE iso_c_binding
        INTEGER(c_size_t) :: IterativeSolverSuggestP
        INTEGER(c_size_t), VALUE :: maximumNumber
        INTEGER(c_size_t), INTENT(inout), DIMENSION(maximumNumber) :: indices
        REAL(c_double), DIMENSION(*), INTENT(in) :: solution
        REAL(c_double), DIMENSION(*), INTENT(in) :: residual
        REAL(c_double), INTENT(in), VALUE :: threshold
      END FUNCTION IterativeSolverSuggestP
    END INTERFACE
    REAL(C_double) :: thresholdC
    INTEGER(c_size_t), DIMENSION(SIZE(indices)) :: indicesC
    INTEGER(c_size_t) :: maximumNumber
    DOUBLE PRECISION, DIMENSION(:), POINTER :: ps, pr
    INTEGER :: i
    CALL check_buffer('Iterative_Solver_Suggest_P', 'solution', solution, local_size(), m_nroot, &
        IterativeSolverDistributedBuffers() .NE. 0)
    CALL check_buffer('Iterative_Solver_Suggest_P', 'residual', residual, local_size(), m_nroot, &
        IterativeSolverDistributedBuffers() .NE. 0)
    CALL c_f_pointer(c_loc(solution), ps, [1])
    CALL c_f_pointer(c_loc(residual), pr, [1])
    indicesC = 0
    maximumNumber = INT(size(indices), c_size_t)
    !write (6,*) 'fortran suggestP, maximumNumber=',size(indices)
    !write (6,*) 'fortran suggestP, indices=',indices
    thresholdC = 0
    IF (PRESENT(threshold)) thresholdC = threshold
    Iterative_Solver_Suggest_P = INT(&
        IterativeSolverSuggestP(ps, pr, maximumNumber, thresholdC, indicesC) &
        )
    do i = 1, Iterative_Solver_Suggest_P
      indices(i) = int(indicesC(i)) + 1
    end do
  END FUNCTION Iterative_Solver_Suggest_P

  !> \brief errors for each root
  FUNCTION Iterative_Solver_Errors()
    DOUBLE PRECISION, DIMENSION(:), ALLOCATABLE :: Iterative_Solver_Errors
    INTERFACE
      SUBROUTINE IterativeSolverErrors(errors) BIND(C, name = 'IterativeSolverErrors')
        USE iso_c_binding
        REAL(C_double), DIMENSION(*), INTENT(inout) :: errors
      END SUBROUTINE IterativeSolverErrors
    END INTERFACE
    ALLOCATE (Iterative_Solver_Errors(m_nroot))
    CALL IterativeSolverErrors(Iterative_Solver_Errors)
  END FUNCTION Iterative_Solver_Errors

  !> \brief the lowest eigenvalues of the reduced problem, for the number of roots sought.
  FUNCTION Iterative_Solver_Eigenvalues()
    !DOUBLE PRECISION, DIMENSION(:), ALLOCATABLE :: Iterative_Solver_Eigenvalues
    DOUBLE PRECISION, DIMENSION(m_nroot) :: Iterative_Solver_Eigenvalues
    INTERFACE
      SUBROUTINE IterativeSolverEigenvalues(eigenvalues) BIND(C, name = 'IterativeSolverEigenvalues')
        USE iso_c_binding
        REAL(C_double), DIMENSION(*), INTENT(inout) :: eigenvalues
      END SUBROUTINE IterativeSolverEigenvalues
    END INTERFACE
    !ALLOCATE (Iterative_Solver_Eigenvalues(m_nroot))
    CALL IterativeSolverEigenvalues(Iterative_Solver_Eigenvalues)
  END FUNCTION Iterative_Solver_Eigenvalues

  !> \brief the eigenvalues of the reduced problem, for the number of roots in working set (not yet converged).
  FUNCTION Iterative_Solver_Working_Set_Eigenvalues(working_set_size)
    !DOUBLE PRECISION, DIMENSION(:), ALLOCATABLE :: Iterative_Solver_Working_Set_Eigenvalues
    INTEGER, INTENT(in) :: working_set_size
    DOUBLE PRECISION, DIMENSION(working_set_size) :: Iterative_Solver_Working_Set_Eigenvalues
    INTERFACE
      SUBROUTINE IterativeSolverWorkingSetEigenvalues(eigenvalues) BIND(C, name = 'IterativeSolverWorkingSetEigenvalues')
        USE iso_c_binding
        REAL(C_double), DIMENSION(*), INTENT(inout) :: eigenvalues
      END SUBROUTINE IterativeSolverWorkingSetEigenvalues
    END INTERFACE
    !ALLOCATE (Iterative_Solver_Working_Set_Eigenvalues(int(working_set_size, c_size_t)))
    CALL IterativeSolverWorkingSetEigenvalues(Iterative_Solver_Working_Set_Eigenvalues)
  END FUNCTION Iterative_Solver_Working_Set_Eigenvalues

  SUBROUTINE Iterative_Solver_Solve(parameters, actions, problem, generate_initial_guess, max_iter, max_p)
    USE Iterative_Solver_Problem, only : problem_class => Problem
    USE iso_c_binding, only : c_loc, c_f_pointer
    implicit none
    double precision, dimension(..), intent(inout), target :: parameters
    double precision, dimension(..), intent(inout), target :: actions
    class(problem_class), intent(inout), target :: problem
    logical, optional :: generate_initial_guess
    integer, optional :: max_iter
    integer, optional :: max_p
    logical :: guess
    logical :: use_diagonals
    double precision, dimension(:, :), pointer :: parameters_, actions_
    double precision :: value
    integer :: nq, nbuffer, nwork
    INTERFACE
      FUNCTION IterativeSolverHasValues() BIND(C, name = 'IterativeSolverHasValues')
        use iso_c_binding
        INTEGER(c_int) :: IterativeSolverHasValues
      END FUNCTION IterativeSolverHasValues
      FUNCTION IterativeSolverHasEigenvalues() BIND(C, name = 'IterativeSolverHasEigenvalues')
        use iso_c_binding
        INTEGER(c_int) :: IterativeSolverHasEigenvalues
      END FUNCTION IterativeSolverHasEigenvalues
      FUNCTION IterativeSolverMaxIter() BIND(C, name = 'IterativeSolverMaxIter')
        use iso_c_binding
        INTEGER(c_int) :: IterativeSolverMaxIter
      END FUNCTION IterativeSolverMaxIter
      SUBROUTINE IterativeSolverSetMaxIter(max_iter) BIND(C, name = 'IterativeSolverSetMaxIter')
        use iso_c_binding
        INTEGER(c_int), INTENT(in), VALUE :: max_iter
      END SUBROUTINE IterativeSolverSetMaxIter
      FUNCTION IterativeSolverNonLinear() BIND(C, name = 'IterativeSolverNonLinear')
        use iso_c_binding
        INTEGER(c_int) :: IterativeSolverNonLinear
      END FUNCTION IterativeSolverNonLinear
      SUBROUTINE IterativeSolverSetDiagonals(diagonals) BIND(C, name = 'IterativeSolverSetDiagonals')
        double precision, dimension(*), intent(in) :: diagonals
      END SUBROUTINE IterativeSolverSetDiagonals
      SUBROUTINE IterativeSolverDiagonals(diagonals) BIND(C, name = 'IterativeSolverDiagonals')
        double precision, dimension(*), intent(inout) :: diagonals
      END SUBROUTINE IterativeSolverDiagonals
    END INTERFACE
    integer :: i, verbosity, loc
    integer, dimension(2) :: own_range
    logical :: reported, distributed, range_given
    current_problem => problem
    distributed = IterativeSolverDistributedBuffers() .ne. 0
    nq = ubound(parameters, 1) - lbound(parameters, 1) + 1
    verbosity = Iterative_Solver_Verbosity()
    nbuffer = 1
    if (rank(parameters).gt.1) nbuffer = ubound(parameters, 2) - lbound(parameters, 2) + 1
    call check_buffer('Iterative_Solver_Solve', 'parameters', parameters, local_size(), int(nbuffer, c_size_t), distributed)
    call check_buffer('Iterative_Solver_Solve', 'actions', actions, local_size(), int(nbuffer, c_size_t), distributed)
    range_given = problem%local_range(1).ge.0
    call attach_distribution(problem, distributed)
    own_range = Iterative_Solver_Range()
    call c_f_pointer(c_loc(parameters), parameters_, [nq, nbuffer])
    call c_f_pointer(c_loc(actions), actions_, [nq, nbuffer])
    guess = .false.
    if (present(generate_initial_guess)) then
      guess = generate_initial_guess
    end if
    if (present(max_iter)) then
      call IterativeSolverSetMaxIter(int(max_iter, c_int))
    end if
    use_diagonals = problem%diagonals(actions_(:, 1))
    if (use_diagonals) call IterativeSolverSetDiagonals(actions_(:, 1))
    ! the buffer of parameters is used as scratch space only to hand the diagonals to the preconditioner
    if (use_diagonals) then
      call IterativeSolverPreserveParameters(0_c_int)
    else
      call IterativeSolverPreserveParameters(1_c_int)
    end if
    if (verbosity .ge. 3) write (6, *) &
        'IterativeSolver_Solve nonlinear=', IterativeSolverNonLinear(), ' use_diagonals=', use_diagonals
    if (IterativeSolverNonLinear() .eq.0 .and. present(max_p) .and. problem%p_space%size.le.0) then
      if (max_p.ge.m_nroot) then
        !      call problem%p_space%add_simple([(i,i=1,min(max_p,m_nq))])
        do i = 1, min(max_p, int(m_nq))
          loc = global_minloc(actions_(:, 1), own_range, distributed)
          call problem%p_space%add_simple([loc])
          if (local_position(loc, own_range, distributed).gt.0) &
              actions_(local_position(loc, own_range, distributed), 1) = 1d50
        end do
      end if
    end if
    if (guess .and. problem%p_space%size.le.0)  then
      if (.not. use_diagonals) error stop 'Default initial guess requested, but diagonal elements are not available'
      parameters_ = 0
      do i = lbound(parameters_, 2), ubound(parameters_, 2)
        loc = global_minloc(actions_(:, 1), own_range, distributed)
        if (local_position(loc, own_range, distributed).gt.0) then
          parameters_(local_position(loc, own_range, distributed), i) = 1d0
          actions_(local_position(loc, own_range, distributed), 1) = 1d50
        end if
      end do
    end if
    nwork = nbuffer
    do Iterative_Solver_Iterations = 1, IterativeSolverMaxIter()
      if (IterativeSolverNonLinear().gt.0) then
        value = problem%residual(parameters_, actions_, Iterative_Solver_Range())
        if (IterativeSolverHasValues().gt.0) then
          nwork = Iterative_Solver_Add_Vector(parameters_, actions_, value = value)
        else
          nwork = Iterative_Solver_Add_Vector(parameters_, actions_)
        end if
      else if (Iterative_Solver_Iterations.eq.1 .and. problem%p_space%size.gt.0) then
        current_problem => problem
        nwork = Iterative_Solver_Add_P(problem%p_space%size, problem%p_space%offsets, problem%p_space%indices, &
            problem%p_space%coefficients, problem%pp_action_matrix(), parameters_, actions_, &
            apply_p_current_problem, .true.)
      else
        call problem%action(parameters_, actions_, Iterative_Solver_Range())
        nwork = Iterative_Solver_Add_Vector(parameters_, actions_)
      end if
      do while (Iterative_Solver_End_Iteration_Needed())
        if (nwork.gt.0) then
          if (use_diagonals) then
            call IterativeSolverDiagonals(parameters_(:, 1))
            if (IterativeSolverHasEigenvalues().ne.0) then
              call problem%precondition(actions_(:, :nwork), shift = Iterative_Solver_Working_Set_Eigenvalues(nwork), &
                  diagonals = parameters_(:, 1), range = Iterative_Solver_Range())
            else
              call problem%precondition(actions_(:, :nwork), &
                  diagonals = parameters_(:, 1), range = Iterative_Solver_Range())
            end if
          else
            call problem%precondition(actions_(:, :nwork), Iterative_Solver_Working_Set_Eigenvalues(nwork), &
                range = Iterative_Solver_Range())
          end if
        end if
        nwork = Iterative_Solver_End_Iteration(parameters_, actions_)
      end do
      if (IterativeSolverHasValues().ne.0) then
        reported = problem%report(Iterative_Solver_Iterations, verbosity, Iterative_Solver_Errors(), &
          value = Iterative_Solver_Value())
      else if (IterativeSolverHasEigenvalues().ne.0) then
        reported = problem%report(Iterative_Solver_Iterations, verbosity, Iterative_Solver_Errors(), &
          eigenvalues = Iterative_Solver_Eigenvalues())
      else
        reported = problem%report(Iterative_Solver_Iterations, verbosity, Iterative_Solver_Errors())
      end if
      if (.not.reported .and. verbosity .ge. 2) then
        write (6, '(A,I3,1X,A,(T32,10F7.2))') 'Iteration', Iterative_Solver_Iterations, &
          'log10(|residual|)=', log10(Iterative_Solver_Errors())
        if (IterativeSolverHasValues().gt.0) write (6, *) 'Objective function value ', Iterative_Solver_Value()
      end if
      if (nwork.lt.1) exit
    end do
    ! a DO loop that runs to completion leaves its variable one past the upper bound
    Iterative_Solver_Iterations = min(Iterative_Solver_Iterations, int(IterativeSolverMaxIter()))
    if (IterativeSolverHasValues().ne.0) then
      reported = problem%report(-nwork, verbosity, Iterative_Solver_Errors(), value = Iterative_Solver_Value())
    else if (IterativeSolverHasEigenvalues().ne.0) then
      reported = problem%report(-nwork, verbosity, Iterative_Solver_Errors(), eigenvalues = Iterative_Solver_Eigenvalues())
    else
      reported = problem%report(-nwork, verbosity, Iterative_Solver_Errors())
    end if
    ! the distribution that the solver filled in is valid only for this solve, unlike one that the user gave in advance
    if (.not. range_given) then
      problem%local_range = [-1, -1]
      problem%nq = -1
    end if
  END SUBROUTINE Iterative_Solver_Solve

  FUNCTION Iterative_Solver_Converged()
    INTERFACE
      FUNCTION IterativeSolverConverged() BIND(C, name = 'IterativeSolverConverged')
        use iso_c_binding
        INTEGER(c_int) :: IterativeSolverConverged
      END FUNCTION IterativeSolverConverged
    END INTERFACE
    LOGICAL :: Iterative_Solver_Converged
    Iterative_Solver_Converged = IterativeSolverConverged() .NE. 0
  END FUNCTION Iterative_Solver_Converged

  !> @private
  !> @brief Convert from Fortran string to C string
  SUBROUTINE c_string_from_f(fstring, cstring)
    CHARACTER(kind = c_char), DIMENSION(*) :: cstring !< A C char[] big enough to hold the result. No checks are made for overflow.
    CHARACTER(*), INTENT(in) :: fstring !< The fortran string to be converted
    INTEGER :: i
    DO i = 1, len_TRIM(fstring)
      cstring(i) = fstring(i:i)
    END DO
    cstring(len_TRIM(fstring) + 1) = C_NULL_CHAR
  END SUBROUTINE c_string_from_f

  !!> Unit testing of IterativeSolver Fortran binding
  !SUBROUTINE Iterative_Solver_Test() BIND(C, name = 'IterativeSolverFTest')
  !  INTEGER, PARAMETER :: n = 100, nroot = 2, nPmax = 20
  !  DOUBLE PRECISION, DIMENSION (n, n) :: m
  !  DOUBLE PRECISION, DIMENSION (n, nroot) :: c, g
  !  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE :: p
  !  DOUBLE PRECISION, DIMENSION (nroot) :: e, error
  !  INTEGER, DIMENSION(0 : nPmax) :: offsets
  !  INTEGER, DIMENSION(nPmax) :: indices
  !  DOUBLE PRECISION, DIMENSION(nPmax) :: coefficients
  !  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE :: pp
  !  INTEGER :: i, j, root
  !  DOUBLE PRECISION :: alpha, anharmonicity, threshold
  !  INTEGER ::  working_set_size
  !  PRINT *, 'Test Fortran binding of IterativeSolver'
  !  m = 1
  !  DO i = 1, n
  !    m(i, i) = 3 * i
  !  END DO

  !  DO irep = 1, 1
  !    WRITE (6, *) 'Without P-space, dimension=', n, ', roots=', nroot
  !    threshold = 1d-6;
  !    CALL Iterative_Solver_Linear_Eigensystem_Initialize(n, nroot, &
  !        thresh = threshold, verbosity = 1)
  !    CALL Iterative_Solver_Option("convergence", "residual")
  !    c = 0; DO i = 1, nroot; c(i, i) = 1;
  !    ENDDO
  !    g = MATMUL(m, c)
  !    IF(Add_Vector(c, g, p) .GT. 0) THEN
  !      e = Iterative_Solver_Eigenvalues()
  !      DO root = 1, nroot
  !        DO j = 1, n
  !          c(j, root) = c(j, root) - g(j, root) / (m(j, j) - e(root) + 1d-15)
  !        END DO
  !      END DO
  !    END IF
  !      IF (Iterative_Solver_End_Iteration(c, g, error)) EXIT
  !    CALL Iterative_Solver_Finalize
  !    !write (6,*) 'end of irep loop ',irep
  !  ENDDO

  !  DO np = nroot, nPmax, nroot
  !    ALLOCATE(pp(np, np))
  !    ALLOCATE(p(np, nroot))
  !    WRITE (6, *) 'P-space=', nP, ', dimension=', n, ', roots=', nroot
  !    CALL Iterative_Solver_Linear_Eigensystem_Initialize(n, nroot, thresh = 1d-8, verbosity = 1)
  !    update = nroot
  !    offsets(0) = 0
  !    DO i = 1, nP
  !      offsets(i) = i
  !      indices(i) = i
  !      coefficients(i) = 1
  !      DO j = 1, nP
  !        pp(i, j) = m(i, j)
  !      END DO
  !    END DO
  !    c = 0
  !    CALL Iterative_Solver_Add_P(nP, offsets, indices, coefficients, pp, c, g, p)
  !    DO iter = 1, 10
  !      e = Iterative_Solver_Eigenvalues()
  !      DO root = 1, nroot
  !        DO i = 1, nP
  !          DO j = 1, n
  !            g(j, root) = g(j, root) + m(j, indices(i)) * p(i, root)
  !          END DO
  !        END DO
  !      END DO
  !      IF (update > 0) THEN
  !        DO root = 1, nroot
  !          DO j = 1, n
  !            c(j, root) = c(j, root) - g(j, root) / (m(j, j) - e(i) + 1d-15)
  !          END DO
  !        END DO
  !      END IF
  !      IF (Iterative_Solver_End_Iteration(c, g, error)) EXIT
  !      g = MATMUL(m, c)
  !      update = Add_Vector(c, g, p)
  !    END DO
  !    CALL Iterative_Solver_Finalize
  !    DEALLOCATE(p)
  !    DEALLOCATE(pp)
  !  END DO

  !  stop
  !  alpha = 1
  !  anharmonicity = .5
  !  WRITE (6, *) 'DIIS, dimension=', n
  !  CALL Iterative_Solver_DIIS_Initialize(n, thresh = 1d-10, verbosity = 1)
  !  c = 0;  c(1, 1) = 1
  !  DO iter = 1, 1000
  !    DO i = 1, n
  !      g(i, 1) = (alpha * (i) + anharmonicity * c(i, 1)) * c(i, 1);
  !      DO j = 1, n
  !        g(i, 1) = g(i, 1) + (i + j - 2) * c(j, 1);
  !      END DO
  !    END DO
  !    !WRITE (6,*) 'c ',c(:,1)
  !    !WRITE (6,*) 'g ',g(:,1)
  !    IF (Add_Vector(c, g, p) .GT. 0) THEN
  !      DO j = 1, n
  !        c(j, 1) = c(j, 1) - g(j, 1) / (alpha * (j))
  !      END DO
  !    END IF
  !    IF (Iterative_Solver_End_Iteration(c, g, error)) EXIT
  !  END DO
  !  WRITE (6, *) 'error ', error(1), SQRT(dot_PRODUCT(c(:, 1), c(:, 1)))
  !  CALL Iterative_Solver_Finalize
  !END SUBROUTINE Iterative_Solver_Test
  subroutine apply_p_current_problem(p, g, nvec, ranges) bind(c)
    use iso_c_binding
    implicit none
    integer(c_size_t), intent(in), value :: nvec
    real(c_double), dimension(*), target, intent(inout) :: g
    real(c_double), dimension(current_problem%p_space%size, nvec), intent(in) :: p
    integer(c_size_t), dimension(2, nvec), intent(in) :: ranges
    real(c_double), dimension(:, :), pointer :: g_
    ! g holds full vectors unless the buffers are distributed, when it holds only the range of each
    if (IterativeSolverDistributedBuffers() .ne. 0) then
      call c_f_pointer(c_loc(g), g_, [ranges(2, 1) - ranges(1, 1), nvec])
    else
      call c_f_pointer(c_loc(g), g_, [m_nq, nvec])
    end if
    call current_problem%p_action(p, g_, int(ranges(:, 1)))
  end subroutine apply_p_current_problem

END MODULE Iterative_Solver

