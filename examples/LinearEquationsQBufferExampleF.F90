!> @example LinearEquationsQBufferExampleF.F90
! This is an example of solving inhomogeneous linear equations A x = b, for several right-hand sides b, with the
! preconditioned conjugate-gradient (PCG) algorithm, keeping the solver's own vectors in memory that the client
! provides, instead of in temporary files. See "Keeping the Q vectors in memory in the Fortran interface" in the
! documentation. The vectors are distributed over the MPI processes, as in LinearEquationsDistributedExampleF.F90, but,
! as this example chooses the distribution itself, not the default one.
!
! The additional steps are:
! - the client chooses an uneven distribution, as a list of borders, and tells the problem with
!   `problem%set_distribution(borders, distributed = .true.)`. The last border is the dimension of the whole space,
!   which the problem keeps, so that the solver needs no `nq`;
! - `q_buffer` is a rank-two array with one column, a slot, for each vector that the solver keeps: PCG keeps two for
!   each right-hand side, the solution and the residual, and never more, so the buffer here is exactly large enough.
!   The first dimension is the size of this process's range of a vector, `local_range`, which differs between the
!   processes because the distribution is uneven. The buffer has to stay allocated until Iterative_Solver_Finalize().
!   Iterative_Solver_Q_Slots_Used() reports how many slots were needed.
! - The search directions of PCG are held in the array of parameters, which the solver therefore needs to be left
!   alone. That is the case here because the problem does not provide diagonals(), which the solver would have to keep
!   in a Q vector, in a file, and hand over in the array of parameters. Instead, the problem overrides precondition(),
!   and computes the diagonal elements of A from its own data when it needs them.
! - Without diagonals() the solver cannot generate an initial guess, so the program gives it the unit vectors, of
!   which each process sets the elements in its own range.
MODULE mod_linear_qbuffer_problem
  USE Iterative_Solver_Problem, ONLY : Problem
  USE Iterative_Solver, ONLY : Iterative_Solver_Gather
  IMPLICIT NONE
  PRIVATE
  DOUBLE PRECISION, PARAMETER, PUBLIC :: alpha = 300
  !> The matrix A(i,j) = alpha*i*delta(i,j) + i + j - 2, which is never stored, and the right-hand sides 1/(i+k-1)
  TYPE, EXTENDS(Problem), PUBLIC :: linear_problem
    INTEGER :: n, nroot
  CONTAINS
    PROCEDURE, PASS :: action
    PROCEDURE, PASS :: RHS
    PROCEDURE, PASS :: precondition
  END TYPE linear_problem
CONTAINS
  !> parameters and actions are (size of this process's range, number of vectors), and row i of them is element
  !> range(1) + i of the whole vector.
  SUBROUTINE action(this, parameters, actions, range)
    CLASS(linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(in), DIMENSION(:, :) :: parameters
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:, :) :: actions
    INTEGER, DIMENSION(2), INTENT(in) :: range
    DOUBLE PRECISION, DIMENSION(this%n, SIZE(parameters, 2)) :: whole
    INTEGER :: i, j, k
    CALL Iterative_Solver_Gather(parameters, whole) ! every process has to make this call
    DO k = 1, SIZE(parameters, 2)
      DO i = range(1) + 1, range(2)
        actions(i - range(1), k) = alpha * i * whole(i, k)
        DO j = 1, this%n
          actions(i - range(1), k) = actions(i - range(1), k) + DBLE(i + j - 2) * whole(j, k)
        END DO
      END DO
    END DO
  END SUBROUTINE action

  !> Divides this process's range of each residual by the diagonal elements of A, which are calculated here
  SUBROUTINE precondition(this, action, shift, diagonals, range)
    CLASS(linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:, :) :: action
    DOUBLE PRECISION, INTENT(in), DIMENSION(:), OPTIONAL :: shift
    DOUBLE PRECISION, INTENT(in), DIMENSION(:), OPTIONAL :: diagonals
    INTEGER, DIMENSION(2), INTENT(in) :: range
    INTEGER :: i, k
    DO k = 1, SIZE(action, 2)
      DO i = range(1) + 1, range(2)
        action(i - range(1), k) = action(i - range(1), k) / (alpha * i + 2 * i - 2)
      END DO
    END DO
  END SUBROUTINE precondition

  !> Fill in only this process's part of right-hand side number instance
  LOGICAL FUNCTION RHS(this, vector, instance, range)
    CLASS(linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:) :: vector
    INTEGER, INTENT(in) :: instance
    INTEGER, DIMENSION(2), INTENT(in) :: range
    INTEGER :: i
    RHS = .false.
    IF (instance .lt. 1 .or. instance .gt. this%nroot) RETURN
    RHS = .true.
    DO i = 1, range(2) - range(1)
      vector(i) = 1 / DBLE(range(1) + i + instance - 1)
    END DO
  END FUNCTION RHS
END MODULE mod_linear_qbuffer_problem

PROGRAM Linear_Equations_QBuffer_Example
  USE Iterative_Solver, ONLY : mpi_finalize, mpi_rank_global, mpi_size_global, Solve_Linear_Equations, &
      Iterative_Solver_Finalize, Iterative_Solver_Converged, Iterative_Solver_Gather, Iterative_Solver_Q_Slots_Used
  USE mod_linear_qbuffer_problem, ONLY : linear_problem, alpha
  USE iso_fortran_env, ONLY : output_unit
  IMPLICIT NONE
  INTEGER, PARAMETER :: n = 30, nroot = 2
  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE :: c, g, q
  DOUBLE PRECISION, DIMENSION(n, nroot) :: whole
  DOUBLE PRECISION, DIMENSION(n, n) :: a
  DOUBLE PRECISION :: error, b(n)
  TYPE(linear_problem) :: problem
  INTEGER, DIMENSION(:), ALLOCATABLE :: borders
  INTEGER :: nprocs, rank, nlocal, i, j, k
  IF (mpi_rank_global() .gt. 0) close(output_unit)
  nprocs = INT(mpi_size_global())
  rank = INT(mpi_rank_global())
  ! Process r owns elements borders(r+1)+1 ... borders(r+2) of every vector. The shares here grow with the rank, to be
  ! uneven.
  ALLOCATE(borders(nprocs + 1))
  DO i = 0, nprocs
    borders(i + 1) = (n * i * i) / (nprocs * nprocs)
  END DO
  problem%n = n
  problem%nroot = nroot
  CALL problem%set_distribution(borders, distributed = .true.)
  nlocal = problem%local_range(2) - problem%local_range(1)
  ! a slot holds this process's range of a vector; PCG needs 2 slots for each equation
  ALLOCATE(c(nlocal, nroot), g(nlocal, nroot), q(nlocal, 2 * nroot))
  ! without diagonals(), the solver cannot generate an initial guess, so give it the unit vectors
  c = 0
  DO k = 1, nroot
    i = k - problem%local_range(1)
    IF (i .ge. 1 .and. i .le. nlocal) c(i, k) = 1
  END DO
  CALL Solve_Linear_Equations(c, g, problem, thresh = 1d-11, verbosity = 2, hermitian = .true., algorithm = 'PCG', &
      generate_initial_guess = .false., distributed_buffers = .true., q_buffer = q)
  IF (rank .eq. 0) PRINT *, 'convergence?', Iterative_Solver_Converged(), ', slots of q_buffer used: ', &
      Iterative_Solver_Q_Slots_Used(), ' of ', SIZE(q, 2)
  IF (.NOT. Iterative_Solver_Converged()) ERROR STOP 'LinearEquationsQBufferExampleF: not converged'
  IF (Iterative_Solver_Q_Slots_Used() .NE. 2 * nroot) ERROR STOP 'LinearEquationsQBufferExampleF: unexpected use of slots'
  ! check the solution independently of the solver, using the whole of the vectors, which are assembled for the purpose
  CALL Iterative_Solver_Gather(c, whole)
  DO j = 1, n
    DO i = 1, n
      a(i, j) = i + j - 2
    END DO
    a(j, j) = a(j, j) + alpha * j
  END DO
  error = 0
  DO k = 1, nroot
    b = [(1 / DBLE(i + k - 1), i = 1, n)]
    error = MAX(error, norm2(MATMUL(a, whole(:, k)) - b) / norm2(b))
  END DO
  IF (rank .eq. 0) PRINT *, 'relative residual ', error
  IF (error .GT. 1d-8) ERROR STOP 'LinearEquationsQBufferExampleF: wrong solution'
  CALL Iterative_Solver_Finalize
  DEALLOCATE(c, g, q, borders) ! q only now that the solver has been finalized
  CALL mpi_finalize
END PROGRAM Linear_Equations_QBuffer_Example
