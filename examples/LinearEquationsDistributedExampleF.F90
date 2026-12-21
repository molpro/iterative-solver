!> @example LinearEquationsDistributedExampleF.F90
!> This is an example of solving inhomogeneous linear equations A x = b, for several right-hand sides b, when the
!> vectors that the client holds are distributed over the MPI processes, and the client chooses the distribution.
!> Each process allocates only its own part of every vector, and supplies only that part of every right-hand side.
!>
!> The steps that differ from LinearEquationsExampleF.F90 are:
!> - the client decides how the vectors are shared out, as a list of borders, and tells the problem with
!>   Problem::set_distribution(); the solver then uses that distribution, and stops if it is asked to use another;
!> - the problem declares `distributed = .true.`, and its methods get, and have to fill in, only the range of this
!>   process, `local_range`, indexed from 1;
!> - the solver is told with `distributed_buffers = .true.`. It takes the dimension of the whole space, which the
!>   buffers no longer show, from the problem, which was given it as the last border; otherwise the argument `nq` is
!>   needed.
!>
!> The distribution is deliberately uneven, as the process that owns the most important or the most expensive part of
!> the vectors in a real application might have a smaller share of them.
!> A problem that needs the whole of a parameter vector, as the multiplication by a matrix does, has to assemble it
!> from the pieces with Iterative_Solver_Gather().
MODULE distributed_linear_module
  USE Iterative_Solver_Problem, only : Problem
  USE Iterative_Solver, only : Iterative_Solver_Gather
  IMPLICIT NONE
  PRIVATE
  DOUBLE PRECISION, PARAMETER, PUBLIC :: alpha = 300
  !> The matrix A(i,j) = alpha*i*delta(i,j) + i + j - 2, which is never stored, and the right-hand sides 1/(i+k-1)
  TYPE, EXTENDS(Problem), PUBLIC :: distributed_linear_problem
    INTEGER :: n, nroot
  CONTAINS
    PROCEDURE, PASS :: action
    PROCEDURE, PASS :: diagonals
    PROCEDURE, PASS :: RHS
  END TYPE distributed_linear_problem
CONTAINS
  !> parameters and actions are (size of this process's range, number of vectors), and row i of them is element
  !> local_range(1) + i of the whole vector.
  SUBROUTINE action(this, parameters, actions, range)
    CLASS(distributed_linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(in), DIMENSION(:, :) :: parameters
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:, :) :: actions
    INTEGER, DIMENSION(2), INTENT(in) :: range
    DOUBLE PRECISION, DIMENSION(this%n, size(parameters, 2)) :: whole
    INTEGER :: i, j, k
    CALL Iterative_Solver_Gather(parameters, whole) ! every process has to make this call
    DO k = 1, size(parameters, 2)
      DO i = range(1) + 1, range(2) ! global index of the element, which is element i - range(1) of actions
        actions(i - range(1), k) = alpha * i * whole(i, k)
        DO j = 1, this%n
          actions(i - range(1), k) = actions(i - range(1), k) + dble(i + j - 2) * whole(j, k)
        END DO
      END DO
    END DO
  END SUBROUTINE action

  !> Only this process's range is wanted
  LOGICAL FUNCTION diagonals(this, d)
    CLASS(distributed_linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:) :: d
    INTEGER :: i
    DO i = 1, this%local_range(2) - this%local_range(1)
      d(i) = alpha * (this%local_range(1) + i) + 2 * (this%local_range(1) + i) - 2
    END DO
    diagonals = .true.
  END FUNCTION diagonals

  !> Fill in only this process's part of right-hand side number instance
  LOGICAL FUNCTION RHS(this, vector, instance, range)
    CLASS(distributed_linear_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:) :: vector
    INTEGER, INTENT(in) :: instance
    INTEGER, DIMENSION(2), INTENT(in) :: range
    INTEGER :: i
    RHS = .false.
    IF (instance .lt. 1 .or. instance .gt. this%nroot) RETURN
    RHS = .true.
    DO i = 1, range(2) - range(1)
      vector(i) = 1 / dble(range(1) + i + instance - 1)
    END DO
  END FUNCTION RHS
END MODULE distributed_linear_module

PROGRAM Linear_Equations_Distributed_Example
  USE Iterative_Solver, only : mpi_finalize, mpi_rank_global, mpi_size_global, Solve_Linear_Equations, &
      Iterative_Solver_Finalize, Iterative_Solver_Converged, Iterative_Solver_Gather, Iterative_Solver_Print_Statistics
  USE distributed_linear_module, only : distributed_linear_problem, alpha
  USE iso_fortran_env, only : output_unit
  IMPLICIT NONE
  INTEGER, PARAMETER :: n = 30, nroot = 2
  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE :: c, g
  DOUBLE PRECISION, DIMENSION(n, nroot) :: whole
  DOUBLE PRECISION, DIMENSION(n, n) :: a
  DOUBLE PRECISION :: error, b(n)
  TYPE(distributed_linear_problem) :: problem
  INTEGER, DIMENSION(:), ALLOCATABLE :: borders
  INTEGER :: nprocs, rank, i, j, k
  IF (mpi_rank_global() .gt. 0) close(output_unit)
  nprocs = int(mpi_size_global())
  rank = int(mpi_rank_global())
  ! Process r owns elements borders(r+1)+1 ... borders(r+2) of every vector, so that there are nprocs+1 borders, the
  ! first of which is 0 and the last n. The shares here grow with the rank, to be uneven.
  ALLOCATE(borders(nprocs + 1))
  DO i = 0, nprocs
    borders(i + 1) = (n * i * i) / (nprocs * nprocs)
  END DO
  problem%n = n
  problem%nroot = nroot
  CALL problem%set_distribution(borders, distributed = .true.)
  ! This process's part of each vector is now problem%local_range, from which the buffers are dimensioned
  ALLOCATE(c(problem%local_range(2) - problem%local_range(1), nroot), g(problem%local_range(2) - problem%local_range(1), nroot))
  CALL Solve_Linear_Equations(c, g, problem, thresh = 1d-11, verbosity = 2, hermitian = .true., &
      distributed_buffers = .true.)
  IF (rank .eq. 0) CALL Iterative_Solver_Print_Statistics
  IF (.NOT. Iterative_Solver_Converged()) ERROR STOP 'LinearEquationsDistributedExampleF: not converged'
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
    b = [(1 / dble(i + k - 1), i = 1, n)]
    error = MAX(error, norm2(MATMUL(a, whole(:, k)) - b) / norm2(b))
  END DO
  IF (rank .eq. 0) PRINT *, 'relative residual ', error
  IF (error .GT. 1d-8) ERROR STOP 'LinearEquationsDistributedExampleF: wrong solution'
  CALL Iterative_Solver_Finalize
  DEALLOCATE(c, g, borders)
  CALL MPI_Finalize
END PROGRAM Linear_Equations_Distributed_Example
