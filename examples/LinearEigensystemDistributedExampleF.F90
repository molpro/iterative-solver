!> @example LinearEigensystemDistributedExampleF.F90
!> This is an example of finding the lowest few eigensolutions of a large matrix when the solution and residual
!> vectors that the client holds are distributed over the MPI processes, so that each process allocates only its own
!> part of every vector, instead of the whole of it.
!>
!> The steps that differ from LinearEigensystemExampleF.F90 are:
!> - the problem is told the dimension of the whole space and that its vectors are distributed, with
!>   `problem%set_distribution(n, distributed = .true.)`, which chooses the default distribution, and its methods get,
!>   and have to fill in, only the range of this process, `problem%local_range`;
!> - the dimension of the buffers is the size of that range;
!> - the solver is told with `distributed_buffers = .true.`. It takes the dimension of the whole space, which the
!>   buffers no longer show, from the problem.
!>
!> A problem that needs the whole of a parameter vector, as the multiplication by a matrix does, has to assemble it
!> from the pieces with Iterative_Solver_Gather().
MODULE distributed_matrix_module
  USE Iterative_Solver_Problem, only : Problem
  USE Iterative_Solver, only : Iterative_Solver_Gather
  IMPLICIT NONE
  PRIVATE
  !> A matrix that every process stores in full, whose vectors are nevertheless distributed
  TYPE, EXTENDS(Problem), PUBLIC :: distributed_matrix_problem
    DOUBLE PRECISION, POINTER, DIMENSION(:, :) :: matrix
  CONTAINS
    PROCEDURE, PASS :: action
    PROCEDURE, PASS :: diagonals
  END TYPE distributed_matrix_problem
CONTAINS
  !> The solver passes parameters and actions as (size of this process's range, number of vectors), and range holds
  !> the 0-based [begin, end) of that range in the whole space, so that row range(1)+i of the matrix gives element i.
  SUBROUTINE action(this, parameters, actions, range)
    CLASS(distributed_matrix_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(in), DIMENSION(:, :) :: parameters
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:, :) :: actions
    INTEGER, DIMENSION(2), INTENT(in) :: range
    DOUBLE PRECISION, DIMENSION(size(this%matrix, 2), size(parameters, 2)) :: whole
    CALL Iterative_Solver_Gather(parameters, whole) ! every process has to make this call
    actions = MATMUL(this%matrix(range(1) + 1:range(2), :), whole)
  END SUBROUTINE action

  !> Only this process's range, which the solver has recorded in this%local_range, is wanted
  LOGICAL FUNCTION diagonals(this, d)
    CLASS(distributed_matrix_problem), INTENT(in) :: this
    DOUBLE PRECISION, INTENT(inout), DIMENSION(:) :: d
    INTEGER :: i
    d(:this%local_range(2) - this%local_range(1)) = [(this%matrix(i, i), i = this%local_range(1) + 1, this%local_range(2))]
    diagonals = .true.
  END FUNCTION diagonals
END MODULE distributed_matrix_module

PROGRAM Linear_Eigensystem_Distributed_Example
  USE Iterative_Solver, only : mpi_finalize, mpi_rank_global, Solve_Linear_Eigensystem, Iterative_Solver_Finalize, &
      Iterative_Solver_Eigenvalues, Iterative_Solver_Converged, &
      Iterative_Solver_Gather, Iterative_Solver_Print_Statistics
  USE distributed_matrix_module, only : distributed_matrix_problem
  USE iso_fortran_env, only : output_unit
  IMPLICIT NONE
  INTEGER, PARAMETER :: n = 300, nroot = 3
  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE, TARGET :: m
  DOUBLE PRECISION, DIMENSION(:, :), ALLOCATABLE :: c, g
  DOUBLE PRECISION, DIMENSION(n, nroot) :: whole
  DOUBLE PRECISION, DIMENSION(nroot) :: eigenvalues
  TYPE(distributed_matrix_problem) :: problem
  INTEGER :: i, k
  IF (mpi_rank_global() .gt. 0) close(output_unit)
  ALLOCATE(m(n, n))
  m = 1
  DO i = 1, n
    m(i, i) = 3 * (n + 1 - i)
  END DO
  problem%matrix => m
  ! the default distribution of a space of dimension n, which also tells the problem its range and the dimension
  CALL problem%set_distribution(n, distributed = .true.)
  ALLOCATE(c(problem%local_range(2) - problem%local_range(1), nroot), &
      g(problem%local_range(2) - problem%local_range(1), nroot))
  CALL Solve_Linear_Eigensystem(c, g, problem, nroot, verbosity = 2, thresh = 1d-8, hermitian = .true., &
      distributed_buffers = .true.)
  IF (mpi_rank_global() .eq. 0) CALL Iterative_Solver_Print_Statistics
  ! check the solution independently of the solver, using the whole of the vectors, which are assembled for the purpose
  IF (.NOT. Iterative_Solver_Converged()) ERROR STOP 'LinearEigensystemDistributedExampleF: not converged'
  eigenvalues = Iterative_Solver_Eigenvalues()
  CALL Iterative_Solver_Gather(c, whole)
  DO k = 1, nroot
    IF (norm2(MATMUL(m, whole(:, k)) - eigenvalues(k) * whole(:, k)) .GT. 1d-6 * norm2(whole(:, k))) &
        ERROR STOP 'LinearEigensystemDistributedExampleF: wrong eigenpair'
  END DO
  CALL Iterative_Solver_Finalize
  DEALLOCATE(m, c, g)
  CALL MPI_Finalize
END PROGRAM Linear_Eigensystem_Distributed_Example
