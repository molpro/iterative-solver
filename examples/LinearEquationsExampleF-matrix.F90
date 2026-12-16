!> @examples LinearEquationsExampleF-matrix.F90
!> This is an examples of simplest use of the LinearEquations framework for iterative
!> solution of linear equations, with both the Davidson and the preconditioned conjugate-gradient (PCG) algorithms.
!> The matrix is symmetric positive definite, as PCG requires. Davidson additionally uses a P space, which PCG does not
!> support.
PROGRAM Linear_Equations_Example
  USE Iterative_Solver, only : mpi_finalize, mpi_rank_global, &
      Solve_Linear_Equations, Iterative_Solver_Print_Statistics, Iterative_Solver_Finalize, Iterative_Solver_Converged
  USE Iterative_Solver_Matrix_Problem, only : Matrix_Problem
  IMPLICIT NONE
  INTEGER, PARAMETER :: n = 300, nroot = 2
  DOUBLE PRECISION, PARAMETER :: alpha = 300
  DOUBLE PRECISION, DIMENSION (n, n), target :: m
  DOUBLE PRECISION, DIMENSION (n, nroot), target :: rhs
  DOUBLE PRECISION, DIMENSION (n, nroot) :: c, g
  TYPE(Matrix_Problem), DIMENSION(2) :: problems ! a problem keeps its P space, so each algorithm gets its own
  DOUBLE PRECISION :: error
  CHARACTER(len = 8), DIMENSION(2), PARAMETER :: algorithms = [CHARACTER(len = 8) :: 'Davidson', 'PCG']
  INTEGER, DIMENSION(2), PARAMETER :: max_p = [30, 0]
  INTEGER :: k, ierr, ialg
  PRINT *, 'Fortran binding of IterativeSolver'
  IF (mpi_rank_global() .gt. 0) CLOSE(6)
  CALL initialise_matrices
  DO ialg = 1, SIZE(problems)
    CALL problems(ialg)%attach(m, rhs)
  END DO
  DO ialg = 1, SIZE(algorithms)
    PRINT *, 'algorithm ', TRIM(algorithms(ialg))
    CALL Solve_Linear_Equations(c, g, problems(ialg), thresh = 1d-11, verbosity = 2, &
        max_p = max_p(ialg), hermitian = .true., algorithm = TRIM(algorithms(ialg)))
    PRINT *, 'convergence?', Iterative_Solver_Converged(), ', residual length: ', norm2(g)
    ! check the solution independently of the solver: relative residual of m x = rhs
    error = 0
    DO k = 1, nroot
      error = MAX(error, norm2(MATMUL(m, c(:, k)) - rhs(:, k)) / norm2(rhs(:, k)))
    END DO
    PRINT *, 'relative residual ', error
    IF (.NOT. Iterative_Solver_Converged() .OR. error .GT. 1d-8) &
        ERROR STOP 'LinearEquationsExampleF-matrix: wrong solution'
    CALL Iterative_Solver_Print_Statistics
    CALL Iterative_Solver_Finalize
  END DO
  CALL mpi_finalize(ierr)
  IF (ierr .NE. 0) STOP 1
CONTAINS
  SUBROUTINE initialise_matrices
    INTEGER :: i, j
    DO i = 1, n; m(i, i) = alpha * i + 2 * i - 2; DO j = 1, n; IF (i.NE.j) m(i, j) = i + j - 2;
    END DO;
    END DO
    DO i = 1, nroot; DO j = 1, n; rhs(j, i) = 1 / DBLE(j + i - 1);
    END DO;
    END DO
  END SUBROUTINE initialise_matrices
END PROGRAM Linear_Equations_Example
