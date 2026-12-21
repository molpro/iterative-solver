!> @example LinearEquationsQBufferExampleF.F90
! This is an example of solving inhomogeneous linear equations A x = b, for several right-hand sides b, with the
! preconditioned conjugate-gradient (PCG) algorithm, keeping the solver's own vectors in memory that the client
! provides, instead of in temporary files. See "Keeping the Q vectors in memory in the Fortran interface" in the documentation.
!
! The only difference from LinearEquationsExampleF.F90 is the optional argument `q_buffer`. It is a rank-two array
! with one column, a slot, for each vector that the solver keeps: PCG keeps two for each right-hand side, the
! solution and the residual, and never more, so the buffer here is exactly large enough. Its search directions are
! held in the array of parameters, which the solver therefore needs to be left alone. That is the case here because the
! problem does not provide diagonals(), which the solver would have to keep in a Q vector, in a file, and hand over
! in the array of parameters. Instead, the problem overrides precondition(), and computes the diagonal elements of A
! from its own data when it needs them.
! The first dimension is the size of this process's range of a vector, which Iterative_Solver_Default_Range() gives.
! The buffer has to stay allocated until Iterative_Solver_Finalize().
! Iterative_Solver_Q_Slots_Used() reports how many slots were needed.
module mod_linear_qbuffer_problem
  use Iterative_Solver_Problem, only : Problem
  DOUBLE PRECISION, PARAMETER :: alpha = 300
  !> The matrix A(i,j) = alpha*i*delta(i,j) + i + j - 2, which is never stored, and the right-hand sides 1/(i+k-1)
  type, extends(Problem) :: linear_problem
    integer :: n, nroot
  contains
    procedure, pass :: action
    procedure, pass :: RHS
    procedure, pass :: precondition
  end type linear_problem
contains
  subroutine action(this, parameters, actions, range)
    class(linear_problem), intent(in) :: this
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: actions
    integer, dimension(2), intent(in) :: range
    integer :: i, j, k
    do k = lbound(parameters, 2), ubound(parameters, 2)
      do i = range(1) + 1, range(2)
        actions(i, k) = alpha * i * parameters(i, k)
        do j = 1, this%n
          actions(i, k) = actions(i, k) + dble(i + j - 2) * parameters(j, k)
        end do
      end do
    end do
  end subroutine action
  !> Divides this process's range of each residual by the diagonal elements of A, which are calculated here
  subroutine precondition(this, action, shift, diagonals, range)
    class(linear_problem), intent(in) :: this
    double precision, intent(inout), dimension(:, :) :: action
    double precision, intent(in), dimension(:), optional :: shift
    double precision, intent(in), dimension(:), optional :: diagonals
    integer, dimension(2), intent(in) :: range
    integer :: i, k
    do k = 1, size(action, 2)
      do i = range(1) + 1, range(2)
        action(i, k) = action(i, k) / (alpha * i + 2 * i - 2)
      end do
    end do
  end subroutine precondition
  logical function RHS(this, vector, instance, range)
    class(linear_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: vector
    integer, intent(in) :: instance
    integer, dimension(2), intent(in) :: range
    integer :: i
    RHS = .false.
    if (instance.lt.1 .or. instance.gt.this%nroot) return
    RHS = .true.
    do i = range(1) + 1, range(2)
      vector(i) = 1 / dble(i + instance - 1)
    end do
  end function RHS
end module mod_linear_qbuffer_problem

PROGRAM Linear_Equations_QBuffer_Example
  USE Iterative_Solver
  USE mod_linear_qbuffer_problem, only : linear_problem
  IMPLICIT NONE
  INTEGER, PARAMETER :: n = 30, nroot = 2
  DOUBLE PRECISION, DIMENSION (n, nroot) :: c, g, ax
  DOUBLE PRECISION, DIMENSION (:, :), ALLOCATABLE :: q
  DOUBLE PRECISION, DIMENSION (n) :: b
  DOUBLE PRECISION :: error
  TYPE(linear_problem) :: problem
  INTEGER :: k, range(2)
  IF (mpi_rank_global() .gt. 0) close(6)
  problem%n = n
  problem%nroot = nroot
  ! the range of each vector that this process holds is what a slot has to hold; PCG needs 2 slots for each equation
  range = Iterative_Solver_Default_Range(n)
  ALLOCATE(q(range(2) - range(1), 2 * nroot))
  ! without diagonals(), the solver cannot generate an initial guess, so give it the unit vectors
  c = 0
  DO k = 1, nroot
    c(k, k) = 1
  END DO
  CALL Solve_Linear_Equations(c, g, problem, thresh = 1d-11, verbosity = 2, hermitian = .true., algorithm = 'PCG', &
      generate_initial_guess = .false., q_buffer = q)
  PRINT *, 'convergence?', Iterative_Solver_Converged(), ', slots of q_buffer used: ', Iterative_Solver_Q_Slots_Used(), &
      ' of ', SIZE(q, 2)
  ! check the solution independently of the solver: relative residual of A x = b
  CALL problem%action(c, ax, [0, n])
  error = 0
  DO k = 1, nroot
    IF (.NOT. problem%RHS(b, k, [0, n])) ERROR STOP 'LinearEquationsQBufferExampleF: missing right-hand side'
    error = MAX(error, norm2(ax(:, k) - b) / norm2(b))
  END DO
  PRINT *, 'relative residual ', error
  IF (.NOT. Iterative_Solver_Converged() .OR. error .GT. 1d-8) ERROR STOP 'LinearEquationsQBufferExampleF: wrong solution'
  IF (Iterative_Solver_Q_Slots_Used() .NE. 2 * nroot) ERROR STOP 'LinearEquationsQBufferExampleF: unexpected use of slots'
  CALL Iterative_Solver_Finalize
  DEALLOCATE(q) ! only now that the solver has been finalized
  CALL mpi_finalize
END PROGRAM Linear_Equations_QBuffer_Example
