module Iterative_Solver_Problem
  use Iterative_Solver_Pspace, only : PSpace
  use iso_c_binding, only : c_int64_t, c_size_t
  implicit none
  private

  !> @brief Abstract class defining the problem-specific interface for the simplified solver
  !> interface to IterativeSolver
  type, abstract, public :: Problem
!  type, public :: Problem
    type(PSpace) :: p_space
    !> Whether the parameter and action arrays that the solver passes to the methods of this class hold only the local
    !> range of each vector, instead of the full vectors. Must agree with the solver (see
    !> Iterative_Solver_Linear_Eigensystem_Initialize, argument distributed_buffers); the solver stops otherwise.
    !> Set it directly, or with set_distribution().
    logical :: distributed = .false.
    !> The part of each vector owned by this process, as 0-based [begin, end), or [-1, -1] if not yet known. Set by
    !> set_distribution(), which the solver calls for you.
    integer, dimension(2) :: local_range = [-1, -1]
    !> The dimension of the whole space, or -1 if not yet known. Set by set_distribution() to the last border, so that
    !> it is available to the Solve_... routines without their argument nq.
    integer :: nq = -1
  contains
    procedure, pass :: set_distribution_borders
    procedure, pass :: set_distribution_default
    generic :: set_distribution => set_distribution_borders, set_distribution_default
    procedure, pass :: diagonals
    procedure, pass :: precondition
    procedure, pass :: residual
    procedure, pass :: action
    procedure, pass :: RHS
    procedure, pass :: report
    procedure, pass :: p_action
    procedure, pass :: pp_action_matrix
    procedure, pass :: test_parameters
  end type Problem
contains

  !> @brief Tell the problem how the vectors are distributed over the processes, so that it can find the part of each
  !> vector that belongs to this process without looking up its own MPI rank. The result is stored in local_range.
  !> It can be called by the user in advance, to declare the distribution that the solver is then required to use, and
  !> it is called by the solver, in every case, when the solver starts (Iterative_Solver_Solve), with the distribution
  !> that it is using. The solver stops if these differ.
  !> @param borders The full distribution: process r of the communicator owns the 0-based range
  !> [borders(r+1), borders(r+2)), so there is one more border than there are processes, and the first is 0. The last
  !> border is the dimension of the whole space, which is stored in nq.
  !> @param comm The MPI communicator over which the vectors are distributed. The default is the global communicator.
  !> @param distributed If present, sets the component distributed.
  subroutine set_distribution_borders(this, borders, comm, distributed)
    class(Problem), intent(inout) :: this !< the problem
    integer, dimension(:), intent(in) :: borders
    integer(c_int64_t), intent(in), optional :: comm
    logical, intent(in), optional :: distributed
    interface
      function IterativeSolver_mpicomm_global() bind(c, name = 'IterativeSolver_mpicomm_global')
        import :: c_int64_t
        integer(c_int64_t) :: IterativeSolver_mpicomm_global
      end function IterativeSolver_mpicomm_global
      function IterativeSolver_mpi_rank(fcomm) bind(c, name = 'IterativeSolver_mpi_rank')
        import :: c_int64_t
        integer(c_int64_t), value :: fcomm
        integer(c_int64_t) :: IterativeSolver_mpi_rank
      end function IterativeSolver_mpi_rank
    end interface
    integer(c_int64_t) :: rank
    if (present(comm)) then
      rank = IterativeSolver_mpi_rank(comm)
    else
      rank = IterativeSolver_mpi_rank(IterativeSolver_mpicomm_global())
    end if
    if (size(borders).lt.2) error stop 'Problem%set_distribution: borders must have one more element than there are processes'
    if (borders(1).ne.0) error stop 'Problem%set_distribution: the first border must be 0'
    if (any(borders(2:) .lt. borders(:size(borders) - 1))) error stop 'Problem%set_distribution: borders must not decrease'
    if (rank.ge.size(borders) - 1) error stop 'Problem%set_distribution: more borders are needed than processes'
    this%local_range = [borders(rank + 1), borders(rank + 2)]
    this%nq = borders(size(borders))
    if (present(distributed)) this%distributed = distributed
  end subroutine set_distribution_borders

  !> @brief Tell the problem that the vectors are distributed in the default way, over the processes of a communicator,
  !> and what the dimension of the whole space is. It is the same as calling set_distribution() with the borders of the
  !> default distribution, which are those that the solver uses unless it is given a range, and it does not need a
  !> solver, so that the buffers can be dimensioned from local_range before the solver is called, which then needs no
  !> argument nq. The communicator has to be the one that the solver uses: pass the same comm as the argument mpicomm of
  !> the solver, if it has one.
  !> @param nq The dimension of the whole space, stored in nq.
  !> @param comm The MPI communicator over which the vectors are distributed. The default is the global communicator.
  !> @param distributed If present, sets the component distributed.
  subroutine set_distribution_default(this, nq, comm, distributed)
    class(Problem), intent(inout) :: this !< the problem
    integer, intent(in) :: nq
    integer(c_int64_t), intent(in), optional :: comm
    logical, intent(in), optional :: distributed
    interface
      function IterativeSolver_mpicomm_global() bind(c, name = 'IterativeSolver_mpicomm_global')
        import :: c_int64_t
        integer(c_int64_t) :: IterativeSolver_mpicomm_global
      end function IterativeSolver_mpicomm_global
      function IterativeSolverDefaultBorders(n, fcomm, borders, capacity) bind(c, name = 'IterativeSolverDefaultBorders')
        import :: c_int64_t, c_size_t
        integer(c_size_t), value :: n, capacity
        integer(c_int64_t), value :: fcomm
        integer(c_size_t), dimension(*), intent(inout) :: borders
        integer(c_size_t) :: IterativeSolverDefaultBorders
      end function IterativeSolverDefaultBorders
    end interface
    integer(c_int64_t) :: comm_
    integer(c_size_t), dimension(:), allocatable :: borders
    integer(c_size_t) :: n_borders
    if (nq.lt.0) error stop 'Problem%set_distribution: the dimension of the space must not be negative'
    comm_ = IterativeSolver_mpicomm_global()
    if (present(comm)) comm_ = comm
    allocate(borders(1))
    n_borders = IterativeSolverDefaultBorders(int(nq, c_size_t), comm_, borders, 0_c_size_t)
    deallocate(borders)
    allocate(borders(n_borders))
    n_borders = IterativeSolverDefaultBorders(int(nq, c_size_t), comm_, borders, n_borders)
    call this%set_distribution_borders(int(borders), comm_, distributed)
  end subroutine set_distribution_default

  !> @brief Optionally provide the diagonal elements of the underlying kernel. If
  !> implemented and returning true, the provided diagonals will be used by
  !> the base precondition() function for preconditioning (and therefore the precondition() function does
  !> not need to be reimplemented), and, in the case of linear problems, for selection of
  !> the P space. Otherwise, preconditioning will be done with precondition(), and any P
  !> space has to be provided manually.
  !> @param d On exit, contains the diagonal elements
  !> @return Whether diagonals have been provided.
  logical function diagonals(this, d)
    class(Problem), intent(in) :: this !< the problem
    double precision, intent(inout), dimension(:) :: d
    diagonals = .false.
  end function diagonals

  !> @brief Apply preconditioning to a residual vector in order to predict a step towards
  !> the solution.
  !> This is a complete implementation provided that the diagonals() function is reimplemented, but can be overridden if desired.
  !> @param action On entry, assumed to be the residual. On exit, the negative of the
  !> predicted step.
  !> @param shift When called from LinearEigensystem, contains the corresponding current
  !> eigenvalue estimates for each of the parameter vectors in the set. All other solvers
  !> should pass a vector of zeroes, which is the default if omitted.
  !> @param diagonals The diagonal elements of the underlying kernel. If passed, they will be used,
  !> otherwise the default preconditioner does nothing.
  !> @param range The range of the space for which actions should be computed. It's OK to provide also the values outside this range (which will happen in a multiprocessing context), but they will be ignored by the solver.
  !> If the problem is distributed, action and diagonals hold only this range, and the element at global index
  !> range(1)+i is the i-th element.
  subroutine precondition(this, action, shift, diagonals, range)
    class(Problem), intent(in) :: this !< the problem
    double precision, intent(inout), dimension(:, :) :: action
    double precision, intent(in), dimension(:), optional :: shift
    double precision, intent(in), dimension(:), optional :: diagonals
    integer, dimension(2), intent(in) :: range
    double precision, parameter :: small = 1e-14
    integer :: i, j, first, last
    first = range(1) + 1
    last = range(2)
    if (this%distributed) then
      first = 1
      last = range(2) - range(1)
    end if
    if (present(diagonals)) then
      do i = lbound(action, 2), ubound(action, 2)
        if (present(shift)) then
          do j = first, last
            action(j, i) = action(j, i) / (diagonals(j) - shift(i) + small)
          end do
        else
          do j = first, last
            action(j, i) = action(j, i) / (diagonals(j) + small)
          end do
        end if
      end do
    end if
  end subroutine precondition

  !> @brief Calculate the residual vector. Used by non-linear solvers (NonLinearEquations,
  !> Optimize) only.
  !> @param parameters The trial solution for which the residual is to be calculated
  !> @param residuals The residual vectors
  !> @param range The range of the space for which actions should be computed. It's OK to provide also the values outside this range (which will happen in a multiprocessing context), but they will be ignored by the solver.
  !> @return In the case where the residual is an exact differential, the corresponding
  !> function value. Used by Optimize but not NonLinearEquations.
  function residual(this, parameters, residuals, range) result(value)
    class(Problem), intent(in) :: this !< the problem
    integer, dimension(2), intent(in) :: range
    double precision :: value
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: residuals
    residuals = 0d0
  end function residual

  !> @brief Calculate the action of the kernel matrix on a set of parameters. Used by
  !> linear solvers, but not by the non-linear solvers (NonLinearEquations, Optimize).
  !> @param parameters The trial solutions for which the action is to be calculated
  !> @param actions The action vectors
  !> @param range The range of the space for which actions should be computed. It's OK to provide also the values outside this range (which will happen in a multiprocessing context), but they will be ignored by the solver.
  subroutine action(this, parameters, actions, range)
    class(Problem), intent(in) :: this !< the problem
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: actions
    integer, dimension(2), intent(in) :: range
  end subroutine action

  !> @brief Provide the inhomogeneous part of one of the sets of linear equations. Implementation required only for linear equation solver.
  !> @param vector Will contain the requested RHS on exit
  !> @param instance Which equation set for which the RHS should be provided
  !> @param range The range of the space for which actions should be computed. It's OK to provide also the values outside this range (which will happen in a multiprocessing context), but they will be ignored by the solver.
  !> @return Whether the requested instance exists
  logical function RHS(this, vector, instance, range)
    class(Problem), intent(in) :: this !< the problem
    double precision, intent(inout), dimension(:) :: vector
    integer, dimension(2), intent(in) :: range
    integer, intent(in) :: instance
    RHS = .false.
  end function RHS

  !> @brief Report progress at the end of each iteration, or at the end of the calculation
  !> @return .true. if the information was used, and therefore the caller should be silent. This is a complete implementation that can be used, but can be overridden if desired.
  logical function report(this, iteration, verbosity, errors, value, eigenvalues)
    class(Problem), intent(in) :: this !< the problem
    integer, intent(in) :: iteration !< The iteration number if positive, or zero indicating successful convergence, or a negative number indicating failure to converge
    integer, intent(in) :: verbosity !< Expected interpretation:
    !< - 0 or less, nothing should be printed
    !< - 1 nothing should be printed if iteration > 0
    !< - 2 or more show progress in each iteration
    double precision, intent(in), dimension(:) :: errors !< The current residual norm for each solution
    double precision, intent(in), optional :: value !< In the case of optimisation only, the current objective function value
    double precision, dimension(:), intent(in), optional :: eigenvalues !< In the case of eigenproblem only, the current eigenvalues
    if ((iteration.le.0 .and. verbosity.ge.1) .or. verbosity.ge.2) then
      if (iteration.gt. 0 .and. verbosity.ge.2) then
        write (6, '(A,I3,1X,A,(T32,10F7.2))') 'Iteration', iteration, 'log10(|residual|)=', log10(errors)
      else if (iteration.eq.0) then
        write (6, '(A,(T32,10F7.2))') 'Converged,   log10(|residual|)=', log10(errors)
      else
        write (6, '(A,(T32,10F7.2))') 'Unconverged, log10(|residual|)=', log10(errors)
      end if
      if (present(value)) then
        write (6, *) 'Objective function value ', value
      end if
      if (present(eigenvalues)) then
        write (6, *) 'Eigenvalues ', eigenvalues
      end if
    end if
    report = .true.
  end function report

  !> @brief Calculate the representation of the kernel matrix in the P space. Implementation required only for linear hermitian problems for which P-space acceleration is wanted.
  function pp_action_matrix(this) result(matrix)
    class(Problem), intent(in) :: this !< the problem
    double precision, dimension(:, :), allocatable :: matrix
    allocate(matrix(this%p_space%size, this%p_space%size))
    if (this%p_space%size.le.0) return
    error stop 'P-space unavailable: unimplemented pp_action_matrix() in Problem class'
!    do i = 1, this%p_space%size
!      do j = 1, this%p_space%size
!        matrix(i, j) = 0d0
!        do ic = this%p_space%offsets(i - 1) + 1, this%p_space%offsets(i)
!          do jc = this%p_space%offsets(j - 1) + 1, this%p_space%offsets(j)
!            matrix(i, j) = matrix(i, j) + this%matrix(this%p_space%indices(ic), this%p_space%indices(jc)) * this%p_space%coefficients(ic) * this%p_space%coefficients(jc)
!          end do
!        end do
!      end do
!    end do
  end function pp_action_matrix

  !> @brief Calculate the action of the kernel matrix on a set of vectors in the P space. Implementation required only for linear hermitian problems for which P-space acceleration is wanted.
  !> @param p_coefficients The projection of the vectors onto to the P space
  !> @param actions On exit, the computed action has been added to the original contents
  !> @param range The range of the full space for which actions should be computed.
  subroutine p_action(this, p_coefficients, actions, range)
    class(Problem), intent(in) :: this !< the problem
    double precision, dimension(:, :), intent(in) :: p_coefficients
    double precision, dimension(:, :), intent(inout) :: actions
    integer, dimension(2), intent(in) :: range
    if (this%p_space%size.le.0) return
    error stop 'P-space unavailable: unimplemented p_action() in Problem class'
    !    do i = lbound(actions, 2), ubound(actions, 2)
    !      do k = 1, this%p_space%size
    !        do kc = this%p_space%offsets(k - 1) + 1, this%p_space%offsets(k)
    !          do j = range(1) + 1, range(2)
    !            actions(j, i) = actions(j, i) + this%matrix(j, this%p_space%indices(kc)) * this%p_space%coefficients(kc) * p_coefficients(k, i)
    !          end do
    !        end do
    !      end do
    !    end do
  end subroutine p_action

  !> @brief Provide values of R vectors for testing the problem class.
  !> For use in a non-linear solver, the first vector (instance=0) should be a reference point, and the remainder
  !> (instance>0) should be close to it, such that meaningful numerical differentation can be done to test the residual
  !> function.
  !> @param instance
  !> @param parameters
  !> @return true if a vector has been provided
  logical function test_parameters(this, instance, parameters)
    class(Problem), intent(in) :: this !< the problem
    integer, intent(in) :: instance
    double precision, dimension(:), intent(inout) :: parameters
    test_parameters = .false.
  end function test_parameters

end module Iterative_Solver_Problem