!> Problems used to test the Fortran interface. Actions and residuals are computed only within the process's range,
!> and function values are the same on every process. Callback calls are recorded in module variables, since the
!> callbacks receive their object as intent(in).
module fortran_interface_test_problems
  use Iterative_Solver_Problem, only : Problem
  use Iterative_Solver, only : Iterative_Solver_Gather
  implicit none
  private
  integer, parameter, public :: n = 40
  integer, public :: n_precondition = 0, n_report = 0, last_report_iteration = huge(1), n_rhs = 0

  !> m(i,j) = i delta(i,j) + small symmetric coupling
  type, extends(Problem), public :: matrix_problem
  contains
    procedure, pass :: action => matrix_action
    procedure, pass :: diagonals => matrix_diagonals
  end type matrix_problem

  !> As matrix_problem, overriding precondition, report and RHS and recording their use
  type, extends(matrix_problem), public :: counting_problem
  contains
    procedure, pass :: precondition => counting_precondition
    procedure, pass :: report => counting_report
    procedure, pass :: RHS => counting_rhs
  end type counting_problem

  !> As counting_problem, but without diagonals(), so that the preconditioner in counting_problem, which uses the matrix
  !> directly, is the only one, and the solver is free to keep its own data in the parameters
  type, extends(counting_problem), public :: lean_problem
  contains
    procedure, pass :: diagonals => lean_diagonals
  end type lean_problem

  !> f(c) = sign * ((1/2) c.m.c - sum(c)), stationary where m.c = 1
  type, extends(Problem), public :: forced_problem
    double precision :: sign = 1
  contains
    procedure, pass :: residual => forced_residual
    procedure, pass :: diagonals => forced_diagonals
  end type forced_problem

  !> As matrix_problem, but for a solver with distributed buffers: every method gets only this process's range
  !> of each vector, so the action has to assemble the whole of the parameters first. Must have distributed = .true.
  type, extends(Problem), public :: distributed_matrix_problem
  contains
    procedure, pass :: action => distributed_action
    procedure, pass :: diagonals => distributed_diagonals
    procedure, pass :: RHS => distributed_rhs
    procedure, pass :: pp_action_matrix => distributed_pp_action_matrix
    procedure, pass :: p_action => distributed_p_action
  end type distributed_matrix_problem

  !> As distributed_matrix_problem, but without diagonals(), and with a preconditioner that uses the matrix directly
  type, extends(distributed_matrix_problem), public :: distributed_lean_problem
  contains
    procedure, pass :: diagonals => distributed_lean_diagonals
    procedure, pass :: precondition => distributed_lean_precondition
  end type distributed_lean_problem

  !> As forced_problem, but distributed. Must have distributed = .true.
  type, extends(Problem), public :: distributed_forced_problem
  contains
    procedure, pass :: residual => distributed_forced_residual
    procedure, pass :: diagonals => distributed_forced_diagonals
  end type distributed_forced_problem

  public :: matrix_element, reset_counters, eigen_residual, forced_error

contains

  pure double precision function matrix_element(i, j)
    integer, intent(in) :: i, j
    if (i .eq. j) then
      matrix_element = i
    else
      matrix_element = 0.01d0 * cos(dble(i + 2 * j)) + 0.01d0 * cos(dble(j + 2 * i))
    end if
  end function matrix_element

  subroutine reset_counters
    n_precondition = 0
    n_report = 0
    last_report_iteration = huge(1)
    n_rhs = 0
  end subroutine reset_counters

  subroutine matrix_action(this, parameters, actions, range)
    class(matrix_problem), intent(in) :: this
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: actions
    integer, dimension(2), intent(in) :: range
    integer :: i, j, k
    do k = 1, size(parameters, 2)
      do i = range(1) + 1, range(2)
        actions(i, k) = sum([(matrix_element(i, j) * parameters(j, k), j = 1, n)])
      end do
    end do
  end subroutine matrix_action

  logical function matrix_diagonals(this, d)
    class(matrix_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    integer :: i
    d(:n) = [(matrix_element(i, i), i = 1, n)]
    matrix_diagonals = .true.
  end function matrix_diagonals

  subroutine counting_precondition(this, action, shift, diagonals, range)
    class(counting_problem), intent(in) :: this
    double precision, intent(inout), dimension(:, :) :: action
    double precision, intent(in), dimension(:), optional :: shift
    double precision, intent(in), dimension(:), optional :: diagonals
    integer, dimension(2), intent(in) :: range
    integer :: i, k
    double precision :: s
    n_precondition = n_precondition + 1
    do k = 1, size(action, 2)
      s = 0
      if (present(shift)) s = shift(k)
      do i = range(1) + 1, range(2)
        action(i, k) = action(i, k) / (matrix_element(i, i) - s + 1d-12)
      end do
    end do
  end subroutine counting_precondition

  logical function counting_report(this, iteration, verbosity, errors, value, eigenvalues)
    class(counting_problem), intent(in) :: this
    integer, intent(in) :: iteration, verbosity
    double precision, intent(in), dimension(:) :: errors
    double precision, intent(in), optional :: value
    double precision, dimension(:), intent(in), optional :: eigenvalues
    n_report = n_report + 1
    last_report_iteration = iteration
    counting_report = .true. ! suppresses the default report
  end function counting_report

  logical function counting_rhs(this, vector, instance, range)
    class(counting_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: vector
    integer, intent(in) :: instance
    integer, dimension(2), intent(in) :: range
    integer :: i
    n_rhs = n_rhs + 1
    counting_rhs = instance .ge. 1 .and. instance .le. 2
    if (counting_rhs) then
      do i = range(1) + 1, range(2)
        vector(i) = 1d0 / dble(i + instance)
      end do
    end if
  end function counting_rhs

  function forced_residual(this, parameters, residuals, range) result(value)
    class(forced_problem), intent(in) :: this
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: residuals
    integer, dimension(2), intent(in) :: range
    double precision :: value
    integer :: i, j
    do i = range(1) + 1, range(2)
      residuals(i, 1) = this%sign * (sum([(matrix_element(i, j) * parameters(j, 1), j = 1, n)]) - 1)
    end do
    value = 0
    do i = 1, n
      value = value + 0.5d0 * parameters(i, 1) * sum([(matrix_element(i, j) * parameters(j, 1), j = 1, n)]) &
          - parameters(i, 1)
    end do
    value = this%sign * value
  end function forced_residual

  logical function forced_diagonals(this, d)
    class(forced_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    integer :: i
    d(:n) = [(this%sign * matrix_element(i, i), i = 1, n)]
    forced_diagonals = .true.
  end function forced_diagonals

  subroutine distributed_action(this, parameters, actions, range)
    class(distributed_matrix_problem), intent(in) :: this
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: actions
    integer, dimension(2), intent(in) :: range
    double precision :: full(n, size(parameters, 2))
    integer :: i, j, k
    call Iterative_Solver_Gather(parameters, full)
    do k = 1, size(parameters, 2)
      do i = range(1) + 1, range(2)
        actions(i - range(1), k) = sum([(matrix_element(i, j) * full(j, k), j = 1, n)])
      end do
    end do
  end subroutine distributed_action

  logical function lean_diagonals(this, d)
    class(lean_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    lean_diagonals = .false.
  end function lean_diagonals

  logical function distributed_lean_diagonals(this, d)
    class(distributed_lean_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    distributed_lean_diagonals = .false.
  end function distributed_lean_diagonals

  !> action holds only this process's range, whose first element is number range(1) + 1
  subroutine distributed_lean_precondition(this, action, shift, diagonals, range)
    class(distributed_lean_problem), intent(in) :: this
    double precision, intent(inout), dimension(:, :) :: action
    double precision, intent(in), dimension(:), optional :: shift
    double precision, intent(in), dimension(:), optional :: diagonals
    integer, dimension(2), intent(in) :: range
    integer :: i, k
    do k = 1, size(action, 2)
      do i = 1, range(2) - range(1)
        action(i, k) = action(i, k) / (matrix_element(range(1) + i, range(1) + i) + 1d-12)
      end do
    end do
  end subroutine distributed_lean_precondition

  logical function distributed_diagonals(this, d)
    class(distributed_matrix_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    integer :: i
    d(:this%local_range(2) - this%local_range(1)) = &
        [(matrix_element(i, i), i = this%local_range(1) + 1, this%local_range(2))]
    distributed_diagonals = .true.
  end function distributed_diagonals

  logical function distributed_rhs(this, vector, instance, range)
    class(distributed_matrix_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: vector
    integer, intent(in) :: instance
    integer, dimension(2), intent(in) :: range
    integer :: i
    distributed_rhs = instance .ge. 1 .and. instance .le. 2
    if (distributed_rhs) then
      do i = range(1) + 1, range(2)
        vector(i - range(1)) = 1d0 / dble(i + instance)
      end do
    end if
  end function distributed_rhs

  function distributed_pp_action_matrix(this) result(matrix)
    class(distributed_matrix_problem), intent(in) :: this
    double precision, dimension(:, :), allocatable :: matrix
    integer :: i, j, ic, jc
    allocate(matrix(this%p_space%size, this%p_space%size))
    do i = 1, this%p_space%size
      do j = 1, this%p_space%size
        matrix(i, j) = 0d0
        do ic = this%p_space%offsets(i - 1) + 1, this%p_space%offsets(i)
          do jc = this%p_space%offsets(j - 1) + 1, this%p_space%offsets(j)
            matrix(i, j) = matrix(i, j) + matrix_element(this%p_space%indices(ic), this%p_space%indices(jc)) &
                * this%p_space%coefficients(ic) * this%p_space%coefficients(jc)
          end do
        end do
      end do
    end do
  end function distributed_pp_action_matrix

  subroutine distributed_p_action(this, p_coefficients, actions, range)
    class(distributed_matrix_problem), intent(in) :: this
    double precision, dimension(:, :), intent(in) :: p_coefficients
    double precision, dimension(:, :), intent(inout) :: actions
    integer, dimension(2), intent(in) :: range
    integer :: i, j, k, kc
    do i = 1, size(actions, 2)
      do k = 1, this%p_space%size
        do kc = this%p_space%offsets(k - 1) + 1, this%p_space%offsets(k)
          do j = range(1) + 1, range(2)
            actions(j - range(1), i) = actions(j - range(1), i) + matrix_element(j, this%p_space%indices(kc)) &
                * this%p_space%coefficients(kc) * p_coefficients(k, i)
          end do
        end do
      end do
    end do
  end subroutine distributed_p_action

  function distributed_forced_residual(this, parameters, residuals, range) result(value)
    class(distributed_forced_problem), intent(in) :: this
    double precision, intent(in), dimension(:, :) :: parameters
    double precision, intent(inout), dimension(:, :) :: residuals
    integer, dimension(2), intent(in) :: range
    double precision :: value
    double precision :: full(n, 1)
    integer :: i, j
    call Iterative_Solver_Gather(parameters, full)
    do i = range(1) + 1, range(2)
      residuals(i - range(1), 1) = sum([(matrix_element(i, j) * full(j, 1), j = 1, n)]) - 1
    end do
    value = 0
    do i = 1, n
      value = value + 0.5d0 * full(i, 1) * sum([(matrix_element(i, j) * full(j, 1), j = 1, n)]) - full(i, 1)
    end do
  end function distributed_forced_residual

  logical function distributed_forced_diagonals(this, d)
    class(distributed_forced_problem), intent(in) :: this
    double precision, intent(inout), dimension(:) :: d
    integer :: i
    d(:this%local_range(2) - this%local_range(1)) = &
        [(matrix_element(i, i), i = this%local_range(1) + 1, this%local_range(2))]
    distributed_forced_diagonals = .true.
  end function distributed_forced_diagonals

  !> Largest relative eigenpair residual |m c - e c| / |c| over the columns of c
  double precision function eigen_residual(c, e)
    double precision, intent(in) :: c(:, :), e(:)
    integer :: i, j, k
    double precision :: r(n)
    eigen_residual = 0
    do k = 1, size(c, 2)
      do i = 1, n
        r(i) = sum([(matrix_element(i, j) * c(j, k), j = 1, n)]) - e(k) * c(i, k)
      end do
      eigen_residual = max(eigen_residual, norm2(r) / norm2(c(:, k)))
    end do
  end function eigen_residual

  !> Largest stationarity error |m c - 1| of the forced problem
  double precision function forced_error(c)
    double precision, intent(in) :: c(:)
    integer :: i, j
    forced_error = maxval([(abs(sum([(matrix_element(i, j) * c(j), j = 1, n)]) - 1), i = 1, n)])
  end function forced_error

end module fortran_interface_test_problems

!> Iterative_Solver_Verbosity returns the requested print level (it used to return 2 for any of 0, 1 and 2)
function test_verbosityF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n
  implicit none
  integer(c_int) :: test_verbosityF
  integer :: v
  test_verbosityF = 1
  do v = 0, 3
    call Iterative_Solver_Linear_Eigensystem_Initialize(n, 1, verbosity = v)
    if (Iterative_Solver_Verbosity() .ne. v) then
      write (6, *) 'test_verbosityF: requested ', v, ' got ', Iterative_Solver_Verbosity()
      test_verbosityF = 0
    end if
    call Iterative_Solver_Finalize
  end do
end function test_verbosityF

!> Iterative_Solver_Finalize_All removes every solver, after which a new one works normally
function test_finalize_allF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n
  implicit none
  integer(c_int) :: test_finalize_allF
  test_finalize_allF = 1
  call Iterative_Solver_Linear_Eigensystem_Initialize(n, 3)
  call Iterative_Solver_DIIS_Initialize(n)
  call Iterative_Solver_Finalize_All
  call Iterative_Solver_Linear_Eigensystem_Initialize(n, 2)
  if (size(Iterative_Solver_Errors()) .ne. 2) test_finalize_allF = 0
  call Iterative_Solver_Finalize
  call Iterative_Solver_Finalize ! with no solver left, this does nothing
end function test_finalize_allF

!> The compute communicator can be set; with mpicomm_self each process solves the whole problem on its own
function test_mpicommF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem, eigen_residual
  implicit none
  integer(c_int) :: test_mpicommF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot)
  type(matrix_problem) :: problem
  integer :: range(2)
  integer(mpicomm_kind) :: comm
  test_mpicommF = 1
  if (mpi_size_global() .lt. 1 .or. mpi_rank_global() .lt. 0 .or. mpi_rank_global() .ge. mpi_size_global()) &
      test_mpicommF = 0
  call set_mpicomm_compute(mpicomm_self())
  if (mpicomm_compute() .ne. mpicomm_self()) test_mpicommF = 0
  range = -1 ! request the default distribution, and receive the range in use
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., range = range)
  if (any(range .ne. [0, n])) then
    write (6, *) 'test_mpicommF: with mpicomm_self the range should be the whole space, but is ', range
    test_mpicommF = 0
  end if
  if (eigen_residual(c, Iterative_Solver_Eigenvalues()) .gt. 1d-8) test_mpicommF = 0
  call Iterative_Solver_Finalize
  call set_mpicomm_compute(mpicomm_global())
  if (mpicomm_compute() .ne. mpicomm_global()) test_mpicommF = 0
  ! a communicator of kind mpicomm_kind is accepted wherever one of kind c_int64_t is expected
  if (mpicomm_kind .ne. c_int64_t) test_mpicommF = 0
  comm = mpicomm_self()
  call problem%set_distribution([0, n], comm)
  if (any(problem%local_range .ne. [0, n])) test_mpicommF = 0
end function test_mpicommF

!> generate_initial_guess=.false. starts from the supplied vectors, and max_iter limits the iterations
function test_initial_guess_and_max_iterF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem, eigen_residual
  implicit none
  integer(c_int) :: test_initial_guess_and_max_iterF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot)
  type(matrix_problem) :: problem
  integer :: iterations_from_scratch
  test_initial_guess_and_max_iterF = 1
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true.)
  iterations_from_scratch = Iterative_Solver_Iterations
  call Iterative_Solver_Finalize
  ! restart from the converged eigenvectors
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., &
      generate_initial_guess = .false.)
  if (.not. Iterative_Solver_Converged() .or. Iterative_Solver_Iterations .ge. iterations_from_scratch &
      .or. eigen_residual(c, Iterative_Solver_Eigenvalues()) .gt. 1d-8) then
    write (6, *) 'test_initial_guess_and_max_iterF: restart took ', Iterative_Solver_Iterations, &
        ' iterations, from scratch ', iterations_from_scratch
    test_initial_guess_and_max_iterF = 0
  end if
  call Iterative_Solver_Finalize
  if (iterations_from_scratch .gt. 2) then
    call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., max_iter = 2)
    if (Iterative_Solver_Converged() .or. Iterative_Solver_Iterations .ne. 2) then
      write (6, *) 'test_initial_guess_and_max_iterF: with max_iter=2, iterations=', Iterative_Solver_Iterations
      test_initial_guess_and_max_iterF = 0
    end if
    call Iterative_Solver_Finalize
  end if
end function test_initial_guess_and_max_iterF

!> options= and algorithm= reach the solver
function test_options_and_algorithmF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, forced_problem, forced_error
  implicit none
  integer(c_int) :: test_options_and_algorithmF
  double precision :: c(n), g(n)
  type(forced_problem) :: problem
  integer :: iterations_default, iterations_max_iter_1, iterations_explicit
  test_options_and_algorithmF = 1
  call Solve_Nonlinear_Equations(c, g, problem, thresh = 1d-9)
  iterations_default = Iterative_Solver_Iterations
  if (.not. Iterative_Solver_Converged() .or. forced_error(c) .gt. 1d-7) test_options_and_algorithmF = 0
  call Iterative_Solver_Finalize
  call Solve_Nonlinear_Equations(c, g, problem, thresh = 1d-9, algorithm = 'DIIS')
  iterations_explicit = Iterative_Solver_Iterations
  call Iterative_Solver_Finalize
  ! an option with a deterministic effect: the solver stops after one iteration, unconverged
  call Solve_Nonlinear_Equations(c, g, problem, thresh = 1d-9, options = 'max_iter=1')
  iterations_max_iter_1 = Iterative_Solver_Iterations
  if (Iterative_Solver_Converged()) test_options_and_algorithmF = 0
  call Iterative_Solver_Finalize
  if (iterations_explicit .ne. iterations_default .or. iterations_max_iter_1 .ne. 1 .or. iterations_default .le. 1) then
    write (6, *) 'test_options_and_algorithmF: iterations default ', iterations_default, ', algorithm=DIIS ', &
        iterations_explicit, ', max_iter=1 ', iterations_max_iter_1
    test_options_and_algorithmF = 0
  end if
end function test_options_and_algorithmF

!> Solve_Optimization minimises, by default and with minimize=.true. (the minimize argument used to be passed to C
!> uninitialised when absent), and maximises with minimize=.false.
function test_minimizeF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, forced_problem, forced_error
  implicit none
  integer(c_int) :: test_minimizeF
  double precision :: c(n), g(n), value_default
  double precision, parameter :: tight(2) = [1d-9, 1d-11]
  integer :: i
  type(forced_problem) :: problem
  test_minimizeF = 1
  call Solve_Optimization(c, g, problem, thresh = 1d-6)
  value_default = Iterative_Solver_Value()
  if (.not. Iterative_Solver_Converged() .or. forced_error(c) .gt. 1d-5) then
    write (6, *) 'test_minimizeF: minimisation failed, error ', forced_error(c)
    test_minimizeF = 0
  end if
  call Iterative_Solver_Finalize
  call Solve_Optimization(c, g, problem, thresh = 1d-6, minimize = .true.)
  if (.not. Iterative_Solver_Converged() .or. forced_error(c) .gt. 1d-5 &
      .or. abs(Iterative_Solver_Value() - value_default) .gt. 1d-10) then
    write (6, *) 'test_minimizeF: minimize=.true. differs from the default'
    test_minimizeF = 0
  end if
  call Iterative_Solver_Finalize
  ! at tight thresholds the convergence flag must agree with the solution returned (issue #634)
  do i = 1, size(tight)
    call Solve_Optimization(c, g, problem, thresh = tight(i))
    if (.not. Iterative_Solver_Converged() .or. maxval(Iterative_Solver_Errors()) .gt. tight(i) &
        .or. norm2(g) .gt. tight(i) .or. forced_error(c) .gt. tight(i)) then
      write (6, *) 'test_minimizeF failed: at thresh ', tight(i), ' expected converged with errors, |g| and', &
          ' stationarity error all within thresh; got converged ', Iterative_Solver_Converged(), &
          ', errors ', Iterative_Solver_Errors(), ', |g| ', norm2(g), ', stationarity error ', forced_error(c)
      test_minimizeF = 0
    end if
    call Iterative_Solver_Finalize
  end do
  ! minimize=.false. maximises: the maximum of -f is the minimum of f, with the value negated (issue #633)
  problem%sign = -1
  call Solve_Optimization(c, g, problem, thresh = 1d-6, minimize = .false.)
  if (.not. Iterative_Solver_Converged() .or. forced_error(c) .gt. 1d-5 .or. norm2(g) .gt. 1d-6 &
      .or. abs(Iterative_Solver_Value() + value_default) .gt. 1d-10) then
    write (6, *) 'test_minimizeF failed: maximising -f with minimize=.false. expected converged, stationarity error', &
        ' within 1e-5 and value ', -value_default, '; got converged ', Iterative_Solver_Converged(), &
        ', stationarity error ', forced_error(c), ', |g| ', norm2(g), ', value ', Iterative_Solver_Value()
    test_minimizeF = 0
  end if
  call Iterative_Solver_Finalize
  problem%sign = 1
end function test_minimizeF

!> Overridden precondition, report and RHS are used by the Solve drivers
function test_problem_callbacksF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_problem_callbacksF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot), r(n)
  type(counting_problem) :: problem
  integer :: i, j, k
  test_problem_callbacksF = 1
  call reset_counters
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true.)
  if (.not. Iterative_Solver_Converged() .or. eigen_residual(c, Iterative_Solver_Eigenvalues()) .gt. 1d-8 &
      .or. n_precondition .lt. 1 .or. n_report .lt. 2 .or. last_report_iteration .ne. 0) then
    write (6, *) 'test_problem_callbacksF (eigensystem): precondition calls ', n_precondition, ', report calls ', &
        n_report, ', last report iteration ', last_report_iteration
    test_problem_callbacksF = 0
  end if
  call Iterative_Solver_Finalize
  call reset_counters
  call Solve_Linear_Equations(c, g, problem, thresh = 1d-10, hermitian = .true.)
  do k = 1, 2
    do i = 1, n
      r(i) = sum([(matrix_element(i, j) * c(j, k), j = 1, n)]) - 1d0 / dble(i + k)
    end do
    if (norm2(r) .gt. 1d-8) test_problem_callbacksF = 0
  end do
  if (.not. Iterative_Solver_Converged() .or. n_rhs .lt. 3 .or. n_precondition .lt. 1 .or. n_report .lt. 2) then
    write (6, *) 'test_problem_callbacksF (linear equations): RHS calls ', n_rhs, ', precondition calls ', &
        n_precondition, ', report calls ', n_report
    test_problem_callbacksF = 0
  end if
  call Iterative_Solver_Finalize
end function test_problem_callbacksF

!> An eigensystem solved with distributed buffers, with the default distribution, gives the eigenvalues of the same
!> problem solved with full buffers, and eigenvectors that satisfy the eigenproblem. Also with a P space.
function test_distributed_eigensystemF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_distributed_eigensystemF
  integer, parameter :: nroot = 2
  double precision :: reference(nroot), full(n, nroot)
  double precision, allocatable :: c(:, :), g(:, :)
  type(matrix_problem) :: full_problem
  type(distributed_matrix_problem) :: problem
  integer :: nlocal(2), max_p, ip
  double precision :: c_full(n, nroot), g_full(n, nroot)
  test_distributed_eigensystemF = 1
  call Solve_Linear_Eigensystem(c_full, g_full, full_problem, nroot, thresh = 1d-10, hermitian = .true.)
  reference = Iterative_Solver_Eigenvalues()
  call Iterative_Solver_Finalize
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot))
  problem%distributed = .true.
  do ip = 1, 2
    max_p = 0
    if (ip .eq. 2) max_p = 6
    c = 0
    g = 0
    if (max_p .gt. 0) then
      call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., max_p = max_p, &
          nq = n, distributed_buffers = .true.)
    else
      call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., &
          nq = n, distributed_buffers = .true.)
    end if
    call Iterative_Solver_Gather(c, full)
    if (.not. Iterative_Solver_Converged() .or. maxval(abs(Iterative_Solver_Eigenvalues() - reference)) .gt. 1d-8 &
        .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8) then
      write (6, *) 'test_distributed_eigensystemF: max_p=', max_p, ' converged ', Iterative_Solver_Converged(), &
          ' eigenvalues ', Iterative_Solver_Eigenvalues(), ' reference ', reference, ' residual ', &
          eigen_residual(full, Iterative_Solver_Eigenvalues())
      test_distributed_eigensystemF = 0
    end if
    call Iterative_Solver_Finalize
  end do
end function test_distributed_eigensystemF

!> A distribution given to the problem in advance, here an uneven one, is the one that the solver uses; the solver
!> leaves it in place, and it gives the problem the local range if the user did not set one
function test_distributed_given_distributionF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_distributed_given_distributionF
  integer, parameter :: nroot = 2
  double precision :: full(n, nroot)
  double precision, allocatable :: c(:, :), g(:, :)
  type(distributed_matrix_problem) :: problem, unset_problem
  integer, allocatable :: borders(:)
  integer :: np, rank, r, nlocal(2)
  test_distributed_given_distributionF = 1
  np = int(mpi_size_global())
  rank = int(mpi_rank_global())
  allocate(borders(np + 1))
  do r = 0, np
    borders(r + 1) = (n * r * r) / (np * np)
  end do
  call problem%set_distribution(borders, distributed = .true.)
  if (problem%nq .ne. n) then
    write (6, *) 'test_distributed_given_distributionF: dimension ', problem%nq, ' expected ', n
    test_distributed_given_distributionF = 0
  end if
  if (any(problem%local_range .ne. [borders(rank + 1), borders(rank + 2)]) .or. .not. problem%distributed) then
    write (6, *) 'test_distributed_given_distributionF: local range ', problem%local_range, ' expected ', &
        borders(rank + 1), borders(rank + 2)
    test_distributed_given_distributionF = 0
  end if
  allocate(c(problem%local_range(2) - problem%local_range(1), nroot), &
      g(problem%local_range(2) - problem%local_range(1), nroot))
  ! nq is not needed, since the problem knows the dimension from its distribution
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., &
      distributed_buffers = .true.)
  call Iterative_Solver_Gather(c, full)
  if (.not. Iterative_Solver_Converged() .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8) then
    write (6, *) 'test_distributed_given_distributionF: not converged or wrong eigenvectors'
    test_distributed_given_distributionF = 0
  end if
  call Iterative_Solver_Finalize
  if (any(problem%local_range .ne. [borders(rank + 1), borders(rank + 2)]) .or. problem%nq .ne. n) &
      test_distributed_given_distributionF = 0
  ! with nothing given in advance, the problem is not left holding the solver's distribution
  unset_problem%distributed = .true.
  deallocate(c, g)
  nlocal = Iterative_Solver_Default_Range(n, mpicomm_global())
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot))
  call Solve_Linear_Eigensystem(c, g, unset_problem, nroot, thresh = 1d-10, hermitian = .true., nq = n, &
      distributed_buffers = .true.)
  call Iterative_Solver_Finalize
  if (any(unset_problem%local_range .ne. [-1, -1]) .or. unset_problem%nq .ne. -1) test_distributed_given_distributionF = 0
  ! the default distribution, given in advance by the dimension, is that of the solver, and needs no nq
  call unset_problem%set_distribution(n, distributed = .true.)
  if (any(unset_problem%local_range .ne. nlocal) .or. unset_problem%nq .ne. n) then
    write (6, *) 'test_distributed_given_distributionF: default distribution ', unset_problem%local_range, &
        ' expected ', nlocal, ' of ', n
    test_distributed_given_distributionF = 0
  end if
  c = 0
  call Solve_Linear_Eigensystem(c, g, unset_problem, nroot, thresh = 1d-10, hermitian = .true., &
      distributed_buffers = .true.)
  call Iterative_Solver_Gather(c, full)
  if (.not. Iterative_Solver_Converged() .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8) then
    write (6, *) 'test_distributed_given_distributionF: default distribution: not converged or wrong eigenvectors'
    test_distributed_given_distributionF = 0
  end if
  call Iterative_Solver_Finalize
  if (any(unset_problem%local_range .ne. nlocal) .or. unset_problem%nq .ne. n) test_distributed_given_distributionF = 0
end function test_distributed_given_distributionF

!> Linear equations with distributed buffers: the right-hand sides come from Problem%RHS, or are passed distributed
!> to the Initialize function
function test_distributed_equationsF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_distributed_equationsF
  integer, parameter :: nroot = 2
  double precision :: full(n, nroot), r(n)
  double precision, allocatable :: c(:, :), g(:, :), rhs(:, :)
  type(distributed_matrix_problem) :: problem
  integer :: nlocal(2), i, j, k, mode
  test_distributed_equationsF = 1
  problem%distributed = .true.
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot), rhs(nlocal(2) - nlocal(1), nroot))
  do k = 1, nroot
    do i = nlocal(1) + 1, nlocal(2)
      rhs(i - nlocal(1), k) = 1d0 / dble(i + k)
    end do
  end do
  do mode = 1, 2
    c = 0
    g = 0
    if (mode .eq. 1) then
      call Solve_Linear_Equations(c, g, problem, thresh = 1d-10, hermitian = .true., nq = n, distributed_buffers = .true.)
    else
      call Iterative_Solver_Linear_Equations_Initialize(n, nroot, rhs, thresh = 1d-10, hermitian = .true., &
          distributed_buffers = .true.)
      call Iterative_Solver_Solve(c, g, problem, .true.)
      call Iterative_Solver_Solution([(i, i = 1, nroot)], c, g, .true.)
    end if
    call Iterative_Solver_Gather(c, full)
    do k = 1, nroot
      do i = 1, n
        r(i) = sum([(matrix_element(i, j) * full(j, k), j = 1, n)]) - 1d0 / dble(i + k)
      end do
      if (norm2(r) .gt. 1d-8) then
        write (6, *) 'test_distributed_equationsF: mode ', mode, ' root ', k, ' residual ', norm2(r)
        test_distributed_equationsF = 0
      end if
    end do
    if (.not. Iterative_Solver_Converged()) test_distributed_equationsF = 0
    call Iterative_Solver_Finalize
  end do
end function test_distributed_equationsF

!> Optimization and non-linear equations with distributed buffers
function test_distributed_nonlinearF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_distributed_nonlinearF
  double precision, allocatable :: c(:, :), g(:, :)
  double precision :: full(n, 1)
  type(distributed_forced_problem) :: problem
  type(forced_problem) :: full_problem
  double precision :: reference_value, c_full(n), g_full(n)
  integer :: nlocal(2), mode
  test_distributed_nonlinearF = 1
  problem%distributed = .true.
  call Solve_Optimization(c_full, g_full, full_problem, thresh = 1d-8)
  reference_value = Iterative_Solver_Value()
  call Iterative_Solver_Finalize
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(c(nlocal(2) - nlocal(1), 1), g(nlocal(2) - nlocal(1), 1))
  do mode = 1, 2
    c = 0
    g = 0
    if (mode .eq. 1) then
      call Solve_Optimization(c(:, 1), g(:, 1), problem, thresh = 1d-8, nq = n, distributed_buffers = .true.)
    else
      call Solve_Nonlinear_Equations(c(:, 1), g(:, 1), problem, thresh = 1d-8, nq = n, distributed_buffers = .true.)
    end if
    call Iterative_Solver_Gather(c, full)
    if (.not. Iterative_Solver_Converged() .or. forced_error(full(:, 1)) .gt. 1d-6 &
        .or. (mode .eq. 1 .and. abs(Iterative_Solver_Value() - reference_value) .gt. 1d-8)) then
      write (6, *) 'test_distributed_nonlinearF: mode ', mode, ' converged ', Iterative_Solver_Converged(), &
          ' stationarity error ', forced_error(full(:, 1))
      test_distributed_nonlinearF = 0
    end if
    call Iterative_Solver_Finalize
  end do
end function test_distributed_nonlinearF

!> Default_Range matches the range that the solver then uses
function test_default_rangeF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n
  implicit none
  integer(c_int) :: test_default_rangeF
  integer :: expected(2), range(2)
  test_default_rangeF = 1
  expected = Iterative_Solver_Default_Range(n)
  range = -1
  call Iterative_Solver_Linear_Eigensystem_Initialize(n, 1, range = range)
  call Iterative_Solver_Finalize
  if (any(range .ne. expected)) test_default_rangeF = 0
  range = -1
  call Iterative_Solver_Linear_Eigensystem_Initialize(n, 1, range = range, distributed_buffers = .true.)
  call Iterative_Solver_Finalize
  if (any(range .ne. expected)) test_default_rangeF = 0
end function test_default_rangeF

!> The Q vectors of every algorithm can be kept in a buffer of the caller, with full and with distributed buffers, and
!> the solutions are those obtained with the Q vectors in files. The buffer is exactly as large as the algorithm
!> needs at the least, and a little larger.
function test_q_bufferF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_q_bufferF
  integer, parameter :: nroot = 2
  double precision :: reference(nroot), full(n, nroot), c_full(n, nroot), g_full(n, nroot), r(n), reference_value
  double precision :: cf(n), gf(n)
  double precision, allocatable :: c(:, :), g(:, :), q(:, :)
  type(matrix_problem) :: problem
  type(counting_problem) :: equations
  type(distributed_matrix_problem) :: distributed_problem
  type(forced_problem) :: forced
  integer :: nlocal(2), nslots, extra, mode, algorithm, i, j, k
  character(len = 8) :: algorithms(2) = [character(len = 8) :: 'Davidson', 'PCG']
  test_q_bufferF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  call Solve_Linear_Eigensystem(c_full, g_full, problem, nroot, thresh = 1d-10, hermitian = .true.)
  reference = Iterative_Solver_Eigenvalues()
  call Iterative_Solver_Finalize
  call Solve_Optimization(cf, gf, forced, thresh = 1d-9)
  reference_value = Iterative_Solver_Value()
  call Iterative_Solver_Finalize
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot))
  distributed_problem%distributed = .true.
  do extra = 0, 7, 7
    ! eigensystem: six slots for each root are needed, besides two for each vector of the Q space
    nslots = 6 * nroot + extra
    allocate(q(nlocal(2) - nlocal(1), nslots))
    do mode = 1, 2
      if (mode .eq. 1) then
        call Solve_Linear_Eigensystem(c_full, g_full, problem, nroot, thresh = 1d-10, hermitian = .true., q_buffer = q)
        full = c_full
      else
        call Solve_Linear_Eigensystem(c, g, distributed_problem, nroot, thresh = 1d-10, hermitian = .true., &
            nq = n, distributed_buffers = .true., q_buffer = q)
        call Iterative_Solver_Gather(c, full)
      end if
      if (.not. Iterative_Solver_Converged() .or. maxval(abs(Iterative_Solver_Eigenvalues() - reference)) .gt. 1d-8 &
          .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8 &
          .or. Iterative_Solver_Q_Slots_Used() .gt. nslots .or. Iterative_Solver_Q_Slots_Used() .lt. 1) then
        write (6, *) 'test_q_bufferF: eigensystem, mode ', mode, ' slots ', nslots, ' used ', &
            Iterative_Solver_Q_Slots_Used(), ' converged ', Iterative_Solver_Converged()
        test_q_bufferF = 0
      end if
      call Iterative_Solver_Finalize
    end do
    deallocate(q)
    ! linear equations: Davidson needs seven slots for each right-hand side, and PCG three
    do algorithm = 1, 2
      if (algorithm .eq. 1) then
        nslots = 7 * nroot + extra
      else
        nslots = 3 * nroot + extra
      end if
      allocate(q(nlocal(2) - nlocal(1), nslots))
      do mode = 1, 2
        if (mode .eq. 1) then
          call Solve_Linear_Equations(c_full, g_full, equations, thresh = 1d-10, hermitian = .true., &
              algorithm = trim(algorithms(algorithm)), q_buffer = q)
          full = c_full
        else
          call Solve_Linear_Equations(c, g, distributed_problem, thresh = 1d-10, hermitian = .true., &
              algorithm = trim(algorithms(algorithm)), nq = n, distributed_buffers = .true., q_buffer = q)
          call Iterative_Solver_Gather(c, full)
        end if
        do k = 1, nroot
          do i = 1, n
            r(i) = sum([(matrix_element(i, j) * full(j, k), j = 1, n)]) - 1d0 / dble(i + k)
          end do
          if (norm2(r) .gt. 1d-8) then
            write (6, *) 'test_q_bufferF: ', trim(algorithms(algorithm)), ' mode ', mode, ' root ', k, ' residual ', norm2(r)
            test_q_bufferF = 0
          end if
        end do
        if (.not. Iterative_Solver_Converged() .or. Iterative_Solver_Q_Slots_Used() .gt. nslots &
            .or. (algorithm .eq. 2 .and. Iterative_Solver_Q_Slots_Used() .ne. 3 * nroot)) then
          write (6, *) 'test_q_bufferF: ', trim(algorithms(algorithm)), ' mode ', mode, ' slots ', nslots, ' used ', &
              Iterative_Solver_Q_Slots_Used(), ' converged ', Iterative_Solver_Converged()
          test_q_bufferF = 0
        end if
        call Iterative_Solver_Finalize
      end do
      deallocate(q)
    end do
  end do
  ! optimization and non-linear equations: two slots for each vector of the Q space, of which there must be one
  do nslots = 2, 8, 6
    allocate(q(nlocal(2) - nlocal(1), nslots))
    call Solve_Optimization(cf, gf, forced, thresh = 1d-9, q_buffer = q)
    if (.not. Iterative_Solver_Converged() .or. abs(Iterative_Solver_Value() - reference_value) .gt. 1d-8 &
        .or. Iterative_Solver_Q_Slots_Used() .gt. nslots) then
      write (6, *) 'test_q_bufferF: optimization, slots ', nslots, ' used ', Iterative_Solver_Q_Slots_Used(), &
          ' converged ', Iterative_Solver_Converged()
      test_q_bufferF = 0
    end if
    call Iterative_Solver_Finalize
    call Solve_Nonlinear_Equations(cf, gf, forced, thresh = 1d-9, q_buffer = q)
    if (.not. Iterative_Solver_Converged() .or. forced_error(cf) .gt. 1d-6 .or. Iterative_Solver_Q_Slots_Used() .gt. nslots) then
      write (6, *) 'test_q_bufferF: non-linear equations, slots ', nslots, ' used ', Iterative_Solver_Q_Slots_Used(), &
          ' converged ', Iterative_Solver_Converged()
      test_q_bufferF = 0
    end if
    call Iterative_Solver_Finalize
    deallocate(q)
  end do
end function test_q_bufferF

!> A distribution that gives the processes different amounts of each vector, with the Q vectors in a buffer, which has to
!> be dimensioned for the local range
function test_q_buffer_given_distributionF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_q_buffer_given_distributionF
  integer, parameter :: nroot = 2
  double precision :: reference(nroot), full(n, nroot), c_full(n, nroot), g_full(n, nroot)
  double precision, allocatable :: c(:, :), g(:, :), q(:, :)
  type(matrix_problem) :: full_problem
  type(distributed_matrix_problem) :: problem
  integer, allocatable :: borders(:)
  integer :: np, r
  test_q_buffer_given_distributionF = 1
  call Solve_Linear_Eigensystem(c_full, g_full, full_problem, nroot, thresh = 1d-10, hermitian = .true.)
  reference = Iterative_Solver_Eigenvalues()
  call Iterative_Solver_Finalize
  np = int(mpi_size_global())
  allocate(borders(np + 1))
  do r = 0, np
    borders(r + 1) = (n * r * r) / (np * np)
  end do
  call problem%set_distribution(borders, distributed = .true.)
  allocate(c(problem%local_range(2) - problem%local_range(1), nroot), g(problem%local_range(2) - problem%local_range(1), nroot), &
      q(problem%local_range(2) - problem%local_range(1), 6 * nroot + 4))
  call Solve_Linear_Eigensystem(c, g, problem, nroot, thresh = 1d-10, hermitian = .true., nq = n, &
      distributed_buffers = .true., q_buffer = q)
  call Iterative_Solver_Gather(c, full)
  if (.not. Iterative_Solver_Converged() .or. maxval(abs(Iterative_Solver_Eigenvalues() - reference)) .gt. 1d-8 &
      .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8) then
    write (6, *) 'test_q_buffer_given_distributionF: converged ', Iterative_Solver_Converged(), ' eigenvalues ', &
        Iterative_Solver_Eigenvalues(), ' reference ', reference
    test_q_buffer_given_distributionF = 0
  end if
  call Iterative_Solver_Finalize
end function test_q_buffer_given_distributionF

!> The Q vectors in mapped files give the same results as those in files, for the eigensystem and the linear
!> equations solvers, in full and in distributed buffers
function test_q_mappedF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_q_mappedF
  integer, parameter :: nroot = 2
  double precision :: reference(nroot), full(n, nroot), c_full(n, nroot), g_full(n, nroot), r(n)
  double precision, allocatable :: c(:, :), g(:, :)
  type(matrix_problem) :: problem
  type(counting_problem) :: equations
  type(distributed_matrix_problem) :: distributed_problem
  integer :: nlocal(2), mode, algorithm, i, j, k
  character(len = 8) :: algorithms(2) = [character(len = 8) :: 'Davidson', 'PCG']
  test_q_mappedF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  call Solve_Linear_Eigensystem(c_full, g_full, problem, nroot, thresh = 1d-10, hermitian = .true.)
  reference = Iterative_Solver_Eigenvalues()
  call Iterative_Solver_Finalize
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot))
  distributed_problem%distributed = .true.
  do mode = 1, 2
    if (mode .eq. 1) then
      call Solve_Linear_Eigensystem(c_full, g_full, problem, nroot, thresh = 1d-10, hermitian = .true., q_mapped = .true.)
      full = c_full
    else
      call Solve_Linear_Eigensystem(c, g, distributed_problem, nroot, thresh = 1d-10, hermitian = .true., &
          nq = n, distributed_buffers = .true., q_mapped = .true.)
      call Iterative_Solver_Gather(c, full)
    end if
    if (.not. Iterative_Solver_Converged() .or. maxval(abs(Iterative_Solver_Eigenvalues() - reference)) .gt. 1d-8 &
        .or. eigen_residual(full, Iterative_Solver_Eigenvalues()) .gt. 1d-8 .or. Iterative_Solver_Q_Slots_Used() .ne. 0) then
      write (6, *) 'test_q_mappedF: eigensystem, mode ', mode, ' converged ', Iterative_Solver_Converged()
      test_q_mappedF = 0
    end if
    call Iterative_Solver_Finalize
  end do
  do algorithm = 1, 2
    do mode = 1, 2
      if (mode .eq. 1) then
        call Solve_Linear_Equations(c_full, g_full, equations, thresh = 1d-10, hermitian = .true., &
            algorithm = trim(algorithms(algorithm)), q_mapped = .true.)
        full = c_full
      else
        call Solve_Linear_Equations(c, g, distributed_problem, thresh = 1d-10, hermitian = .true., &
            algorithm = trim(algorithms(algorithm)), nq = n, distributed_buffers = .true., q_mapped = .true.)
        call Iterative_Solver_Gather(c, full)
      end if
      do k = 1, nroot
        do i = 1, n
          r(i) = sum([(matrix_element(i, j) * full(j, k), j = 1, n)]) - 1d0 / dble(i + k)
        end do
        if (norm2(r) .gt. 1d-8) then
          write (6, *) 'test_q_mappedF: ', trim(algorithms(algorithm)), ' mode ', mode, ' root ', k, ' residual ', norm2(r)
          test_q_mappedF = 0
        end if
      end do
      if (.not. Iterative_Solver_Converged()) then
        write (6, *) 'test_q_mappedF: ', trim(algorithms(algorithm)), ' mode ', mode, ' not converged'
        test_q_mappedF = 0
      end if
      call Iterative_Solver_Finalize
    end do
  end do
end function test_q_mappedF

!> PCG without diagonals() keeps its search directions in the parameters, so needs two slots for each equation, in full
!> and in distributed buffers
function test_q_buffer_leanF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems
  implicit none
  integer(c_int) :: test_q_buffer_leanF
  integer, parameter :: nroot = 2
  double precision :: full(n, nroot), c_full(n, nroot), g_full(n, nroot), r(n)
  double precision, allocatable :: c(:, :), g(:, :), q(:, :)
  type(lean_problem) :: problem
  type(distributed_lean_problem) :: distributed_problem
  integer :: nlocal(2), nslots, extra, mode, i, j, k
  test_q_buffer_leanF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(c(nlocal(2) - nlocal(1), nroot), g(nlocal(2) - nlocal(1), nroot))
  distributed_problem%distributed = .true.
  do extra = 0, 5, 5
    nslots = 2 * nroot + extra
    allocate(q(nlocal(2) - nlocal(1), nslots))
    do mode = 1, 2
      ! no diagonals, so no generated initial guess: start from unit vectors
      c_full = 0
      c = 0
      do k = 1, nroot
        c_full(k, k) = 1
        if (k .gt. nlocal(1) .and. k .le. nlocal(2)) c(k - nlocal(1), k) = 1
      end do
      if (mode .eq. 1) then
        call Solve_Linear_Equations(c_full, g_full, problem, thresh = 1d-10, hermitian = .true., algorithm = 'PCG', &
            generate_initial_guess = .false., q_buffer = q)
        full = c_full
      else
        call Solve_Linear_Equations(c, g, distributed_problem, thresh = 1d-10, hermitian = .true., algorithm = 'PCG', &
            generate_initial_guess = .false., nq = n, distributed_buffers = .true., q_buffer = q)
        call Iterative_Solver_Gather(c, full)
      end if
      do k = 1, nroot
        do i = 1, n
          r(i) = sum([(matrix_element(i, j) * full(j, k), j = 1, n)]) - 1d0 / dble(i + k)
        end do
        if (norm2(r) .gt. 1d-8) then
          write (6, *) 'test_q_buffer_leanF: mode ', mode, ' root ', k, ' residual ', norm2(r)
          test_q_buffer_leanF = 0
        end if
      end do
      if (.not. Iterative_Solver_Converged() .or. Iterative_Solver_Q_Slots_Used() .ne. 2 * nroot) then
        write (6, *) 'test_q_buffer_leanF: mode ', mode, ' slots ', nslots, ' used ', Iterative_Solver_Q_Slots_Used(), &
            ' converged ', Iterative_Solver_Converged()
        test_q_buffer_leanF = 0
      end if
      call Iterative_Solver_Finalize
    end do
    deallocate(q)
  end do
end function test_q_buffer_leanF

!> Leaves a solver alive, as a program that stops with an error does
function test_live_solverF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n
  implicit none
  integer(c_int) :: test_live_solverF
  test_live_solverF = 1
  call Iterative_Solver_Linear_Eigensystem_Initialize(n, 2)
end function test_live_solverF

!> Each of these is a misuse that has to stop with a message; they are run in a process of their own
function test_buffer_too_small_fullF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_buffer_too_small_fullF
  double precision :: c(n - 1, 2), g(n - 1, 2)
  type(matrix_problem) :: problem
  test_buffer_too_small_fullF = 1
  call Solve_Linear_Eigensystem(c, g, problem, 2, nq = n)
end function test_buffer_too_small_fullF

function test_buffer_too_small_distributedF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, distributed_matrix_problem
  implicit none
  integer(c_int) :: test_buffer_too_small_distributedF
  double precision, allocatable :: c(:, :), g(:, :)
  type(distributed_matrix_problem) :: problem
  integer :: nlocal(2)
  test_buffer_too_small_distributedF = 1
  problem%distributed = .true.
  nlocal = Iterative_Solver_Default_Range(n)
  ! one element short on every process
  allocate(c(nlocal(2) - nlocal(1) - 1, 2), g(nlocal(2) - nlocal(1) - 1, 2))
  call Solve_Linear_Eigensystem(c, g, problem, 2, nq = n, distributed_buffers = .true.)
end function test_buffer_too_small_distributedF

function test_problem_distribution_mismatchF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_problem_distribution_mismatchF
  double precision, allocatable :: c(:, :), g(:, :)
  type(matrix_problem) :: problem ! does not declare distributed buffers
  integer :: nlocal(2)
  test_problem_distribution_mismatchF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(c(nlocal(2) - nlocal(1), 2), g(nlocal(2) - nlocal(1), 2))
  call Solve_Linear_Eigensystem(c, g, problem, 2, nq = n, distributed_buffers = .true.)
end function test_problem_distribution_mismatchF

!> One slot too few for an eigensystem
function test_q_buffer_too_few_slotsF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_q_buffer_too_few_slotsF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot)
  double precision, allocatable :: q(:, :)
  type(matrix_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_too_few_slotsF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1), 6 * nroot - 1))
  call Solve_Linear_Eigensystem(c, g, problem, nroot, hermitian = .true., q_buffer = q)
end function test_q_buffer_too_few_slotsF

!> One slot too few for PCG
function test_q_buffer_too_few_slots_pcgF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, counting_problem
  implicit none
  integer(c_int) :: test_q_buffer_too_few_slots_pcgF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot)
  double precision, allocatable :: q(:, :)
  type(counting_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_too_few_slots_pcgF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1), 3 * nroot - 1))
  call Solve_Linear_Equations(c, g, problem, hermitian = .true., algorithm = 'PCG', q_buffer = q)
end function test_q_buffer_too_few_slots_pcgF

!> A buffer whose first dimension is not the size of this process's range
function test_q_buffer_wrong_shapeF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_q_buffer_wrong_shapeF
  double precision :: c(n, 2), g(n, 2)
  double precision, allocatable :: q(:, :)
  type(matrix_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_wrong_shapeF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1) + 1, 40))
  call Solve_Linear_Eigensystem(c, g, problem, 2, hermitian = .true., q_buffer = q)
end function test_q_buffer_wrong_shapeF

!> A buffer and mapped files are alternatives
function test_q_buffer_and_mappedF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_q_buffer_and_mappedF
  double precision :: c(n, 2), g(n, 2)
  double precision, allocatable :: q(:, :)
  type(matrix_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_and_mappedF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1), 40))
  call Solve_Linear_Eigensystem(c, g, problem, 2, hermitian = .true., q_buffer = q, q_mapped = .true.)
end function test_q_buffer_and_mappedF

!> An algorithm whose use of Q vectors is not bounded runs out of slots
function test_q_buffer_exhaustedF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, matrix_problem
  implicit none
  integer(c_int) :: test_q_buffer_exhaustedF
  double precision :: c(n, 1), g(n, 1)
  double precision, allocatable :: q(:, :)
  type(matrix_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_exhaustedF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1), 4))
  call Solve_Linear_Eigensystem(c, g, problem, 1, thresh = 1d-14, hermitian = .true., algorithm = 'RSPT', q_buffer = q)
end function test_q_buffer_exhaustedF

!> One slot too few for PCG without diagonals(), which needs two for each equation
function test_q_buffer_too_few_slots_leanF() bind(C)
  use iso_c_binding
  use Iterative_Solver
  use fortran_interface_test_problems, only : n, lean_problem
  implicit none
  integer(c_int) :: test_q_buffer_too_few_slots_leanF
  integer, parameter :: nroot = 2
  double precision :: c(n, nroot), g(n, nroot)
  double precision, allocatable :: q(:, :)
  type(lean_problem) :: problem
  integer :: nlocal(2)
  test_q_buffer_too_few_slots_leanF = 1
  nlocal = Iterative_Solver_Default_Range(n)
  allocate(q(nlocal(2) - nlocal(1), 2 * nroot - 1))
  c = 0
  c(1, 1) = 1
  c(2, 2) = 1
  call Solve_Linear_Equations(c, g, problem, hermitian = .true., algorithm = 'PCG', generate_initial_guess = .false., &
      q_buffer = q)
end function test_q_buffer_too_few_slots_leanF
