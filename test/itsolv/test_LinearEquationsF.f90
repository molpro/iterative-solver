function test_LinearEquationsF(matrix, rhs, n, np, nroot, hermitian, augmented_hessian, pcg) BIND(C)
  use iso_c_binding
  use Iterative_Solver
  implicit none
  integer(c_int) test_LinearEquationsF
  integer(c_size_t), intent(in), value :: n, np, nroot
  integer(c_int), intent(in), value :: hermitian
  integer(c_int), intent(in), value :: pcg !< nonzero to use the preconditioned conjugate-gradient algorithm
  double precision, intent(in), dimension(n, n), target :: matrix
  double precision, intent(in), dimension(n, nroot), target :: rhs
  double precision, intent(in), value :: augmented_hessian
  double precision, dimension(n, nroot) :: c, g
  double precision :: error
  integer :: nwork, i, j, k, iterations
  double precision, dimension(nroot) :: reported, calculated
  integer, dimension(nroot) :: guess
  double precision :: guess_value
  double precision, parameter :: thresh = 1d-10
  character(len = :), allocatable :: algorithm

  if (np .gt. 0) return
  if (pcg .ne. 0) then
    algorithm = 'PCG'
  else
    algorithm = 'Davidson'
  end if
  !  write (6, *) 'test_linearEquationsF ', hermitian, n, nroot
  !    write (6, *) 'matrix'
  !    do i = 1, n
  !      write (6, *) matrix(:, i)
  !    end do
  !    write (6, *) 'rhs'
  !    do i = 1, nroot
  !      write (6, *) rhs(:, i)
  !    end do
  !  call flush(6)
  !  options->convergence_threshold = 1.0e-8;
  !  //    options->norm_thresh = 1.0e-14;
  !  //    options->svd_thresh = 1.0e-10;
  !  options->max_size_qspace = std::max(std::min(n, 6 * nroot), std::min(n, std::min(1000, 6 * nroot)) - np);
  !  options->reset_D = 8;
  call Iterative_Solver_Linear_Equations_Initialize(int(n), int(nroot), rhs, augmented_hessian = augmented_hessian, &
      hermitian = hermitian.ne.0, &
      thresh = thresh, thresh_value = 1d50, algorithm = algorithm)
  nwork = nroot
  c = 0
  do k = 1, nroot
    do i = k, n
      c(i, k) = -rhs(i, k) / matrix(i, i)
    end do
  end do
  !  write (6, *) 'guess'
  !  do i = 1, nroot
  !    write (6, *) c(:, i)
  !  end do
  do i = 1, 1000
    g = matmul(matrix, c)
    nwork = Iterative_Solver_Add_Vector(c, g);
    !    write (6, *) 'nwork after add_vector ', nwork
    if (nwork.le.0) exit
    do k = 1, nwork
      do j = 1, n
        g(j, k) = g(j, k) / matrix(j, j)
      end do
    end do
    nwork = Iterative_Solver_End_Iteration(c, g);
    !    write (6, *) 'nwork after end_iteration ', nwork, Iterative_Solver_Errors(); call flush(6)
    if (nwork.le.0) exit
  end do
  iterations = i
  call Iterative_Solver_Solution([(i, i = 1, nroot)], c, g)
  error = 0
  do i = 1, nroot
    !    write (6, *) 'solution ', i, c(:, i)
    !    write (6, *) 'reported residual ', i, g(:, i)
    reported(i) = sqrt(dot_product(g(:, i), g(:, i)))
    error = max(error, reported(i))
    !    write (6, *) 'reported residual length ', sqrt(dot_product(g(:, i), g(:, i)))
    if (.true.) then ! TODO really check this, as sometimes it differs
      g(:, i) = matmul(matrix, c(:, i)) - rhs(:, i)
!      write (6, *) 'calculated residual ', i, g(:, i)
      calculated(i) = sqrt(dot_product(g(:, i), g(:, i)))
      ! the solver scales its residual by |rhs|, so compare the recalculated residual on the same scale
      error = max(error, calculated(i) / sqrt(dot_product(rhs(:, i), rhs(:, i))))
!      write (6, *) 'calculated residual length ', sqrt(dot_product(g(:, i), g(:, i)))
    end if
  end do
  test_LinearEquationsF = 1
  if (error.gt.1d-6) then
    write (6, *) 'test_linearEquationsF has failed ', error
    ! diagnostics for issue #637: is the solver's own residual small while the recalculated one is not?
    write (6, *) '  n=', n, ' nroot=', nroot, ' iterations=', iterations, ' (limit 1000) last nwork=', nwork, &
        ' converged=', Iterative_Solver_Converged()
    write (6, *) '  solver errors       ', Iterative_Solver_Errors()
    do i = 1, int(nroot)
      write (6, '(A,I3,3(A,ES10.3))') '   root', i, ': reported residual', reported(i), ', recalculated residual', &
          calculated(i), ', |rhs|', sqrt(dot_product(rhs(:, i), rhs(:, i)))
    end do
    test_LinearEquationsF = 0
  end if
  call Iterative_Solver_Finalize
  call simplified_solver
  return
contains
  subroutine simplified_solver
    use Iterative_Solver_Matrix_Problem, only : Matrix_Problem
    type(Matrix_Problem) :: prob
    call prob%attach(matrix, rhs)
    call Solve_Linear_Equations(c, g, prob, augmented_hessian = augmented_hessian, &
        hermitian = hermitian.ne.0, &
        thresh = thresh, thresh_value = 1d50, verbosity=2, algorithm = algorithm)
    if (.not. Iterative_Solver_Converged()) then
      error stop  '!!! failure !!!'
    end if
    call Iterative_Solver_Finalize
  end subroutine simplified_solver
end function test_LinearEquationsF
!> Solves with the exact solution as the initial guess, which must be used as given: the solvers then converge
!> within two iterations
function test_LinearEquationsGuessF(matrix, rhs, solution, n, nroot) BIND(C)
  use iso_c_binding
  use Iterative_Solver
  use Iterative_Solver_Matrix_Problem, only : Matrix_Problem
  implicit none
  integer(c_int) test_LinearEquationsGuessF
  integer(c_size_t), intent(in), value :: n, nroot
  double precision, intent(in), dimension(n, n), target :: matrix
  double precision, intent(in), dimension(n, nroot), target :: rhs
  double precision, intent(in), dimension(n, nroot) :: solution
  double precision, dimension(n, nroot) :: c, g
  character(len = 8), dimension(2), parameter :: algorithms = [character(len = 8) :: 'Davidson', 'PCG']
  type(Matrix_Problem) :: prob
  integer :: ialg
  test_LinearEquationsGuessF = 1
  do ialg = 1, size(algorithms)
    c = solution
    call prob%attach(matrix, rhs)
    call Solve_Linear_Equations(c, g, prob, generate_initial_guess = .false., hermitian = .true., thresh = 1d-10, &
        algorithm = trim(algorithms(ialg)))
    if (.not. Iterative_Solver_Converged() .or. Iterative_Solver_Iterations .gt. 2 &
        .or. maxval(abs(c - solution)) .gt. 1d-9) then
      write (6, *) 'test_LinearEquationsGuessF has failed for ', trim(algorithms(ialg)), ': converged ', &
          Iterative_Solver_Converged(), ', iterations ', Iterative_Solver_Iterations
      test_LinearEquationsGuessF = 0
    end if
    call Iterative_Solver_Finalize
  end do
end function test_LinearEquationsGuessF
