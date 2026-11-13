! Check the errors in the directives of a plugin loaded with `flang -fc1 -load`
! for the loop that follows them. (Syntax errors, which the plugin reports,
! are in plugin-directives-parse.f90: they stop compilation before semantics.)

! REQUIRES: plugins, examples
! XFAIL: system-aix
! UNSUPPORTED: system-windows

! RUN: not %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -fsyntax-only %s 2>&1 | FileCheck %s

subroutine s(x)
  real :: x
  integer :: i
  ! CHECK: error: 's' is not a variable
  !dir$ example checkpoint(s)
  do i = 1, 2
  end do
  ! CHECK: error: Must be an integer constant
  !dir$ example checkpoint(x, snapshots=1.5)
  do i = 1, 2
  end do
  !dir$ example checkpoint(x)
  x = 1.
end
