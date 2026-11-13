! Check that the plugin, loaded with `flang -fc1 -load`, parses the text after
! its prefix: its errors are reported where it says, values it returns are
! parsed by flang as the kind it asks for, and nothing is an ignored
! directive.

! REQUIRES: plugins, examples
! XFAIL: system-aix
! UNSUPPORTED: system-windows

! RUN: not %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -fsyntax-only %s 2>&1 | FileCheck %s
! RUN: rm -rf %t && mkdir -p %t
! RUN: %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -fdebug-unparse -module-dir %t %S/Inputs/plugin-directives-unparse.f90 \
! RUN:   | FileCheck %s --check-prefix=UNPARSE --ignore-case

! The canonical form, also for the plugin's own syntax, after semantics
! folded the constants.
! UNPARSE: !DIR$ example track(x, by=y)
! UNPARSE: !DIR$ example callback(handler=s, priority=3_4)

subroutine s
  real :: x
  ! CHECK: [[@LINE+1]]:17: error: unknown directive 'nothing'
  !dir$ example nothing
  ! CHECK: [[@LINE+1]]:29: error: 'frob' is not an argument of 'callback'
  !dir$ example callback(s, frob=1)
  ! CHECK: [[@LINE+1]]:37: error: malformed argument list
  !dir$ example callback(handler=s) trailing
  ! CHECK: [[@LINE+1]]:17: error: 'callback' requires argument 'handler'
  !dir$ example callback(priority=1)
  ! CHECK: [[@LINE+1]]:25: error: expected '=> variable'
  !dir$ example track x y
  ! CHECK: [[@LINE+1]]:46: error: expected a constant expression
  !dir$ example callback(handler=s, priority=*)
  ! CHECK: [[@LINE+1]]:17: error: 'checkpoint' takes 1 to 64 positional argument(s)
  !dir$ example checkpoint(snapshots=4)
  ! CHECK: [[@LINE+1]]:43: error: a positional argument must come before the keyword arguments
  !dir$ example checkpoint(x, memory=1.0, x)
  ! CHECK-NOT: Unrecognized compiler directive
end
