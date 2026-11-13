! Check that the directives of a plugin loaded with `flang -fc1 -load` are
! attached to the operations of what they apply to.

! REQUIRES: plugins, examples
! XFAIL: system-aix
! UNSUPPORTED: system-windows

! RUN: rm -rf %t && mkdir -p %t
! RUN: %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -emit-hlfir -module-dir %t -o - %s | FileCheck %s

module m
  real :: x, y
  common /blk/ z
  real :: z
  integer, parameter :: base = 40
  interface gen
    module procedure gen_i, gen_r
  end interface

  ! A directive in a module names what it applies to; the syntax of TRACK is
  ! the plugin's own.
  !dir$ example track x => y
  !$example track /blk/
  !dir$ example note(y, text="a variable")
  ! A generic interface stands for each of its specific procedures.
  !dir$ example note(gen, text="generic")
contains
  subroutine gen_i(i)
    integer :: i
  end
  subroutine gen_r(r)
    real :: r
  end

  subroutine on_call
  end

  ! In a subprogram, the subject is the subprogram unless named. Constants
  ! are folded.
  subroutine s
    !dir$ example callback(handler=on_call, priority=base + 2, tag="s")
  end

  ! A function's own name, without a RESULT clause, is the function.
  function f()
    real :: f
    !DIR$ EXAMPLE CALLBACK(f, HANDLER=on_call)
    f = 0.
  end

  ! The plugin's sentinel, with a continuation line.
  subroutine sentinel
    !$example callback(handler=on_call, &
    !$example tag="sentinel")
  end
end

! A procedure the unit does not define or call.
subroutine t
  interface
    subroutine ext
    end
  end interface
  !dir$ example callback(ext, handler=t)
end

! CHECK-DAG: fir.global @_QMmEx {example.directives = [{args = {by = @_QMmEy}, keyword = "track"}]}
! CHECK-DAG: fir.global @_QMmEy {example.directives = [{args = {text = "a variable"}, keyword = "note"}]}
! CHECK-DAG: fir.global common @blk_({{.*}}) <{{.*}}> {example.directives = [{args = {}, keyword = "track"}]}
! CHECK-DAG: func.func @_QMmPs() attributes {example.directives = [{args = {handler = @_QMmPon_call, priority = 42 : i64, tag = "s"}, keyword = "callback"}]}
! CHECK-DAG: func.func @_QMmPgen_i({{.*}}) attributes {example.directives = [{args = {text = "generic"}, keyword = "note"}]}
! CHECK-DAG: func.func @_QMmPgen_r({{.*}}) attributes {example.directives = [{args = {text = "generic"}, keyword = "note"}]}
! CHECK-DAG: func.func @_QMmPf() -> f32 attributes {example.directives = [{args = {handler = @_QMmPon_call}, keyword = "callback"}]}
! CHECK-DAG: func.func @_QMmPsentinel() attributes {example.directives = [{args = {handler = @_QMmPon_call, tag = "sentinel"}, keyword = "callback"}]}
! CHECK-DAG: func.func private @_QPext() attributes {example.directives = [{args = {handler = @_QPt}, keyword = "callback"}]}
