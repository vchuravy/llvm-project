! Check that a directive of a plugin loaded with `flang -fc1 -load` for the
! loop that follows it is lowered onto the loop: its fir.do_loop or
! scf.while, or, for an unstructured loop, the branch back to its header. The
! example plugin attaches its own `example.checkpoint` attribute there.

! REQUIRES: plugins, examples
! XFAIL: system-aix
! UNSUPPORTED: system-windows

! RUN: rm -rf %t && mkdir -p %t
! RUN: %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -emit-hlfir -module-dir %t -o - %s | FileCheck %s
! RUN: %flang_fc1 -load %llvmshlibdir/flangDirectivesPlugin%pluginext \
! RUN:   -mllvm -lower-do-while-to-scf-while -emit-hlfir -module-dir %t -o - %s \
! RUN:   | FileCheck %s --check-prefix=SCF

module m_loop
  real :: u(10)
  common /blk/ w
  real :: w
contains
  subroutine iterate(n, v)
    integer :: n, i
    real :: v(n)
    real, allocatable :: a(:)
    logical :: done
    allocate(a(n))
    !dir$ example checkpoint(u, v, snapshots=10, scheme="revolve")
    do i = 1, 100
      u = u * 0.5
    end do
    !$example checkpoint(a, /blk/, memory=.5)
    do while (.not. done)
      done = .true.
    end do
    !dir$ example checkpoint(w)
    do i = 1, n
      if (u(i) < 0) exit
      u(i) = u(i) - 1
    end do
    !dir$ example checkpoint(v, snapshots=3)
    do
      v = v * 0.5
      if (v(1) < 1) exit
    end do
  end
end

! The structured DO: on its fir.do_loop. A module variable is a reference to
! its global, another variable the unique name of its declaration.
! CHECK-LABEL: func.func @_QMm_loopPiterate(
! CHECK:         fir.do_loop {{.*}} attributes {example.checkpoint = {scheme = "revolve", snapshots = 10 : i64, variables = [@_QMm_loopEu, "_QMm_loopFiterateEv"]}}
! An unstructured DO WHILE: on the branch back to its header.
! CHECK:       ^[[WHILE:bb[0-9]+]]:
! CHECK:         cf.cond_br %{{.*}}, ^[[WBODY:bb[0-9]+]], ^
! CHECK:       ^[[WBODY]]:
! CHECK:         cf.br ^[[WHILE]] {example.checkpoint = {memory = 5.000000e-01 : f32, variables = ["_QMm_loopFiterateEa", @blk_]}}
! A DO with an EXIT, unstructured: the same, and a COMMON member is named by
! its declaration.
! CHECK:         cf.br ^{{.*}} {example.checkpoint = {variables = ["_QMm_loopEw"]}}
! A DO without loop control.
! CHECK:         cf.br ^{{.*}} {example.checkpoint = {snapshots = 3 : i64, variables = ["_QMm_loopFiterateEv"]}}

! A structured DO WHILE lowered to scf.while: on the scf.while.
! SCF-LABEL: func.func @_QMm_loopPiterate(
! SCF:         scf.while : () -> () {
! SCF:         } attributes {example.checkpoint = {memory = 5.000000e-01 : f32, variables = ["_QMm_loopFiterateEa", @blk_]}}
