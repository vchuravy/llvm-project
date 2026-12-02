; Check that the full-unroll cost analysis folds a select whose condition
; becomes known in each unrolled iteration. Here the select clamps the
; induction variable, so every iteration computes a constant and the
; arithmetic that follows is free after unrolling.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=30 -unroll-max-percent-threshold-boost=400 | FileCheck %s

; CHECK-LABEL: @select_index(
; CHECK-NOT:     select
; CHECK-COUNT-8: store i64
; CHECK-NOT:     store i64
; CHECK:         ret void

define void @select_index(ptr %out, i64 %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %small = icmp ult i64 %i, 3
  %k = select i1 %small, i64 %i, i64 3
  %k2 = mul i64 %k, %k
  %k3 = mul i64 %k2, 7
  %k4 = add i64 %k3, 11
  %k5 = xor i64 %k4, 5
  %v = add i64 %k5, %x
  %p = getelementptr i64, ptr %out, i64 %i
  store i64 %v, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 8
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
