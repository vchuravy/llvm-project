; Check the full-unroll cost analysis of loop nests. The outer loop of the
; triangular nest below runs 5 times, and the inner loop runs i-1 times. Once
; the outer loop is unrolled, every inner trip count and every shared-memory
; offset is a constant, so most of the address arithmetic and all of the inner
; loop control fold away.

; The unrolled size of the outer loop exceeds the threshold, so it is only
; unrolled if the nest analysis credits the simplifications.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=400 | FileCheck %s --check-prefix=NEST
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-max-percent-threshold-boost=400 | FileCheck %s --check-prefix=NONEST
; The simulation of the inner loops is limited by the per-loop iteration count.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=400 -unroll-max-iteration-count-to-analyze=3 | FileCheck %s --check-prefix=NONEST
; ... and by the total number of simulated instructions.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=400 -unroll-max-nest-insts-to-analyze=50 | FileCheck %s --check-prefix=NONEST
; Without the boost, the simplifications are not enough.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=100 | FileCheck %s --check-prefix=NONEST
; The function pass does not revisit the inner loops that full unrolling
; clones, so it does not use the nest analysis.
; RUN: opt < %s -S -passes=loop-unroll -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=400 -unroll-allow-partial=false -unroll-runtime=false | FileCheck %s --check-prefix=NONEST

; After the outer loop is unrolled, the inner loops become top-level loops with
; constant trip counts, and the unroller fully unrolls them as well.
; RUN: opt < %s -S -passes='loop(loop-unroll-full)' -unroll-threshold=50 -unroll-analyze-loop-nests -unroll-max-percent-threshold-boost=400 | FileCheck %s --check-prefix=FULL

@shmem = internal addrspace(3) global [25 x float] poison, align 4

; NEST-LABEL: @triangular(
; NEST-NOT:     %i = phi
; NEST:         ret void
; NONEST-LABEL: @triangular(
; NONEST:       outer:
; NONEST:       br i1 %{{.*}}, label %exit, label %outer
; FULL-LABEL:   @triangular(
; FULL-COUNT-5: fdiv float
; FULL-NOT:     phi i64
; FULL:         ret void
define void @triangular(i64 %col) {
entry:
  %base = getelementptr float, ptr addrspace(3) @shmem, i64 %col
  br label %outer

outer:
  %i = phi i64 [ 1, %entry ], [ %i.next, %outer.latch ]
  %n = add nsw i64 %i, -1
  %p = getelementptr float, ptr addrspace(3) %base, i64 %i
  %init = load float, ptr addrspace(3) %p, align 4
  %skip = icmp eq i64 %n, 0
  br i1 %skip, label %outer.latch, label %inner.ph

inner.ph:
  br label %inner

inner:
  %acc = phi float [ %init, %inner.ph ], [ %acc.next, %inner ]
  %j = phi i64 [ 1, %inner.ph ], [ %j.next, %inner ]
  %row = mul nuw nsw i64 %j, 5
  %idx = add nuw nsw i64 %row, %i
  %q = getelementptr float, ptr addrspace(3) %base, i64 %idx
  %v = load float, ptr addrspace(3) %q, align 4
  %acc.next = fsub float %acc, %v
  %done = icmp eq i64 %j, %n
  %j.next = add nuw nsw i64 %j, 1
  br i1 %done, label %inner.exit, label %inner

inner.exit:
  %acc.lcssa = phi float [ %acc.next, %inner ]
  br label %outer.latch

outer.latch:
  %sum = phi float [ %init, %outer ], [ %acc.lcssa, %inner.exit ]
  %drow = mul nuw nsw i64 %n, 5
  %didx = add nuw nsw i64 %drow, %i
  %d.p = getelementptr float, ptr addrspace(3) @shmem, i64 %didx
  %d = load float, ptr addrspace(3) %d.p, align 4
  %r = fdiv float %sum, %d
  store float %r, ptr addrspace(3) %p, align 4
  %last = icmp eq i64 %i, 5
  %i.next = add nuw nsw i64 %i, 1
  br i1 %last, label %exit, label %outer

exit:
  ret void
}

; The inner trip count depends on a function argument, so it does not become
; constant when the outer loop is unrolled. The analysis must give up.
; NEST-LABEL: @unknown_inner_trip(
; NEST:       outer:
; NEST:       br i1 %{{.*}}, label %exit, label %outer
define void @unknown_inner_trip(i64 %col, i64 %m) {
entry:
  %base = getelementptr float, ptr addrspace(3) @shmem, i64 %col
  br label %outer

outer:
  %i = phi i64 [ 1, %entry ], [ %i.next, %outer.latch ]
  %p = getelementptr float, ptr addrspace(3) %base, i64 %i
  %init = load float, ptr addrspace(3) %p, align 4
  br label %inner

inner:
  %acc = phi float [ %init, %outer ], [ %acc.next, %inner ]
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %row = mul nuw nsw i64 %j, 5
  %idx = add nuw nsw i64 %row, %i
  %q = getelementptr float, ptr addrspace(3) %base, i64 %idx
  %v = load float, ptr addrspace(3) %q, align 4
  %acc.next = fsub float %acc, %v
  %j.next = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %j.next, %m
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %acc.lcssa = phi float [ %acc.next, %inner ]
  %drow = mul nuw nsw i64 %i, 6
  %d.p = getelementptr float, ptr addrspace(3) @shmem, i64 %drow
  %d = load float, ptr addrspace(3) %d.p, align 4
  %r = fdiv float %acc.lcssa, %d
  store float %r, ptr addrspace(3) %p, align 4
  %last = icmp eq i64 %i, 5
  %i.next = add nuw nsw i64 %i, 1
  br i1 %last, label %exit, label %outer

exit:
  ret void
}

; The inner loop runs over i+1:4, with the upper bound clamped by a select as
; Julia emits for ranges. The select must fold once i is known.
; NEST-LABEL: @clamped_range(
; NEST-NOT:     %i = phi
; NEST:         ret void
; NONEST-LABEL: @clamped_range(
; NONEST:       %i = phi
define void @clamped_range(ptr addrspace(3) %base) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 1, %entry ], [ %i.next, %outer.latch ]
  %lo = add nuw nsw i64 %i, 1
  %empty = icmp ugt i64 %i, 3
  %hi = select i1 %empty, i64 %i, i64 4
  %p = getelementptr float, ptr addrspace(3) %base, i64 %i
  %init = load float, ptr addrspace(3) %p, align 4
  br i1 %empty, label %outer.latch, label %inner.ph

inner.ph:
  br label %inner

inner:
  %acc = phi float [ %init, %inner.ph ], [ %acc.next, %inner ]
  %j = phi i64 [ %lo, %inner.ph ], [ %j.next, %inner ]
  %row = mul nuw nsw i64 %j, 4
  %idx = add nuw nsw i64 %row, %i
  %q = getelementptr float, ptr addrspace(3) %base, i64 %idx
  %v = load float, ptr addrspace(3) %q, align 4
  %acc.next = fsub float %acc, %v
  %done = icmp eq i64 %j, %hi
  %j.next = add nuw nsw i64 %j, 1
  br i1 %done, label %inner.exit, label %inner

inner.exit:
  %acc.lcssa = phi float [ %acc.next, %inner ]
  br label %outer.latch

outer.latch:
  %sum = phi float [ %init, %outer ], [ %acc.lcssa, %inner.exit ]
  %drow = mul nuw nsw i64 %i, 5
  %d.p = getelementptr float, ptr addrspace(3) %base, i64 %drow
  %d = load float, ptr addrspace(3) %d.p, align 4
  %r = fdiv float %sum, %d
  store float %r, ptr addrspace(3) %p, align 4
  %last = icmp eq i64 %i, 4
  %i.next = add nuw nsw i64 %i, 1
  br i1 %last, label %exit, label %outer

exit:
  ret void
}
