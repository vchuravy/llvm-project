; NVPTX enables the full-unroll cost analysis of loop nests. The triangular
; solve below is reduced from CUDA.jl issue #68: its outer loop exceeds the O2
; full-unroll threshold, but once it is unrolled every inner trip count and
; every shared-memory offset is a constant, which ptxas needs to combine the
; loads. The inner loops are then fully unrolled as siblings.
; RUN: opt < %s -S -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75 -passes='loop(loop-unroll-full)' | FileCheck %s
; RUN: opt < %s -S -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75 -passes='loop(loop-unroll-full)' -unroll-analyze-loop-nests=false | FileCheck %s --check-prefix=NONEST

@shmem = internal addrspace(3) global [49 x float] poison, align 4

; CHECK-LABEL:   @triangular(
; CHECK-COUNT-7: fdiv float
; CHECK-NOT:     phi i64
; CHECK:         ret void
; NONEST-LABEL:  @triangular(
; NONEST:        %i = phi i64
; NONEST:        br i1 %last, label %exit, label %outer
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
  %row = mul nuw nsw i64 %j, 7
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
  %drow = mul nuw nsw i64 %n, 7
  %didx = add nuw nsw i64 %drow, %i
  %d.p = getelementptr float, ptr addrspace(3) @shmem, i64 %didx
  %d = load float, ptr addrspace(3) %d.p, align 4
  %r = fdiv float %sum, %d
  store float %r, ptr addrspace(3) %p, align 4
  %last = icmp eq i64 %i, 7
  %i.next = add nuw nsw i64 %i, 1
  br i1 %last, label %exit, label %outer

exit:
  ret void
}
