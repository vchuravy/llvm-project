; RUN: opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -passes='loop-unroll<O2>' -S < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,UB
; RUN: opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -passes='loop-unroll<O2>' -S < %s \
; RUN:   -nvptx-unroll-upper-bound=0 | FileCheck %s --check-prefixes=CHECK,NOUB

; This loop runs at most 4 times, but its trip count is unknown. NVPTX fully
; unrolls it to that upper bound (each copy exits early), instead of leaving a
; loop that ptxas unrolls with a remainder loop. This is the shape of the inner
; loop of a small triangular nest.

define void @upper_bound(ptr addrspace(1) %p, i64 %n, float %s) {
; CHECK-LABEL: define void @upper_bound(
; UB:          loop:
; UB:            br i1 %done, label %exit{{.*}}, label %loop.1
; UB:          loop.3:
; UB-NOT:        label %loop{{$}}
; UB:            ret void
; NOUB:          br i1 %done, label %exit{{.*}}, label %loop{{$}}
; NOUB:          ret void
entry:
  %hi = call i64 @llvm.umin.i64(i64 %n, i64 4)
  %empty = icmp eq i64 %hi, 0
  br i1 %empty, label %exit, label %loop

loop:
  %i = phi i64 [ %i.next, %loop ], [ 0, %entry ]
  %gp = getelementptr float, ptr addrspace(1) %p, i64 %i
  %v = load float, ptr addrspace(1) %gp
  %m = fmul float %v, %s
  %a = fadd float %m, %v
  %d = fdiv float %a, %s
  store float %d, ptr addrspace(1) %gp
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %hi
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare i64 @llvm.umin.i64(i64, i64)
