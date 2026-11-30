; RUN: opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -passes='loop-unroll<O2>' -S < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,BONUS
; RUN: opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -passes='loop-unroll<O2>' -S < %s \
; RUN:   -nvptx-unroll-threshold-shared-local=0 | FileCheck %s --check-prefixes=CHECK,NOBONUS
; RUN: opt -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -passes='loop-unroll<O2>' -S < %s \
; RUN:   -nvptx-unroll-threshold=300 -nvptx-unroll-threshold-shared-local=0 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,FLAT

; At O2 the generic full-unroll threshold is 150. NVPTX raises it to 300 for
; loops whose shared- or local-memory addresses vary with the loop, because
; full unrolling turns those addresses into constant offsets that ptxas can
; combine into vector accesses (and lets SROA promote local arrays). Each loop
; below unrolls to a size between 150 and 300.

target datalayout = "e-p3:32:32-p4:32:32-p5:32:32-p6:32:32-p7:32:32-i64:64-i128:128-v16:16-v32:32-n16:32:64"

@shared = internal addrspace(3) global [32 x float] poison, align 4
@tri = internal addrspace(3) global [16 x [16 x float]] poison, align 4

; Stores to shared memory at an address that depends on the induction variable.
define void @shared_varying(ptr addrspace(1) %in, float %s) {
; CHECK-LABEL: define void @shared_varying(
; BONUS-NOT:     br i1
; BONUS:         store float %a.31, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @shared, i32 124)
; NOBONUS:       br i1 %done{{.*}}, label %exit, label %loop
; FLAT-NOT:      br i1
; CHECK:         ret void
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gin = getelementptr inbounds float, ptr addrspace(1) %in, i64 %i
  %v = load float, ptr addrspace(1) %gin, align 4
  %m = fmul float %v, %s
  %a = fadd float %m, %v
  %gsh = getelementptr inbounds [32 x float], ptr addrspace(3) @shared, i64 0, i64 %i
  store float %a, ptr addrspace(3) %gsh, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 32
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; The same loop writing to global memory gets no bonus.
define void @global_varying(ptr addrspace(1) %in, ptr addrspace(1) %out, float %s) {
; CHECK-LABEL: define void @global_varying(
; BONUS:         br i1 %done{{.*}}, label %exit, label %loop
; NOBONUS:       br i1 %done{{.*}}, label %exit, label %loop
; FLAT-NOT:      br i1
; CHECK:         ret void
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gin = getelementptr inbounds float, ptr addrspace(1) %in, i64 %i
  %v = load float, ptr addrspace(1) %gin, align 4
  %m = fmul float %v, %s
  %a = fadd float %m, %v
  %gout = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i
  store float %a, ptr addrspace(1) %gout, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 32
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; A shared-memory address that does not change in the loop gets no bonus.
define void @shared_invariant(ptr addrspace(1) %in, ptr addrspace(1) %out, i64 %k) {
; CHECK-LABEL: define void @shared_invariant(
; BONUS:         br i1 %done{{.*}}, label %exit, label %loop
; NOBONUS:       br i1 %done{{.*}}, label %exit, label %loop
; FLAT-NOT:      br i1
; CHECK:         ret void
entry:
  %gsh = getelementptr inbounds [32 x float], ptr addrspace(3) @shared, i64 0, i64 %k
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gin = getelementptr inbounds float, ptr addrspace(1) %in, i64 %i
  %v = load float, ptr addrspace(1) %gin, align 4
  %s = load volatile float, ptr addrspace(3) %gsh, align 4
  %m = fmul float %v, %s
  %gout = getelementptr inbounds float, ptr addrspace(1) %out, i64 %i
  store float %m, ptr addrspace(1) %gout, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 32
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Stores to a local array (an alloca, addressed through a generic pointer).
define float @local_varying(ptr addrspace(1) %in, float %s, i64 %k) {
; CHECK-LABEL: define float @local_varying(
; BONUS-NOT:     br i1
; NOBONUS:       br i1 %done{{.*}}, label %exit, label %loop
; FLAT-NOT:      br i1
; CHECK:         ret float
entry:
  %arr = alloca [32 x float], align 4
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gin = getelementptr inbounds float, ptr addrspace(1) %in, i64 %i
  %v = load float, ptr addrspace(1) %gin, align 4
  %m = fmul float %v, %s
  %a = fadd float %m, %v
  %gl = getelementptr inbounds [32 x float], ptr %arr, i64 0, i64 %i
  store float %a, ptr %gl, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 32
  br i1 %done, label %exit, label %loop

exit:
  %gk = getelementptr inbounds [32 x float], ptr %arr, i64 0, i64 %k
  %r = load float, ptr %gk, align 4
  ret float %r
}

; Triangular nest (CUDA.jl issue #68): the inner trip count depends on the
; outer induction variable, so only full unrolling of the outer loop makes the
; shared-memory addresses in the inner loop constant. The access is in the
; subloop, which still counts.
define void @shared_triangular() {
; CHECK-LABEL: define void @shared_triangular(
; BONUS-NOT:     %outer.done
; BONUS:         fdiv float {{.*}}
; BONUS:         %q.7 = fdiv float
; NOBONUS:       br i1 %outer.done, label %exit, label %outer
; FLAT-NOT:      %outer.done
; FLAT:          %q.7 = fdiv float
; CHECK:         ret void
entry:
  br label %outer

outer:
  %i = phi i64 [ 1, %entry ], [ %i.next, %outer.latch ]
  %pi = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @tri, i64 0, i64 %i, i64 %i
  %init = load float, ptr addrspace(3) %pi, align 4
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %acc = phi float [ %init, %outer ], [ %sub, %inner ]
  %pj = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @tri, i64 0, i64 %j, i64 %i
  %x = load float, ptr addrspace(3) %pj, align 4
  %sub = fsub float %acc, %x
  %j.next = add nuw nsw i64 %j, 1
  %inner.done = icmp eq i64 %j.next, %i
  br i1 %inner.done, label %outer.latch, label %inner

outer.latch:
  %d = getelementptr inbounds [16 x [16 x float]], ptr addrspace(3) @tri, i64 0, i64 %i, i64 0
  %dv = load float, ptr addrspace(3) %d, align 4
  %q = fdiv float %sub, %dv
  store float %q, ptr addrspace(3) %pi, align 4
  %i.next = add nuw nsw i64 %i, 1
  %outer.done = icmp eq i64 %i.next, 9
  br i1 %outer.done, label %exit, label %outer

exit:
  ret void
}
