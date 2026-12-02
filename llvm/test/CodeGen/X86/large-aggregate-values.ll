; RUN: llc -mtriple=x86_64-- -O0 < %s | FileCheck %s

; An aggregate with more than 65535 elements is one SelectionDAG node with one
; value per element, which overflowed SDNode's value count.

define i8 @load_extract(ptr %p) {
; CHECK-LABEL: load_extract:
; CHECK: movb {{.*}}65535(%rdi), %al
; CHECK-NEXT: retq
  %v = load [65536 x i8], ptr %p
  %e = extractvalue [65536 x i8] %v, 65535
  ret i8 %e
}
