// Test that discardable attributes on fir.load and fir.store are kept on the
// llvm.load and llvm.store they are lowered to. Out-of-tree passes use them to
// annotate memory accesses (e.g. Enzyme's enzyme.truetype).

// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s

func.func @load_store(%arg0: !fir.ref<f64>, %arg1: !fir.ref<f64>) {
  %0 = fir.load %arg0 {test.attr = 1 : i32} : !fir.ref<f64>
  fir.store %0 to %arg1 {test.attr = 2 : i32} : !fir.ref<f64>
  return
}

// CHECK-LABEL: llvm.func @load_store(
// CHECK-SAME:    %[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: !llvm.ptr
// CHECK:         %[[VAL:.*]] = llvm.load %[[ARG0]] {test.attr = 1 : i32} : !llvm.ptr -> f64
// CHECK:         llvm.store %[[VAL]], %[[ARG1]] {test.attr = 2 : i32} : f64, !llvm.ptr
