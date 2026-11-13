//===-- Lower/PluginDirectives.h -- lowering plugin directives --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// How a directive defined by a plugin (flang/Support/PluginDirectives.h) gets
// into the IR. Lowering finds the operation of what the directive applies to
// and turns its values into builtin attributes; the plugin decides what to
// attach, e.g. attributes of its own dialect.
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_LOWER_PLUGINDIRECTIVES_H
#define FORTRAN_LOWER_PLUGINDIRECTIVES_H

#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/StringRef.h"
#include <functional>

namespace mlir {
class Operation;
} // namespace mlir

namespace Fortran::lower {

/// A plugin directive, lowered.
struct LoweredPluginDirective {
  /// The operation of what the directive applies to: the func.func of a
  /// procedure (a declaration if it is defined elsewhere), the fir.global of
  /// a module variable or COMMON block, or for a directive on the loop that
  /// follows it, its fir.do_loop or scf.while, or the branch back to its
  /// header if the loop is unstructured.
  mlir::Operation *op;
  llvm::StringRef prefix;
  llvm::StringRef keyword;
  /// The keyword arguments: an integer as an i64 IntegerAttr, a real as a
  /// FloatAttr of its kind, a string as a StringAttr, and a procedure,
  /// variable or COMMON block as a FlatSymbolRefAttr to its func.func or
  /// fir.global, or else as a StringAttr holding its unique name.
  mlir::DictionaryAttr args;
  /// For a directive on a loop, its positional arguments, as `args` has
  /// them; null otherwise.
  mlir::ArrayAttr variables;
};

/// Attach a lowered directive to its operation. A plugin that does not
/// register one gets attachPluginDirectiveDefault.
using PluginDirectiveLowering =
    std::function<void(const LoweredPluginDirective &)>;

/// Register how the directives of `prefix` are lowered. Call from a static
/// initializer of the plugin, next to registerPluginDirectives.
void registerPluginDirectiveLowering(
    llvm::StringRef prefix, PluginDirectiveLowering lowering);

/// Lower `directive` with the lowering registered for its prefix, or with
/// attachPluginDirectiveDefault.
void lowerPluginDirective(const LoweredPluginDirective &directive);

/// Append {keyword, args[, variables]} to the `<prefix>.directives` array
/// attribute of the operation.
void attachPluginDirectiveDefault(const LoweredPluginDirective &directive);

} // namespace Fortran::lower

#endif // FORTRAN_LOWER_PLUGINDIRECTIVES_H
