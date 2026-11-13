//===-- PluginDirectives.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Lower/PluginDirectives.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringMap.h"

namespace Fortran::lower {

static llvm::StringMap<PluginDirectiveLowering> &getLowerings() {
  static llvm::StringMap<PluginDirectiveLowering> lowerings;
  return lowerings;
}

void registerPluginDirectiveLowering(
    llvm::StringRef prefix, PluginDirectiveLowering lowering) {
  getLowerings()[prefix] = std::move(lowering);
}

void lowerPluginDirective(const LoweredPluginDirective &directive) {
  auto it = getLowerings().find(directive.prefix);
  if (it != getLowerings().end() && it->second)
    it->second(directive);
  else
    attachPluginDirectiveDefault(directive);
}

void attachPluginDirectiveDefault(const LoweredPluginDirective &directive) {
  mlir::Builder builder{directive.op->getContext()};
  llvm::SmallVector<mlir::NamedAttribute> fields{
      builder.getNamedAttr("keyword", builder.getStringAttr(directive.keyword)),
      builder.getNamedAttr("args", directive.args)};
  if (directive.variables)
    fields.push_back(builder.getNamedAttr("variables", directive.variables));
  std::string name{(directive.prefix + ".directives").str()};
  llvm::SmallVector<mlir::Attribute> all;
  if (auto existing = directive.op->getAttrOfType<mlir::ArrayAttr>(name))
    all.append(existing.begin(), existing.end());
  all.push_back(builder.getDictionaryAttr(fields));
  directive.op->setAttr(name, builder.getArrayAttr(all));
}

} // namespace Fortran::lower
