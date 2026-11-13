//===-- DirectivesPlugin.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Example plugin defining compiler directives with the prefix "example"
// (flang/Support/PluginDirectives.h). Loaded with `flang -fc1 -load`, it makes
// flang accept, check and lower
//
//   !DIR$ EXAMPLE CALLBACK([proc,] HANDLER=proc [, PRIORITY=n] [, TAG=str])
//   !DIR$ EXAMPLE NOTE([proc-or-var,] TEXT=str)
//   !DIR$ EXAMPLE CHECKPOINT(var [, var]... [, SNAPSHOTS=n] [, SCHEME=str]
//                            [, MEMORY=real])
//   !DIR$ EXAMPLE TRACK var [=> var]
//
// The first three use the call-style syntax that flang provides
// (parseCallStyleDirective); TRACK shows a syntax of the plugin's own. Each
// may also be spelled with the plugin's comment sentinel, e.g.
// `!$EXAMPLE NOTE(TEXT="...")`, which other compilers see as a comment.
//
// Flang lowers each one onto the operation of its subject: the func.func or
// fir.global of a procedure or variable, or, for CHECKPOINT, the loop that
// follows it. CHECKPOINT becomes an `example.checkpoint` attribute of the
// plugin's choosing (registerPluginDirectiveLowering); the others get flang's
// default, an entry in `example.directives`. A pass of the plugin would act
// on them; this one defines no pass.
//
//===----------------------------------------------------------------------===//

#include "flang/Lower/PluginDirectives.h"
#include "flang/Support/PluginDirectives.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"

using namespace Fortran::common;

namespace {

using Kind = PluginDirectiveValueKind;

const std::vector<PluginDirectiveCallStyle> &callStyleDirectives() {
  static const std::vector<PluginDirectiveCallStyle> forms{
      // Call HANDLER when the subject procedure (by default, the subprogram
      // the directive is in) is called.
      {"callback", PluginDirectiveSubject::Entities, Kind::Procedure, 0, 1,
          {{"handler", Kind::Procedure, /*required=*/true},
              {"priority", Kind::Integer}, {"tag", Kind::String}}},
      // A remark on procedures or variables.
      {"note", PluginDirectiveSubject::Entities, Kind::Entity, 0, 8,
          {{"text", Kind::String, /*required=*/true}}},
      // Checkpoint the DO or DO WHILE loop that follows for reverse-mode
      // automatic differentiation: instead of recording every iteration,
      // keep at most SNAPSHOTS snapshots of the loop's state (the variables),
      // at iterations chosen by SCHEME (e.g. "revolve"), within MEMORY GiB,
      // and recompute the iterations in between.
      {"checkpoint", PluginDirectiveSubject::NextLoop, Kind::Variable, 1, 64,
          {{"snapshots", Kind::Integer}, {"scheme", Kind::String},
              {"memory", Kind::Real}}},
  };
  return forms;
}

// TRACK u [=> v]: track the variable (or COMMON block) u, through v.
void parseTrack(std::string_view text, PluginDirectiveParse &result) {
  std::vector<PluginDirectiveToken> tokens{lexPluginDirective(text)};
  result.keyword = "track";
  // tokens[0] is "track". In fixed form, the blanks are gone and it runs
  // into the variable: "tracku=>v".
  std::string_view first{tokens[0].text.substr(5)};
  std::size_t at{1};
  if (first.empty()) {
    if (at >= tokens.size()) {
      result.addError(text, "TRACK needs a variable");
      return;
    }
    if (tokens[at].text == "/" && at + 2 < tokens.size() &&
        tokens[at + 2].text == "/") {
      // A COMMON block, /name/.
      first = std::string_view{tokens[at].text.data(),
          static_cast<std::size_t>(tokens[at + 2].text.data() + 1 -
              tokens[at].text.data())};
      at += 3;
    } else {
      first = tokens[at++].text;
    }
  }
  result.values.push_back({"", first, Kind::Variable});
  if (at < tokens.size()) {
    if (tokens[at].text != "=>" || at + 2 != tokens.size()) {
      result.addError(tokens[at].text, "expected '=> variable'");
      return;
    }
    result.values.push_back({"by", tokens[at + 1].text, Kind::Variable});
  }
}

void parseExampleDirective(std::string_view text, PluginDirectiveParse &result) {
  if (text.substr(0, 5) == "track") {
    parseTrack(text, result);
  } else {
    parseCallStyleDirective(text, callStyleDirectives(), result);
  }
}

// CHECKPOINT: the arguments and the loop's variables in one dictionary,
// `example.checkpoint`, on the loop.
void lowerExampleDirective(const Fortran::lower::LoweredPluginDirective &d) {
  if (d.keyword != "checkpoint") {
    Fortran::lower::attachPluginDirectiveDefault(d);
    return;
  }
  mlir::Builder builder{d.op->getContext()};
  llvm::SmallVector<mlir::NamedAttribute> fields{d.args.begin(), d.args.end()};
  fields.push_back(builder.getNamedAttr("variables", d.variables));
  d.op->setAttr("example.checkpoint", builder.getDictionaryAttr(fields));
}

[[maybe_unused]] const bool registered{[] {
  registerPluginDirectives({"example", /*sentinel=*/true, parseExampleDirective});
  Fortran::lower::registerPluginDirectiveLowering(
      "example", lowerExampleDirective);
  return true;
}()};

} // namespace
