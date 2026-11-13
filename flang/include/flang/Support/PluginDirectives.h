//===-- include/flang/Support/PluginDirectives.h ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compiler directives defined by plugins.
//
// A plugin loaded with `flang -fc1 -load` claims a directive prefix from a
// static initializer:
//
//   !DIR$ prefix <text>
//   !$prefix <text>          (only if the plugin asks for the sentinel)
//
// Flang recognizes the prefix and nothing else. The rest of the line is the
// plugin's: its parse callback reads the text and returns
//   - the directive's keyword,
//   - what the directive applies to, and
//   - the parts of the text that name Fortran entities or hold constants,
//     each with the kind of value it must be.
// Flang then resolves those names in the scope of the directive, checks them
// against the requested kinds, folds the constants, writes the directive to
// module files, and lowers it onto the operation of what it applies to, where
// the plugin attaches what its own passes read (flang/Lower/PluginDirectives.h).
//
// Text the parse callback does not return is not looked at by flang, so a
// plugin defines its own syntax. parseCallStyleDirective() implements the
// common `keyword [( [name =] value, ... )]` form for plugins that want it.
//
// In fixed form, blanks are not significant in a directive either: the text
// has none outside character literals. Outside character literals the text is
// lower case.
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_SUPPORT_PLUGINDIRECTIVES_H_
#define FORTRAN_SUPPORT_PLUGINDIRECTIVES_H_

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Fortran::common {

/// What a part of a directive's text must be. Flang parses the part with its
/// own grammar for that kind and checks it in semantics.
enum class PluginDirectiveValueKind {
  /// A name resolving to a subprogram or an external procedure: not a dummy
  /// procedure, a procedure pointer, a statement function or an intrinsic.
  /// A generic interface as the subject stands for its specific procedures.
  Procedure,
  /// A name resolving to a variable, or a COMMON block written `/name/`.
  Variable,
  /// Either of the above.
  Entity,
  /// A scalar integer constant expression.
  Integer,
  /// A scalar real or integer constant expression.
  Real,
  /// A character literal.
  String,
};

/// What a directive applies to.
enum class PluginDirectiveSubject {
  /// The entity of each positional value, or, if there is none, the
  /// subprogram whose specification part holds the directive.
  Entities,
  /// The DO or DO WHILE loop that follows the directive. Its positional
  /// values are variables that the plugin's passes may evaluate at the loop.
  NextLoop,
};

/// A part of the directive's text that flang resolves or folds.
struct PluginDirectiveValue {
  /// Empty for a positional value. Otherwise the argument's name: a part of
  /// the text, or any string the syntax implies (e.g. "by" for `u => v`).
  std::string keyword;
  /// A part of the text.
  std::string_view value;
  PluginDirectiveValueKind kind{PluginDirectiveValueKind::Entity};
};

/// What a parse callback returns.
class PluginDirectiveParse {
public:
  /// The directive's keyword, which module files and the lowered attribute
  /// carry. A name: lower case letters, digits and underscores.
  std::string keyword;
  PluginDirectiveSubject subject{PluginDirectiveSubject::Entities};
  std::vector<PluginDirectiveValue> values;

  /// Report an error at `where`, a part of the text (or empty for the whole
  /// directive). A directive with errors is dropped.
  void addError(std::string_view where, std::string message) {
    errors_.push_back({where, std::move(message)});
  }
  const std::vector<std::pair<std::string_view, std::string>> &
  errors() const {
    return errors_;
  }

private:
  std::vector<std::pair<std::string_view, std::string>> errors_;
};

/// Parse the text after the prefix (and after the blanks that follow it).
/// Called once per directive in the source; never for directives read from
/// module files, which flang writes and reads in its own canonical form.
using PluginDirectiveParser =
    std::function<void(std::string_view text, PluginDirectiveParse &)>;

struct PluginDirectiveHandler {
  /// Lower case letters, digits and underscores, starting with a letter,
  /// e.g. "enzyme".
  std::string prefix;
  /// Also accept `!$prefix` lines. Other compilers see a comment there.
  bool sentinel{false};
  PluginDirectiveParser parse;
};

/// Claim a directive prefix. Call from a static initializer of a plugin.
/// A prefix that flang uses for its own directives (e.g. "unroll", or "no",
/// which in fixed form starts "noinline"), a sentinel that flang already
/// knows (e.g. "omp", "acc", "cuf") and a prefix claimed twice are not
/// registered; `flang -fc1 -load` reports them as errors after loading the
/// plugin (getPluginDirectiveRegistrationErrors).
void registerPluginDirectives(PluginDirectiveHandler handler);

/// The handler for a prefix, or null.
const PluginDirectiveHandler *lookupPluginDirectives(std::string_view prefix);

/// The `$prefix` sentinels of the handlers that asked for one.
std::vector<std::string> getPluginDirectiveSentinels();

/// The registrations that were refused, with the reason.
const std::vector<std::string> &getPluginDirectiveRegistrationErrors();

//===----------------------------------------------------------------------===//
// Helpers for parse callbacks
//===----------------------------------------------------------------------===//

/// A token of a directive's text.
struct PluginDirectiveToken {
  enum class Kind { Name, Number, String, Punctuation, Error };
  Kind kind;
  /// A part of the text. A Number includes a sign directly in front of it
  /// and its exponent and kind (`-1.0e-6_8`); a String its delimiters and
  /// kind; Punctuation is one character, or `=>` or `::`.
  std::string_view text;
};

/// Split a directive's text into tokens, skipping blanks.
std::vector<PluginDirectiveToken> lexPluginDirective(std::string_view text);

/// The kind of each keyword argument of a call-style directive.
struct PluginDirectiveArgSpec {
  std::string_view keyword;
  PluginDirectiveValueKind kind;
  bool required{false};
};

/// A directive of the call-style form
///
///   keyword [ ( [ value [, value]... ] [, name = value]... ) ]
///
/// The positional values are its subjects (for Entities) or its variables
/// (for NextLoop); each `name = value` must be one of `args`.
struct PluginDirectiveCallStyle {
  std::string_view keyword;
  PluginDirectiveSubject subject{PluginDirectiveSubject::Entities};
  PluginDirectiveValueKind positionalKind{PluginDirectiveValueKind::Entity};
  /// The least and most number of positional values.
  unsigned minPositional{0}, maxPositional{1};
  std::vector<PluginDirectiveArgSpec> args;
};

/// Parse `text` as one of the call-style directives `forms`, as a parse
/// callback would, reporting unknown keywords, unknown, missing and repeated
/// arguments, and malformed argument lists. A value runs to the next `,` or
/// `)` outside parentheses, so Integer and Real values may be expressions.
void parseCallStyleDirective(std::string_view text,
    const std::vector<PluginDirectiveCallStyle> &forms,
    PluginDirectiveParse &result);

} // namespace Fortran::common

#endif // FORTRAN_SUPPORT_PLUGINDIRECTIVES_H_
