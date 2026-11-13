//===-- lib/Support/PluginDirectives.cpp ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Support/PluginDirectives.h"
#include <algorithm>
#include <cctype>
#include <list>
#include <set>

namespace Fortran::common {

// A list, so that a handler never moves once registered.
static std::list<PluginDirectiveHandler> &getHandlers() {
  static std::list<PluginDirectiveHandler> handlers;
  return handlers;
}

static std::vector<std::string> &getErrors() {
  static std::vector<std::string> errors;
  return errors;
}

// The first words of flang's own !DIR$ directives. A prefix that starts one
// of them would take it over: in fixed form the blanks are gone, and the
// longest registered prefix of the first name is taken
// ("noinline" -> prefix "no").
static constexpr std::string_view builtinDirectiveWords[]{"assume_aligned",
    "forceinline", "ignore_tkr", "inline", "inlinealways", "ivdep", "loop",
    "noinline", "nounroll", "nounroll_and_jam", "novector", "prefetch", "simd",
    "unroll", "unroll_and_jam", "vector",
    // `!dir$ plugin prefix ...` is how module files hold plugin directives.
    "plugin"};

// Sentinels flang knows (without their `$`), and `dir`, so that `!$dir` is
// never confused with `!dir$`.
static constexpr std::string_view reservedSentinels[]{
    "acc", "cuf", "dir", "omp", "ompx", "omx"};

static bool IsValidPrefix(std::string_view prefix) {
  if (prefix.empty() || !std::islower(static_cast<unsigned char>(prefix[0]))) {
    return false;
  }
  return std::all_of(prefix.begin(), prefix.end(), [](char c) {
    return std::islower(static_cast<unsigned char>(c)) ||
        std::isdigit(static_cast<unsigned char>(c)) || c == '_';
  });
}

void registerPluginDirectives(PluginDirectiveHandler handler) {
  const std::string &prefix{handler.prefix};
  auto refuse{[&](std::string why) {
    getErrors().push_back(
        "cannot register directive prefix '" + prefix + "': " + why);
  }};
  if (!IsValidPrefix(prefix)) {
    refuse("a prefix is a lower case name");
    return;
  }
  if (!handler.parse) {
    refuse("no parse callback");
    return;
  }
  for (std::string_view word : builtinDirectiveWords) {
    if (word.substr(0, prefix.size()) == prefix) {
      refuse("flang's own '" + std::string{word} + "' directive starts with it");
      return;
    }
  }
  if (handler.sentinel) {
    for (std::string_view reserved : reservedSentinels) {
      if (reserved == prefix) {
        refuse("flang already uses the sentinel '!$" + prefix + "'");
        return;
      }
    }
  }
  if (lookupPluginDirectives(prefix)) {
    refuse("another plugin registered it");
    return;
  }
  getHandlers().push_back(std::move(handler));
}

const PluginDirectiveHandler *lookupPluginDirectives(std::string_view prefix) {
  for (const PluginDirectiveHandler &handler : getHandlers()) {
    if (handler.prefix == prefix) {
      return &handler;
    }
  }
  return nullptr;
}

std::vector<std::string> getPluginDirectiveSentinels() {
  std::vector<std::string> sentinels;
  for (const PluginDirectiveHandler &handler : getHandlers()) {
    if (handler.sentinel) {
      sentinels.push_back("$" + handler.prefix);
    }
  }
  return sentinels;
}

const std::vector<std::string> &getPluginDirectiveRegistrationErrors() {
  return getErrors();
}

//===----------------------------------------------------------------------===//
// Lexer
//===----------------------------------------------------------------------===//

static bool IsNameChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}
static bool IsDigit(char c) { return std::isdigit(static_cast<unsigned char>(c)); }

std::vector<PluginDirectiveToken> lexPluginDirective(std::string_view text) {
  using Kind = PluginDirectiveToken::Kind;
  std::vector<PluginDirectiveToken> tokens;
  std::size_t i{0}, n{text.size()};
  // A sign is part of a number where an operand starts.
  auto operandStarts{[&]() {
    if (tokens.empty()) {
      return true;
    }
    const PluginDirectiveToken &last{tokens.back()};
    return last.kind == Kind::Punctuation && last.text != ")";
  }};
  while (i < n) {
    char c{text[i]};
    if (c == ' ' || c == '\t') {
      ++i;
      continue;
    }
    std::size_t start{i};
    bool signedNumber{(c == '+' || c == '-') && operandStarts() && i + 1 < n &&
        (IsDigit(text[i + 1]) ||
            (text[i + 1] == '.' && i + 2 < n && IsDigit(text[i + 2])))};
    if (IsDigit(c) || signedNumber ||
        (c == '.' && i + 1 < n && IsDigit(text[i + 1]))) {
      if (signedNumber) {
        ++i;
      }
      while (i < n && IsDigit(text[i])) {
        ++i;
      }
      if (i < n && text[i] == '.') {
        ++i;
        while (i < n && IsDigit(text[i])) {
          ++i;
        }
      }
      if (i < n && (text[i] == 'e' || text[i] == 'd' || text[i] == 'q')) {
        std::size_t j{i + 1};
        if (j < n && (text[j] == '+' || text[j] == '-')) {
          ++j;
        }
        if (j < n && IsDigit(text[j])) {
          i = j;
          while (i < n && IsDigit(text[i])) {
            ++i;
          }
        }
      }
      if (i + 1 < n && text[i] == '_' && IsNameChar(text[i + 1])) {
        ++i;
        while (i < n && IsNameChar(text[i])) {
          ++i;
        }
      }
      tokens.push_back({Kind::Number, text.substr(start, i - start)});
    } else if (std::isalpha(static_cast<unsigned char>(c))) {
      while (i < n && IsNameChar(text[i])) {
        ++i;
      }
      tokens.push_back({Kind::Name, text.substr(start, i - start)});
    } else if (c == '\'' || c == '"') {
      ++i;
      bool closed{false};
      while (i < n) {
        if (text[i] == c) {
          if (i + 1 < n && text[i + 1] == c) {
            i += 2; // a doubled delimiter
            continue;
          }
          ++i;
          closed = true;
          break;
        }
        ++i;
      }
      tokens.push_back({closed ? Kind::String : Kind::Error,
          text.substr(start, i - start)});
    } else if ((c == '=' && i + 1 < n && text[i + 1] == '>') ||
        (c == ':' && i + 1 < n && text[i + 1] == ':')) {
      i += 2;
      tokens.push_back({Kind::Punctuation, text.substr(start, 2)});
    } else {
      ++i;
      tokens.push_back({Kind::Punctuation, text.substr(start, 1)});
    }
  }
  return tokens;
}

//===----------------------------------------------------------------------===//
// Call-style directives
//===----------------------------------------------------------------------===//

// The text from the start of `first` to the end of `last`.
static std::string_view Span(
    const PluginDirectiveToken &first, const PluginDirectiveToken &last) {
  return std::string_view{first.text.data(),
      static_cast<std::size_t>(
          last.text.data() + last.text.size() - first.text.data())};
}

void parseCallStyleDirective(std::string_view text,
    const std::vector<PluginDirectiveCallStyle> &forms,
    PluginDirectiveParse &result) {
  using Kind = PluginDirectiveToken::Kind;
  std::vector<PluginDirectiveToken> tokens{lexPluginDirective(text)};
  if (tokens.empty() || tokens[0].kind != Kind::Name) {
    result.addError(text, "expected a directive keyword");
    return;
  }
  const PluginDirectiveCallStyle *form{nullptr};
  for (const PluginDirectiveCallStyle &f : forms) {
    if (f.keyword == tokens[0].text) {
      form = &f;
    }
  }
  if (!form) {
    result.addError(tokens[0].text,
        "unknown directive '" + std::string{tokens[0].text} + "'");
    return;
  }
  result.keyword = form->keyword;
  result.subject = form->subject;

  std::size_t at{1};
  unsigned positional{0};
  std::set<std::string_view> seen;
  auto malformed{[&](std::string_view where) {
    result.addError(where, "malformed argument list");
  }};
  if (at < tokens.size()) {
    if (tokens[at].text != "(") {
      malformed(tokens[at].text);
      return;
    }
    ++at;
    bool first{true};
    while (at < tokens.size() && tokens[at].text != ")") {
      if (!first) {
        if (tokens[at].text != ",") {
          malformed(tokens[at].text);
          return;
        }
        ++at;
      }
      first = false;
      if (at >= tokens.size()) {
        break;
      }
      std::string_view keyword;
      if (tokens[at].kind == Kind::Name && at + 1 < tokens.size() &&
          tokens[at + 1].text == "=") {
        keyword = tokens[at].text;
        at += 2;
      }
      // The value runs to the next ',' or ')' outside parentheses.
      std::size_t begin{at};
      int depth{0};
      for (; at < tokens.size(); ++at) {
        std::string_view t{tokens[at].text};
        if (depth == 0 && (t == "," || t == ")")) {
          break;
        }
        depth += t == "(" ? 1 : t == ")" ? -1 : 0;
        if (tokens[at].kind == Kind::Error) {
          result.addError(t, "unterminated character literal");
          return;
        }
      }
      if (begin == at) {
        malformed(at < tokens.size() ? tokens[at].text : text.substr(text.size()));
        return;
      }
      PluginDirectiveValue value;
      value.keyword = std::string{keyword};
      value.value = Span(tokens[begin], tokens[at - 1]);
      if (keyword.empty()) {
        if (!seen.empty()) {
          result.addError(value.value,
              "a positional argument must come before the keyword arguments");
          continue;
        }
        value.kind = form->positionalKind;
        ++positional;
      } else {
        const PluginDirectiveArgSpec *spec{nullptr};
        for (const PluginDirectiveArgSpec &a : form->args) {
          if (a.keyword == keyword) {
            spec = &a;
          }
        }
        if (!spec) {
          result.addError(keyword,
              "'" + std::string{keyword} + "' is not an argument of '" +
                  std::string{form->keyword} + "'");
          continue;
        }
        if (!seen.insert(keyword).second) {
          result.addError(keyword,
              "argument '" + std::string{keyword} + "' appears more than once");
          continue;
        }
        value.kind = spec->kind;
      }
      result.values.push_back(value);
    }
    if (at >= tokens.size()) {
      result.addError(text, "expected ')'");
      return;
    }
    if (at + 1 < tokens.size()) {
      malformed(tokens[at + 1].text);
      return;
    }
  }
  if (positional < form->minPositional || positional > form->maxPositional) {
    result.addError(text,
        "'" + std::string{form->keyword} + "' takes " +
            (form->minPositional == form->maxPositional
                    ? std::to_string(form->minPositional)
                    : std::to_string(form->minPositional) + " to " +
                        std::to_string(form->maxPositional)) +
            " positional argument(s)");
  }
  for (const PluginDirectiveArgSpec &a : form->args) {
    if (a.required && !seen.count(a.keyword)) {
      result.addError(text,
          "'" + std::string{form->keyword} + "' requires argument '" +
              std::string{a.keyword} + "'");
    }
  }
}

} // namespace Fortran::common
