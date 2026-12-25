// What KFlash's copy lane (copy_lane.h) also copies from: text of the prompt in the form a reply repeats it in, when
// that is not the form the prompt has it in. A coding agent's file reads come back with line numbers (cat -n's
// "    12<tab>code", "12→code", "00012| code", "12: code"), and its edits quote the code without them, so every line
// start breaks a copy of the prompt's own tokens. numbered_blocks gives those listings without the numbers; the
// engine tokenizes them as the lane's second source. Host only: no model, no GPU (tests/copy_lane_test.cpp).
#pragma once
#include <string>
#include <vector>

namespace ni {

namespace copy_forms {
// A line's number prefix: spaces, 1-9 digits and a delimiter (1 tab, 2 "→", 3 '|', 4 ':'). 0: none.
inline int prefix(const std::string& t, size_t b, size_t e, long* n, size_t* rest) {
  size_t i = b;
  while (i < e && t[i] == ' ') ++i;
  const size_t d0 = i;
  long v = 0;
  while (i < e && t[i] >= '0' && t[i] <= '9' && i - d0 < 9) v = v * 10 + (t[i++] - '0');
  if (i == d0 || i >= e) return 0;
  int kind = 0;
  if (t[i] == '\t') kind = 1, i += 1;
  else if (e - i >= 3 && !t.compare(i, 3, "\xE2\x86\x92")) kind = 2, i += 3;
  else if (t[i] == '|') kind = 3, i += 1;
  else if (t[i] == ':') kind = 4, i += 1;
  *n = v;
  *rest = i;
  return kind;
}
}  // namespace copy_forms

// Every run of 3 or more lines numbered n, n + 1, ... with the same delimiter, as its lines without the prefixes.
// After '|' and ':' one space goes too when every line with text has it ("00012| code").
inline std::vector<std::string> numbered_blocks(const std::string& text) {
  struct Line { size_t rest, end; };
  std::vector<std::string> out;
  std::vector<Line> run;
  long next = 0;
  int kind = 0;
  auto flush = [&] {
    if (run.size() >= 3) {
      bool space = kind >= 3;
      for (const Line& l : run) space = space && (l.rest == l.end || text[l.rest] == ' ');
      std::string b;
      for (size_t i = 0; i < run.size(); ++i) {
        const size_t r = run[i].rest + (space && run[i].rest < run[i].end ? 1 : 0);
        if (i) b += '\n';
        b.append(text, r, run[i].end - r);
      }
      out.push_back(std::move(b));
    }
    run.clear();
  };
  for (size_t b = 0; b <= text.size();) {
    size_t e = text.find('\n', b);
    if (e == std::string::npos) e = text.size();
    long n = 0;
    size_t rest = 0;
    const int k = copy_forms::prefix(text, b, e, &n, &rest);
    if (!k || (!run.empty() && (k != kind || n != next))) flush();
    if (k) {
      run.push_back({rest, e});
      kind = k;
      next = n + 1;
    }
    b = e + 1;
  }
  flush();
  return out;
}

}  // namespace ni
