// KFlash's copy lane (src/model/copy_lane.h): what it proposes from a conversation's own tokens. CPU only.
#include "model/copy_forms.h"
#include "model/copy_lane.h"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void check(bool ok, const char* what) {
  printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  fails += !ok;
}

int main() {
  std::vector<int> t(4096, -1);
  for (int i = 0; i < 100; ++i) t[size_t(i)] = 1000 + i;
  {
    ni::CopyLane c;
    check(c.propose(t.data(), 99, 7) == 0, "no repeated run: nothing");
    check(t[100] == -1, "nothing is written without a proposal");
    for (int i = 0; i < 7; ++i) t[size_t(100 + i)] = 1010 + i;
    check(c.propose(t.data(), 106, 7) == 0, "a run of 7: too short");
    t[107] = 1017;
    check(c.propose(t.data(), 107, 7) == 7, "a run of 8: copied");
    bool same = true;
    for (int i = 0; i < 7; ++i) same = same && t[size_t(108 + i)] == 1018 + i;
    check(same, "the drafts are the tokens that followed the run");
    check(t[115] == -1, "no more than asked is written");
    c.result(7, 0);
    check(c.propose(t.data(), 107, 7) == 0, "after a miss a longer run is asked for");
    for (int i = 0; i < 8; ++i) t[size_t(108 + i)] = 1018 + i;
    check(c.propose(t.data(), 115, 3) == 3, "a run of 16 passes it, capped at max");
    c.result(3, 3);
    check(c.propose(t.data(), 115, 0) == 0, "max 0: nothing");
  }
  {
    std::vector<int> r(64, 5);  // one token over and over: the source is the position before, one draft at most
    ni::CopyLane c;
    check(c.propose(r.data(), 20, 7) == 1, "a source next to the end gives only known tokens");
  }
  {
    std::vector<int> r = {1, 2, 3};
    ni::CopyLane c;
    check(c.propose(r.data(), 2, 7) == 0, "a prompt shorter than a gram");
  }
  {
    // the second source: a listing without its line numbers. The conversation has 20 tokens, then 9 of the source's
    std::vector<int> a(40);
    for (int i = 0; i < 40; ++i) a[size_t(i)] = 5000 + i;
    std::vector<int> r(256, -1);
    for (int i = 0; i < 20; ++i) r[size_t(i)] = 100 + i;
    for (int i = 0; i < 9; ++i) r[size_t(20 + i)] = 5010 + i;
    ni::CopyLane c;
    check(c.propose(r.data(), 28, 7) == 0, "no second source: nothing");
    c.add_source(a.data(), 40);
    check(c.propose(r.data(), 28, 7) == 7 && r[29] == 5019 && r[35] == 5025, "a run of the second source is copied");
    std::vector<int> b(12);
    for (int i = 0; i < 12; ++i) b[size_t(i)] = 7000 + i;
    c.add_source(b.data(), 12);
    for (int i = 0; i < 9; ++i) r[size_t(40 + i)] = 5031 + i;
    check(c.propose(r.data(), 48, 7) == 0, "at a source's end there is nothing to copy, not the next source's start");
    for (int i = 0; i < 9; ++i) r[size_t(60 + i)] = 5029 + i;
    check(c.propose(r.data(), 68, 7) == 2 && r[69] == 5038 && r[70] == 5039, "a source's last tokens, and no more");
    // the conversation repeats a run of its own that the source has too: the source continues it
    for (int i = 0; i < 9; ++i) r[size_t(80 + i)] = 5010 + i;
    check(c.propose(r.data(), 88, 7) == 7 && r[89] == 5019, "a tie goes to the second source");
    std::vector<int> s(4, 1);
    c.add_source(s.data(), 4);
    check(c.propose(r.data(), 88, 7) == 7, "a source shorter than a gram is left out");
  }
  {
    using S = std::vector<std::string>;
    check(ni::numbered_blocks("     1\tdef f():\n     2\t    return 1\n     3\t") == S{"def f():\n    return 1\n"},
          "cat -n lines lose their numbers, indentation and empty lines stay");
    check(ni::numbered_blocks("x\n10\xE2\x86\x92""a\n11\xE2\x86\x92  b\n12\xE2\x86\x92""c\ny") == S{"a\n  b\nc"}, "arrow-numbered lines");
    check(ni::numbered_blocks("00001| a\n00002|\n00003|   b") == S{"a\n\n  b"}, "a bar's one space goes when every line with text has it");
    check(ni::numbered_blocks("1:a\n2: b\n3:c") == S{"a\n b\nc"}, "and stays when one line has none");
    check(ni::numbered_blocks("1\ta\n2\tb\n\n7\tc\n8\td\n9\te\n10\tf").size() == 1, "two lines are not a listing, four are");
    check(ni::numbered_blocks("1\ta\n3\tb\n5\tc\n1\ta\n2:b\n3\tc").empty(), "numbers that skip or delimiters that change: none");
    check(ni::numbered_blocks("no numbers here\n12 apples\n2026-12-25").empty(), "plain text: none");
  }
  printf("copy_lane_test: %d failures\n", fails);
  return fails != 0;
}
