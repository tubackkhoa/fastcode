// KFlash's copy lane (src/model/copy_lane.h): what it proposes from a conversation's own tokens. CPU only.
#include "model/copy_lane.h"

#include <cstdio>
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
  printf("copy_lane_test: %d failures\n", fails);
  return fails != 0;
}
