// KFlash's copy lane for the MTP cycle: when the conversation's last tokens already occurred earlier in it (a coding
// agent quoting code for an edit, or writing a file out again), the tokens that followed there are this cycle's drafts.
// The target verifies them as it verifies the MTP head's, so the replies are the same; only the drafting passes go.
// Host only: no model, no GPU (tests/copy_lane_test.cpp). State: one request's index, dropped with the request.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace ni {

class CopyLane {
 public:
  static constexpr int kGram = 6;       // tokens hashed per position
  static constexpr int kMinMatch = 8;   // the shortest repeated run that is copied
  static constexpr int kMaxMatch = 64;  // the longest that is counted (and asked for after misses)

  // Drafts for the positions after tok[P] (tok[0 .. P] known): writes up to `max` of them to tok[P + 1 ..] and returns
  // how many. 0: no earlier run is long enough. Call with P growing.
  int propose(int* tok, int P, int max) {
    // positions end at P - 1: the current one is looked up before it is entered, so it never finds itself
    for (; next_ < P; ++next_)
      if (next_ + 1 >= kGram) at_[key(tok, next_)] = next_;
    if (P + 1 < kGram || max < 1) return 0;
    const auto it = at_.find(key(tok, P));
    if (it == at_.end()) return 0;
    const int q = it->second;
    int m = 0;
    while (m < kMaxMatch && m <= q && tok[q - m] == tok[P - m]) ++m;
    if (m < need_) return 0;
    const int n = std::min(max, P - q);
    for (int i = 1; i <= n; ++i) tok[P + i] = tok[q + i];
    return n;
  }

  // What the verify took of the last proposal: a poor one doubles the run the next must repeat, a full one resets it
  void result(int drafted, int accepted) {
    if (accepted >= drafted) need_ = kMinMatch;
    else if (accepted * 2 < drafted) need_ = std::min(need_ * 2, kMaxMatch);
  }

 private:
  static uint64_t key(const int* tok, int p) {
    uint64_t h = 1469598103934665603ull;
    for (int i = p - kGram + 1; i <= p; ++i) h = (h ^ uint64_t(uint32_t(tok[i]))) * 1099511628211ull;
    return h;
  }
  std::unordered_map<uint64_t, int> at_;  // a gram's last position (a collision only costs a check of the tokens)
  int next_ = 0;
  int need_ = kMinMatch;
};

}  // namespace ni
