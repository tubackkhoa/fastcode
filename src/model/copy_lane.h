// KFlash's copy lane for the MTP cycle: when the conversation's last tokens already occurred earlier in it (a coding
// agent quoting code for an edit, or writing a file out again), the tokens that followed there are this cycle's drafts.
// The target verifies them as it verifies the MTP head's, so the replies are the same; only the drafting passes go.
// A second source holds text of the prompt in the form a reply repeats it in (copy_forms.h: file listings without their
// line numbers). Host only: no model, no GPU (tests/copy_lane_test.cpp). State: one request's index, dropped with the
// request.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ni {

class CopyLane {
 public:
  static constexpr int kGram = 6;       // tokens hashed per position
  static constexpr int kMinMatch = 8;   // the shortest repeated run that is copied
  static constexpr int kMaxMatch = 64;  // the longest that is counted
  static constexpr int kCandidates = 4; // earlier places with the same last tokens that are compared

  // Another run of tokens to copy from (never part of the conversation). Runs do not continue into each other.
  void add_source(const int* t, int n) {
    if (n < kGram) return;
    const int at = int(alt_.size()) + 1;
    alt_.push_back(-1);
    alt_.insert(alt_.end(), t, t + n);
    alt_prev_.resize(alt_.size(), 0);
    for (int p = at + kGram - 1; p < at + n; ++p) {
      int& last = alt_at_[key(alt_.data(), p)];
      alt_prev_[size_t(p)] = last;
      last = p;
    }
  }

  // Drafts for the positions after tok[P] (tok[0 .. P] known): writes up to `max` of them to tok[P + 1 ..] and returns
  // how many. 0: no earlier run is long enough. Call with P growing.
  int propose(int* tok, int P, int max) {
    // positions end at P - 1: the current one is looked up before it is entered, so it never finds itself
    if (size_t(P) > prev_.size()) prev_.resize(size_t(P) + 1024, 0);
    for (; next_ < P; ++next_)
      if (next_ + 1 >= kGram) {
        int& last = at_[key(tok, next_)];
        prev_[size_t(next_)] = last;
        last = next_;
      }
    if (P + 1 < kGram || max < 1) return 0;
    const uint64_t k = key(tok, P);
    const int* src = nullptr;
    int best = 0, n = 0;
    // of the places that end in the same gram, the one whose run is longest: the text being copied, not a line like it
    if (const auto it = at_.find(k); it != at_.end())
      for (int q = it->second, c = 0; q > 0 && c < kCandidates; q = prev_[size_t(q)], ++c) {
        int m = 0;
        while (m < kMaxMatch && m <= q && tok[q - m] == tok[P - m]) ++m;
        if (m >= need_ && m > best) best = m, src = tok + q + 1, n = std::min(max, P - q);
      }
    // the second source wins a tie with the conversation, whose copy of a listing stops at the line's end
    if (const auto it = alt_at_.find(k); it != alt_at_.end()) {
      const int end = int(alt_.size());
      bool tie = true;
      for (int q = it->second, c = 0; q > 0 && c < kCandidates; q = alt_prev_[size_t(q)], ++c) {
        int m = 0, r = 0;
        while (m < kMaxMatch && alt_[size_t(q - m)] == tok[P - m]) ++m;  // (a run's -1 before it ends the walk)
        while (r < max && q + 1 + r < end && alt_[size_t(q + 1 + r)] >= 0) ++r;
        if (m >= need_ && r > 0 && (m > best || (tie && m == best))) best = m, src = alt_.data() + q + 1, n = r, tie = false;
      }
    }
    run_ = best;
    for (int i = 0; i < n; ++i) tok[P + 1 + i] = src[i];
    return n;
  }

  // What the verify took of the last proposal. A poor one from a short run doubles the run the next must repeat, a
  // full one resets it. A poor one from a long run changes nothing: that is a quote ending or an edit starting.
  void result(int drafted, int accepted) {
    if (accepted >= drafted) need_ = kMinMatch;
    else if (accepted * 2 < drafted && run_ < 2 * kMinMatch) need_ = std::min(need_ * 2, kMaxMatch);
  }

 private:
  static uint64_t key(const int* tok, int p) {
    uint64_t h = 1469598103934665603ull;
    for (int i = p - kGram + 1; i <= p; ++i) h = (h ^ uint64_t(uint32_t(tok[i]))) * 1099511628211ull;
    return h;
  }
  std::unordered_map<uint64_t, int> at_;  // a gram's last position (a collision only costs a check of the tokens)
  std::vector<int> prev_;                 // a position's gram's position before it (0: none; grams end at 5 or later)
  std::vector<int> alt_;                      // the second source's runs, a -1 before each
  std::unordered_map<uint64_t, int> alt_at_;  // a gram's last position in alt_
  std::vector<int> alt_prev_;                 // as prev_
  int next_ = 0;
  int need_ = kMinMatch;
  int run_ = 0;  // the last proposal's run
};

}  // namespace ni
