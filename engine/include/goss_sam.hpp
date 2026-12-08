#pragma once

// Track 2b: CPU suffix-automaton (SAM) prompt-lookup drafter. Zero GPU.
//
// The automaton indexes every token handed to append() and answers "what
// followed the longest suffix of (history + anchor) the last time we saw it?"
// in O(query window) with no allocation. Callers must append exactly the
// committed decode history H = tokens[0 .. cur_pos-1]; the anchor token is
// passed to lookup_next() and is deliberately NOT in H so a query can never
// trivially match itself at the end of the archive.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace goss {

class GossSuffixDrafter {
public:
    static constexpr int kSmallCap    = 8;
    static constexpr int kMaxQueryWin = 16;
    static constexpr int kMaxPropHops = 24;
    static constexpr int kMaxDraftOut = 8;

    struct Match {
        int     matched_len    = 0;   // suffix length matched inside the archive
        int     match_end_pos  = -1;  // archive position of the last matched token
        int     draft_len      = 0;   // continuation tokens available (0 = no hit)
        int32_t draft_tokens[kMaxDraftOut]{};
    };

    GossSuffixDrafter() { reset(); }
    explicit GossSuffixDrafter(size_t reserve_tokens) { reset(reserve_tokens); }

    GossSuffixDrafter(const GossSuffixDrafter &) = delete;
    GossSuffixDrafter & operator=(const GossSuffixDrafter &) = delete;
    GossSuffixDrafter(GossSuffixDrafter &&) noexcept = default;
    GossSuffixDrafter & operator=(GossSuffixDrafter &&) noexcept = default;
    ~GossSuffixDrafter() = default;

    void reset(size_t reserve_tokens = 0) {
        states_.clear();
        tokens_.clear();
        if (reserve_tokens > 0) {
            states_.reserve(reserve_tokens * 2 + 4);
            tokens_.reserve(reserve_tokens);
        }
        states_.push_back(State{});
        last_ = 0;
    }

    void append(int32_t tok) {
        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(tok);

        const int cur = static_cast<int>(states_.size());
        states_.push_back(State{});
        states_[static_cast<size_t>(cur)].len      = states_[static_cast<size_t>(last_)].len + 1;
        states_[static_cast<size_t>(cur)].last_pos = pos;

        int p = last_;
        while (p >= 0 && states_[static_cast<size_t>(p)].find_next(tok) < 0) {
            states_[static_cast<size_t>(p)].set_next(tok, cur);
            p = states_[static_cast<size_t>(p)].link;
        }

        if (p < 0) {
            states_[static_cast<size_t>(cur)].link = 0;
        } else {
            const int q = states_[static_cast<size_t>(p)].find_next(tok);
            if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                states_.push_back(State{});
                states_[static_cast<size_t>(clone)].len      = states_[static_cast<size_t>(p)].len + 1;
                states_[static_cast<size_t>(clone)].link     = states_[static_cast<size_t>(q)].link;
                states_[static_cast<size_t>(clone)].last_pos = states_[static_cast<size_t>(q)].last_pos;
                states_[static_cast<size_t>(clone)].copy_transitions_from(states_[static_cast<size_t>(q)]);
                while (p >= 0 && states_[static_cast<size_t>(p)].find_next(tok) == q) {
                    states_[static_cast<size_t>(p)].set_next(tok, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link   = clone;
                states_[static_cast<size_t>(cur)].link = clone;
            }
        }

        // Propagate the most recent end position along a bounded suffix-link
        // chain: lookups then see the newest occurrence in O(1).
        int u = states_[static_cast<size_t>(cur)].link;
        for (int hops = 0; u > 0 && hops < kMaxPropHops; ++hops) {
            states_[static_cast<size_t>(u)].last_pos = pos;
            u = states_[static_cast<size_t>(u)].link;
        }
        last_ = cur;
    }

    // Longest suffix of (last kMaxQueryWin-1 archive tokens + anchor) found in
    // the archive whose occurrence has at least one continuation token.
    Match lookup_next(int32_t anchor, int min_match, int max_draft) const noexcept {
        Match res{};
        const int n = static_cast<int>(tokens_.size());
        if (n <= 1 || min_match <= 0 || max_draft <= 0) return res;

        const int tail = std::min(kMaxQueryWin - 1, n);
        const int qlen = tail + 1;

        int v = 0;
        int l = 0;
        for (int i = 0; i < qlen; ++i) {
            const int32_t tok = (i < tail)
                ? tokens_[static_cast<size_t>(n - tail + i)]
                : anchor;
            for (;;) {
                const int nx = states_[static_cast<size_t>(v)].find_next(tok);
                if (nx >= 0) {
                    v = nx;
                    ++l;
                    break;
                }
                if (v == 0) {
                    l = 0;
                    break;
                }
                v = states_[static_cast<size_t>(v)].link;
                if (v <= 0) {
                    v = 0;
                    l = 0;
                    break;
                }
                l = states_[static_cast<size_t>(v)].len;
            }
        }

        while (v > 0 && l >= min_match) {
            const int ep = states_[static_cast<size_t>(v)].last_pos;
            if (ep >= 0 && ep + 1 < n) {
                res.matched_len   = l;
                res.match_end_pos = ep;
                res.draft_len     = std::min({max_draft, kMaxDraftOut, n - (ep + 1)});
                for (int k = 0; k < res.draft_len; ++k) {
                    res.draft_tokens[k] = tokens_[static_cast<size_t>(ep + 1 + k)];
                }
                return res;
            }
            v = states_[static_cast<size_t>(v)].link;
            l = (v > 0) ? states_[static_cast<size_t>(v)].len : 0;
        }
        return res;
    }

    size_t size()       const noexcept { return tokens_.size(); }
    size_t num_states() const noexcept { return states_.size(); }

    // Approximate resident host bytes (states + transitions + archive).
    size_t host_bytes() const noexcept {
        size_t bytes = states_.capacity() * sizeof(State) + tokens_.capacity() * sizeof(int32_t);
        size_t big   = 0;
        size_t ents  = 0;
        for (const auto & s : states_) {
            if (s.big_next) {
                ++big;
                ents += s.big_next->size();
            }
        }
        bytes += big * sizeof(std::unordered_map<int32_t, int>) + ents * 2 * sizeof(size_t);
        return bytes;
    }

private:
    struct State {
        int link     = -1;
        int len      = 0;
        int last_pos = -1;
        int small_n  = 0;
        int32_t small_k[kSmallCap]{};
        int     small_v[kSmallCap]{};
        std::unique_ptr<std::unordered_map<int32_t, int>> big_next;

        int find_next(int32_t tok) const noexcept {
            if (big_next) {
                const auto it = big_next->find(tok);
                return (it == big_next->end()) ? -1 : it->second;
            }
            for (int i = 0; i < small_n; ++i) {
                if (small_k[i] == tok) return small_v[i];
            }
            return -1;
        }

        void set_next(int32_t tok, int dst) {
            if (big_next) {
                (*big_next)[tok] = dst;
                return;
            }
            for (int i = 0; i < small_n; ++i) {
                if (small_k[i] == tok) {
                    small_v[i] = dst;
                    return;
                }
            }
            if (small_n < kSmallCap) {
                small_k[small_n] = tok;
                small_v[small_n] = dst;
                ++small_n;
                return;
            }
            big_next = std::make_unique<std::unordered_map<int32_t, int>>();
            big_next->reserve(16);
            for (int i = 0; i < small_n; ++i) {
                (*big_next)[small_k[i]] = small_v[i];
            }
            (*big_next)[tok] = dst;
            small_n = 0;
        }

        void copy_transitions_from(const State & src) {
            small_n = src.small_n;
            for (int i = 0; i < src.small_n; ++i) {
                small_k[i] = src.small_k[i];
                small_v[i] = src.small_v[i];
            }
            if (src.big_next) {
                big_next = std::make_unique<std::unordered_map<int32_t, int>>(*src.big_next);
            }
        }
    };

    std::vector<State>   states_;
    std::vector<int32_t> tokens_;
    int                  last_ = 0;
};

} // namespace goss
