// SPDX-License-Identifier: MIT

#pragma once

// =============================================================================
// goss_penalty.hpp — deterministic logit penalties (P1 M1)
//
// Three penalties applied to raw logits *before* min_p -> top_k -> top_p:
//
//   repetition_penalty   l > 0 ? l / r : l * r        r in (0, 10], 1.0 = off
//   presence_penalty     l -= p  once if count > 0    p in [-2, 2], 0   = off
//   frequency_penalty    l -= f * count               f in [-2, 2], 0   = off
//
// Scope is "generated-only" (v1.0 default, P1 §1.4.2 option A): the table
// starts empty at the first generated token, so the result is identical under a
// cold prefill and a prefix-cache hit. `last_n = -1` uses the whole generated
// prefix, `last_n = 0` disables all three (llama.cpp convention).
//
// The class is header-only with no RNG and no allocation on the hot path, so the
// CPU tests can link it without the sampler.
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace goss {

struct GossPenaltyParams {
    float repetition = 1.0f;
    float presence   = 0.0f;
    float frequency  = 0.0f;
    int   last_n     = 64;

    bool active() const noexcept {
        return last_n != 0 && (repetition != 1.0f || presence != 0.0f || frequency != 0.0f);
    }
};

class GossPenaltyState {
public:
    void reset(int V, const GossPenaltyParams & p) {
        V_ = std::max(0, V);
        p_ = p;
        counts_.assign(static_cast<size_t>(V_), 0);
        ring_.clear();
        ov_add_.assign(static_cast<size_t>(V_), 0);
        ov_touched_.clear();
        ov_overlay_.clear();
    }

    const GossPenaltyParams & params() const noexcept { return p_; }
    bool active() const noexcept { return p_.active(); }
    int  vocab() const noexcept { return V_; }

    void add(int32_t tok) {
        if (tok < 0 || tok >= V_) return;
        if (p_.last_n == 0) return;
        if (p_.last_n > 0 && static_cast<int>(ring_.size()) >= p_.last_n) {
            const int32_t old = ring_.front();
            if (old >= 0 && old < V_ && counts_[static_cast<size_t>(old)] > 0) {
                --counts_[static_cast<size_t>(old)];
            }
            ring_.erase(ring_.begin());
        }
        ring_.push_back(tok);
        ++counts_[static_cast<size_t>(tok)];
    }

    // Speculative overlay: tokens accepted inside the current verify step only.
    void overlay_push(int32_t tok) {
        if (tok < 0 || tok >= V_) return;
        if (p_.last_n == 0) return;
        ++ov_add_[static_cast<size_t>(tok)];
        ov_touched_.push_back(tok);
        ov_overlay_.push_back(tok);
    }

    void overlay_clear() noexcept {
        for (int32_t tok : ov_touched_) {
            if (tok >= 0 && tok < V_) ov_add_[static_cast<size_t>(tok)] = 0;
        }
        ov_touched_.clear();
        ov_overlay_.clear();
    }

    int count_of(int32_t tok) const noexcept {
        if (tok < 0 || tok >= V_) return 0;
        if (needs_window_math()) return effective_counts()[static_cast<size_t>(tok)];
        return counts_[static_cast<size_t>(tok)] + ov_add_[static_cast<size_t>(tok)];
    }

    size_t ring_size() const noexcept { return ring_.size(); }
    size_t overlay_size() const noexcept { return ov_overlay_.size(); }

    // In-place, O(V + |overlay|). Tokens that were never generated are left
    // bit-identical (count == 0 is skipped).
    void apply(float * logits, int V) const {
        if (logits == nullptr || V <= 0) return;
        const int n = std::min(V, V_);
        // With a finite window the overlay can push the oldest ring entries out
        // of scope inside a speculative step. Build the windowed counts once
        // (O(V + last_n)) instead of scoring a stale table.
        const bool windowed = needs_window_math();
        const std::vector<int32_t> & base = windowed ? effective_counts() : counts_;
        for (int id = 0; id < n; ++id) {
            const int32_t c = windowed
                ? base[static_cast<size_t>(id)]
                : base[static_cast<size_t>(id)] + ov_add_[static_cast<size_t>(id)];
            if (c == 0) continue;
            float l = logits[id];
            if (p_.repetition != 1.0f) {
                l = (l > 0.0f) ? l / p_.repetition : l * p_.repetition;
            }
            if (p_.frequency != 0.0f) l -= p_.frequency * static_cast<float>(c);
            if (p_.presence != 0.0f) l -= p_.presence;
            logits[id] = l;
        }
    }

private:
    // True when base ring + speculative overlay exceed a finite last_n window.
    bool needs_window_math() const noexcept {
        return p_.last_n > 0 && !ov_overlay_.empty() &&
               ring_.size() + ov_overlay_.size() > static_cast<size_t>(p_.last_n);
    }

    // counts_ as the window would look after committing the overlay: the
    // virtual sequence is ring_ followed by ov_overlay_; only its last
    // `last_n` tokens count.
    const std::vector<int32_t> & effective_counts() const {
        eff_ = counts_;
        const size_t n = static_cast<size_t>(p_.last_n);
        const size_t ov_keep = std::min(ov_overlay_.size(), n);
        const size_t base_keep = n - ov_keep;
        if (ring_.size() > base_keep) {
            const size_t evict = ring_.size() - base_keep;
            for (size_t i = 0; i < evict; ++i) --eff_[static_cast<size_t>(ring_[i])];
        }
        for (size_t i = ov_overlay_.size() - ov_keep; i < ov_overlay_.size(); ++i) {
            ++eff_[static_cast<size_t>(ov_overlay_[i])];
        }
        return eff_;
    }

    GossPenaltyParams    p_{};
    int                  V_ = 0;
    std::vector<int32_t> counts_;
    std::vector<int32_t> ring_;
    std::vector<int32_t> ov_add_;
    std::vector<int32_t> ov_touched_;
    std::vector<int32_t> ov_overlay_;
    mutable std::vector<int32_t> eff_;
};

// Argmax with "first index wins" tie-break, matching compute_target_dist's
// strict `v > max_logit` scan. Returns -1 only for an empty/invalid row.
inline int32_t goss_argmax_first(const float * logits, int V) {
    float best = -3.402823466e+38f; // -FLT_MAX
    int32_t best_id = -1;
    for (int i = 0; i < V; ++i) {
        const float v = logits[i];
        if (v > best) { best = v; best_id = i; }
    }
    return best_id;
}

} // namespace goss
