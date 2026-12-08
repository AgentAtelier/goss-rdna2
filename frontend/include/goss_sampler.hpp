// SPDX-License-Identifier: MIT

#pragma once

#include "goss_penalty.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace goss {

struct GossSamplingParams {
    float                    temperature = 0.7f;
    int                      top_k       = 40;
    float                    top_p       = 0.95f;
    float                    min_p       = 0.05f;
    int64_t                  seed        = -1;
    int                      max_tokens  = 2048;
    std::vector<std::string> stop;
    GossPenaltyParams        penalties;

    bool is_greedy() const noexcept {
        return temperature <= 0.0f || top_k == 1;
    }

    // Penalties are only active when last_n != 0 and at least one of the three
    // terms differs from its neutral value (P1 §1.4.1).
    bool has_penalties() const noexcept {
        return penalties.active();
    }
};

class GossSampler {
public:
    explicit GossSampler(const GossSamplingParams & params = {}) {
        reset(params);
    }

    void reset(const GossSamplingParams & params) {
        params_ = params;
        if (params_.seed >= 0) {
            rng_.seed(static_cast<uint64_t>(params_.seed));
        } else {
            std::random_device rd;
            const uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
            rng_.seed(s);
        }
    }

    int32_t sample(const float * logits, int V) {
        if (V <= 0) return -1;
        compute_target_dist(logits, V, target_dist_);
        return sample_from_dist(target_dist_);
    }

    int32_t sample(const std::vector<float> & logits) {
        return sample(logits.data(), static_cast<int>(logits.size()));
    }

    // Populate out_dist with the normalized target distribution (id, prob)
    // after applying min_p -> top_k -> top_p filtering.
    void compute_distribution(const float * logits, int V,
                              std::vector<std::pair<int32_t, double>> & out_dist) {
        compute_target_dist(logits, V, out_dist);
    }

    // Sample one token and export its sparse float distribution out_q for
    // lossless speculative rejection verification.
    int32_t sample_with_dist(const float * logits, int V,
                             std::vector<std::pair<int32_t, float>> & out_q) {
        out_q.clear();
        if (V <= 0) return 0;
        compute_target_dist(logits, V, target_dist_);
        out_q.reserve(target_dist_.size());
        for (const auto & kv : target_dist_) {
            out_q.emplace_back(kv.first, static_cast<float>(kv.second));
        }
        return sample_from_dist(target_dist_);
    }

    // sample() with penalties applied to a copy of the row (n=1 decode path).
    int32_t sample_penalized(const float * logits, int V, GossPenaltyState * pen) {
        if (V <= 0) return -1;
        if (pen == nullptr || !pen->active()) return sample(logits, V);
        pen_scratch_.resize(static_cast<size_t>(V));
        std::memcpy(pen_scratch_.data(), logits, static_cast<size_t>(V) * sizeof(float));
        pen->apply(pen_scratch_.data(), V);
        compute_target_dist(pen_scratch_.data(), V, target_dist_);
        return sample_from_dist(target_dist_);
    }

    // Greedy argmax over a penalized copy of the row. Used when
    // params.is_greedy() && params.has_penalties(); never a device argmax.
    int32_t argmax_penalized(const float * logits, int V, GossPenaltyState * pen) {
        if (V <= 0) return -1;
        if (pen == nullptr || !pen->active()) return goss_argmax_first(logits, V);
        pen_scratch_.resize(static_cast<size_t>(V));
        std::memcpy(pen_scratch_.data(), logits, static_cast<size_t>(V) * sizeof(float));
        pen->apply(pen_scratch_.data(), V);
        return goss_argmax_first(pen_scratch_.data(), V);
    }

    // Greedy speculative verification. Accepts draft_tokens[i] while the
    // penalized argmax of row i matches; the first mismatch contributes the
    // correction token. Returns [accepted..., correction] or [accepted..., bonus].
    std::vector<int32_t> greedy_verify_rejection(
            const float * all_logits,
            int V,
            const std::vector<int32_t> & draft_tokens,
            GossPenaltyState * pen = nullptr) {
        std::vector<int32_t> result;
        const size_t n_draft = draft_tokens.size();
        result.reserve(n_draft + 1);
        const bool use_pen = (pen != nullptr && pen->active());
        if (use_pen) {
            pen->overlay_clear();
            pen_scratch_.resize(static_cast<size_t>(V));
        }
        auto row_argmax = [&](const float * row) -> int32_t {
            if (!use_pen) return goss_argmax_first(row, V);
            std::memcpy(pen_scratch_.data(), row, static_cast<size_t>(V) * sizeof(float));
            pen->apply(pen_scratch_.data(), V);
            return goss_argmax_first(pen_scratch_.data(), V);
        };

        for (size_t i = 0; i < n_draft; ++i) {
            const int32_t a = row_argmax(all_logits + i * static_cast<size_t>(V));
            result.push_back(a);
            if (a != draft_tokens[i]) {
                if (use_pen) pen->overlay_clear();
                return result;
            }
            if (use_pen) pen->overlay_push(draft_tokens[i]);
        }
        result.push_back(row_argmax(all_logits + n_draft * static_cast<size_t>(V)));
        if (use_pen) pen->overlay_clear();
        return result;
    }

    // Exact lossless speculative rejection sampling (src-opt / Leviathan et al.):
    // Given target logits [n_draft + 1, V] and draft distributions q[0..n_draft-1],
    // returns [accepted_0, ..., accepted_{a-1}, correction_or_bonus] of length in [1..n_draft+1].
    //
    // `pen` (optional) applies penalties to every target row before min_p/top_k/
    // top_p. The draft distribution q stays unpenalized: rejection sampling is
    // exact for an arbitrary proposal, so target-only penalties are exact
    // against the n=1 path (P1 §1.4.4). The overlay is cleared on every exit.
    std::vector<int32_t> verify_rejection(
            const float * all_logits,
            int V,
            const std::vector<int32_t> & draft_tokens,
            const std::vector<std::vector<std::pair<int32_t, float>>> & draft_q,
            GossPenaltyState * pen = nullptr) {
        std::vector<int32_t> result;
        const size_t n_draft = draft_tokens.size();
        result.reserve(n_draft + 1);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const bool use_pen = (pen != nullptr && pen->active());
        if (use_pen) {
            pen->overlay_clear();
            pen_scratch_.resize(static_cast<size_t>(V));
        }

        auto q_prob_of = [](const std::vector<std::pair<int32_t, float>> & q, int32_t id) -> double {
            for (const auto & kv : q) {
                if (kv.first == id) return static_cast<double>(kv.second);
            }
            return 0.0;
        };

        auto penalized_row = [&](const float * row) -> const float * {
            if (!use_pen) return row;
            std::memcpy(pen_scratch_.data(), row, static_cast<size_t>(V) * sizeof(float));
            pen->apply(pen_scratch_.data(), V);
            return pen_scratch_.data();
        };

        size_t i = 0;
        for (; i < n_draft; ++i) {
            compute_target_dist(penalized_row(all_logits + i * static_cast<size_t>(V)), V, target_dist_);
            const int32_t d_tok = draft_tokens[i];
            const auto & q = draft_q[i];

            double p_x = 0.0;
            for (const auto & kv : target_dist_) {
                if (kv.first == d_tok) {
                    p_x = kv.second;
                    break;
                }
            }
            const double q_x = q_prob_of(q, d_tok);

            if (q_x > 0.0 && (p_x >= q_x || uni(rng_) < (p_x / q_x))) {
                result.push_back(d_tok);
                if (use_pen) pen->overlay_push(d_tok); // row i+1 sees draft_tokens[i]
                continue;
            }

            residual_.clear();
            double sum_r = 0.0;
            for (const auto & kv : target_dist_) {
                const double r = kv.second - q_prob_of(q, kv.first);
                if (r > 0.0) {
                    residual_.emplace_back(kv.first, r);
                    sum_r += r;
                }
            }
            if (sum_r > 0.0) {
                const double inv = 1.0 / sum_r;
                for (auto & kv : residual_) {
                    kv.second *= inv;
                }
                result.push_back(sample_from_dist(residual_));
            } else {
                result.push_back(sample_from_dist(target_dist_));
            }
            if (use_pen) pen->overlay_clear();
            return result;
        }

        // All n_draft accepted -> sample bonus token from position n_draft.
        compute_target_dist(penalized_row(all_logits + n_draft * static_cast<size_t>(V)), V, target_dist_);
        result.push_back(sample_from_dist(target_dist_));
        if (use_pen) pen->overlay_clear();
        return result;
    }

private:
    void compute_target_dist(const float * logits, int V, std::vector<std::pair<int32_t, double>> & out_dist) {
        out_dist.clear();
        if (V <= 0) return;

        float max_logit = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int i = 0; i < V; ++i) {
            const float v = logits[static_cast<size_t>(i)];
            if (std::isfinite(v) && v > max_logit) {
                max_logit = v;
                best_id = static_cast<int32_t>(i);
            }
        }
        if (!std::isfinite(max_logit)) {
            out_dist.emplace_back(0, 1.0);
            return;
        }
        if (params_.is_greedy()) {
            out_dist.emplace_back(best_id, 1.0);
            return;
        }

        const float temp = params_.temperature;
        const bool use_min_p = (params_.min_p > 0.0f && params_.min_p < 1.0f);
        const float min_p_floor = use_min_p
            ? (max_logit + temp * std::log(params_.min_p))
            : -std::numeric_limits<float>::infinity();

        auto cmp_desc = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) noexcept {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };

        const bool use_top_p = (params_.top_p > 0.0f && params_.top_p < 1.0f);
        const double inv_temp = 1.0 / static_cast<double>(temp);

        cand_.clear();
        uint32_t drop_n0 = 0u, drop_n1 = 0u, drop_n2 = 0u, drop_n3 = 0u;
        float b0 = -std::numeric_limits<float>::infinity();
        float b1 = b0, b2 = b0, b3 = b0;
        bool track_dropped = false;

        if (params_.top_k > 0 && params_.top_k < V) {
            // Streaming top-K min-heap: avoids O(V) allocation/nth_element when min_p == 0.
            const size_t K = static_cast<size_t>(params_.top_k);
            cand_.reserve(K);
            for (int i = 0; i < V; ++i) {
                const float v = logits[static_cast<size_t>(i)];
                if (!std::isfinite(v)) continue;
                if (i != best_id && v < min_p_floor) continue;
                const std::pair<float, int32_t> item{v, static_cast<int32_t>(i)};
                if (cand_.size() < K) {
                    cand_.push_back(item);
                    if (cand_.size() == K) {
                        std::make_heap(cand_.begin(), cand_.end(), cmp_desc);
                    }
                } else if (cmp_desc(item, cand_.front())) {
                    std::pop_heap(cand_.begin(), cand_.end(), cmp_desc);
                    cand_.back() = item;
                    std::push_heap(cand_.begin(), cand_.end(), cmp_desc);
                }
            }
        } else {
            // Pure top-p (or top_k >= V): sound tail pre-filter with 4-band upper bound.
            float eff_cut = min_p_floor;
            if (use_top_p) {
                const double tail_budget = std::max(
                    1e-30, (1.0 - static_cast<double>(params_.top_p)) / static_cast<double>(V));
                const float pre_cut_raw = static_cast<float>(
                    static_cast<double>(max_logit) + static_cast<double>(temp) * std::log(tail_budget));
                const float pre_cut = std::isfinite(pre_cut_raw)
                    ? std::nextafter(pre_cut_raw, -std::numeric_limits<float>::infinity())
                    : -std::numeric_limits<float>::infinity();
                if (pre_cut > min_p_floor) {
                    eff_cut = pre_cut;
                    b0 = eff_cut;
                    b1 = b0 - 2.0f * temp;
                    b2 = b0 - 4.0f * temp;
                    b3 = b0 - 8.0f * temp;
                    track_dropped = true;
                }
            }
            for (int i = 0; i < V; ++i) {
                const float v = logits[static_cast<size_t>(i)];
                if (!std::isfinite(v)) continue;
                if (i == best_id || v >= eff_cut) {
                    cand_.emplace_back(v, static_cast<int32_t>(i));
                } else if (track_dropped && v >= min_p_floor) {
                    if (v >= b1)      ++drop_n0;
                    else if (v >= b2) ++drop_n1;
                    else if (v >= b3) ++drop_n2;
                    else              ++drop_n3;
                }
            }
        }

        if (cand_.empty()) {
            out_dist.emplace_back(best_id, 1.0);
            return;
        }
        std::sort(cand_.begin(), cand_.end(), cmp_desc);

        double total_p = 0.0;
        probs_.resize(cand_.size());
        for (size_t i = 0; i < cand_.size(); ++i) {
            const double p = std::exp(static_cast<double>(cand_[i].first - max_logit) * inv_temp);
            probs_[i] = p;
            total_p += p;
        }

        if (use_top_p && total_p > 0.0) {
            const double top_p_d = static_cast<double>(params_.top_p);
            const uint64_t n_dropped = uint64_t(drop_n0) + uint64_t(drop_n1)
                                     + uint64_t(drop_n2) + uint64_t(drop_n3);
            if (!track_dropped || n_dropped == 0ull) {
                const double target_cum = top_p_d * total_p;
                double cum = 0.0;
                size_t keep = 0;
                for (size_t i = 0; i < probs_.size(); ++i) {
                    cum += probs_[i];
                    keep = i + 1;
                    if (cum >= target_cum) break;
                }
                probs_.resize(keep);
                cand_.resize(keep);
                total_p = cum;
            } else {
                auto tail_exp = [&](uint32_t count, float bound) -> double {
                    if (count == 0u || !std::isfinite(bound)) return 0.0;
                    return static_cast<double>(count)
                         * std::exp((static_cast<double>(bound) - static_cast<double>(max_logit)) * inv_temp);
                };
                const double ub_drop = tail_exp(drop_n0, b0) + tail_exp(drop_n1, b1)
                                     + tail_exp(drop_n2, b2) + tail_exp(drop_n3, b3);
                const double target_lo = top_p_d * total_p;
                const double target_hi = top_p_d * (total_p + ub_drop);
                double cum_lo = 0.0;
                size_t keep_lo = 0;
                for (size_t i = 0; i < probs_.size(); ++i) {
                    cum_lo += probs_[i];
                    keep_lo = i + 1;
                    if (cum_lo >= target_lo) break;
                }
                if (cum_lo >= target_hi) {
                    probs_.resize(keep_lo);
                    cand_.resize(keep_lo);
                    total_p = cum_lo;
                } else {
                    // Exact fallback on hairline distributions: sum dropped tail mass directly.
                    double exact_drop = 0.0;
                    for (int i = 0; i < V; ++i) {
                        const float v = logits[static_cast<size_t>(i)];
                        if (!std::isfinite(v)) continue;
                        if (i != best_id && v >= min_p_floor && v < b0) {
                            exact_drop += std::exp(static_cast<double>(v - max_logit) * inv_temp);
                        }
                    }
                    const double target_exact = top_p_d * (total_p + exact_drop);
                    if (total_p >= target_exact) {
                        double cum = 0.0;
                        size_t keep = 0;
                        for (size_t i = 0; i < probs_.size(); ++i) {
                            cum += probs_[i];
                            keep = i + 1;
                            if (cum >= target_exact) break;
                        }
                        probs_.resize(keep);
                        cand_.resize(keep);
                        total_p = cum;
                    } else {
                        // Ultra-rare subnormal fallback: include dropped items and re-sort.
                        cand_.clear();
                        for (int i = 0; i < V; ++i) {
                            const float v = logits[static_cast<size_t>(i)];
                            if (std::isfinite(v) && (i == best_id || v >= min_p_floor)) {
                                cand_.emplace_back(v, static_cast<int32_t>(i));
                            }
                        }
                        std::sort(cand_.begin(), cand_.end(), cmp_desc);
                        total_p = 0.0;
                        probs_.resize(cand_.size());
                        for (size_t i = 0; i < cand_.size(); ++i) {
                            const double p = std::exp(static_cast<double>(cand_[i].first - max_logit) * inv_temp);
                            probs_[i] = p;
                            total_p += p;
                        }
                        const double target_cum = top_p_d * total_p;
                        double cum = 0.0;
                        size_t keep = 0;
                        for (size_t i = 0; i < probs_.size(); ++i) {
                            cum += probs_[i];
                            keep = i + 1;
                            if (cum >= target_cum) break;
                        }
                        probs_.resize(keep);
                        cand_.resize(keep);
                        total_p = cum;
                    }
                }
            }
        }

        if (total_p <= 0.0 || !std::isfinite(total_p)) {
            out_dist.emplace_back(cand_[0].second, 1.0);
            return;
        }

        const double inv_tot = 1.0 / total_p;
        out_dist.reserve(cand_.size());
        for (size_t i = 0; i < cand_.size(); ++i) {
            out_dist.emplace_back(cand_[i].second, probs_[i] * inv_tot);
        }
    }

    int32_t sample_from_dist(const std::vector<std::pair<int32_t, double>> & dist) {
        if (dist.empty()) return 0;
        if (dist.size() == 1) return dist[0].first;
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        const double r = udist(rng_);
        double acc = 0.0;
        for (const auto & kv : dist) {
            acc += kv.second;
            if (r <= acc) {
                return kv.first;
            }
        }
        return dist.back().first;
    }

    GossSamplingParams                      params_{};
    std::mt19937_64                         rng_{};
    std::vector<std::pair<float, int32_t>>  cand_;
    std::vector<double>                     probs_;
    std::vector<std::pair<int32_t, double>> target_dist_;
    std::vector<std::pair<int32_t, double>> residual_;
    std::vector<float>                      pen_scratch_;
};

/// Stop-string filter for both streaming and non-streaming generation.
/// Holds back only the longest suffix that could still complete a stop string.
// Largest prefix of `s` (at most `limit` bytes) that ends on a complete UTF-8
// scalar. An incomplete trailing scalar, if any, is excluded so callers can
// replace it with U+FFFD instead of emitting invalid UTF-8.
inline size_t goss_utf8_complete_prefix(const std::string & s, size_t limit) {
    if (limit > s.size()) limit = s.size();
    if (limit == 0) return 0;
    size_t j = limit - 1;
    size_t back = 0;
    while (j > 0 && (static_cast<uint8_t>(s[j]) & 0xC0u) == 0x80u && back < 3) {
        --j;
        ++back;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[j]);
    size_t need = 1;
    if (b0 < 0x80u) need = 1;
    else if (b0 >= 0xC2u && b0 <= 0xDFu) need = 2;
    else if (b0 >= 0xE0u && b0 <= 0xEFu) need = 3;
    else if (b0 >= 0xF0u && b0 <= 0xF4u) need = 4;
    else return j; // invalid lead byte: keep everything before it
    if (j + need > limit) return j;
    return limit;
}

class GossStopFilter {
public:
    explicit GossStopFilter(const std::vector<std::string> & stops = {}) {
        reset(stops);
    }

    void reset(const std::vector<std::string> & stops) {
        stops_.clear();
        for (const auto & s : stops) {
            if (!s.empty()) stops_.push_back(s);
        }
        holdback_.clear();
        stopped_ = false;
    }

    std::string push(const std::string & text) {
        if (stopped_) return {};
        if (stops_.empty()) return text;

        holdback_ += text;

        size_t best_pos = std::string::npos;
        for (const auto & s : stops_) {
            const size_t pos = holdback_.find(s);
            if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos)) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            stopped_ = true;
            std::string out = holdback_.substr(0, best_pos);
            holdback_.clear();
            return out;
        }

        size_t max_overlap = 0;
        for (const auto & s : stops_) {
            const size_t lim = std::min(holdback_.size(), s.size() - 1);
            for (size_t k = lim; k > max_overlap; --k) {
                if (holdback_.compare(holdback_.size() - k, k, s, 0, k) == 0) {
                    max_overlap = k;
                    break;
                }
            }
        }

        size_t emit_len = holdback_.size() - max_overlap;
        // Never emit a partial UTF-8 scalar, including when the input chunk
        // itself arrived split across token boundaries.
        emit_len = goss_utf8_complete_prefix(holdback_, emit_len);
        if (emit_len == 0) return {};

        std::string out = holdback_.substr(0, emit_len);
        holdback_.erase(0, emit_len);
        return out;
    }

    std::string flush() {
        if (stopped_ || holdback_.empty()) {
            holdback_.clear();
            return {};
        }
        const size_t good = goss_utf8_complete_prefix(holdback_, holdback_.size());
        std::string out = holdback_.substr(0, good);
        if (good < holdback_.size()) {
            // A truncated multi-byte scalar is not valid UTF-8 in a JSON body.
            out += "\xEF\xBF\xBD";
        }
        holdback_.clear();
        return out;
    }

    bool stopped() const noexcept { return stopped_; }

private:
    std::vector<std::string> stops_;
    std::string              holdback_;
    bool                     stopped_ = false;
};

} // namespace goss
