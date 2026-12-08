// SPDX-License-Identifier: MIT

// Zero-GPU tests & microbenchmark for GossSampler CPU fast-path (D5-4):
//   - Bit-for-bit parity (0 ID diffs, max_prob_diff <= 1e-12) vs full-sort reference
//   - Edge cases: top_k > V, top_k == 0, min_p + top_p cutoffs, hairline fallback,
//     exact tie-breaking (smaller ID wins), NaN/Inf/all-NaN, V=1/8/135400/248320
//   - sample_with_dist() sum-to-1 and seed determinism
//   - Optional `--bench <path.f32>` on real dumped [8, 135400] RX 6800 logits

#include "goss_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string & what) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2u == 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

double quantile_of(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1u, static_cast<size_t>(q * double(v.size() - 1u)))];
}

// Reference full O(V) sort implementation (exact mirror of pre-D5-4 GossSampler).
void reference_target_dist(const float * logits, int V, const goss::GossSamplingParams & params,
                           std::vector<std::pair<int32_t, double>> & out_dist) {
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
    if (params.is_greedy()) {
        out_dist.emplace_back(best_id, 1.0);
        return;
    }

    const float temp = params.temperature;
    const bool use_min_p = (params.min_p > 0.0f && params.min_p < 1.0f);
    const float min_p_floor = use_min_p
        ? (max_logit + temp * std::log(params.min_p))
        : -std::numeric_limits<float>::infinity();

    std::vector<std::pair<float, int32_t>> cand;
    for (int i = 0; i < V; ++i) {
        const float v = logits[static_cast<size_t>(i)];
        if (std::isfinite(v) && (i == best_id || v >= min_p_floor)) {
            cand.emplace_back(v, static_cast<int32_t>(i));
        }
    }
    if (cand.empty()) {
        out_dist.emplace_back(best_id, 1.0);
        return;
    }

    auto cmp_desc = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) noexcept {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    if (params.top_k > 0 && static_cast<size_t>(params.top_k) < cand.size()) {
        std::nth_element(cand.begin(), cand.begin() + params.top_k, cand.end(), cmp_desc);
        cand.resize(static_cast<size_t>(params.top_k));
    }
    std::sort(cand.begin(), cand.end(), cmp_desc);

    const double inv_temp = 1.0 / static_cast<double>(temp);
    double total_p = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        const double p = std::exp(static_cast<double>(cand[i].first - max_logit) * inv_temp);
        probs[i] = p;
        total_p += p;
    }

    if (params.top_p > 0.0f && params.top_p < 1.0f && total_p > 0.0) {
        const double target_cum = static_cast<double>(params.top_p) * total_p;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= target_cum) break;
        }
        probs.resize(keep);
        cand.resize(keep);
        total_p = cum;
    }

    if (total_p <= 0.0 || !std::isfinite(total_p)) {
        out_dist.emplace_back(cand[0].second, 1.0);
        return;
    }

    const double inv_tot = 1.0 / total_p;
    out_dist.reserve(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        out_dist.emplace_back(cand[i].second, probs[i] * inv_tot);
    }
}

void verify_parity(const std::string & label, const std::vector<float> & logits,
                   const goss::GossSamplingParams & params) {
    const int V = static_cast<int>(logits.size());
    goss::GossSampler sampler(params);
    std::vector<std::pair<int32_t, double>> ref_d, fast_d;
    reference_target_dist(logits.data(), V, params, ref_d);
    sampler.compute_distribution(logits.data(), V, fast_d);

    bool same_len = (ref_d.size() == fast_d.size());
    int id_err = same_len ? 0 : 1;
    double max_dp = 0.0;
    if (same_len) {
        for (size_t i = 0; i < ref_d.size(); ++i) {
            if (ref_d[i].first != fast_d[i].first) ++id_err;
            max_dp = std::max(max_dp, std::abs(ref_d[i].second - fast_d[i].second));
        }
    }
    check(same_len && id_err == 0 && max_dp <= 1e-12,
          label + " parity (len=" + std::to_string(ref_d.size()) + " vs " +
              std::to_string(fast_d.size()) + ", id_err=" + std::to_string(id_err) +
              ", max_dp=" + std::to_string(max_dp) + ")");
}

int run_bench(const char * path) {
    constexpr int V = 135400;
    constexpr int R = 8;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open bench logits: %s\n", path);
        return 1;
    }
    std::vector<float> logits(static_cast<size_t>(R) * V);
    if (!f.read(reinterpret_cast<char *>(logits.data()),
                static_cast<std::streamsize>(logits.size() * sizeof(float)))) {
        std::fprintf(stderr, "Short read on bench logits: %s\n", path);
        return 1;
    }

    struct BenchCase {
        const char * name;
        goss::GossSamplingParams p;
    };
    std::vector<BenchCase> cases;
    {
        goss::GossSamplingParams p;
        p.temperature = 0.7f; p.top_k = 40; p.min_p = 0.05f; p.top_p = 0.95f; p.seed = 42;
        cases.push_back({"stoch_default", p});
    }
    {
        goss::GossSamplingParams p;
        p.temperature = 1.0f; p.top_k = 20; p.min_p = 0.0f; p.top_p = 0.95f; p.seed = 42;
        cases.push_back({"stoch_q5", p});
    }
    {
        goss::GossSamplingParams p;
        p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.95f; p.seed = 42;
        cases.push_back({"stoch_pure_topp", p});
    }

    std::vector<std::pair<int32_t, double>> ref_d, fast_d;
    bool all_ok = true;
    for (const auto & c : cases) {
        int id_err = 0;
        double max_dp = 0.0;
        goss::GossSampler sampler(c.p);
        for (int r = 0; r < R; ++r) {
            const float * row = logits.data() + static_cast<size_t>(r) * V;
            reference_target_dist(row, V, c.p, ref_d);
            sampler.compute_distribution(row, V, fast_d);
            if (ref_d.size() != fast_d.size()) {
                ++id_err;
            } else {
                for (size_t i = 0; i < ref_d.size(); ++i) {
                    if (ref_d[i].first != fast_d[i].first) ++id_err;
                    max_dp = std::max(max_dp, std::abs(ref_d[i].second - fast_d[i].second));
                }
            }
        }
        // Negative control: mutating row 0 token 0 must change top candidate.
        std::vector<float> mut(logits.begin(), logits.begin() + V);
        mut[0] += 50.0f;
        sampler.compute_distribution(mut.data(), V, fast_d);
        reference_target_dist(logits.data(), V, c.p, ref_d);
        if (fast_d[0].first == ref_d[0].first && ref_d[0].first != 0) all_ok = false;
        if (id_err != 0 || max_dp > 1e-12) all_ok = false;

        std::vector<double> t_ref, t_fast;
        for (int rep = 0; rep < 8; ++rep) {
            for (int r = 0; r < R; ++r) {
                const float * row = logits.data() + static_cast<size_t>(r) * V;
                const auto t0 = Clock::now();
                reference_target_dist(row, V, c.p, ref_d);
                volatile int32_t rtok = ref_d[0].first;
                (void)rtok;
                const double rms = ms_since(t0);
                if (rep >= 2) t_ref.push_back(rms);

                const auto t1 = Clock::now();
                volatile int32_t ftok = sampler.sample(row, V);
                (void)ftok;
                const double fms = ms_since(t1);
                if (rep >= 2) t_fast.push_back(fms);
            }
        }
        const double rm = median_of(t_ref), fm = median_of(t_fast);
        std::printf("%-18s id_err=%d max_dp=%.2e | ref=%.3f ms (p95=%.3f) -> fast=%.3f ms (p95=%.3f) | %.2fx\n",
                    c.name, id_err, max_dp, rm, quantile_of(t_ref, 0.95),
                    fm, quantile_of(t_fast, 0.95), rm / fm);
    }
    return all_ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 3 && std::string(argv[1]) == "--bench") {
        return run_bench(argv[2]);
    }

    // 1. Realistic skewed logit distributions at V = 135,400 and V = 248,320
    auto make_skewed = [](int V, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist(-2.0f, 3.0f);
        std::vector<float> logits(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) logits[static_cast<size_t>(i)] = dist(rng);
        logits[42] = 24.5f;
        logits[1000] = 22.8f;
        logits[7] = 21.9f;
        logits[V - 1] = 20.5f;
        return logits;
    };

    const auto logits_135k = make_skewed(135400, 12345ULL);
    const auto logits_248k = make_skewed(248320, 67890ULL);

    for (const auto & pair : std::vector<std::pair<std::string, const std::vector<float> *>>{
             {"135k", &logits_135k}, {"248k", &logits_248k}}) {
        const std::string & tag = pair.first;
        const auto & logits = *pair.second;

        {
            goss::GossSamplingParams p;
            p.temperature = 0.7f; p.top_k = 40; p.min_p = 0.05f; p.top_p = 0.95f;
            verify_parity(tag + " stoch_default", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 20; p.min_p = 0.0f; p.top_p = 0.95f;
            verify_parity(tag + " stoch_q5", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.95f;
            verify_parity(tag + " stoch_pure_topp", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.5f;
            verify_parity(tag + " stoch_tight_topp", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.9999f;
            verify_parity(tag + " stoch_wide_topp", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 0.8f; p.top_k = 300000; p.min_p = 0.0f; p.top_p = 0.9f;
            verify_parity(tag + " stoch_large_topk", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 0.9f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 1.0f;
            verify_parity(tag + " stoch_no_filter", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 0; p.min_p = 1e-7f; p.top_p = 0.95f;
            verify_parity(tag + " min_p_below_precut", logits, p);
        }
        {
            goss::GossSamplingParams p;
            p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.01f; p.top_p = 0.95f;
            verify_parity(tag + " min_p_above_precut", logits, p);
        }
    }

    // 2. Adversarial hairline distribution triggering exact fallback
    {
        constexpr int V = 135400;
        const double tail_budget = (1.0 - 0.95) / double(V);
        const float pre_cut = static_cast<float>(std::log(tail_budget));
        std::vector<float> adv(V, pre_cut - 1e-4f);
        adv[0] = 0.0f;
        // Put mass right around 0.95 boundary so upper bound triggers exact pass
        adv[1] = std::log(18.9f);
        adv[0] = std::log(19.0f); // max
        // Normalize relative to max: second has exp(log(18.9) - log(19.0)) = 0.9947 -> already > 0.95
        // Now construct true hairline: max=0, second=log(0.95 * (1 + 0.05) - 1) ~ -0.05? No:
        // top_p * total_kept = 0.95 * (1 + exp(-0.052)) ~ 1.852 -> 1.0 < 1.852, 1.0 + exp(-0.052) >= 1.949
        // With many dropped elements right below pre_cut, ub_drop ~ 0.05, pushing 0.95*(1+ub_drop) > 1.0!
        std::vector<float> hairline(V, pre_cut - 1e-5f);
        hairline[0] = 0.0f;
        hairline[1] = static_cast<float>(std::log(18.999)); // max ~ 2.944
        hairline[2] = 0.0f; // exp(0 - 2.944) ~ 0.0526, ratio 1 / 1.0526 = 0.95002 -> hairline!
        goss::GossSamplingParams p;
        p.temperature = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.95f;
        verify_parity("adversarial hairline fallback", hairline, p);
    }

    // 3. Exact tie-breaking (smaller token ID wins), NaN / Inf / all-NaN, tiny V
    {
        std::vector<float> ties = {1.0f, 5.0f, 5.0f, 5.0f, 5.0f,
                                   std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity()};
        for (int k : {0, 1, 2, 3, 8}) {
            goss::GossSamplingParams p;
            p.temperature = 0.8f; p.top_k = k; p.min_p = 0.0f; p.top_p = 0.95f;
            verify_parity("ties+nonfinite k=" + std::to_string(k), ties, p);
        }
        verify_parity("V=1", std::vector<float>{3.14f}, goss::GossSamplingParams{});
        verify_parity("all NaN", std::vector<float>(16, std::numeric_limits<float>::quiet_NaN()),
                      goss::GossSamplingParams{});
    }

    // 4. sample_with_dist() sum-to-1 and seed determinism
    {
        goss::GossSamplingParams p;
        p.temperature = 1.0f; p.top_k = 20; p.min_p = 0.0f; p.top_p = 0.95f; p.seed = 42;
        goss::GossSampler s1(p), s2(p);
        std::vector<std::pair<int32_t, float>> q1, q2;
        const int32_t t1 = s1.sample_with_dist(logits_135k.data(), static_cast<int>(logits_135k.size()), q1);
        const int32_t t2 = s2.sample_with_dist(logits_135k.data(), static_cast<int>(logits_135k.size()), q2);
        check(t1 == t2 && q1 == q2, "sample_with_dist deterministic for identical seed");
        double sum_q = 0.0;
        for (const auto & kv : q1) sum_q += kv.second;
        check(std::abs(sum_q - 1.0) < 1e-5, "sample_with_dist probabilities sum to 1");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
