// SPDX-License-Identifier: MIT

// Zero-GPU tests for the v1.0 logit penalties (P1 M1).
//
// The critical property is *stepping*: `verify_rejection` must apply exactly the
// same penalty state to row i as the n=1 loop applies after generating i tokens.
// A wrong overlay order changes the second generated token, so the greedy
// comparison below is exact and deterministic.

#include "goss_sampler.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string & what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

std::vector<float> rows(int n_rows, int V, float a, float b) {
    std::vector<float> r(static_cast<size_t>(n_rows) * V, 0.0f);
    for (int i = 0; i < n_rows; ++i) {
        r[static_cast<size_t>(i) * V + 1] = a;
        r[static_cast<size_t>(i) * V + 2] = b;
    }
    return r;
}

// n=1 reference: one token per row, penalty state updated after each token.
std::vector<int32_t> greedy_reference(const std::vector<float> & all, int rows_n, int V,
                                      const goss::GossPenaltyParams & pp,
                                      const std::vector<int32_t> & anchor) {
    goss::GossSamplingParams sp;
    sp.temperature = 0.0f;
    sp.penalties = pp;
    goss::GossSampler s(sp);
    goss::GossPenaltyState st;
    st.reset(V, pp);
    for (int32_t t : anchor) st.add(t);
    std::vector<int32_t> out;
    for (int i = 0; i < rows_n; ++i) {
        const int32_t tok = s.argmax_penalized(all.data() + static_cast<size_t>(i) * V, V, &st);
        out.push_back(tok);
        st.add(tok);
    }
    return out;
}

void test_greedy_stepping(const char * name, goss::GossPenaltyParams pp,
                          std::vector<int32_t> anchor) {
    constexpr int V = 4;
    constexpr int R = 8;
    const auto all = rows(R, V, 5.0f, 4.9f);

    const auto ref = greedy_reference(all, R, V, pp, anchor);
    // At least one flip is required, otherwise the test cannot detect stepping.
    bool flipped = false;
    for (size_t i = 1; i < ref.size(); ++i) flipped |= (ref[i] != ref[0]);
    check(flipped, std::string(name) + ": fixture produces a token flip");

    goss::GossSamplingParams sp;
    sp.temperature = 0.0f;
    sp.penalties = pp;
    goss::GossSampler s(sp);
    goss::GossPenaltyState st;
    st.reset(V, pp);
    for (int32_t t : anchor) st.add(t);

    std::vector<int32_t> draft(ref.begin(), ref.end() - 1);
    const auto got = s.greedy_verify_rejection(all.data(), V, draft, &st);
    check(got == ref, std::string(name) + ": stepped verify matches n=1 sequence");
    check(st.overlay_size() == 0, std::string(name) + ": overlay cleared after verify");
}

} // namespace

int main() {
    using goss::GossPenaltyParams;

    {
        GossPenaltyParams pp;
        pp.frequency = 0.2f;
        pp.last_n = -1;
        test_greedy_stepping("frequency full-prefix", pp, {});
    }
    {
        GossPenaltyParams pp;
        pp.frequency = 0.2f;
        pp.last_n = 2;
        test_greedy_stepping("frequency windowed", pp, {});
    }
    {
        GossPenaltyParams pp;
        pp.repetition = 2.0f;
        pp.last_n = -1;
        test_greedy_stepping("repetition", pp, {});
    }
    {
        GossPenaltyParams pp;
        pp.presence = 1.0f;
        pp.last_n = -1;
        test_greedy_stepping("presence", pp, {});
    }
    {
        GossPenaltyParams pp;
        pp.frequency = 0.2f;
        pp.last_n = -1;
        test_greedy_stepping("seeded anchor", pp, {3});
    }

    // --- penalty math on the raw row ---------------------------------------
    {
        constexpr int V = 4;
        GossPenaltyParams pp;
        pp.repetition = 2.0f;
        pp.presence = 0.5f;
        pp.frequency = 0.25f;
        pp.last_n = -1;
        goss::GossPenaltyState st;
        st.reset(V, pp);
        st.add(1);
        st.add(1);
        std::vector<float> row = {0.0f, 4.0f, 2.0f, 0.0f};
        st.apply(row.data(), V);
        // 4/2 - 0.25*2 - 0.5 = 1.0
        check(row[1] == 1.0f, "repetition + frequency + presence combine exactly");
        // Negative logits multiply by r instead of dividing.
        st.reset(V, pp);
        st.add(2);
        std::vector<float> neg = {0.0f, 0.0f, -4.0f, 0.0f};
        st.apply(neg.data(), V);
        check(neg[2] == -8.0f - 0.25f - 0.5f, "negative logit multiplied by repetition");
        // last_n = 0 disables all penalties (llama.cpp convention).
        pp.last_n = 0;
        check(!pp.active(), "last_n=0 disables penalties");
        GossPenaltyParams off;
        check(!off.active(), "default penalties are inactive");
        off.last_n = -1;
        check(!off.active(), "identity values stay inactive");
        off.presence = 0.1f;
        check(off.active(), "one non-neutral term activates penalties");
    }

    // --- stochastic single-step parity ------------------------------------
    {
        constexpr int V = 6;
        goss::GossSamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        sp.seed = 1234;
        sp.penalties.frequency = 0.3f;
        sp.penalties.last_n = -1;

        std::vector<float> row = {0.1f, 0.4f, -0.2f, 0.0f, 0.3f, -0.5f};
        goss::GossPenaltyState st;
        st.reset(V, sp.penalties);
        st.add(1);
        st.add(1);
        st.add(3);

        goss::GossSampler a(sp);
        const int32_t direct = a.sample_penalized(row.data(), V, &st);

        goss::GossSampler b(sp);
        goss::GossPenaltyState st2;
        st2.reset(V, sp.penalties);
        st2.add(1);
        st2.add(1);
        st2.add(3);
        const auto seq = b.verify_rejection(row.data(), V, {}, {}, &st2);
        check(seq.size() == 1, "empty draft returns exactly the bonus token");
        check(seq[0] == direct, "stochastic verify bonus == sample_penalized (same seed)");
    }

    // --- stochastic multi-step: penalties applied on every row ------------
    {
        constexpr int V = 5;
        constexpr int R = 6;
        goss::GossSamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        sp.seed = 77;
        sp.penalties.presence = 1.0f;
        sp.penalties.last_n = -1;

        auto all = rows(R, V, 1.0f, 0.9f);
        std::vector<int32_t> draft = {1, 2, 1, 2, 1};
        // q_x = 1e-12 > 0 and p_x >= q_x for any token in the filtered dist,
        // so every draft token is accepted; the bonus comes from row 5.
        std::vector<std::vector<std::pair<int32_t, float>>> q;
        for (int32_t t : draft) q.push_back({{t, 1e-12f}});

        goss::GossSampler s(sp);
        goss::GossPenaltyState st;
        st.reset(V, sp.penalties);
        const auto out = s.verify_rejection(all.data(), V, draft, q, &st);
        check(out.size() == draft.size() + 1, "all-accepted draft returns n+1 tokens");
        bool prefix_ok = true;
        for (size_t i = 0; i < draft.size(); ++i) prefix_ok &= (out[i] == draft[i]);
        check(prefix_ok, "accepted stochastic prefix preserved");
        for (int32_t t : out) check(t >= 0 && t < V, "token id in range");
        check(st.overlay_size() == 0, "stochastic overlay cleared");
    }

    // --- SAM auto-disable predicate (mirrors goss_server) ------------------
    {
        goss::GossSamplingParams sp;
        sp.temperature = 0.0f;
        sp.penalties.presence = 0.5f;
        const bool sam_enabled = true;
        const bool sam_after = sam_enabled && !(sp.is_greedy() && sp.has_penalties());
        check(sp.is_greedy() && sp.has_penalties(), "greedy + penalties detected");
        check(!sam_after, "SAM auto-disabled under greedy penalties");
        sp.penalties = {};
        check(sam_enabled && !(sp.is_greedy() && sp.has_penalties()),
              "SAM stays enabled without penalties");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                checks, failures);
    return failures == 0 ? 0 : 1;
}
