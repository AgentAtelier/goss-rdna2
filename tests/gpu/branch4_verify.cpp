// SPDX-License-Identifier: MIT
#include "goss2_dmtp.hpp"
#include "goss2_mall_drafter.hpp"
#include "goss2_native_mtp.hpp"
#include "goss2_spec_compat.hpp"
#include "goss2_spine.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss_sam.hpp"
#include "goss_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int g_failures = 0;

void fail(const char * msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
}

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::vector<int32_t> make_prompt(uint32_t n, uint32_t salt = 1u) {
    std::vector<int32_t> toks(n);
    for (uint32_t i = 0u; i < n; ++i) {
        toks[i] = static_cast<int32_t>(((uint64_t(i) * 1315423911ull + salt * 2654435761ull) % 45000ull) + 100ull);
    }
    return toks;
}

std::vector<int32_t> load_code_prompt(const goss::GossTokenizer & tok, uint32_t target_len) {
    std::ifstream sf("engine/src/goss2_spine.cpp");
    std::string text((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    if (text.size() > 16384u) text.resize(16384u);
    auto base = tok.encode(text);
    if (base.empty()) return make_prompt(target_len, 7u);
    std::vector<int32_t> out;
    out.reserve(target_len);
    while (out.size() < target_len) {
        const size_t take = std::min<size_t>(target_len - out.size(), base.size());
        out.insert(out.end(), base.begin(), base.begin() + take);
    }
    return out;
}

std::vector<int32_t> load_csv_tokens(const std::string & csv_path, size_t max_tokens = 0u) {
    if (!std::filesystem::exists(csv_path)) {
        throw std::runtime_error("CSV file not found: " + csv_path);
    }
    std::ifstream cf(csv_path);
    std::string contents((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    std::vector<int32_t> ids;
    if (max_tokens > 0u) ids.reserve(max_tokens);
    const char * p = contents.data();
    const char * end = p + contents.size();
    while (p < end && (max_tokens == 0u || ids.size() < max_tokens)) {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == ',' || *p == '\t')) ++p;
        if (p >= end) break;
        char * nxt = nullptr;
        const long v = std::strtol(p, &nxt, 10);
        if (nxt == p) { ++p; continue; }
        ids.push_back(static_cast<int32_t>(v));
        p = nxt;
    }
    return ids;
}

size_t count_exact_matches(const std::vector<int32_t> & ref, const std::vector<int32_t> & cand, int * first_diff_out = nullptr) {
    const size_t n = std::min(ref.size(), cand.size());
    size_t exact = 0u;
    int first_diff = -1;
    for (size_t i = 0u; i < n; ++i) {
        if (ref[i] == cand[i]) {
            ++exact;
        } else if (first_diff < 0) {
            first_diff = static_cast<int>(i);
        }
    }
    if (first_diff < 0 && ref.size() != cand.size()) first_diff = static_cast<int>(n);
    if (first_diff_out != nullptr) *first_diff_out = first_diff;
    return exact;
}

int32_t argmax_token(const std::vector<float> & logits, uint32_t * nonfinite_out = nullptr) {
    uint32_t bad = 0u;
    int32_t best_id = 0;
    float best_val = -1e30f;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            ++bad;
            continue;
        }
        if (v > best_val) {
            best_val = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    if (nonfinite_out != nullptr) *nonfinite_out = bad;
    return best_id;
}

int32_t argmax_row(const float * row, size_t V, uint32_t * nonfinite_out = nullptr) {
    uint32_t bad = 0u;
    int32_t best_id = 0;
    float best_val = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        const float v = row[i];
        if (!std::isfinite(v)) {
            ++bad;
            continue;
        }
        if (v > best_val) {
            best_val = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    if (nonfinite_out != nullptr) *nonfinite_out = bad;
    return best_id;
}

inline double tranche_ratio_R(bool is_mallard, int32_t pos) noexcept {
    if (!is_mallard) {
        if (pos < 12000) return 1.138;
        if (pos < 28000) return 1.186;
        if (pos < 49000) return 1.213;
        return 1.376;
    }
    if (pos < 12000) return 1.198;
    if (pos < 28000) return 1.218;
    if (pos < 49000) return 1.242;
    return 1.280;
}

goss2::SpineConfig make_base_w4_cfg(uint32_t ctx, uint32_t pool, uint32_t active,
                                    uint32_t sparse_prefill, uint32_t ub) {
    goss2::SpineConfig cfg{};
    cfg.model_path = "models/trunks/daisyrose-27b-w4h1024-p1g.goss";
    cfg.trunk_format = goss2::TrunkFormat::SymW4G256;
    cfg.verify_sha256 = false;
    cfg.ledger.ctx_len = ctx;
    cfg.ledger.pool_tokens = pool;
    cfg.ledger.active_tokens = active;
    cfg.ledger.ub = ub;
    cfg.sparse_prefill_tokens = sparse_prefill;
    cfg.prefill_a4 = goss2::PrefillA4Mode::All;
    cfg.prefill_pv_mode = goss2::PrefillPvMode::Auto;
    cfg.prefill_flush_mode = goss2::PrefillFlushMode::LazyEvict;
    cfg.gpu_prefill_topk = true;
    return cfg;
}

struct SpecRunResult {
    std::vector<int32_t> tokens;
    size_t spec_steps = 0;
    size_t sam_hits   = 0;
    size_t g1_steps   = 0;
    size_t g2_steps   = 0;
    double decode_sec = 0.0;
    double tok_s() const { return decode_sec > 0.0 ? double(tokens.size()) / decode_sec : 0.0; }
    double tau() const { return spec_steps > 0 ? double(tokens.size()) / double(spec_steps) : 0.0; }
};

std::vector<int32_t> run_n1_from_node(goss2::Goss2Spine & spine, goss2::NodeId node,
                                      const std::vector<float> & pf_logits, uint32_t n_gen) {
    std::vector<int32_t> out;
    out.reserve(n_gen);
    std::vector<float> logits = pf_logits;
    for (uint32_t i = 0; i < n_gen; ++i) {
        const int32_t tok = argmax_token(logits);
        out.push_back(tok);
        if (i + 1u < n_gen) {
            spine.forward(node, &tok, 1u, true, logits.data());
        }
    }
    return out;
}

std::vector<int32_t> run_n1_greedy(goss2::Goss2Spine & spine, const std::vector<int32_t> & prompt, uint32_t n_gen) {
    const auto node = spine.create_root();
    std::vector<float> logits(spine.vocab_size());
    spine.forward(node, prompt.data(), static_cast<uint32_t>(prompt.size()), true, logits.data());
    auto out = run_n1_from_node(spine, node, logits, n_gen);
    spine.release_node(node);
    return out;
}

std::vector<int32_t> run_n1_greedy_split(goss2::Goss2Spine & spine, const std::vector<int32_t> & prompt,
                                         uint32_t split_at, uint32_t n_gen) {
    const auto node = spine.create_root();
    std::vector<float> logits(spine.vocab_size());
    if (split_at > 0u && split_at < prompt.size()) {
        spine.forward(node, prompt.data(), split_at, false, nullptr);
        spine.forward(node, prompt.data() + split_at, static_cast<uint32_t>(prompt.size()) - split_at, true, logits.data());
    } else {
        spine.forward(node, prompt.data(), static_cast<uint32_t>(prompt.size()), true, logits.data());
    }
    auto out = run_n1_from_node(spine, node, logits, n_gen);
    spine.release_node(node);
    return out;
}

struct SpecLoopOpts {
    bool use_sam         = false;
    int  sam_min_match   = 4;
    bool adaptive_draft  = true;
    uint32_t mtp_steps   = 2u;
    uint32_t max_draft   = 7u;
};

// Runs speculative greedy generation on an already-prefilled node with dmtp/mtp initialized as needed.
// Leaves node at committed end of Turn 1 and returns generated tokens + stats.
SpecRunResult run_spec_on_node(
        goss2::Goss2Spine & spine,
        goss2::NodeId node,
        const std::vector<int32_t> & prompt_tokens,
        const std::vector<float> & prefill_logits,
        float * d_h_cur,
        goss2::Goss2NativeMtp * mtp,
        goss2::Goss2DmtpDrafter * dmtp,
        const SpecLoopOpts & opts,
        uint32_t n_gen) {
    SpecRunResult res{};
    const size_t V = spine.vocab_size();
    const size_t D = goss2::Goss2NativeMtp::kDModel;

    goss::GossSuffixDrafter sam;
    if (opts.use_sam) {
        sam.reset(prompt_tokens.size() + n_gen);
        for (int32_t t : prompt_tokens) sam.append(t);
    }

    std::vector<float> verify_logits(8u * V);
    std::vector<float> last_logits = prefill_logits;
    uint32_t cur_len = static_cast<uint32_t>(prompt_tokens.size());

    bool have_cur = false;
    int32_t cur_tok = 0;
    float adapt_calib = 0.90f;
    float adapt_pt1   = 0.78f;

    const auto t0 = Clock::now();
    while (res.tokens.size() < n_gen) {
        if (!have_cur) {
            const int32_t tok = argmax_token(last_logits);
            res.tokens.push_back(tok);
            ++res.spec_steps;
            if (res.tokens.size() >= n_gen) break;
            cur_tok = tok;
            have_cur = true;
        }

        const uint32_t rem = n_gen - static_cast<uint32_t>(res.tokens.size());
        const uint32_t max_d = (rem > 1u) ? std::min<uint32_t>(opts.max_draft, rem - 1u) : 0u;
        const int32_t cur_pos = static_cast<int32_t>(cur_len);
        int32_t verify_toks[8]{};
        verify_toks[0] = cur_tok;

        std::vector<int32_t> draft_vec;
        float p_surv[8]{};
        uint32_t used_cont_n = 0u;
        uint32_t used_df_n   = 0u;
        bool used_dmtp_cont  = false;
        bool used_dflash2    = false;

        if (max_d > 0u && opts.use_sam) {
            const auto m = sam.lookup_next(cur_tok, opts.sam_min_match, static_cast<int>(max_d));
            if (m.draft_len > 0) {
                draft_vec.assign(m.draft_tokens, m.draft_tokens + m.draft_len);
                for (int i = 0; i < m.draft_len; ++i) verify_toks[1 + i] = m.draft_tokens[i];
                ++res.sam_hits;
                ++res.g2_steps;
            }
        }
        if (max_d > 0u && draft_vec.empty() && dmtp != nullptr && dmtp->initialized()) {
            if (dmtp->has_t1_residual() && mtp != nullptr && mtp->initialized()) {
                int32_t t1 = 0;
                mtp->propose_one_for_dmtp(spine, cur_tok, d_h_cur, cur_pos, t1);
                verify_toks[1] = t1;
                draft_vec.push_back(t1);
                const uint32_t max_cont = dmtp->header().block_size > 2u ? (dmtp->header().block_size - 2u) : 0u;
                const uint32_t n_cont   = std::min<uint32_t>(max_cont, max_d - 1u);
                if (n_cont > 0u) {
                    int32_t tmp_cont[8]{};
                    dmtp->propose_greedy_dmtp(spine, cur_tok, t1, mtp->last_h_mtp_normed(),
                                              static_cast<uint32_t>(cur_pos), n_cont, tmp_cont,
                                              true, p_surv);
                    uint32_t use_cont = n_cont;
                    if (opts.adaptive_draft && dmtp->has_selector() && n_cont > 2u) {
                        double e4 = 1.0 + double(adapt_pt1)
                                  * (1.0 + std::clamp(double(adapt_calib) * double(p_surv[0]), 0.0, 1.0)
                                         + std::clamp(double(adapt_calib) * double(p_surv[1]), 0.0, 1.0));
                        double e8 = e4;
                        for (uint32_t j = 2u; j < n_cont; ++j) {
                            e8 += double(adapt_pt1) * std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                        }
                        if ((e8 / e4) > tranche_ratio_R(spine.mallard_active(), cur_pos)) {
                            use_cont = n_cont;
                            ++res.g2_steps;
                        } else {
                            use_cont = 2u;
                            ++res.g1_steps;
                        }
                    }
                    used_cont_n    = use_cont;
                    used_dmtp_cont = true;
                    for (uint32_t i = 0u; i < use_cont; ++i) {
                        verify_toks[2u + i] = tmp_cont[i];
                        draft_vec.push_back(tmp_cont[i]);
                    }
                }
            } else {
                const uint32_t max_df = dmtp->header().block_size > 1u ? (dmtp->header().block_size - 1u) : 0u;
                const uint32_t n_df   = std::min<uint32_t>(max_df, max_d);
                if (n_df > 0u) {
                    int32_t tmp_df[8]{};
                    dmtp->propose_greedy_dflash2(spine, cur_tok, static_cast<uint32_t>(cur_pos),
                                                 n_df, tmp_df, p_surv);
                    uint32_t use_df = n_df;
                    if (opts.adaptive_draft && dmtp->has_selector() && n_df > 3u) {
                        double e4 = 1.0;
                        for (uint32_t j = 0u; j < 3u; ++j) {
                            e4 += std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                        }
                        double e8 = e4;
                        for (uint32_t j = 3u; j < n_df; ++j) {
                            e8 += std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                        }
                        if ((e8 / e4) > tranche_ratio_R(spine.mallard_active(), cur_pos)) {
                            use_df = n_df;
                            ++res.g2_steps;
                        } else {
                            use_df = 3u;
                            ++res.g1_steps;
                        }
                    }
                    used_df_n    = use_df;
                    used_dflash2 = true;
                    draft_vec.resize(use_df);
                    for (uint32_t i = 0u; i < use_df; ++i) {
                        verify_toks[1u + i] = tmp_df[i];
                        draft_vec[i]        = tmp_df[i];
                    }
                }
            }
        } else if (max_d > 0u && draft_vec.empty() && mtp != nullptr && mtp->initialized() && opts.mtp_steps > 0u) {
            const uint32_t ks = std::min(opts.mtp_steps, max_d);
            draft_vec.resize(ks);
            mtp->propose_greedy(spine, cur_tok, d_h_cur, cur_pos, ks, verify_toks + 1);
            for (uint32_t i = 0u; i < ks; ++i) draft_vec[i] = verify_toks[1u + i];
        }

        const uint32_t N = 1u + static_cast<uint32_t>(draft_vec.size());
        spine.forward_verify_readonly(node, verify_toks, N, verify_logits.data());

        std::vector<int32_t> accepted;
        accepted.reserve(N);
        bool all_matched = true;
        for (uint32_t i = 0u; i < draft_vec.size(); ++i) {
            const int32_t a = argmax_row(verify_logits.data() + i * V, V);
            accepted.push_back(a);
            if (a != draft_vec[i]) {
                all_matched = false;
                break;
            }
        }
        if (all_matched) {
            const int32_t bonus = argmax_row(verify_logits.data() + draft_vec.size() * V, V);
            accepted.push_back(bonus);
        }
        ++res.spec_steps;

        if (used_dflash2 && used_df_n > 0u) {
            double pred_d = 0.0;
            for (uint32_t j = 0u; j < used_df_n; ++j) pred_d += double(p_surv[j]);
            const uint32_t k_draft_acc = (accepted.size() > 1u) ? static_cast<uint32_t>(accepted.size() - 1u) : 0u;
            const float obs = std::clamp(float(double(k_draft_acc) / std::max(0.25, pred_d)), 0.15f, 1.35f);
            adapt_calib = std::clamp(0.85f * adapt_calib + 0.15f * obs, 0.45f, 1.15f);
        } else if (used_dmtp_cont && used_cont_n > 0u) {
            const float t1_hit = (accepted.size() >= 2u) ? 1.0f : 0.0f;
            adapt_pt1 = std::clamp(0.85f * adapt_pt1 + 0.15f * t1_hit, 0.30f, 0.98f);
            if (accepted.size() >= 2u) {
                double pred_c = 0.0;
                for (uint32_t j = 0u; j < used_cont_n; ++j) pred_c += double(p_surv[j]);
                const uint32_t k_cont_acc = static_cast<uint32_t>(accepted.size() - 2u);
                const float obs = std::clamp(float(double(k_cont_acc) / std::max(0.25, pred_c)), 0.15f, 1.35f);
                adapt_calib = std::clamp(0.85f * adapt_calib + 0.15f * obs, 0.45f, 1.15f);
            }
        }

        uint32_t k_commit = 0u;
        bool keep_going = false;
        for (size_t i = 0; i < accepted.size(); ++i) {
            res.tokens.push_back(accepted[i]);
            if (res.tokens.size() >= n_gen) {
                k_commit = static_cast<uint32_t>(i + 1u);
                have_cur = false;
                break;
            }
            if (i + 1u == accepted.size()) {
                k_commit = static_cast<uint32_t>(accepted.size());
                cur_tok = accepted[i];
                have_cur = true;
                keep_going = true;
            }
        }
        if (k_commit == 0u) k_commit = 1u;

        if (mtp != nullptr && mtp->initialized() && d_h_cur != nullptr) {
            const float * spine_h = spine.last_hidden_device();
            if (keep_going) {
                if (mtp->kv_end_pos() + 1 <= cur_pos) {
                    mtp->advance_kv(spine, &verify_toks[0], d_h_cur, 1u, cur_pos);
                }
                const int32_t start_j = std::max(1, mtp->kv_end_pos() + 1 - cur_pos);
                if (static_cast<uint32_t>(start_j) < k_commit) {
                    mtp->advance_kv(spine, verify_toks + start_j,
                                    spine_h + static_cast<size_t>(start_j - 1) * D,
                                    k_commit - static_cast<uint32_t>(start_j),
                                    cur_pos + start_j);
                }
            }
            HIP_CHECK(hipMemcpyAsync(d_h_cur, spine_h + static_cast<size_t>(k_commit - 1u) * D,
                                     D * sizeof(float), hipMemcpyDeviceToDevice, spine.compute_stream()));
            HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
        }
        if (opts.use_sam && keep_going) {
            for (uint32_t j = 0u; j < k_commit; ++j) sam.append(verify_toks[j]);
        }
        spine.commit_verify(node, k_commit);
        // Bug 1 fix: always inject committed verify taps regardless of keep_going.
        if (dmtp != nullptr && dmtp->initialized()) {
            dmtp->inject_verify_taps(spine, k_commit, static_cast<uint32_t>(cur_pos));
        }
        cur_len += k_commit;
        if (!keep_going) break;
    }
    res.decode_sec = elapsed_sec(t0);
    return res;
}

// =============================================================================
// Check 1: Unified Drafter Parity + Multi-Turn DMTP Continuity + Goss2MallDrafter
// =============================================================================
void run_check_1_drafters(const goss::GossTokenizer & tok) {
    std::printf("\n=== Check 1: Unified Drafter Parity, Multi-Turn DMTP, & Goss2MallDrafter ===\n");
    const std::string dflash_path = "models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm";
    const std::string dmtp_path   = "models/drafters/dmtp-qwen38-27b-w4g256-p1g.g2dm";
    const std::string mtp_path    = "models/drafters/daisyrose-27b-mtp-nl4-i8-g256.g2mt";
    const std::string g2md_path   = "models/drafters/daisyrose-27b-mall-drafter-d2048-v32k.g2md";

    const auto code_512 = load_code_prompt(tok, 512u);
    const std::vector<int32_t> turn2_ext = tok.encode("\n// Turn 2 continuation test: implement helper.\n");

    // 2a. SAM-only + Native MTP + DFlash2 + Multi-Turn Continuity
    {
        goss2::G2dmHeader dhdr{};
        const uint64_t dflash_b = goss2::Goss2DmtpDrafter::estimate_vram_bytes(dflash_path, 512u, &dhdr);
        auto cfg = make_base_w4_cfg(65536u, 65536u, 16384u, 16384u, 512u);
        cfg.enable_dmtp_taps = true;
        cfg.enable_verify_tape = true;
        cfg.ledger.drafter_vram_bytes = dflash_b;

        goss2::Goss2DmtpDrafter dflash;
        dflash.init(dflash_path, 512u);

        goss2::Goss2Spine spine;
        spine.set_dmtp_tap_layers(dflash.header().target_layers, dflash.header().n_taps);
        spine.init(cfg);
        spine.set_gpu_topk(true);
        spine.set_dmtp_tap_capture(true);

        const auto ref_128 = run_n1_greedy(spine, code_512, 128u);

        // SAM-only
        {
            const auto node = spine.create_root();
            std::vector<float> pf_logits(spine.vocab_size());
            spine.forward(node, code_512.data(), static_cast<uint32_t>(code_512.size()), true, pf_logits.data());
            SpecLoopOpts opts{};
            opts.use_sam = true;
            opts.adaptive_draft = false;
            const auto r = run_spec_on_node(spine, node, code_512, pf_logits, nullptr, nullptr, nullptr, opts, 128u);
            spine.release_node(node);
            int fd = -1;
            const size_t ex = count_exact_matches(ref_128, r.tokens, &fd);
            std::printf("[Check 1a SAM-only] parity=%zu/128 first_diff=%d tau=%.3f sam_hits=%zu speed=%.2f tok/s\n",
                        ex, fd, r.tau(), r.sam_hits, r.tok_s());
            if (ex != 128u) fail("Check 1a SAM-only parity failed");
            if (r.sam_hits == 0u) fail("Check 1a SAM-only expected sam_hits > 0 on repeated code prompt");
        }

        // DFlash2 + Multi-Turn Continuity check
        {
            dflash.reset();
            spine.set_dmtp_prefill_hook(dflash.make_prefill_hook(static_cast<uint32_t>(code_512.size())));
            const auto node = spine.create_root();
            std::vector<float> pf_logits(spine.vocab_size());
            spine.forward(node, code_512.data(), static_cast<uint32_t>(code_512.size()), true, pf_logits.data());
            spine.clear_dmtp_prefill_hook();

            SpecLoopOpts opts{};
            opts.use_sam = true;
            opts.adaptive_draft = true;
            const auto r1 = run_spec_on_node(spine, node, code_512, pf_logits, nullptr, nullptr, &dflash, opts, 128u);
            const uint32_t end_len1 = spine.seq_len(node);
            const int32_t  dmtp_len1 = dflash.kv_len();
            int fd1 = -1;
            const size_t ex1 = count_exact_matches(ref_128, r1.tokens, &fd1);
            std::printf("[Check 1a DFlash2 Turn 1] parity=%zu/128 first_diff=%d tau=%.3f speed=%.2f tok/s spine_len=%u dmtp_kv_len=%d\n",
                        ex1, fd1, r1.tau(), r1.tok_s(), end_len1, dmtp_len1);
            if (ex1 != 128u) fail("Check 1a DFlash2 Turn 1 parity failed");
            if (dmtp_len1 != static_cast<int32_t>(end_len1)) fail("Check 1a DFlash2 Turn 1 KV ring hole detected!");

            // Turn 2: extend same node with un-fed suffix (final emitted token + turn2_ext) while dflash retains Turn 1 KV,
            // then fork an N=1 reference directly from that exact Turn 2 post-prefill state.
            std::vector<int32_t> prompt2 = code_512;
            prompt2.insert(prompt2.end(), r1.tokens.begin(), r1.tokens.end());
            prompt2.insert(prompt2.end(), turn2_ext.begin(), turn2_ext.end());
            const uint32_t suffix_n = static_cast<uint32_t>(prompt2.size() - end_len1);
            spine.set_dmtp_prefill_hook(dflash.make_prefill_hook(static_cast<uint32_t>(prompt2.size())));
            spine.forward(node, prompt2.data() + end_len1, suffix_n, true, pf_logits.data());
            spine.clear_dmtp_prefill_hook();

            const auto ref_t2_node = spine.fork(node);
            const auto ref_t2_64 = run_n1_from_node(spine, ref_t2_node, pf_logits, 64u);
            spine.release_node(ref_t2_node);

            const auto r2 = run_spec_on_node(spine, node, prompt2, pf_logits, nullptr, nullptr, &dflash, opts, 64u);
            const uint32_t end_len2 = spine.seq_len(node);
            const int32_t  dmtp_len2 = dflash.kv_len();
            int fd2 = -1;
            const size_t ex2 = count_exact_matches(ref_t2_64, r2.tokens, &fd2);
            std::printf("[Check 1a DFlash2 Turn 2] parity=%zu/64 first_diff=%d tau=%.3f speed=%.2f tok/s spine_len=%u dmtp_kv_len=%d\n",
                        ex2, fd2, r2.tau(), r2.tok_s(), end_len2, dmtp_len2);
            if (ex2 != 64u) fail("Check 1a DFlash2 Turn 2 multi-turn parity failed");
            if (dmtp_len2 != static_cast<int32_t>(end_len2)) fail("Check 1a DFlash2 Turn 2 KV len mismatch");
            spine.release_node(node);
        }

        spine.release();
        dflash.release();
    }

    // 1b. Native MTP (k=2 + SAM) and DMTP (dmtp + MTP + SAM)
    {
        const uint64_t mtp_b  = goss2::Goss2NativeMtp::estimate_vram_bytes(mtp_path, static_cast<uint32_t>(tok.vocab_size()), 4096u);
        goss2::G2dmHeader dhdr{};
        const uint64_t dmtp_b = goss2::Goss2DmtpDrafter::estimate_vram_bytes(dmtp_path, 512u, &dhdr);
        auto cfg = make_base_w4_cfg(65536u, 53248u, 16384u, 16384u, 512u);
        cfg.enable_dmtp_taps = true;
        cfg.enable_verify_tape = true;
        cfg.ledger.drafter_vram_bytes = mtp_b + dmtp_b;

        goss2::Goss2NativeMtp mtp;
        mtp.init(mtp_path, static_cast<uint32_t>(tok.vocab_size()), 4096u);
        goss2::Goss2DmtpDrafter dmtp;
        dmtp.init(dmtp_path, 512u);

        goss2::Goss2Spine spine;
        spine.set_dmtp_tap_layers(dmtp.header().target_layers, dmtp.header().n_taps);
        spine.init(cfg);
        spine.set_gpu_topk(true);
        spine.set_dmtp_tap_capture(true);

        const size_t D = goss2::Goss2NativeMtp::kDModel;
        float * d_h_cur = nullptr;
        float * d_h_tail = nullptr;
        HIP_CHECK(hipMalloc(&d_h_cur, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_tail, 512u * D * sizeof(float)));

        // Match the exact 448 + 64 prefill split used to prime MTP hidden taps.
        const auto ref_128 = run_n1_greedy_split(spine, code_512, 448u, 128u);

        auto prime_and_run = [&](bool with_dmtp, const char * label) {
            dmtp.reset();
            if (with_dmtp) {
                spine.set_dmtp_prefill_hook(dmtp.make_prefill_hook(static_cast<uint32_t>(code_512.size())));
            }
            const auto node = spine.create_root();
            std::vector<float> pf_logits(spine.vocab_size());
            // Split at page boundary 448 + tail 64 (<= ub=512)
            spine.forward(node, code_512.data(), 448u, false, nullptr);
            spine.forward(node, code_512.data() + 448u, 64u, true, pf_logits.data());
            spine.clear_dmtp_prefill_hook();
            spine.export_post_l63_hidden(d_h_tail, 64u, true);
            HIP_CHECK(hipMemcpyAsync(d_h_cur, d_h_tail + 63u * D, D * sizeof(float),
                                     hipMemcpyDeviceToDevice, spine.compute_stream()));
            HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
            mtp.reset(static_cast<int32_t>(512 - 64 + 1));
            mtp.advance_kv(spine, code_512.data() + 449, d_h_tail, 63u, static_cast<int32_t>(449));

            SpecLoopOpts opts{};
            opts.use_sam = true;
            opts.adaptive_draft = true;
            opts.mtp_steps = 2u;
            const auto r = run_spec_on_node(spine, node, code_512, pf_logits, d_h_cur, &mtp,
                                            with_dmtp ? &dmtp : nullptr, opts, 128u);
            spine.release_node(node);
            int fd = -1;
            const size_t ex = count_exact_matches(ref_128, r.tokens, &fd);
            std::printf("[Check 1b %s] parity=%zu/128 first_diff=%d tau=%.3f sam_hits=%zu speed=%.2f tok/s\n",
                        label, ex, fd, r.tau(), r.sam_hits, r.tok_s());
            if (ex != 128u) fail("Check 1b drafter parity failed");
        };

        prime_and_run(false, "Native-MTP+SAM");
        prime_and_run(true,  "DMTP+MTP+SAM");

        HIP_CHECK(hipFree(d_h_cur));
        HIP_CHECK(hipFree(d_h_tail));
        spine.release();
        dmtp.release();
        mtp.release();
    }

    // 1c. Goss2MallDrafter (G2MD Nano-EAGLE3) GPU smoke test
    {
        uint64_t g2md_b = 0ull;
        std::string g2md_err;
        if (!goss2::probe_g2md_header(g2md_path, &g2md_b, &g2md_err)) {
            fail(("Check 1c probe_g2md_header failed: " + g2md_err).c_str());
            return;
        }
        auto cfg = make_base_w4_cfg(8192u, 8192u, 4096u, 4096u, 256u);
        cfg.enable_eagle_taps = true;
        cfg.enable_verify_tape = true;
        cfg.ledger.drafter_expects_mall = true;
        cfg.ledger.mall_drafter_vram_bytes = g2md_b;
        cfg.ledger.drafter_vram_bytes = g2md_b;

        goss2::Goss2MallDrafter mall_d(g2md_path);
        const uint64_t dev_b = mall_d.device_bytes();
        if (dev_b > goss2::Rx6800Spec::kMallBurstDrafterCap) {
            fail("Check 1c Goss2MallDrafter device_bytes > 96 MiB");
        }

        goss2::Goss2Spine spine;
        spine.init(cfg);
        spine.set_eagle_tap_capture(true);
        const size_t V = spine.vocab_size();

        const auto node = spine.create_root();
        std::vector<float> logits(V);
        const uint32_t prime_n = 63u;
        spine.forward(node, code_512.data(), prime_n, true, logits.data());
        mall_d.prime({spine.eagle_tap(0), spine.eagle_tap(1), spine.eagle_tap(2)},
                     code_512.data() + 1, static_cast<int>(prime_n), spine.compute_stream());
        const int32_t anchor_tok = argmax_token(logits);
        spine.forward(node, &anchor_tok, 1u, true, logits.data());
        const int32_t next_tok = argmax_token(logits);

        int32_t drafts[7]{};
        mall_d.propose({spine.eagle_tap(0), spine.eagle_tap(1), spine.eagle_tap(2)},
                       next_tok, 7, drafts, spine.compute_stream());
        bool ids_ok = true;
        for (int i = 0; i < 7; ++i) {
            if (drafts[i] < 0 || drafts[i] >= static_cast<int32_t>(V)) ids_ok = false;
        }
        int32_t vtoks[8]{next_tok, drafts[0], drafts[1], drafts[2], drafts[3], drafts[4], drafts[5], drafts[6]};
        std::vector<float> vlogits(8u * V);
        spine.forward_verify_readonly(node, vtoks, 8u, vlogits.data());
        uint32_t k_acc = 1u;
        for (uint32_t i = 0u; i < 7u; ++i) {
            if (argmax_row(vlogits.data() + i * V, V) != drafts[i]) break;
            ++k_acc;
        }
        spine.commit_verify(node, k_acc);
        mall_d.commit({spine.eagle_tap(0), spine.eagle_tap(1), spine.eagle_tap(2)},
                      vtoks, static_cast<int>(k_acc), spine.compute_stream());
        spine.release_node(node);

        std::printf("[Check 1c Goss2MallDrafter G2MD] vram=%.2f MiB (cap 96 MiB) prime=%u proposed=7 ids_ok=%s k_accept=%u\n",
                    double(dev_b) / goss2::kMiB, prime_n, ids_ok ? "true" : "false", k_acc);
        if (!ids_ok) fail("Check 1c Goss2MallDrafter emitted out-of-range token ID");
        spine.release();
    }
}

// =============================================================================
// Check 2: vNext Flagship 128K Certification (MLA + W8o + MTP + MALL-DMTP + SAM)
// =============================================================================
void run_check_2_vnext_128k(const goss::GossTokenizer & tok) {
    std::printf("\n=== Check 2: vNext Flagship 128K Certification ===\n");
    const std::string trunk_path     = "models/trunks/daisyrose-27b-w4h1024-p1g.goss";
    const std::string mla_path       = "models/sidecars/daisyrose-27b-vnext-mla.g2ml";
    const std::string w8o_path       = "models/sidecars/daisyrose-27b-vnext-w8o-sidecar.bin";
    const std::string mtp_path       = "models/drafters/daisyrose-27b-mtp-nl4-i8-g256.g2mt";
    const std::string mall_dmtp_path = "models/drafters/daisyrose-27b-mall-dmtp.g2dm";
    const std::string dflash_path    = "models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm";

    const auto code_512 = load_code_prompt(tok, 512u);

    // 3a. vnext 128K: MTP + MALL-DMTP (N=8 vs N=4 cliff) + 128K Needles
    {
        goss2::SpecPlanRequest sreq{};
        sreq.mallard_active = true;
        sreq.ub             = 512u;
        sreq.mtp_path       = mtp_path;
        sreq.mtp_steps      = 2u;
        sreq.dmtp_path      = mall_dmtp_path;
        sreq.use_sam        = true;
        sreq.sam_explicit   = true;
        const auto plan = goss2::resolve_speculative_plan(sreq);
        if (!plan.ok || !plan.drafter_expects_mall || plan.mall_drafter_vram_bytes > goss2::Rx6800Spec::kMallBurstDrafterCap) {
            fail("Check 3a vnext spec plan failed");
            return;
        }

        goss2::Goss2W8GqaSidecar w8;
        std::string w8_err;
        if (!w8.load(w8o_path, &w8_err)) {
            fail(("Check 3a W8o load failed: " + w8_err).c_str());
            return;
        }

        goss2::Goss2NativeMtp mtp;
        mtp.init(mtp_path, static_cast<uint32_t>(tok.vocab_size()), 4096u);
        goss2::Goss2DmtpDrafter dmtp;
        dmtp.init(mall_dmtp_path, 512u);

        goss2::SpineConfig cfg{};
        cfg.model_path                      = trunk_path;
        cfg.mallard_path                    = mla_path;
        cfg.trunk_format                    = goss2::TrunkFormat::SymW4G256;
        cfg.verify_sha256                   = false;
        cfg.ledger.ctx_len                  = 131072u;
        cfg.ledger.pool_tokens              = 40960u;
        cfg.ledger.active_tokens            = 16384u;
        cfg.ledger.ub                       = 512u;
        cfg.sparse_prefill_tokens           = 16384u;
        cfg.prefill_a4                      = goss2::PrefillA4Mode::All;
        cfg.prefill_pv_mode                 = goss2::PrefillPvMode::Auto;
        cfg.mallard_idx_int8                = 1;
        cfg.mallard_block_topk              = 8u;
        cfg.sdma_ring_slots                 = 3u;
        cfg.ledger.sdma_ring_bytes          = w8.required_ring_bytes(goss2::W8GqaMode::OutOnly, 3u);
        cfg.enable_dmtp_taps                = true;
        cfg.enable_verify_tape              = true;
        cfg.ledger.drafter_expects_mall     = plan.drafter_expects_mall;
        cfg.ledger.mall_drafter_vram_bytes  = plan.mall_drafter_vram_bytes;
        cfg.ledger.drafter_vram_bytes       = plan.total_drafter_vram_bytes;

        goss2::Goss2Spine spine;
        spine.set_dmtp_tap_layers(dmtp.header().target_layers, dmtp.header().n_taps);
        spine.init(cfg);
        spine.bind_w8_gqa(w8.binding(goss2::W8GqaMode::OutOnly));
        spine.set_dmtp_tap_capture(true);

        const double free_mib = double(spine.hip_free_bytes_after_init()) / goss2::kMiB;
        std::printf("[Check 2a vnext-128K init] hip_free_mib=%.2f mall_dmtp_mib=%.2f mtp_mib=%.2f idx_int8=%d blk_topk=%u\n",
                    free_mib, double(dmtp.vram_bytes()) / goss2::kMiB,
                    double(mtp.vram_bytes()) / goss2::kMiB,
                    spine.mallard_idx_int8() ? 1 : 0, spine.mallard_block_topk());
        if (!(free_mib > 1000.0)) fail("Check 2a expected > 1000 MiB free VRAM on vnext 128K");

        const size_t D = goss2::Goss2NativeMtp::kDModel;
        float * d_h_cur = nullptr;
        float * d_h_tail = nullptr;
        HIP_CHECK(hipMalloc(&d_h_cur, D * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_h_tail, 512u * D * sizeof(float)));

        // Match the exact 448 + 64 prefill split used by run_vnext_spec.
        const auto ref_128 = run_n1_greedy_split(spine, code_512, 448u, 128u);

        auto run_vnext_spec = [&](uint32_t max_draft, const char * label) {
            dmtp.reset();
            spine.set_dmtp_prefill_hook(dmtp.make_prefill_hook(static_cast<uint32_t>(code_512.size())));
            const auto node = spine.create_root();
            std::vector<float> pf_logits(spine.vocab_size());
            spine.forward(node, code_512.data(), 448u, false, nullptr);
            spine.forward(node, code_512.data() + 448u, 64u, true, pf_logits.data());
            spine.clear_dmtp_prefill_hook();
            spine.export_post_l63_hidden(d_h_tail, 64u, true);
            HIP_CHECK(hipMemcpyAsync(d_h_cur, d_h_tail + 63u * D, D * sizeof(float),
                                     hipMemcpyDeviceToDevice, spine.compute_stream()));
            HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
            mtp.reset(static_cast<int32_t>(512 - 64 + 1));
            mtp.advance_kv(spine, code_512.data() + 449, d_h_tail, 63u, 449);

            SpecLoopOpts opts{};
            opts.use_sam = true;
            opts.adaptive_draft = false;
            opts.mtp_steps = 2u;
            opts.max_draft = max_draft;
            const auto r = run_spec_on_node(spine, node, code_512, pf_logits, d_h_cur, &mtp, &dmtp, opts, 128u);
            spine.release_node(node);
            int fd = -1;
            const size_t ex = count_exact_matches(ref_128, r.tokens, &fd);
            std::printf("[Check 2a %s] parity=%zu/128 first_diff=%d tau=%.3f sam_hits=%zu speed=%.2f tok/s\n",
                        label, ex, fd, r.tau(), r.sam_hits, r.tok_s());
            if (ex != 128u) fail("Check 2a vnext spec parity failed");
        };

        run_vnext_spec(7u, "MALL-DMTP+MTP+SAM(N=8)");
        run_vnext_spec(3u, "MALL-DMTP+MTP+SAM(N=4)");

        // 5-depth 128K cloze passkey needles (zero-H2D MLA prefill + CoW fork)
        {
            struct NeedleProbe { const char * name; const char * code; int depth_pct; int logit_pos; int32_t expect[4]; };
            const std::vector<NeedleProbe> probes128 = {
                {"FOXTROT", "4729", 10, 126225, {19, 22, 17, 24}},
                {"GOLF",    "8306", 30, 126234, {23, 18, 15, 21}},
                {"HOTEL",   "1954", 50, 126243, {16, 24, 20, 19}},
                {"INDIA",   "6283", 70, 126252, {21, 17, 23, 18}},
                {"JULIET",  "9517", 90, 126263, {24, 20, 16, 22}},
            };
            const char * needle128_env = std::getenv("GOSS_NEEDLE_128K_CSV");
            const std::string needle128_path = (needle128_env && needle128_env[0] != '\0')
                ? std::string(needle128_env)
                : std::string("data/needle_128k_ids.csv");
            const auto needle128 = load_csv_tokens(needle128_path, 0u);
            const auto snap = spine.create_root();
            const auto tp0 = Clock::now();
            spine.forward(snap, needle128.data(), 126221u, false, nullptr);
            const double pf_sec = elapsed_sec(tp0);
            const double pf_tok_s = 126221.0 / pf_sec;
            std::printf("[Check 2a 128K-Prefill] len=126221 time=%.2f s speed=%.1f tok/s H2D=0.00 GiB\n",
                        pf_sec, pf_tok_s);

            int pass_cnt = 0;
            std::vector<float> logits(spine.vocab_size());
            for (const auto & pr : probes128) {
                const auto pnode = spine.fork(snap);
                const int lead = pr.logit_pos - 126221;
                if (lead > 0) spine.forward(pnode, needle128.data() + 126221, static_cast<uint32_t>(lead), false, nullptr);
                bool ok = true;
                int32_t cur = needle128[static_cast<size_t>(pr.logit_pos)];
                int32_t got[4]{};
                for (int k = 0; k < 4; ++k) {
                    spine.forward(pnode, &cur, 1u, true, logits.data());
                    const int32_t pred = argmax_token(logits);
                    got[k] = pred;
                    if (pred != pr.expect[k]) ok = false;
                    cur = pred;
                }
                if (ok) ++pass_cnt;
                std::printf("[Check 2a 128K-Needle %-7s depth=%2d%%] hit=%s expect=%s got=[%d,%d,%d,%d]\n",
                            pr.name, pr.depth_pct, ok ? "PASS" : "FAIL", pr.code,
                            got[0], got[1], got[2], got[3]);
                spine.release_node(pnode);
            }
            spine.release_node(snap);
            std::printf("[Check 2a 128K-Needles Summary] pass=%d/5 prefill=%.1f tok/s\n", pass_cnt, pf_tok_s);
            if (pass_cnt != 5) fail("Check 2a 128K passkey needles failed (< 5/5)");
        }

        HIP_CHECK(hipFree(d_h_cur));
        HIP_CHECK(hipFree(d_h_tail));
        spine.release();
        dmtp.release();
        mtp.release();
        w8.release();
    }

    // 3b. vnext 128K with DFlash2 (no MTP) comparison
    {
        goss2::G2dmHeader dhdr{};
        const uint64_t df_b = goss2::Goss2DmtpDrafter::estimate_vram_bytes(dflash_path, 512u, &dhdr);
        goss2::Goss2W8GqaSidecar w8;
        std::string w8_err;
        if (!w8.load(w8o_path, &w8_err)) {
            fail(("Check 3b W8o load failed: " + w8_err).c_str());
            return;
        }
        goss2::Goss2DmtpDrafter df;
        df.init(dflash_path, 512u);

        goss2::SpineConfig cfg{};
        cfg.model_path             = trunk_path;
        cfg.mallard_path           = mla_path;
        cfg.trunk_format           = goss2::TrunkFormat::SymW4G256;
        cfg.verify_sha256          = false;
        cfg.ledger.ctx_len         = 131072u;
        cfg.ledger.pool_tokens     = 40960u;
        cfg.ledger.active_tokens   = 16384u;
        cfg.ledger.ub              = 512u;
        cfg.sparse_prefill_tokens  = 16384u;
        cfg.prefill_a4             = goss2::PrefillA4Mode::All;
        cfg.prefill_pv_mode        = goss2::PrefillPvMode::Auto;
        cfg.mallard_idx_int8       = 1;
        cfg.mallard_block_topk     = 8u;
        cfg.sdma_ring_slots        = 3u;
        cfg.ledger.sdma_ring_bytes = w8.required_ring_bytes(goss2::W8GqaMode::OutOnly, 3u);
        cfg.enable_dmtp_taps       = true;
        cfg.enable_verify_tape     = true;
        cfg.ledger.drafter_vram_bytes = df_b;

        goss2::Goss2Spine spine;
        spine.set_dmtp_tap_layers(df.header().target_layers, df.header().n_taps);
        spine.init(cfg);
        spine.bind_w8_gqa(w8.binding(goss2::W8GqaMode::OutOnly));
        spine.set_dmtp_tap_capture(true);

        const auto ref_128 = run_n1_greedy(spine, code_512, 128u);
        df.reset();
        spine.set_dmtp_prefill_hook(df.make_prefill_hook(static_cast<uint32_t>(code_512.size())));
        const auto node = spine.create_root();
        std::vector<float> pf_logits(spine.vocab_size());
        spine.forward(node, code_512.data(), static_cast<uint32_t>(code_512.size()), true, pf_logits.data());
        spine.clear_dmtp_prefill_hook();

        SpecLoopOpts opts{};
        opts.use_sam = true;
        opts.adaptive_draft = true;
        const auto r = run_spec_on_node(spine, node, code_512, pf_logits, nullptr, nullptr, &df, opts, 128u);
        spine.release_node(node);
        int fd_b = -1;
        const size_t ex_b = count_exact_matches(ref_128, r.tokens, &fd_b);
        std::printf("[Check 2b vnext+DFlash2+SAM] hip_free_mib=%.2f parity=%zu/128 first_diff=%d tau=%.3f sam_hits=%zu speed=%.2f tok/s\n",
                    double(spine.hip_free_bytes_after_init()) / goss2::kMiB,
                    ex_b, fd_b, r.tau(), r.sam_hits, r.tok_s());
        if (ex_b != 128u) fail("Check 2b vnext+DFlash2 parity failed");

        spine.release();
        df.release();
        w8.release();
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::printf("=== Goss Branch 4 GPU Verification Window ===\n");
    const std::string trunk_path = "models/trunks/daisyrose-27b-w4h1024-p1g.goss";
    goss::GossTokenizer tok;
    tok.load("models/tokenizers/daisyrose-27b-tokenizer.json",
             goss::GossTokenizer::read_goss_remap(trunk_path));

    run_check_1_drafters(tok);
    run_check_2_vnext_128k(tok);

    std::printf("\n[BRANCH4 GPU VERIFY] %s (failures=%d)\n",
                g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
