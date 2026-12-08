// SPDX-License-Identifier: MIT
#include "goss2_spine.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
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

std::vector<int32_t> make_prompt(uint32_t n, uint32_t salt = 1u) {
    std::vector<int32_t> toks(n);
    for (uint32_t i = 0u; i < n; ++i) {
        toks[i] = static_cast<int32_t>(((uint64_t(i) * 1315423911ull + salt * 2654435761ull) % 45000ull) + 100ull);
    }
    return toks;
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

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return 1e30f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) return 1e30f;
        if (d > mx) mx = d;
    }
    return mx;
}

double cosine_similarity(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i];
        const double vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double kl_divergence(const std::vector<float> & ref_logits, const std::vector<float> & cand_logits) {
    if (ref_logits.size() != cand_logits.size() || ref_logits.empty()) return 1e30;
    double max_r = -1e30, max_c = -1e30;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
        max_r = std::max(max_r, double(ref_logits[i]));
        max_c = std::max(max_c, double(cand_logits[i]));
    }
    double sum_r = 0.0, sum_c = 0.0;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
        sum_r += std::exp(double(ref_logits[i]) - max_r);
        sum_c += std::exp(double(cand_logits[i]) - max_c);
    }
    const double log_zr = std::log(sum_r) + max_r;
    const double log_zc = std::log(sum_c) + max_c;
    double kl = 0.0;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
        const double log_pr = double(ref_logits[i]) - log_zr;
        const double log_pc = double(cand_logits[i]) - log_zc;
        const double pr = std::exp(log_pr);
        if (pr > 1e-30) {
            kl += pr * (log_pr - log_pc);
        }
    }
    return std::max(0.0, kl);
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
    cfg.prefill_a4 = goss2::PrefillA4Mode::Off;
    cfg.prefill_pv_mode = goss2::PrefillPvMode::Fp32Opt;
    return cfg;
}

void run_pr1_check_1a() {
    std::printf("\n=== Check 1a: PR1 LazyEvict + gpu_prefill_topk + PV1 vs StockSync (resident L=4096) ===\n");
    const uint32_t prompt_len = 4096u;
    const auto prompt = make_prompt(prompt_len, 11u);
    auto prompt_neg = prompt;
    prompt_neg[prompt_len / 2u] = 7777;

    auto run_mode = [&](bool pr1_enabled, const std::vector<int32_t> & p,
                        std::vector<float> & prefill_logits,
                        std::vector<std::vector<float>> & dec_logits,
                        goss2::KvSubstrateStats & stats_out) {
        auto cfg = make_base_w4_cfg(8192u, 8192u, 2048u, 3072u, 256u);
        cfg.prefill_flush_mode = pr1_enabled ? goss2::PrefillFlushMode::LazyEvict : goss2::PrefillFlushMode::StockSync;
        cfg.gpu_prefill_topk = pr1_enabled;
        goss2::Goss2Spine spine;
        spine.init(cfg);
        spine.set_gpu_topk(pr1_enabled);
        const auto root = spine.create_root();
        prefill_logits.resize(spine.vocab_size());
        spine.forward(root, p.data(), static_cast<uint32_t>(p.size()), true, prefill_logits.data());
        int32_t tok = argmax_token(prefill_logits);
        dec_logits.resize(4);
        for (int s = 0; s < 4; ++s) {
            dec_logits[s].resize(spine.vocab_size());
            spine.forward(root, &tok, 1u, true, dec_logits[s].data());
            tok = argmax_token(dec_logits[s]);
        }
        stats_out = spine.kv_stats();
        spine.release();
    };

    std::vector<float> pf_ref, pf_pr1, pf_neg;
    std::vector<std::vector<float>> dec_ref, dec_pr1, dec_neg;
    goss2::KvSubstrateStats st_ref{}, st_pr1{}, st_neg{};

    run_mode(false, prompt, pf_ref, dec_ref, st_ref);
    run_mode(true, prompt, pf_pr1, dec_pr1, st_pr1);
    run_mode(true, prompt_neg, pf_neg, dec_neg, st_neg);

    const float pf_diff = max_abs_diff(pf_ref, pf_pr1);
    float dec_diff = 0.0f;
    for (int s = 0; s < 4; ++s) dec_diff = std::max(dec_diff, max_abs_diff(dec_ref[s], dec_pr1[s]));
    const float neg_diff = max_abs_diff(pf_pr1, pf_neg);

    std::printf("[Check 1a] prefill max_abs=%.6g decode4 max_abs=%.6g neg_control max_abs=%.6g "
                "pr1_d2h_bytes=%llu ref_d2h_bytes=%llu gpu_prefill_topk_calls=%llu\n",
                pf_diff, dec_diff, neg_diff,
                static_cast<unsigned long long>(st_pr1.flush_d2h_bytes),
                static_cast<unsigned long long>(st_ref.flush_d2h_bytes),
                static_cast<unsigned long long>(st_pr1.prefill_gpu_topk_calls));

    if (pf_diff != 0.0f || dec_diff != 0.0f) fail("Check 1a PR1 bit-exact parity failed");
    if (st_pr1.flush_d2h_bytes != 0ull) fail("Check 1a PR1 expected flush_d2h_bytes == 0 in resident mode");
    if (st_ref.flush_d2h_bytes == 0ull) fail("Check 1a StockSync expected flush_d2h_bytes > 0");
    if (st_pr1.prefill_gpu_topk_calls == 0ull) fail("Check 1a expected prefill_gpu_topk_calls > 0");
    if (!(neg_diff > 0.1f)) fail("Check 1a negative control failed");
}

void run_pr1_check_1b() {
    std::printf("\n=== Check 1b: PR1 LazyEvict Oversubscribed + CoW fork() Parity (pool=4096 < L=5120) ===\n");
    const auto prompt = make_prompt(5120u, 29u);
    const auto child_ext = make_prompt(64u, 97u);

    auto run_oversub = [&](bool pr1_enabled,
                           std::vector<float> & parent_dec_out,
                           std::vector<float> & child_dec_out,
                           goss2::KvSubstrateStats & stats_out) {
        auto cfg = make_base_w4_cfg(12288u, 4096u, 2048u, 3072u, 256u);
        cfg.prefill_flush_mode = pr1_enabled ? goss2::PrefillFlushMode::LazyEvict : goss2::PrefillFlushMode::StockSync;
        cfg.gpu_prefill_topk = pr1_enabled;
        goss2::Goss2Spine spine;
        spine.init(cfg);
        spine.set_gpu_topk(pr1_enabled);

        const auto parent = spine.create_root();
        spine.forward(parent, prompt.data(), 4608u, false, nullptr);
        const auto child = spine.fork(parent);

        std::vector<float> tmp(spine.vocab_size());
        spine.activate(parent);
        spine.forward(parent, prompt.data() + 4608u, 512u, true, tmp.data());
        int32_t ptok = argmax_token(tmp);
        for (int s = 0; s < 4; ++s) {
            spine.forward(parent, &ptok, 1u, true, tmp.data());
            ptok = argmax_token(tmp);
        }
        parent_dec_out = tmp;

        spine.activate(child);
        spine.forward(child, child_ext.data(), static_cast<uint32_t>(child_ext.size()), true, tmp.data());
        int32_t ctok = argmax_token(tmp);
        for (int s = 0; s < 4; ++s) {
            spine.forward(child, &ctok, 1u, true, tmp.data());
            ctok = argmax_token(tmp);
        }
        child_dec_out = tmp;
        stats_out = spine.kv_stats();
        spine.release();
    };

    std::vector<float> p_ref, c_ref, p_pr1, c_pr1;
    goss2::KvSubstrateStats st_ref{}, st_pr1{};
    run_oversub(false, p_ref, c_ref, st_ref);
    run_oversub(true, p_pr1, c_pr1, st_pr1);

    const float p_diff = max_abs_diff(p_ref, p_pr1);
    const float c_diff = max_abs_diff(c_ref, c_pr1);
    std::printf("[Check 1b] parent max_abs=%.6g child max_abs=%.6g flush_evict_pages=%llu flush_d2h_bytes=%llu cow_copies=%llu\n",
                p_diff, c_diff,
                static_cast<unsigned long long>(st_pr1.flush_evict_d2h_pages),
                static_cast<unsigned long long>(st_pr1.flush_d2h_bytes),
                static_cast<unsigned long long>(st_pr1.cow_tail_page_copies));

    if (p_diff != 0.0f || c_diff != 0.0f) fail("Check 1b oversubscribed fork parity failed");
    if (st_pr1.flush_evict_d2h_pages == 0ull || st_pr1.flush_d2h_bytes == 0ull) {
        fail("Check 1b expected victim eviction D2H flushes > 0");
    }
}

void run_pr2_pr4_check_2() {
    std::printf("\n=== Check 2: PR2 cu_u4sp + PR4 PV3 (PrefillPvMode::Auto) vs PV1 at L=4096 & L=16384 (ub=512, code corpus) ===\n");
    const std::string trunk_path = "models/trunks/daisyrose-27b-w4h1024-p1g.goss";
    goss::GossTokenizer tok;
    tok.load("models/tokenizers/daisyrose-27b-tokenizer.json",
             goss::GossTokenizer::read_goss_remap(trunk_path));
    std::ifstream sf("engine/src/goss2_spine.cpp");
    std::string code_text((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
    if (code_text.size() > 32768u) code_text.resize(32768u);
    const auto base_code_toks = tok.encode(code_text);
    if (base_code_toks.empty()) {
        fail("Check 2 failed to encode code corpus");
        return;
    }

    auto cfg = make_base_w4_cfg(24576u, 24576u, 16384u, 16384u, 512u);
    cfg.prefill_a4 = goss2::PrefillA4Mode::All;
    cfg.prefill_pv_mode = goss2::PrefillPvMode::Auto;
    cfg.prefill_flush_mode = goss2::PrefillFlushMode::LazyEvict;
    cfg.gpu_prefill_topk = true;

    goss2::Goss2Spine spine;
    spine.init(cfg);
    spine.set_gpu_topk(true);

    for (uint32_t L : {4096u, 16384u}) {
        std::vector<int32_t> prompt;
        prompt.reserve(L);
        while (prompt.size() < L) {
            const size_t rem = L - prompt.size();
            const size_t take = std::min(rem, base_code_toks.size());
            prompt.insert(prompt.end(), base_code_toks.begin(), base_code_toks.begin() + take);
        }
        std::vector<float> logits_pv3(spine.vocab_size());
        std::vector<float> logits_pv1(spine.vocab_size());

        auto run_once = [&](goss2::PrefillPvMode pv_mode, std::vector<float> & out_logits) -> double {
            spine.set_prefill_pv_mode(pv_mode);
            const auto node = spine.create_root();
            const auto t0 = Clock::now();
            spine.forward(node, prompt.data(), L, true, out_logits.data());
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            spine.release_node(node);
            return sec;
        };

        const double sec_pv3 = run_once(goss2::PrefillPvMode::Auto, logits_pv3);
        const double sec_pv1 = run_once(goss2::PrefillPvMode::Fp32Opt, logits_pv1);

        uint32_t bad3 = 0u, bad1 = 0u;
        const int32_t top3 = argmax_token(logits_pv3, &bad3);
        const int32_t top1 = argmax_token(logits_pv1, &bad1);
        const float mx = max_abs_diff(logits_pv3, logits_pv1);
        const double cos = cosine_similarity(logits_pv3, logits_pv1);
        const double kld = kl_divergence(logits_pv1, logits_pv3);
        std::printf("[Check 2] L=%u PV3_Auto=%.3f s (%.1f tok/s) PV1_FP32=%.3f s (%.1f tok/s) "
                    "kld=%.6f cos=%.6f max_abs=%.4f top1=%d/%d bad=%u/%u\n",
                    L, sec_pv3, double(L) / sec_pv3, sec_pv1, double(L) / sec_pv1,
                    kld, cos, mx, top3, top1, bad3, bad1);

        if (bad3 > 0u || bad1 > 0u) fail("Check 2 non-finite logits encountered");
        if (top3 != top1) fail("Check 2 PV3 vs PV1 top-1 mismatch");
        if (kld > 0.25) fail("Check 2 PV3 vs PV1 KLD > 0.25");
        if (L >= 16384u && !(sec_pv3 < sec_pv1)) fail("Check 2 expected PV3 faster than PV1 at 16K");
    }
    spine.release();
}

void run_nl4_v2_check_3() {
    std::printf("\n=== Check 3: Live Rebuilt NL4 v2 + W8 GQA Sidecar + --pool auto Completion ===\n");
    const std::string trunk_path = "models/trunks/daisyrose-27b-nl4-i8-g256-p1g.goss";
    const std::string tok_path   = "models/tokenizers/daisyrose-27b-tokenizer.json";
    const std::string w8_path    = "models/sidecars/daisyrose-27b-w8-gqa-sidecar.bin";

    goss::GossTokenizer tok;
    tok.load(tok_path, goss::GossTokenizer::read_goss_remap(trunk_path));

    goss2::Goss2W8GqaSidecar w8;
    std::string w8_err;
    if (!w8.load(w8_path, &w8_err)) {
        fail(("Check 3 W8 sidecar load failed: " + w8_err).c_str());
        return;
    }

    goss2::GossFileProbeInfo info{};
    std::string probe_err;
    if (!goss2::probe_goss_file_info(trunk_path, info, &probe_err)) {
        fail(("Check 3 trunk probe failed: " + probe_err).c_str());
        return;
    }

    goss2::SpineConfig cfg{};
    cfg.model_path = trunk_path;
    cfg.trunk_format = goss2::TrunkFormat::Nl4I8G256;
    cfg.verify_sha256 = false;
    cfg.sdma_ring_slots = 3u;
    cfg.ledger.ctx_len = 163840u;
    cfg.ledger.active_tokens = 16384u;
    cfg.ledger.ub = 256u;
    cfg.ledger.sdma_ring_bytes = w8.required_ring_bytes(goss2::W8GqaMode::KvAndOut, 3u);
    cfg.sparse_prefill_tokens = 16384u;

    goss2::LedgerConfig probe_ledger = cfg.ledger;
    if (info.vram_weight_bytes > 0ull) probe_ledger.geom.trunk_weight_bytes = info.vram_weight_bytes;
    const auto sized = goss2::auto_size_pool_tokens(probe_ledger);
    if (!sized.ok) {
        fail("Check 3 auto_size_pool_tokens failed");
        return;
    }
    cfg.ledger.pool_tokens = sized.pool_tokens;

    goss2::Goss2Spine spine;
    spine.init(cfg);
    spine.bind_w8_gqa(w8.binding(goss2::W8GqaMode::KvAndOut));
    spine.set_gpu_topk(true);

    const std::string prompt_text =
        "Write a concise C++ function `int gcd(int a, int b)` using Euclid's algorithm:\n```cpp\n";
    auto tokens = tok.encode(prompt_text);
    const auto root = spine.create_root();
    std::vector<float> logits(spine.vocab_size());
    spine.forward(root, tokens.data(), static_cast<uint32_t>(tokens.size()), true, logits.data());

    std::vector<int32_t> generated;
    generated.reserve(64);
    const auto t0 = Clock::now();
    for (int step = 0; step < 64; ++step) {
        uint32_t bad = 0u;
        const int32_t next_tok = argmax_token(logits, &bad);
        if (bad > 0u) {
            fail("Check 3 non-finite logits during decode");
            break;
        }
        generated.push_back(next_tok);
        if (step + 1 < 64) {
            spine.forward(root, &next_tok, 1u, true, logits.data());
        }
    }
    const double dec_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    std::string decoded;
    goss::GossUtf8StreamDecoder utf8;
    for (int32_t t : generated) {
        decoded += utf8.push_token(tok, t, false);
    }

    std::printf("[Check 3] resolved_pool=%u hip_free_mib=%.2f prompt_tok=%zu gen_tok=%zu decode=%.2f tok/s\n",
                cfg.ledger.pool_tokens,
                double(spine.hip_free_bytes_after_init()) / goss2::kMiB,
                tokens.size(), generated.size(),
                double(generated.size()) / std::max(1e-6, dec_sec));
    std::printf("[Check 3 Output]\n%s\n[/Check 3 Output]\n", decoded.c_str());

    if (generated.size() != 64u || decoded.empty()) fail("Check 3 generation incomplete");
    // Ensure output isn't stuck repeating a single token id
    bool all_same = true;
    for (size_t i = 1; i < generated.size(); ++i) {
        if (generated[i] != generated[0]) { all_same = false; break; }
    }
    if (all_same) fail("Check 3 degenerate repeated-token output");

    spine.release();
    w8.release();
}

} // namespace

int main() {
    std::printf("=== Goss Branch 3 GPU Verification Window ===\n");
    run_pr1_check_1a();
    run_pr1_check_1b();
    run_pr2_pr4_check_2();
    run_nl4_v2_check_3();
    std::printf("\n[BRANCH3 GPU VERIFY] %s (failures=%d)\n",
                g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
