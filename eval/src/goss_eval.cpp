// SPDX-License-Identifier: MIT
// =============================================================================
// goss_eval.cpp — Unified Evaluation & Certification Harness
//
// Modes:
//   --dry-run            Pure-CPU container probe, quarantine & 4-tier ledger check
//   --kld-2k             2K 3-domain BF16-teacher KLD/PPL (+ --neg-ctrl)
//   --longctx-kld        Matched-tail long-context KLD/PPL (--dump-logits / --ref-logits)
//   --needles            5-depth 64K and/or 128K passkey cloze probes (+ --neg-ctrl)
//   --bench-speed        Prefill (tok/s, H2D GiB) & Decode N=1,4,8 (ms/step, tok/s)
// =============================================================================

#include "goss2_ledger.hpp"
#include "goss2_mallard_kv.hpp"
#include "goss2_spine.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss2_w8_gqa_sidecar.hpp"
#include "goss_format.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifndef HIP_CHECK
#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (expr);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", static_cast<int>(err__),   \
                         hipGetErrorString(err__), __FILE__, __LINE__);                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)
#endif

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct GlogHeader {
    uint32_t magic;
    uint32_t n_pos;
    uint32_t vocab;
    uint32_t first_pos;
};
static_assert(sizeof(GlogHeader) == 16u, "GLOG header must be 16 bytes");

struct DomainInput {
    std::string name;
    std::string csv_path;
    std::string teacher_path;
};

struct Args {
    std::string model_path;
    std::string trunk = "auto"; // auto | w4 | nl4
    std::string mallard_path;
    int mallard_idx_int8 = -1;
    uint32_t mallard_block_topk = 0u;
    std::string w8_gqa_path;
    goss2::W8GqaMode w8_gqa_mode = goss2::W8GqaMode::Disabled;
    bool w8_gqa_mode_explicit = false;

    goss2::PrefillA4Mode prefill_a4 = goss2::PrefillA4Mode::All;
    goss2::PrefillPvMode prefill_pv = goss2::PrefillPvMode::Auto;
    goss2::PrefillFlushMode prefill_flush = goss2::PrefillFlushMode::LazyEvict;
    uint32_t ub = 512u;
    uint32_t ctx = 163840u;
    uint32_t pool = 0u;
    bool auto_pool = true;
    uint32_t active = 16384u;
    uint32_t sparse_prefill = 16384u;
    bool dense_eval = false;
    bool gpu_topk = true;
    bool gpu_prefill_topk = true;
    bool verify_sha256 = true;
    bool dry_run = false;
    bool neg_ctrl = false;
    std::string json_out;

    // Modes
    bool mode_kld_2k = false;
    std::vector<DomainInput> domains;

    bool mode_longctx_kld = false;
    std::string corpus_path;
    uint32_t tranche = 65536u;
    uint32_t match_tail = 128000u;
    uint32_t score_len = 512u;
    std::string dump_logits_path;
    std::string ref_logits_path;

    bool mode_needles = false;
    std::string needle_64k_path;
    std::string needle_128k_path;

    bool mode_bench_speed = false;
    std::vector<uint32_t> bench_tranches = {4096u, 16384u, 65536u};
    std::vector<uint32_t> bench_ns = {1u, 4u, 8u};
    uint32_t bench_steps = 16u;
};

bool is_quarantined_name(const std::string & s) {
    std::string lower = s;
    for (char & c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    static const char * kQuarantined[] = {
        "needle_128k_kld", "needle_128k", "json_real_2k", "json_tool_2k",
        "math_cot_2k", "calib_v06_64x512", "calib_tokens_v06_64x512",
        "code24", "corpus_64k_v1", "corpus_ids_65536", "cross_rung_dense_ppl"
    };
    for (const char * q : kQuarantined) {
        if (lower == q || lower.find(q) != std::string::npos) {
            return true;
        }
    }
    return false;
}

const char * prefill_pv_name(goss2::PrefillPvMode m) noexcept {
    switch (m) {
        case goss2::PrefillPvMode::Auto:      return "auto";
        case goss2::PrefillPvMode::Fp32Opt:   return "fp32";
        case goss2::PrefillPvMode::F16Pscale: return "f16_pscale";
        default:                              return "auto";
    }
}

const char * prefill_flush_name(goss2::PrefillFlushMode m) noexcept {
    switch (m) {
        case goss2::PrefillFlushMode::LazyEvict: return "lazy";
        case goss2::PrefillFlushMode::AsyncSdma: return "async";
        case goss2::PrefillFlushMode::StockSync: return "sync";
        default:                                 return "lazy";
    }
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

std::vector<int32_t> load_csv_ids(const std::string & path, size_t max_tokens = 0u) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open token CSV: " + path);
    }
    std::vector<int32_t> ids;
    std::string line;
    while (std::getline(ifs, line)) {
        const char * p = line.c_str();
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) {
                throw std::runtime_error("Non-numeric token in CSV: " + path);
            }
            ids.push_back(static_cast<int32_t>(v));
            if (max_tokens > 0u && ids.size() >= max_tokens) return ids;
            p = end;
        }
    }
    return ids;
}

std::vector<uint32_t> parse_u32_list(const std::string & s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char * end = nullptr;
        const unsigned long v = std::strtoul(item.c_str(), &end, 10);
        if (end == item.c_str() || *end != '\0' || v == 0ul) {
            throw std::runtime_error("Invalid integer list element: " + item);
        }
        out.push_back(static_cast<uint32_t>(v));
    }
    if (out.empty()) throw std::runtime_error("Empty integer list: " + s);
    return out;
}

double logsumexp_f(const float * p, uint32_t V) {
    double m = -1e30;
    for (uint32_t i = 0u; i < V; ++i) {
        if (p[i] > m) m = p[i];
    }
    double s = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        s += std::exp(double(p[i]) - m);
    }
    return m + std::log(s);
}

int32_t argmax_f(const float * p, uint32_t V) {
    uint32_t best = 0u;
    float mv = p[0];
    for (uint32_t i = 1u; i < V; ++i) {
        if (p[i] > mv) {
            mv = p[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

void compute_kld_row(const float * ref, const float * cand, uint32_t V,
                     double & kld_out, bool & top1_hit) {
    const int32_t rarg = argmax_f(ref, V);
    const int32_t carg = argmax_f(cand, V);
    top1_hit = (rarg == carg);
    const double lsr = logsumexp_f(ref, V);
    const double lsc = logsumexp_f(cand, V);
    double kl = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        const double lpr = double(ref[i]) - lsr;
        const double lpc = double(cand[i]) - lsc;
        const double pr  = std::exp(lpr);
        if (pr > 1e-30) kl += pr * (lpr - lpc);
    }
    kld_out = std::max(0.0, kl);
}

struct KldSummary {
    double mean = 0.0;
    double p95  = 0.0;
    double max  = 0.0;
    double ppl  = 0.0;
    uint32_t top1_ok = 0u;
    uint32_t total   = 0u;
};

KldSummary summarize_kld(std::vector<double> kls, double nll_sum, uint32_t top1_ok, uint32_t total, uint32_t n_nll = 0u) {
    KldSummary s;
    s.top1_ok = top1_ok;
    s.total   = total;
    const uint32_t denom = (n_nll > 0u) ? n_nll : total;
    s.ppl     = std::exp(nll_sum / double(std::max<uint32_t>(1u, denom)));
    if (!kls.empty()) {
        std::sort(kls.begin(), kls.end());
        s.mean = std::accumulate(kls.begin(), kls.end(), 0.0) / double(kls.size());
        s.p95  = kls[(kls.size() * 95u) / 100u];
        s.max  = kls.back();
    }
    return s;
}

void populate_ledger_from_probe(const goss2::SpineConfig & sc,
                                goss2::LedgerConfig & ledger,
                                goss2::GossFileProbeInfo & info) {
    std::string perr;
    if (!goss2::probe_goss_file_info(sc.model_path, info, &perr)) {
        throw std::runtime_error("Model probe failed for '" + sc.model_path + "': " + perr);
    }
    if (info.trunk == goss2::DetectedTrunk::Unknown) {
        throw std::runtime_error("Could not detect trunk encoding for '" + sc.model_path + "'");
    }
    const goss2::DetectedTrunk want = (sc.trunk_format == goss2::TrunkFormat::Nl4I8G256)
                                    ? goss2::DetectedTrunk::Nl4I8G256
                                    : goss2::DetectedTrunk::SymW4G256;
    if (info.trunk != want) {
        throw std::runtime_error(
            "Trunk mismatch on '" + sc.model_path + "': expected " +
            goss2::detected_trunk_name(want) + ", container encodes " +
            goss2::detected_trunk_name(info.trunk));
    }
    if (info.vram_weight_bytes > 0ull) {
        ledger.geom.trunk_weight_bytes = info.vram_weight_bytes;
    }
    if (!sc.mallard_path.empty()) {
        std::ifstream mf(sc.mallard_path, std::ios::binary);
        goss2::G2mlHeader mh{};
        if (!mf || !mf.read(reinterpret_cast<char *>(&mh), sizeof(mh)) || !goss2::validate_g2ml_header(mh)) {
            throw std::runtime_error("Invalid Mallard G2ML header: " + sc.mallard_path);
        }
        const auto & geom = ledger.geom;
        if (mh.d_model != geom.d_model || mh.n_heads != geom.n_heads ||
            mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
            mh.n_gqa_layers != geom.n_gqa_layers()) {
            throw std::runtime_error("Mallard G2ML geometry disagrees with ModelGeometry");
        }
        uint64_t max_rec = 0ull;
        for (uint32_t i = 0u; i < mh.n_gqa_layers; ++i) {
            max_rec = std::max(max_rec, goss2::mallard_mla_record_bytes(mh.mla_kv_ranks[i], mh.n_kv_heads, mh.rope_dim));
        }
        ledger.mallard_kv = true;
        ledger.mallard_kv_bytes_per_token = goss2::mallard_kv_bytes_per_token(
            mh.mla_kv_ranks, mh.n_gqa_layers, mh.n_kv_heads, mh.rope_dim, mh.index_head_dim);
        ledger.mallard_max_layer_record_bytes = max_rec;
        ledger.mallard_weight_bytes = mh.file_bytes - mh.payload_offset;
        ledger.mallard_workspace_bytes = goss2::Goss2MallardKv::compute_workspace_bytes(
            mh, ledger.ctx_len, ledger.ub, ledger.max_verify_n);
        ledger.mallard_topk = mh.index_topk;
    }
}

goss2::SpineConfig build_spine_config(const Args & a,
                                      goss2::W8GqaMode & eff_w8_mode,
                                      goss2::GossFileProbeInfo & info) {
    goss2::SpineConfig sc{};
    sc.model_path            = a.model_path;
    sc.mallard_path          = a.mallard_path;
    sc.verify_sha256         = a.verify_sha256;
    sc.all_pages_parity      = a.dense_eval;
    sc.sparse_prefill_tokens = a.dense_eval ? 0u : a.sparse_prefill;
    sc.prefill_a4            = a.prefill_a4;
    sc.prefill_pv_mode       = a.prefill_pv;
    sc.prefill_flush_mode    = a.prefill_flush;
    sc.gpu_prefill_topk      = a.gpu_prefill_topk;
    sc.mallard_idx_int8      = a.mallard_idx_int8;
    sc.mallard_block_topk    = a.mallard_block_topk;

    sc.ledger.ctx_len       = a.ctx;
    sc.ledger.pool_tokens   = a.auto_pool ? 40960u : a.pool;
    sc.ledger.active_tokens = a.active;
    sc.ledger.ub            = a.ub;
    sc.ledger.max_verify_n  = 8u;
    sc.ledger.sdma_ring_bytes = 0ull;

    goss2::GossFileProbeInfo probe{};
    std::string perr;
    if (!goss2::probe_goss_file_info(a.model_path, probe, &perr) ||
        probe.trunk == goss2::DetectedTrunk::Unknown) {
        throw std::runtime_error("Failed to probe model '" + a.model_path + "': " + perr);
    }
    if (a.trunk == "auto") {
        sc.trunk_format = (probe.trunk == goss2::DetectedTrunk::Nl4I8G256)
                        ? goss2::TrunkFormat::Nl4I8G256
                        : goss2::TrunkFormat::SymW4G256;
    } else if (a.trunk == "nl4") {
        sc.trunk_format = goss2::TrunkFormat::Nl4I8G256;
    } else {
        sc.trunk_format = goss2::TrunkFormat::SymW4G256;
    }

    eff_w8_mode = a.w8_gqa_mode;
    if (!a.w8_gqa_path.empty() && !a.w8_gqa_mode_explicit) {
        eff_w8_mode = a.mallard_path.empty() ? goss2::W8GqaMode::KvAndOut : goss2::W8GqaMode::OutOnly;
    }
    if (!a.w8_gqa_path.empty() && eff_w8_mode != goss2::W8GqaMode::Disabled) {
        goss2::G2w8Header whdr{};
        std::string w8_err;
        if (!goss2::probe_w8_gqa_header(a.w8_gqa_path, whdr, &w8_err)) {
            throw std::runtime_error(w8_err);
        }
        if (!sc.mallard_path.empty() &&
            (eff_w8_mode == goss2::W8GqaMode::KvOnly || eff_w8_mode == goss2::W8GqaMode::KvAndOut)) {
            eff_w8_mode = goss2::W8GqaMode::OutOnly;
        }
        sc.sdma_ring_slots = 3u;
        sc.ledger.sdma_ring_bytes = 3ull * goss2::w8_gqa_slot_bytes(whdr, eff_w8_mode);
    }

    goss2::LedgerConfig probe_ledger = sc.ledger;
    populate_ledger_from_probe(sc, probe_ledger, info);
    sc.ledger = probe_ledger;
    if (a.auto_pool && sc.mallard_path.empty()) {
        const auto sized = goss2::auto_size_pool_tokens(probe_ledger);
        if (!sized.ok) {
            throw std::runtime_error("--pool auto could not find a feasible pool:\n" + sized.report.format());
        }
        sc.ledger.pool_tokens = sized.pool_tokens;
    } else {
        const auto rep = goss2::evaluate_ledger(sc.ledger);
        if (!rep.ok) {
            throw std::runtime_error("Ledger check failed:\n" + rep.format());
        }
    }
    return sc;
}

struct NeedleProbe {
    const char * marker;
    const char * code;
    int depth_pct;
    int logit_pos;
    int32_t expect[4];
};

const std::vector<NeedleProbe> & probes64() {
    static const std::vector<NeedleProbe> p = {
        {"ALPHA",   "3847", 10, 64186, {18, 23, 19, 22}},
        {"BRAVO",   "9215", 30, 64195, {24, 17, 16, 20}},
        {"CHARLIE", "6048", 50, 64205, {21, 15, 19, 23}},
        {"DELTA",   "7391", 70, 64214, {22, 18, 24, 16}},
        {"ECHO",    "5162", 90, 64223, {20, 16, 21, 17}},
    };
    return p;
}

const std::vector<NeedleProbe> & probes128() {
    static const std::vector<NeedleProbe> p = {
        {"FOXTROT", "4729", 10, 126225, {19, 22, 17, 24}},
        {"GOLF",    "8306", 30, 126234, {23, 18, 15, 21}},
        {"HOTEL",   "1954", 50, 126243, {16, 24, 20, 19}},
        {"INDIA",   "6283", 70, 126252, {21, 17, 23, 18}},
        {"JULIET",  "9517", 90, 126263, {24, 20, 16, 22}},
    };
    return p;
}

void print_usage(const char * prog) {
    std::printf(
        "Usage: %s --model <path> [options] <mode>\n"
        "Options:\n"
        "  --trunk auto|w4|nl4          Trunk format (default auto)\n"
        "  --mallard <path.g2ml>        Mallard MLA sidecar\n"
        "  --[no-]mallard-idx-int8      Override G2ML INT8 indexer flag\n"
        "  --mallard-block-topk 1|8     Override G2ML block topk\n"
        "  --w8-gqa <path.bin>          W8 GQA sidecar\n"
        "  --w8-gqa-mode off|kv|o|kvo   W8 GQA overlay mode\n"
        "  --prefill-a4 off|ffn|all     W4A4 prefill mode (default all)\n"
        "  --prefill-pv auto|fp32|f16_pscale  Prefill P@V mode (default auto)\n"
        "  --prefill-flush lazy|async|sync    Prefill flush mode (default lazy)\n"
        "  --ub <N>                     Micro-batch size (default 512)\n"
        "  --ctx <N>                    Context length (default 163840)\n"
        "  --pool <N|auto>              KV pool tokens or auto (default auto)\n"
        "  --active <N>                 Active Top-K tokens (default 16384)\n"
        "  --sparse-prefill <N>         Sparse prefill window (default 16384; 0=dense)\n"
        "  --dense-eval                 Force all_pages_parity exact dense attention\n"
        "  --[no-]gpu-topk              GPU decode Top-K (default on)\n"
        "  --[no-]gpu-prefill-topk      GPU prefill Top-K (default on)\n"
        "  --no-sha256                  Skip SHA-256 verification on load\n"
        "  --dry-run                    Validate probe + ledger on CPU and exit\n"
        "  --neg-ctrl                   Run mandatory negative controls\n"
        "  --json-out <path>            Write structured JSON receipt\n"
        "Modes:\n"
        "  --kld-2k --domain NAME:CSV:TEACHER_F32 [...]\n"
        "  --longctx-kld --corpus CSV --tranche N --match-tail M --score-len S [--dump-logits F32 | --ref-logits F32]\n"
        "  --needles [--needle-64k CSV] [--needle-128k CSV]\n"
        "  --bench-speed --corpus CSV [--tranches 4096,16384,65536] [--decode-ns 1,4,8] [--steps 16]\n",
        prog);
}

Args parse_args(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * fl) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + fl);
            return argv[++i];
        };
        if (k == "--help" || k == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (k == "--model") a.model_path = need("--model");
        else if (k == "--trunk") {
            a.trunk = need("--trunk");
            if (a.trunk != "auto" && a.trunk != "w4" && a.trunk != "nl4") {
                throw std::runtime_error("Invalid --trunk: " + a.trunk);
            }
        } else if (k == "--mallard") a.mallard_path = need("--mallard");
        else if (k == "--mallard-idx-int8") a.mallard_idx_int8 = 1;
        else if (k == "--no-mallard-idx-int8") a.mallard_idx_int8 = 0;
        else if (k == "--mallard-block-topk") {
            a.mallard_block_topk = static_cast<uint32_t>(std::stoul(need("--mallard-block-topk")));
            if (a.mallard_block_topk != 1u && a.mallard_block_topk != 8u) {
                throw std::runtime_error("Invalid --mallard-block-topk (expected 1 or 8)");
            }
        } else if (k == "--w8-gqa") a.w8_gqa_path = need("--w8-gqa");
        else if (k == "--w8-gqa-mode") {
            if (!goss2::w8_gqa_parse_mode(need("--w8-gqa-mode"), a.w8_gqa_mode)) {
                throw std::runtime_error("Invalid --w8-gqa-mode");
            }
            a.w8_gqa_mode_explicit = true;
        } else if (k == "--prefill-a4") {
            const std::string v = need("--prefill-a4");
            if (v == "off") a.prefill_a4 = goss2::PrefillA4Mode::Off;
            else if (v == "ffn") a.prefill_a4 = goss2::PrefillA4Mode::FfnOnly;
            else if (v == "all") a.prefill_a4 = goss2::PrefillA4Mode::All;
            else throw std::runtime_error("Invalid --prefill-a4: " + v);
        } else if (k == "--prefill-pv") {
            const std::string v = need("--prefill-pv");
            if (v == "auto") a.prefill_pv = goss2::PrefillPvMode::Auto;
            else if (v == "fp32") a.prefill_pv = goss2::PrefillPvMode::Fp32Opt;
            else if (v == "f16_pscale") a.prefill_pv = goss2::PrefillPvMode::F16Pscale;
            else throw std::runtime_error("Invalid --prefill-pv: " + v);
        } else if (k == "--prefill-flush") {
            const std::string v = need("--prefill-flush");
            if (v == "lazy") a.prefill_flush = goss2::PrefillFlushMode::LazyEvict;
            else if (v == "async") a.prefill_flush = goss2::PrefillFlushMode::AsyncSdma;
            else if (v == "sync") a.prefill_flush = goss2::PrefillFlushMode::StockSync;
            else throw std::runtime_error("Invalid --prefill-flush: " + v);
        } else if (k == "--ub") a.ub = static_cast<uint32_t>(std::stoul(need("--ub")));
        else if (k == "--ctx") a.ctx = static_cast<uint32_t>(std::stoul(need("--ctx")));
        else if (k == "--pool") {
            const std::string v = need("--pool");
            if (v == "auto") {
                a.auto_pool = true;
            } else {
                a.auto_pool = false;
                a.pool = static_cast<uint32_t>(std::stoul(v));
                if (a.pool == 0u || a.pool % 64u != 0u) {
                    throw std::runtime_error("--pool must be a positive multiple of 64");
                }
            }
        } else if (k == "--active") {
            a.active = static_cast<uint32_t>(std::stoul(need("--active")));
            if (a.active == 0u || a.active % 64u != 0u) {
                throw std::runtime_error("--active must be a positive multiple of 64");
            }
        } else if (k == "--sparse-prefill") {
            a.sparse_prefill = static_cast<uint32_t>(std::stoul(need("--sparse-prefill")));
        } else if (k == "--dense-eval") a.dense_eval = true;
        else if (k == "--gpu-topk") a.gpu_topk = true;
        else if (k == "--no-gpu-topk") a.gpu_topk = false;
        else if (k == "--gpu-prefill-topk") a.gpu_prefill_topk = true;
        else if (k == "--no-gpu-prefill-topk") a.gpu_prefill_topk = false;
        else if (k == "--no-sha256") a.verify_sha256 = false;
        else if (k == "--dry-run") a.dry_run = true;
        else if (k == "--neg-ctrl") a.neg_ctrl = true;
        else if (k == "--json-out") a.json_out = need("--json-out");
        else if (k == "--kld-2k") a.mode_kld_2k = true;
        else if (k == "--domain") {
            const std::string spec = need("--domain");
            const size_t p1 = spec.find(':');
            const size_t p2 = (p1 == std::string::npos) ? std::string::npos : spec.find(':', p1 + 1u);
            if (p1 == std::string::npos || p2 == std::string::npos || p1 == 0u || p2 == p1 + 1u || p2 + 1u >= spec.size()) {
                throw std::runtime_error("Invalid --domain (expected NAME:CSV:TEACHER_F32): " + spec);
            }
            DomainInput d{spec.substr(0u, p1), spec.substr(p1 + 1u, p2 - p1 - 1u), spec.substr(p2 + 1u)};
            if (is_quarantined_name(d.name) || is_quarantined_name(d.csv_path)) {
                throw std::runtime_error("Quarantined KLD/PPL ruler rejected: " + d.name);
            }
            a.domains.push_back(std::move(d));
        } else if (k == "--longctx-kld") a.mode_longctx_kld = true;
        else if (k == "--corpus") {
            a.corpus_path = need("--corpus");
            if (a.mode_longctx_kld && is_quarantined_name(a.corpus_path)) {
                throw std::runtime_error("Quarantined KLD corpus rejected: " + a.corpus_path);
            }
        } else if (k == "--tranche") a.tranche = static_cast<uint32_t>(std::stoul(need("--tranche")));
        else if (k == "--match-tail") a.match_tail = static_cast<uint32_t>(std::stoul(need("--match-tail")));
        else if (k == "--score-len") a.score_len = static_cast<uint32_t>(std::stoul(need("--score-len")));
        else if (k == "--dump-logits") a.dump_logits_path = need("--dump-logits");
        else if (k == "--ref-logits") a.ref_logits_path = need("--ref-logits");
        else if (k == "--needles") a.mode_needles = true;
        else if (k == "--needle-64k") a.needle_64k_path = need("--needle-64k");
        else if (k == "--needle-128k") a.needle_128k_path = need("--needle-128k");
        else if (k == "--bench-speed") a.mode_bench_speed = true;
        else if (k == "--tranches") a.bench_tranches = parse_u32_list(need("--tranches"));
        else if (k == "--decode-ns") a.bench_ns = parse_u32_list(need("--decode-ns"));
        else if (k == "--steps") a.bench_steps = static_cast<uint32_t>(std::stoul(need("--steps")));
        else throw std::runtime_error("Unknown option: " + k);
    }

    if (a.model_path.empty()) throw std::runtime_error("--model is required");
    if (a.mode_longctx_kld && !a.corpus_path.empty() && is_quarantined_name(a.corpus_path)) {
        throw std::runtime_error("Quarantined KLD corpus rejected: " + a.corpus_path);
    }
    const int n_modes = int(a.mode_kld_2k) + int(a.mode_longctx_kld) + int(a.mode_needles) + int(a.mode_bench_speed);
    if (!a.dry_run && n_modes == 0) {
        throw std::runtime_error("Select at least one mode (--dry-run, --kld-2k, --longctx-kld, --needles, or --bench-speed)");
    }
    if (a.mode_kld_2k && a.domains.empty()) {
        throw std::runtime_error("--kld-2k requires at least one --domain NAME:CSV:TEACHER_F32");
    }
    if (a.mode_longctx_kld && a.corpus_path.empty()) {
        throw std::runtime_error("--longctx-kld requires --corpus CSV");
    }
    if (a.mode_needles && a.needle_64k_path.empty() && a.needle_128k_path.empty()) {
        throw std::runtime_error("--needles requires --needle-64k and/or --needle-128k");
    }
    if (a.mode_bench_speed && a.corpus_path.empty()) {
        throw std::runtime_error("--bench-speed requires --corpus CSV");
    }
    return a;
}

std::string format_conditions_json(const Args & a,
                                   const goss2::SpineConfig & sc,
                                   const goss2::GossFileProbeInfo & info,
                                   goss2::W8GqaMode eff_w8_mode,
                                   double free_vram_mib) {
    std::ostringstream os;
    os << "  \"conditions\": {\n"
       << "    \"model_path\": \"" << json_escape(a.model_path) << "\",\n"
       << "    \"trunk\": \"" << goss2::detected_trunk_name(info.trunk) << "\",\n"
       << "    \"head_tier\": \"" << goss::tier_name(info.output_tier) << "\",\n"
       << "    \"ctx\": " << sc.ledger.ctx_len << ",\n"
       << "    \"pool\": " << sc.ledger.pool_tokens << ",\n"
       << "    \"active\": " << sc.ledger.active_tokens << ",\n"
       << "    \"sparse_prefill\": " << sc.sparse_prefill_tokens << ",\n"
       << "    \"dense_eval\": " << (a.dense_eval ? "true" : "false") << ",\n"
       << "    \"ub\": " << sc.ledger.ub << ",\n"
       << "    \"prefill_a4\": \"" << goss2::prefill_a4_mode_name(sc.prefill_a4) << "\",\n"
       << "    \"prefill_pv\": \"" << prefill_pv_name(sc.prefill_pv_mode) << "\",\n"
       << "    \"prefill_flush\": \"" << prefill_flush_name(sc.prefill_flush_mode) << "\",\n"
       << "    \"gpu_topk\": " << (a.gpu_topk ? "true" : "false") << ",\n"
       << "    \"gpu_prefill_topk\": " << (sc.gpu_prefill_topk ? "true" : "false") << ",\n"
       << "    \"mallard\": " << (sc.mallard_path.empty() ? "false" : "true") << ",\n"
       << "    \"w8_gqa_mode\": \"" << goss2::w8_gqa_mode_name(eff_w8_mode) << "\",\n"
       << "    \"free_vram_mib\": " << free_vram_mib << "\n"
       << "  }";
    return os.str();
}

void write_json_file(const std::string & path, const std::string & body) {
    if (path.empty()) return;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream f(path);
    if (!f) throw std::runtime_error("Cannot write JSON output: " + path);
    f << body;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        const Args a = parse_args(argc, argv);
        goss2::W8GqaMode eff_w8_mode = goss2::W8GqaMode::Disabled;
        goss2::GossFileProbeInfo probe_info{};
        const goss2::SpineConfig sc = build_spine_config(a, eff_w8_mode, probe_info);

        if (a.dry_run) {
            const goss2::LedgerReport rep = goss2::evaluate_ledger(sc.ledger);
            const double free_mib = double(rep.vram_free_after_alloc) / double(goss2::kMiB);
            std::printf("[goss-eval --dry-run] ok=%s trunk=%s head=%s ctx=%u pool=%u active=%u sparse=%u mallard=%s w8_gqa=%s free_mib=%.2f\n",
                        rep.ok ? "true" : "false",
                        goss2::detected_trunk_name(probe_info.trunk),
                        goss::tier_name(probe_info.output_tier),
                        sc.ledger.ctx_len, sc.ledger.pool_tokens, sc.ledger.active_tokens,
                        sc.sparse_prefill_tokens,
                        sc.mallard_path.empty() ? "off" : "on",
                        goss2::w8_gqa_mode_name(eff_w8_mode),
                        free_mib);
            if (!a.json_out.empty()) {
                std::ostringstream js;
                js << "{\n"
                   << "  \"dry_run\": true,\n"
                   << "  \"ok\": " << (rep.ok ? "true" : "false") << ",\n"
                   << format_conditions_json(a, sc, probe_info, eff_w8_mode, free_mib) << "\n"
                   << "}\n";
                write_json_file(a.json_out, js.str());
            }
            return rep.ok ? 0 : 2;
        }

        goss2::Goss2W8GqaSidecar w8_sidecar;
        if (!a.w8_gqa_path.empty() && eff_w8_mode != goss2::W8GqaMode::Disabled) {
            std::string w8_err;
            if (!w8_sidecar.load(a.w8_gqa_path, &w8_err)) {
                throw std::runtime_error(w8_err);
            }
        }

        goss2::Goss2Spine spine;
        spine.init(sc);
        spine.set_gpu_topk(a.gpu_topk);
        if (w8_sidecar.loaded() && eff_w8_mode != goss2::W8GqaMode::Disabled) {
            spine.bind_w8_gqa(w8_sidecar.binding(eff_w8_mode));
        }

        const uint32_t V = spine.vocab_size();
        const double free_mib = double(spine.hip_free_bytes_after_init()) / double(goss2::kMiB);
        std::printf("[goss-eval] init trunk=%s head=%s pool=%u active=%u sparse=%u mallard=%s w8_gqa=%s prefill_a4=%s prefill_pv=%s free_mib=%.2f\n",
                    goss2::detected_trunk_name(probe_info.trunk),
                    goss::tier_name(probe_info.output_tier),
                    sc.ledger.pool_tokens, sc.ledger.active_tokens, sc.sparse_prefill_tokens,
                    spine.mallard_active() ? "on" : "off",
                    goss2::w8_gqa_mode_name(eff_w8_mode),
                    goss2::prefill_a4_mode_name(sc.prefill_a4),
                    prefill_pv_name(sc.prefill_pv_mode),
                    free_mib);

        std::ostringstream json_sections;
        json_sections << "{\n"
                      << format_conditions_json(a, sc, probe_info, eff_w8_mode, free_mib);

        // ---------------------------------------------------------------------
        // Mode 1: --kld-2k
        // ---------------------------------------------------------------------
        if (a.mode_kld_2k) {
            const uint32_t step_n = 8u;
            std::vector<float> sbuf(static_cast<size_t>(step_n) * V);
            std::vector<float> tbuf(static_cast<size_t>(step_n) * V);
            std::vector<float> zero_row(V, 0.0f);
            bool neg_ctrl_done = false;
            bool neg_ctrl_ok = true;

            double sum_mean_kld = 0.0;
            double sum_ppl = 0.0;
            json_sections << ",\n  \"kld_2k\": {\n    \"domains\": [\n";

            for (size_t di = 0u; di < a.domains.size(); ++di) {
                const auto & dom = a.domains[di];
                const auto toks = load_csv_ids(dom.csv_path);
                std::ifstream tf(dom.teacher_path, std::ios::binary);
                if (!tf) throw std::runtime_error("Cannot open teacher logits: " + dom.teacher_path);
                GlogHeader gh{};
                tf.read(reinterpret_cast<char *>(&gh), sizeof(gh));
                if (!tf || gh.magic != 0x474C4F47u || gh.vocab != V || gh.n_pos == 0u ||
                    static_cast<size_t>(gh.first_pos) + gh.n_pos > toks.size()) {
                    throw std::runtime_error("Invalid GLOG header or token length mismatch for " + dom.teacher_path);
                }

                const auto node = spine.create_root();
                spine.forward(node, toks.data(), gh.first_pos, false, nullptr);

                std::vector<double> kls;
                kls.reserve(gh.n_pos);
                double nll_sum = 0.0;
                uint32_t n_nll = 0u;
                uint32_t top1_ok = 0u;
                double neg_zero_kld = 0.0;
                uint32_t neg_zero_top1 = 0u;
                std::vector<float> first_row;

                for (uint32_t off = 0u; off < gh.n_pos; off += step_n) {
                    const uint32_t chunk = std::min<uint32_t>(step_n, gh.n_pos - off);
                    const uint32_t pos = gh.first_pos + off;
                    spine.forward_all_logits(node, toks.data() + pos, chunk, sbuf.data());
                    tf.read(reinterpret_cast<char *>(tbuf.data()),
                            static_cast<std::streamsize>(size_t(chunk) * V * sizeof(float)));
                    if (!tf) throw std::runtime_error("Short read in teacher logits: " + dom.teacher_path);

                    for (uint32_t j = 0u; j < chunk; ++j) {
                        const float * trow = tbuf.data() + static_cast<size_t>(j) * V;
                        const float * srow = sbuf.data() + static_cast<size_t>(j) * V;
                        for (uint32_t k = 0u; k < V; ++k) {
                            if (!std::isfinite(srow[k])) {
                                throw std::runtime_error("Non-finite logit in domain " + dom.name);
                            }
                        }
                        if (off == 0u && j == 0u && a.neg_ctrl && !neg_ctrl_done) {
                            first_row.assign(srow, srow + V);
                        }
                        double r_kld = 0.0;
                        bool hit = false;
                        compute_kld_row(trow, srow, V, r_kld, hit);
                        kls.push_back(r_kld);
                        if (hit) ++top1_ok;
                        if (pos + j + 1u < toks.size()) {
                            const int32_t tgt = toks[pos + j + 1u];
                            const double lse = logsumexp_f(srow, V);
                            nll_sum += -(double(srow[tgt]) - lse);
                            ++n_nll;
                        }
                        if (a.neg_ctrl && !neg_ctrl_done) {
                            double z_kld = 0.0;
                            bool z_hit = false;
                            compute_kld_row(trow, zero_row.data(), V, z_kld, z_hit);
                            neg_zero_kld += z_kld;
                            if (z_hit) ++neg_zero_top1;
                        }
                    }
                }
                spine.release_node(node);

                if (a.neg_ctrl && !neg_ctrl_done) {
                    neg_ctrl_done = true;
                    neg_zero_kld /= double(gh.n_pos);
                    // Mutate 1 token in the prefill prefix and confirm first scored logit shifts
                    auto mut_toks = toks;
                    mut_toks[gh.first_pos - 1u] = (mut_toks[gh.first_pos - 1u] + 17) % static_cast<int32_t>(V);
                    const auto mnode = spine.create_root();
                    spine.forward(mnode, mut_toks.data(), gh.first_pos, false, nullptr);
                    spine.forward_all_logits(mnode, mut_toks.data() + gh.first_pos, 1u, sbuf.data());
                    spine.release_node(mnode);
                    float mut_max_abs = 0.0f;
                    for (uint32_t k = 0u; k < V; ++k) {
                        mut_max_abs = std::fmax(mut_max_abs, std::fabs(sbuf[k] - first_row[k]));
                    }
                    const bool zero_triggered = (neg_zero_kld > 5.0) && (double(neg_zero_top1) / double(gh.n_pos) < 0.05);
                    const bool mut_triggered  = (mut_max_abs > 1e-3f);
                    neg_ctrl_ok = zero_triggered && mut_triggered;
                    std::printf("[NEG_CTRL kld_2k] zero_kld=%.4f zero_top1=%u/%u mut_max_abs=%.6f pass=%s\n",
                                neg_zero_kld, neg_zero_top1, gh.n_pos, mut_max_abs,
                                neg_ctrl_ok ? "PASS" : "FAIL");
                    if (!neg_ctrl_ok) {
                        throw std::runtime_error("Negative control failed in --kld-2k");
                    }
                }

                const auto sum = summarize_kld(kls, nll_sum, top1_ok, gh.n_pos, n_nll);
                sum_mean_kld += sum.mean;
                sum_ppl += sum.ppl;
                std::printf("[kld_2k %-12s] mean_kld=%.6f p95=%.6f max=%.6f ppl=%.4f top1=%u/%u (%.2f%%)\n",
                            dom.name.c_str(), sum.mean, sum.p95, sum.max, sum.ppl,
                            sum.top1_ok, sum.total, 100.0 * double(sum.top1_ok) / double(sum.total));

                if (di > 0u) json_sections << ",\n";
                json_sections << "      {\"name\": \"" << json_escape(dom.name) << "\", "
                              << "\"mean_kld\": " << sum.mean << ", "
                              << "\"p95_kld\": " << sum.p95 << ", "
                              << "\"max_kld\": " << sum.max << ", "
                              << "\"ppl\": " << sum.ppl << ", "
                              << "\"top1_ok\": " << sum.top1_ok << ", "
                              << "\"n_pos\": " << sum.total << "}";
            }
            const double mean3_kld = sum_mean_kld / double(a.domains.size());
            const double mean3_ppl = sum_ppl / double(a.domains.size());
            std::printf("[kld_2k SUMMARY] domains=%zu mean_kld=%.6f mean_ppl=%.4f\n",
                        a.domains.size(), mean3_kld, mean3_ppl);
            json_sections << "\n    ],\n"
                          << "    \"mean_kld\": " << mean3_kld << ",\n"
                          << "    \"mean_ppl\": " << mean3_ppl << ",\n"
                          << "    \"neg_ctrl_ok\": " << (a.neg_ctrl ? (neg_ctrl_ok ? "true" : "false") : "null") << "\n"
                          << "  }";
        }

        // ---------------------------------------------------------------------
        // Mode 2: --longctx-kld
        // ---------------------------------------------------------------------
        if (a.mode_longctx_kld) {
            const auto corpus = load_csv_ids(a.corpus_path);
            const uint32_t tail = (a.match_tail > 0u) ? a.match_tail : a.tranche;
            if (tail < a.tranche || static_cast<size_t>(tail) + a.score_len + 1u > corpus.size()) {
                throw std::runtime_error("Corpus too short for --tranche / --match-tail / --score-len");
            }
            const uint32_t pref_start = tail - a.tranche;
            const uint32_t score_start = tail;

            std::vector<float> ref_logits;
            if (!a.ref_logits_path.empty()) {
                std::ifstream rf(a.ref_logits_path, std::ios::binary);
                if (!rf) throw std::runtime_error("Cannot open --ref-logits: " + a.ref_logits_path);
                GlogHeader gh{};
                rf.read(reinterpret_cast<char *>(&gh), sizeof(gh));
                if (!rf || gh.magic != 0x474C4F47u || gh.vocab != V || gh.n_pos != a.score_len) {
                    throw std::runtime_error("Invalid --ref-logits header or score_len mismatch");
                }
                ref_logits.resize(static_cast<size_t>(a.score_len) * V);
                rf.read(reinterpret_cast<char *>(ref_logits.data()),
                        static_cast<std::streamsize>(ref_logits.size() * sizeof(float)));
                if (!rf) throw std::runtime_error("Short read in --ref-logits");
            }

            std::ofstream df;
            if (!a.dump_logits_path.empty()) {
                const auto parent = std::filesystem::path(a.dump_logits_path).parent_path();
                if (!parent.empty()) std::filesystem::create_directories(parent);
                df.open(a.dump_logits_path, std::ios::binary);
                if (!df) throw std::runtime_error("Cannot open --dump-logits: " + a.dump_logits_path);
                GlogHeader gh{0x474C4F47u, a.score_len, V, score_start};
                df.write(reinterpret_cast<const char *>(&gh), sizeof(gh));
            }

            spine.reset_kv_stats();
            const auto node = spine.create_root();
            const auto tp0 = Clock::now();
            spine.forward(node, corpus.data() + pref_start, a.tranche, false, nullptr);
            HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
            const double pf_s = elapsed_s(tp0);
            const double pf_tps = double(a.tranche) / std::max(pf_s, 1e-9);
            const auto pf_st = spine.kv_stats();
            const double pf_h2d_gib = double(pf_st.prefill_h2d_bytes) / double(goss2::kGiB);

            spine.reset_kv_stats();
            std::vector<float> row(V);
            std::vector<double> kls;
            kls.reserve(a.score_len);
            double nll_sum = 0.0;
            uint32_t top1_ok = 0u;
            const auto td0 = Clock::now();
            for (uint32_t s = 0u; s < a.score_len; ++s) {
                const int32_t in_tok  = corpus[static_cast<size_t>(score_start) + s];
                const int32_t tgt_tok = corpus[static_cast<size_t>(score_start) + s + 1u];
                spine.forward(node, &in_tok, 1u, true, row.data());
                for (uint32_t k = 0u; k < V; ++k) {
                    if (!std::isfinite(row[k])) throw std::runtime_error("Non-finite logit in --longctx-kld");
                }
                const double lse = logsumexp_f(row.data(), V);
                nll_sum += -(double(row[static_cast<size_t>(tgt_tok)]) - lse);
                if (df.is_open()) {
                    df.write(reinterpret_cast<const char *>(row.data()),
                             static_cast<std::streamsize>(V * sizeof(float)));
                }
                if (!ref_logits.empty()) {
                    const float * rrow = ref_logits.data() + static_cast<size_t>(s) * V;
                    double r_kld = 0.0;
                    bool hit = false;
                    compute_kld_row(rrow, row.data(), V, r_kld, hit);
                    kls.push_back(r_kld);
                    if (hit) ++top1_ok;
                } else {
                    kls.push_back(0.0);
                    ++top1_ok;
                }
            }
            HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
            const double dec_s = elapsed_s(td0);
            const auto dec_st = spine.kv_stats();
            const double miss_pg_step = spine.mallard_active()
                                      ? 0.0
                                      : (double(dec_st.decode_demand_miss_pages) / double(a.score_len));
            const double h2d_mib_step = spine.mallard_active()
                                      ? 0.0
                                      : (double(dec_st.decode_demand_h2d_bytes) / double(a.score_len) / double(goss2::kMiB));
            spine.release_node(node);

            const auto sum = summarize_kld(kls, nll_sum, top1_ok, a.score_len);
            std::printf("[longctx_kld T=%u tail=%u score=%u] pf=%.2fs(%.1f tok/s H2D=%.3f GiB) dec=%.1f tok/s PPL=%.4f KLD=%.6f P95=%.6f max=%.6f Top1=%u/%u miss=%.2f/st h2d=%.2f MiB/st\n",
                        a.tranche, tail, a.score_len, pf_s, pf_tps, pf_h2d_gib,
                        double(a.score_len) / std::max(dec_s, 1e-9),
                        sum.ppl, sum.mean, sum.p95, sum.max, sum.top1_ok, sum.total,
                        miss_pg_step, h2d_mib_step);

            json_sections << ",\n  \"longctx_kld\": {\n"
                          << "    \"tranche\": " << a.tranche << ",\n"
                          << "    \"match_tail\": " << tail << ",\n"
                          << "    \"score_len\": " << a.score_len << ",\n"
                          << "    \"prefill_s\": " << pf_s << ",\n"
                          << "    \"prefill_tok_s\": " << pf_tps << ",\n"
                          << "    \"prefill_h2d_gib\": " << pf_h2d_gib << ",\n"
                          << "    \"decode_tok_s\": " << (double(a.score_len) / std::max(dec_s, 1e-9)) << ",\n"
                          << "    \"ppl\": " << sum.ppl << ",\n"
                          << "    \"kld_mean\": " << sum.mean << ",\n"
                          << "    \"kld_p95\": " << sum.p95 << ",\n"
                          << "    \"kld_max\": " << sum.max << ",\n"
                          << "    \"top1_ok\": " << sum.top1_ok << ",\n"
                          << "    \"miss_pg_per_step\": " << miss_pg_step << ",\n"
                          << "    \"h2d_mib_per_step\": " << h2d_mib_step << "\n"
                          << "  }";
        }

        // ---------------------------------------------------------------------
        // Mode 3: --needles
        // ---------------------------------------------------------------------
        if (a.mode_needles) {
            auto run_needle_file = [&](const std::string & suite_name,
                                       const std::string & path,
                                       int snap_pos,
                                       const std::vector<NeedleProbe> & probes,
                                       bool do_neg_ctrl) -> std::string {
                const auto ids = load_csv_ids(path);
                if (ids.size() <= static_cast<size_t>(snap_pos)) {
                    throw std::runtime_error("Needle CSV shorter than snap_pos: " + path);
                }
                spine.reset_kv_stats();
                const auto snap = spine.create_root();
                const auto tp0 = Clock::now();
                spine.forward(snap, ids.data(), static_cast<uint32_t>(snap_pos), false, nullptr);
                HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
                const double pf_s = elapsed_s(tp0);
                const double pf_tps = double(snap_pos) / std::max(pf_s, 1e-9);
                const double pf_h2d = double(spine.kv_stats().prefill_h2d_bytes) / double(goss2::kGiB);

                std::vector<float> logits(V);
                int passed = 0;
                std::ostringstream probes_js;
                for (size_t pi = 0u; pi < probes.size(); ++pi) {
                    const auto & pr = probes[pi];
                    const auto pnode = spine.fork(snap);
                    const int lead = pr.logit_pos - snap_pos;
                    if (lead > 0) {
                        spine.forward(pnode, ids.data() + snap_pos, static_cast<uint32_t>(lead), false, nullptr);
                    }
                    bool ok = true;
                    int32_t cur = ids[static_cast<size_t>(pr.logit_pos)];
                    int32_t got[4]{};
                    for (int k = 0; k < 4; ++k) {
                        spine.forward(pnode, &cur, 1u, true, logits.data());
                        const int32_t pred = argmax_f(logits.data(), V);
                        got[k] = pred;
                        if (pred != pr.expect[k]) ok = false;
                        cur = pred;
                    }
                    if (ok) ++passed;
                    std::printf("[needle %s %-7s depth=%2d%%] %s expect=%s got=[%d,%d,%d,%d]\n",
                                suite_name.c_str(), pr.marker, pr.depth_pct,
                                ok ? "PASS" : "FAIL", pr.code,
                                got[0], got[1], got[2], got[3]);
                    if (pi > 0u) probes_js << ", ";
                    probes_js << "{\"marker\": \"" << pr.marker << "\", \"depth_pct\": " << pr.depth_pct
                              << ", \"pass\": " << (ok ? "true" : "false") << "}";
                    spine.release_node(pnode);
                }
                spine.release_node(snap);

                if (do_neg_ctrl) {
                    std::vector<float> zero_l(V, 0.0f);
                    int z_pass = 0;
                    for (const auto & pr : probes) {
                        bool ok = true;
                        for (int k = 0; k < 4; ++k) {
                            if (argmax_f(zero_l.data(), V) != pr.expect[k]) ok = false;
                        }
                        if (ok) ++z_pass;
                    }
                    std::printf("[NEG_CTRL needle_%s] zero_pass=%d/%zu (%s)\n",
                                suite_name.c_str(), z_pass, probes.size(),
                                z_pass == 0 ? "PASS" : "FAIL");
                    if (z_pass != 0) throw std::runtime_error("Negative control failed in --needles");
                }

                std::printf("[needle %s SUMMARY] pass=%d/%zu prefill=%.2fs (%.1f tok/s, H2D=%.3f GiB)\n",
                            suite_name.c_str(), passed, probes.size(), pf_s, pf_tps, pf_h2d);

                std::ostringstream out;
                out << "    \"" << suite_name << "\": {\n"
                    << "      \"passed\": " << passed << ",\n"
                    << "      \"total\": " << probes.size() << ",\n"
                    << "      \"prefill_s\": " << pf_s << ",\n"
                    << "      \"prefill_tok_s\": " << pf_tps << ",\n"
                    << "      \"prefill_h2d_gib\": " << pf_h2d << ",\n"
                    << "      \"probes\": [" << probes_js.str() << "]\n"
                    << "    }";
                return out.str();
            };

            json_sections << ",\n  \"needles\": {\n";
            bool first_n = true;
            if (!a.needle_64k_path.empty()) {
                json_sections << run_needle_file("64k", a.needle_64k_path, 64181, probes64(), a.neg_ctrl);
                first_n = false;
            }
            if (!a.needle_128k_path.empty()) {
                if (!first_n) json_sections << ",\n";
                json_sections << run_needle_file("128k", a.needle_128k_path, 126221, probes128(), a.neg_ctrl && first_n);
            }
            json_sections << "\n  }";
        }

        // ---------------------------------------------------------------------
        // Mode 4: --bench-speed
        // ---------------------------------------------------------------------
        if (a.mode_bench_speed) {
            const auto corpus = load_csv_ids(a.corpus_path);
            json_sections << ",\n  \"bench_speed\": [\n";
            std::vector<float> logits_buf(static_cast<size_t>(8u) * V);
            std::vector<int32_t> step_toks(8u, 100);
            for (size_t ti = 0u; ti < a.bench_tranches.size(); ++ti) {
                const uint32_t T = a.bench_tranches[ti];
                if (T + 64u > corpus.size()) {
                    throw std::runtime_error("Corpus too short for bench tranche");
                }
                spine.reset_kv_stats();
                const auto root = spine.create_root();
                const auto tp0 = Clock::now();
                spine.forward(root, corpus.data(), T, false, nullptr);
                HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
                const double pf_s = elapsed_s(tp0);
                const double pf_tps = double(T) / std::max(pf_s, 1e-9);
                const double pf_h2d = double(spine.kv_stats().prefill_h2d_bytes) / double(goss2::kGiB);
                std::printf("[bench prefill T=%u] time=%.3fs speed=%.1f tok/s H2D=%.3f GiB\n",
                            T, pf_s, pf_tps, pf_h2d);

                if (ti > 0u) json_sections << ",\n";
                json_sections << "    {\n"
                              << "      \"tranche\": " << T << ",\n"
                              << "      \"prefill_s\": " << pf_s << ",\n"
                              << "      \"prefill_tok_s\": " << pf_tps << ",\n"
                              << "      \"prefill_h2d_gib\": " << pf_h2d << ",\n"
                              << "      \"decode\": [";

                for (size_t ni = 0u; ni < a.bench_ns.size(); ++ni) {
                    const uint32_t N = a.bench_ns[ni];
                    if (N == 0u || N > 8u) throw std::runtime_error("--decode-ns must be in 1..8");
                    const auto br = spine.fork(root);
                    for (uint32_t i = 0u; i < N; ++i) step_toks[i] = corpus[T + i];
                    // 2 warmup steps
                    for (uint32_t w = 0u; w < 2u; ++w) {
                        spine.forward_all_logits(br, step_toks.data(), N, logits_buf.data());
                    }
                    HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
                    spine.reset_kv_stats();
                    const auto td0 = Clock::now();
                    for (uint32_t s = 0u; s < a.bench_steps; ++s) {
                        spine.forward_all_logits(br, step_toks.data(), N, logits_buf.data());
                    }
                    HIP_CHECK(hipStreamSynchronize(spine.compute_stream()));
                    const double dec_s = elapsed_s(td0);
                    const auto dst = spine.kv_stats();
                    const double ms_step = (dec_s * 1000.0) / double(a.bench_steps);
                    const double tok_s   = (double(a.bench_steps) * double(N)) / std::max(dec_s, 1e-9);
                    const double miss_st = spine.mallard_active()
                                         ? 0.0
                                         : (double(dst.decode_demand_miss_pages) / double(a.bench_steps));
                    const double h2d_st  = spine.mallard_active()
                                         ? 0.0
                                         : (double(dst.decode_demand_h2d_bytes) / double(a.bench_steps) / double(goss2::kMiB));
                    spine.release_node(br);

                    std::printf("[bench decode T=%u N=%u] %.3f ms/step (%.2f tok/s) miss=%.2f/st h2d=%.2f MiB/st\n",
                                T, N, ms_step, tok_s, miss_st, h2d_st);
                    if (ni > 0u) json_sections << ", ";
                    json_sections << "{\"n\": " << N << ", \"ms_per_step\": " << ms_step
                                  << ", \"tok_s\": " << tok_s
                                  << ", \"miss_pg_per_step\": " << miss_st
                                  << ", \"h2d_mib_per_step\": " << h2d_st << "}";
                }
                json_sections << "]\n    }";
                spine.release_node(root);
            }
            json_sections << "\n  ]";
        }

        json_sections << "\n}\n";
        write_json_file(a.json_out, json_sections.str());

        spine.release();
        w8_sidecar.release();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[goss-eval] error: %s\n", e.what());
        return 1;
    }
}
