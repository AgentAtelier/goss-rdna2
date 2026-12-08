// SPDX-License-Identifier: MIT
// =============================================================================
// goss_bench_eval.cpp — Task-score harness (HellaSwag continuation scoring)
//
// Modes:
//   1. Scoring (GPU):
//      goss-bench-eval --model <m.goss> --cases <cases.csv> [runtime flags]
//      Prints: CASE <name> nll_sum=<f> n_tok=<n> nll_mean=<f>
//      With --self-check: re-scores case 0 token-by-token and enforces
//      |batched_nll_mean - seq_nll_mean| < 1e-3.
//
//   2. Case builder (pure CPU, zero GPU calls):
//      goss-bench-eval --build-hellaswag --txt <hellaswag_val_full.txt>
//          --model <m.goss> --tokenizer <tok.json>
//          --out-cases <cases.csv> --out-meta <meta.json> [--start 0] [--tasks 500]
// =============================================================================

#include "goss2_ledger.hpp"
#include "goss2_mallard_kv.hpp"
#include "goss2_spine.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss2_w8_gqa_sidecar.hpp"
#include "goss_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

double logsumexp_f(const float * p, uint32_t n) {
    double m = -1e30;
    for (uint32_t i = 0u; i < n; ++i) {
        if (p[i] > m) m = p[i];
    }
    double s = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        s += std::exp(double(p[i]) - m);
    }
    return m + std::log(s);
}

struct Case {
    std::string name;
    uint32_t n_ctx = 0u;
    std::vector<int32_t> ids;
};

bool parse_case_line(const std::string & line, Case & out) {
    std::stringstream ss(line);
    std::string tok;
    if (!std::getline(ss, out.name, ',') || out.name.empty()) return false;
    if (!std::getline(ss, tok, ',')) return false;
    char * end = nullptr;
    const long nc = std::strtol(tok.c_str(), &end, 10);
    if (end == tok.c_str() || nc <= 0) return false;
    out.n_ctx = static_cast<uint32_t>(nc);
    out.ids.clear();
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        char * e2 = nullptr;
        const long v = std::strtol(tok.c_str(), &e2, 10);
        if (e2 == tok.c_str()) return false;
        out.ids.push_back(static_cast<int32_t>(v));
    }
    return out.ids.size() > out.n_ctx;
}

std::vector<Case> load_cases(const std::string & path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open cases: " + path);
    std::vector<Case> cases;
    std::string line;
    size_t lineno = 0u;
    while (std::getline(f, line)) {
        ++lineno;
        if (line.empty() || line[0] == '#') continue;
        Case c;
        if (!parse_case_line(line, c)) {
            throw std::runtime_error("Bad case line " + std::to_string(lineno) + " in " + path);
        }
        cases.push_back(std::move(c));
    }
    return cases;
}

struct Score {
    double nll_sum = 0.0;
    uint32_t n_tok = 0u;
};

Score score_case(goss2::Goss2Spine & spine, const Case & c, uint32_t chunk_max, bool sequential) {
    const uint32_t V = spine.vocab_size();
    const auto node = spine.create_root();
    const int32_t * ids = c.ids.data();
    const uint32_t n = static_cast<uint32_t>(c.ids.size());

    spine.forward(node, ids, c.n_ctx - 1u, false, nullptr);

    std::vector<float> rows(static_cast<size_t>(chunk_max) * V);
    Score s;
    uint32_t pos = c.n_ctx - 1u;
    const uint32_t fed_end = n - 1u;

    while (pos < fed_end) {
        const uint32_t chunk = std::min(chunk_max, fed_end - pos);
        if (sequential) {
            float * row = rows.data();
            for (uint32_t r = 0u; r < chunk; ++r) {
                spine.forward(node, ids + pos + r, 1u, true, row);
                const int32_t tgt = ids[pos + r + 1u];
                const double lp = double(row[tgt]) - logsumexp_f(row, V);
                s.nll_sum += -lp;
                s.n_tok += 1u;
            }
        } else {
            spine.forward_all_logits(node, ids + pos, chunk, rows.data());
            for (uint32_t r = 0u; r < chunk; ++r) {
                const float * row = rows.data() + static_cast<size_t>(r) * V;
                const int32_t tgt = ids[pos + r + 1u];
                const double lp = double(row[tgt]) - logsumexp_f(row, V);
                s.nll_sum += -lp;
                s.n_tok += 1u;
            }
        }
        pos += chunk;
    }
    spine.release_node(node);
    return s;
}

int build_hellaswag_cases(const std::string & txt_path,
                          const std::string & model_path,
                          const std::string & tokenizer_path,
                          const std::string & out_cases_path,
                          const std::string & out_meta_path,
                          uint32_t start,
                          uint32_t tasks_count) {
    if (txt_path.empty() || model_path.empty() || tokenizer_path.empty() ||
        out_cases_path.empty() || out_meta_path.empty()) {
        throw std::runtime_error(
            "--build-hellaswag requires --txt, --model, --tokenizer, --out-cases, --out-meta");
    }

    std::ifstream tf(txt_path);
    if (!tf) throw std::runtime_error("Cannot open HellaSwag txt: " + txt_path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(tf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }
    while (!lines.empty() && lines.back().empty()) lines.pop_back();
    if (lines.size() % 6u != 0u) {
        throw std::runtime_error("HellaSwag txt line count is not a multiple of 6");
    }
    const uint32_t total_tasks = static_cast<uint32_t>(lines.size() / 6u);
    if (start >= total_tasks || start + tasks_count > total_tasks) {
        throw std::runtime_error("Requested slice out of range for HellaSwag txt");
    }

    const auto remap = goss::GossTokenizer::read_goss_remap(model_path);
    goss::GossTokenizer tok;
    tok.load(tokenizer_path, remap);

    if (const auto p = std::filesystem::path(out_cases_path).parent_path(); !p.empty()) {
        std::filesystem::create_directories(p);
    }
    if (const auto p = std::filesystem::path(out_meta_path).parent_path(); !p.empty()) {
        std::filesystem::create_directories(p);
    }

    std::ofstream cf(out_cases_path);
    std::ofstream mf(out_meta_path);
    if (!cf || !mf) throw std::runtime_error("Failed to open output files");

    mf << "{\n  \"start\": " << start << ",\n  \"tasks\": " << tasks_count << ",\n  \"labels\": {\n";
    uint32_t max_len = 0u;
    uint64_t ctx_tok_sum = 0ull;

    for (uint32_t ti = 0u; ti < tasks_count; ++ti) {
        const uint32_t idx = start + ti;
        const size_t base = static_cast<size_t>(idx) * 6u;
        const std::string & ctx_str = lines[base];
        const int label = std::stoi(lines[base + 1u]);
        if (label < 0 || label > 3) {
            throw std::runtime_error("Invalid HellaSwag label at task " + std::to_string(idx));
        }
        const std::string prefix = ctx_str + " ";
        const auto ctx_ids = tok.encode(prefix);
        if (ctx_ids.empty()) {
            throw std::runtime_error("Empty context tokenization at task " + std::to_string(idx));
        }
        ctx_tok_sum += ctx_ids.size();

        char tname[32];
        std::snprintf(tname, sizeof(tname), "t%05u", idx);
        if (ti > 0u) mf << ",\n";
        mf << "    \"" << tname << "\": " << label;

        for (uint32_t e = 0u; e < 4u; ++e) {
            const auto ids = tok.encode(prefix + lines[base + 2u + e]);
            if (ids.size() <= ctx_ids.size()) {
                throw std::runtime_error("Empty continuation at task " + std::to_string(idx) + " ending " + std::to_string(e));
            }
            max_len = std::max<uint32_t>(max_len, static_cast<uint32_t>(ids.size()));
            cf << tname << "e" << e << "," << ctx_ids.size();
            for (int32_t id : ids) cf << "," << id;
            cf << "\n";
        }
    }
    mf << "\n  },\n  \"max_len\": " << max_len
       << ",\n  \"mean_ctx\": " << (double(ctx_tok_sum) / double(std::max<uint32_t>(1u, tasks_count)))
       << "\n}\n";

    std::printf("[bench] built %u tasks (%u cases) max_len=%u mean_ctx=%.1f -> %s\n",
                tasks_count, tasks_count * 4u, max_len,
                double(ctx_tok_sum) / double(std::max<uint32_t>(1u, tasks_count)),
                out_cases_path.c_str());
    return 0;
}

const char * prefill_pv_name(goss2::PrefillPvMode m) noexcept {
    switch (m) {
        case goss2::PrefillPvMode::Auto:      return "auto";
        case goss2::PrefillPvMode::Fp32Opt:   return "fp32";
        case goss2::PrefillPvMode::F16Pscale: return "f16_pscale";
        default:                              return "auto";
    }
}

void print_usage(const char * prog) {
    std::printf(
        "Usage:\n"
        "  %s --model <m.goss> --cases <cases.csv> [--trunk auto|w4|nl4]\n"
        "     [--mallard <g2ml>] [--[no-]mallard-idx-int8] [--mallard-block-topk 1|8]\n"
        "     [--w8-gqa <bin>] [--w8-gqa-mode off|kv|o|kvo]\n"
        "     [--prefill-a4 off|ffn|all] [--prefill-pv auto|fp32|f16_pscale]\n"
        "     [--prefill-flush lazy|async|sync] [--ub N] [--ctx N] [--pool N|auto]\n"
        "     [--active N] [--sparse N] [--max-cases N] [--self-check] [--no-sha256]\n"
        "  %s --build-hellaswag --txt <hellaswag.txt> --model <m.goss> --tokenizer <tok.json>\n"
        "     --out-cases <cases.csv> --out-meta <meta.json> [--start 0] [--tasks 500]\n",
        prog, prog);
}

} // namespace

int main(int argc, char ** argv) {
    try {
        std::string trunk = "auto";
        std::string model_path;
        std::string cases_path;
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
        uint32_t ctx = 16384u;
        uint32_t pool = 8192u;
        bool auto_pool = false;
        uint32_t active_tokens = 16384u;
        uint32_t sparse_prefill = 0u;
        uint32_t max_cases = 0u;
        bool self_check = false;
        bool verify_sha256 = true;

        bool build_hs = false;
        std::string hs_txt;
        std::string hs_tok;
        std::string hs_out_cases;
        std::string hs_out_meta;
        uint32_t hs_start = 0u;
        uint32_t hs_tasks = 500u;

        std::vector<std::string> pos_args;

        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            auto need = [&](const char * fl) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + fl);
                return argv[++i];
            };
            if (k == "--help" || k == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (k == "--build-hellaswag") build_hs = true;
            else if (k == "--txt") hs_txt = need("--txt");
            else if (k == "--tokenizer") hs_tok = need("--tokenizer");
            else if (k == "--out-cases") hs_out_cases = need("--out-cases");
            else if (k == "--out-meta") hs_out_meta = need("--out-meta");
            else if (k == "--start") hs_start = static_cast<uint32_t>(std::stoul(need("--start")));
            else if (k == "--tasks") hs_tasks = static_cast<uint32_t>(std::stoul(need("--tasks")));
            else if (k == "--model") model_path = need("--model");
            else if (k == "--cases") cases_path = need("--cases");
            else if (k == "--trunk") {
                trunk = need("--trunk");
                if (trunk != "auto" && trunk != "w4" && trunk != "nl4") {
                    throw std::runtime_error("Invalid --trunk: " + trunk);
                }
            } else if (k == "--mallard") mallard_path = need("--mallard");
            else if (k == "--mallard-idx-int8") mallard_idx_int8 = 1;
            else if (k == "--no-mallard-idx-int8") mallard_idx_int8 = 0;
            else if (k == "--mallard-block-topk") {
                mallard_block_topk = static_cast<uint32_t>(std::stoul(need("--mallard-block-topk")));
            } else if (k == "--w8-gqa") w8_gqa_path = need("--w8-gqa");
            else if (k == "--w8-gqa-mode") {
                if (!goss2::w8_gqa_parse_mode(need("--w8-gqa-mode"), w8_gqa_mode)) {
                    throw std::runtime_error("Invalid --w8-gqa-mode");
                }
                w8_gqa_mode_explicit = true;
            } else if (k == "--prefill-a4") {
                const std::string v = need("--prefill-a4");
                if (v == "off") prefill_a4 = goss2::PrefillA4Mode::Off;
                else if (v == "ffn") prefill_a4 = goss2::PrefillA4Mode::FfnOnly;
                else if (v == "all") prefill_a4 = goss2::PrefillA4Mode::All;
                else throw std::runtime_error("Invalid --prefill-a4");
            } else if (k == "--prefill-pv") {
                const std::string v = need("--prefill-pv");
                if (v == "auto") prefill_pv = goss2::PrefillPvMode::Auto;
                else if (v == "fp32") prefill_pv = goss2::PrefillPvMode::Fp32Opt;
                else if (v == "f16_pscale") prefill_pv = goss2::PrefillPvMode::F16Pscale;
                else throw std::runtime_error("Invalid --prefill-pv");
            } else if (k == "--prefill-flush") {
                const std::string v = need("--prefill-flush");
                if (v == "lazy") prefill_flush = goss2::PrefillFlushMode::LazyEvict;
                else if (v == "async") prefill_flush = goss2::PrefillFlushMode::AsyncSdma;
                else if (v == "sync") prefill_flush = goss2::PrefillFlushMode::StockSync;
                else throw std::runtime_error("Invalid --prefill-flush");
            } else if (k == "--ub") ub = static_cast<uint32_t>(std::stoul(need("--ub")));
            else if (k == "--ctx") ctx = static_cast<uint32_t>(std::stoul(need("--ctx")));
            else if (k == "--pool") {
                const std::string v = need("--pool");
                if (v == "auto") auto_pool = true;
                else {
                    auto_pool = false;
                    pool = static_cast<uint32_t>(std::stoul(v));
                }
            } else if (k == "--active") active_tokens = static_cast<uint32_t>(std::stoul(need("--active")));
            else if (k == "--sparse" || k == "--sparse-prefill") {
                sparse_prefill = static_cast<uint32_t>(std::stoul(need(k.c_str())));
            } else if (k == "--max-cases") max_cases = static_cast<uint32_t>(std::stoul(need("--max-cases")));
            else if (k == "--self-check") self_check = true;
            else if (k == "--no-sha256") verify_sha256 = false;
            else if (!k.empty() && k[0] == '-') throw std::runtime_error("Unknown flag: " + k);
            else pos_args.push_back(k);
        }

        if (build_hs) {
            return build_hellaswag_cases(hs_txt, model_path, hs_tok, hs_out_cases, hs_out_meta, hs_start, hs_tasks);
        }

        if (model_path.empty() && pos_args.size() >= 2u) {
            model_path = pos_args[0];
            cases_path = pos_args[1];
        } else if (cases_path.empty() && pos_args.size() >= 1u) {
            cases_path = pos_args[0];
        }
        if (model_path.empty() || cases_path.empty()) {
            print_usage(argv[0]);
            return 2;
        }

        auto cases = load_cases(cases_path);
        if (cases.empty()) throw std::runtime_error("No cases in " + cases_path);
        if (max_cases > 0u && max_cases < cases.size()) cases.resize(max_cases);

        goss2::GossFileProbeInfo pinfo{};
        std::string perr;
        if (!goss2::probe_goss_file_info(model_path, pinfo, &perr) ||
            pinfo.trunk == goss2::DetectedTrunk::Unknown) {
            throw std::runtime_error("Failed to probe model '" + model_path + "': " + perr);
        }
        const std::string detected = goss2::detected_trunk_name(pinfo.trunk);
        if (trunk != "auto" && trunk != detected) {
            throw std::runtime_error("Trunk mismatch: requested " + trunk + ", container encodes " + detected);
        }

        goss2::SpineConfig sc{};
        sc.model_path            = model_path;
        sc.mallard_path          = mallard_path;
        sc.trunk_format          = (pinfo.trunk == goss2::DetectedTrunk::Nl4I8G256)
                                 ? goss2::TrunkFormat::Nl4I8G256
                                 : goss2::TrunkFormat::SymW4G256;
        sc.verify_sha256         = verify_sha256;
        sc.sparse_prefill_tokens = sparse_prefill;
        sc.prefill_a4            = prefill_a4;
        sc.prefill_pv_mode       = prefill_pv;
        sc.prefill_flush_mode    = prefill_flush;
        sc.mallard_idx_int8      = mallard_idx_int8;
        sc.mallard_block_topk    = mallard_block_topk;
        sc.ledger.ctx_len        = ctx;
        sc.ledger.pool_tokens    = pool;
        sc.ledger.active_tokens  = active_tokens;
        sc.ledger.ub             = ub;
        sc.ledger.max_verify_n   = 8u;
        if (pinfo.vram_weight_bytes > 0ull) {
            sc.ledger.geom.trunk_weight_bytes = pinfo.vram_weight_bytes;
        }

        goss2::W8GqaMode eff_w8 = w8_gqa_mode;
        if (!w8_gqa_path.empty() && !w8_gqa_mode_explicit) {
            eff_w8 = mallard_path.empty() ? goss2::W8GqaMode::KvAndOut : goss2::W8GqaMode::OutOnly;
        }
        goss2::Goss2W8GqaSidecar w8_sidecar;
        if (!w8_gqa_path.empty() && eff_w8 != goss2::W8GqaMode::Disabled) {
            std::string w8_err;
            if (!w8_sidecar.load(w8_gqa_path, &w8_err)) throw std::runtime_error(w8_err);
            if (!mallard_path.empty() &&
                (eff_w8 == goss2::W8GqaMode::KvOnly || eff_w8 == goss2::W8GqaMode::KvAndOut)) {
                eff_w8 = goss2::W8GqaMode::OutOnly;
            }
            sc.sdma_ring_slots = 3u;
            sc.ledger.sdma_ring_bytes = w8_sidecar.required_ring_bytes(eff_w8, 3u);
        }

        if (auto_pool && mallard_path.empty()) {
            const auto sized = goss2::auto_size_pool_tokens(sc.ledger);
            if (!sized.ok) throw std::runtime_error("--pool auto failed:\n" + sized.report.format());
            sc.ledger.pool_tokens = sized.pool_tokens;
        }

        goss2::Goss2Spine spine;
        spine.init(sc);
        spine.set_gpu_topk(true);
        if (w8_sidecar.loaded() && eff_w8 != goss2::W8GqaMode::Disabled) {
            spine.bind_w8_gqa(w8_sidecar.binding(eff_w8));
        }

        const uint32_t chunk_max = sc.ledger.max_verify_n;
        std::printf("[bench] model=%s trunk=%s cases=%zu mallard=%s w8_gqa=%s prefill_a4=%s prefill_pv=%s free_mib=%.2f\n",
                    model_path.c_str(), detected.c_str(), cases.size(),
                    spine.mallard_active() ? "on" : "off",
                    goss2::w8_gqa_mode_name(eff_w8),
                    goss2::prefill_a4_mode_name(sc.prefill_a4),
                    prefill_pv_name(sc.prefill_pv_mode),
                    double(spine.hip_free_bytes_after_init()) / double(goss2::kMiB));

        if (self_check) {
            const Score b = score_case(spine, cases[0], chunk_max, false);
            const Score q = score_case(spine, cases[0], chunk_max, true);
            const double bm = b.nll_sum / double(b.n_tok);
            const double qm = q.nll_sum / double(q.n_tok);
            const double diff = std::fabs(bm - qm);
            std::printf("[bench] self_check case=%s batched=%.8f seq=%.8f delta=%.6e\n",
                        cases[0].name.c_str(), bm, qm, diff);
            if (diff >= 1e-3) {
                throw std::runtime_error("self_check failed: batched vs sequential delta >= 1e-3");
            }
        }

        const double t0 = now_s();
        uint64_t tok_total = 0ull;
        for (size_t i = 0u; i < cases.size(); ++i) {
            const Score s = score_case(spine, cases[i], chunk_max, false);
            tok_total += s.n_tok;
            std::printf("CASE %s nll_sum=%.10f n_tok=%u nll_mean=%.10f\n",
                        cases[i].name.c_str(), s.nll_sum, s.n_tok,
                        s.nll_sum / double(s.n_tok));
            if ((i + 1u) % 200u == 0u || i + 1u == cases.size()) {
                std::fprintf(stderr, "[bench] %zu/%zu cases (%.1f s)\n",
                             i + 1u, cases.size(), now_s() - t0);
                std::fflush(stderr);
            }
        }
        std::printf("[bench] scored %zu cases (%llu tokens) in %.2f s\n",
                    cases.size(), static_cast<unsigned long long>(tok_total), now_s() - t0);

        spine.release();
        w8_sidecar.release();
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[goss-bench-eval] error: %s\n", e.what());
        return 1;
    }
}
